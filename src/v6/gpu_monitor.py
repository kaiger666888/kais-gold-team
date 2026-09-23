"""GPU VRAM monitor and manager.

Provides real-time VRAM usage tracking, allocation checks, and per-engine
memory accounting.  Uses ``nvidia-smi`` for hardware-level readings plus
an in-process registry for per-engine estimates.

J3-B (2026-09-23) 真值修复, 见 docs/j3-priority-and-crossaccount-design.md §2.0:
容器经 CDI 锚定宿主 GPU 后容器内只可见一张卡 (重编号为 index 0), 旧
``DEFAULT_GPU_INDEX = 1`` 沿用宿主编号 → 查询恒失败 → 假分支恒报满额空闲。
现在: index 由 :func:`resolve_gpu_index` 解析 (UUID 反查优先), 查询失败
fail-closed (``ok=False`` → ``can_allocate`` False / 观测输出 degraded),
``GOLD_TEAM_GPU_FAIL_OPEN=1`` 保留旧 fail-open 作逃生口 (默认关)。
"""
from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass, field
from time import monotonic
from typing import Any

logger = logging.getLogger(__name__)

# ── defaults ────────────────────────────────────────────────────────────
DEFAULT_GPU_INDEX = 1          # HOST numbering: RTX 3090 (CUDA inference primary).
                               # ⚠️ Container-local numbering differs under CDI —
                               # never use this directly; go through resolve_gpu_index().
VRAM_RESERVE_MB = 2048         # keep 2 GB for system / misc
VRAM_TOTAL_MB = 24576           # RTX 3090

# J3-B env keys
_GPU_UUID_ENV = "GOLD_TEAM_GPU_UUID"        # CDI-pinned GPU UUID (host numbering immune)
_FAIL_OPEN_ENV = "GOLD_TEAM_GPU_FAIL_OPEN"  # "1" = legacy fail-open escape hatch (default off)

# Rate limit for repeated ERROR logs (seconds between same-key emissions)
_ERROR_THROTTLE_SEC = 30.0
_last_error_at: dict[str, float] = {}

# Cache of the resolved container-local GPU index (None = not yet resolved;
# only unambiguous resolutions are cached — the loud fallback re-resolves)
_resolved_gpu_index: int | None = None


def _log_error_throttled(key: str, msg: str, *args: Any) -> None:
    """ERROR at most once per _ERROR_THROTTLE_SEC per key (poll loops spam otherwise)."""
    now = monotonic()
    if now - _last_error_at.get(key, 0.0) < _ERROR_THROTTLE_SEC:
        return
    _last_error_at[key] = now
    logger.error(msg, *args)


def _fail_open_enabled() -> bool:
    """GOLD_TEAM_GPU_FAIL_OPEN=1 → restore legacy fail-open (rollback hatch)."""
    return os.environ.get(_FAIL_OPEN_ENV, "").strip() == "1"

# ── data classes ──────────────────────────────────────────────────────────

@dataclass
class EngineMemoryRecord:
    """Tracks a single engine's VRAM footprint."""
    engine_id: str
    vram_mb: int
    loaded_at: float = field(default_factory=monotonic)   # last acquire
    last_used_at: float = field(default_factory=monotonic)

    def touch(self) -> None:
        self.last_used_at = monotonic()


@dataclass
class GPUStatus:
    total_mb: int
    used_mb: int
    free_mb: int
    gpu_name: str = ""
    gpu_index: int = DEFAULT_GPU_INDEX
    # J3-B fail-closed: ok=False marks an unresolvable/failed query — used/free
    # are then meaningless fabrications and must not gate any allocation.
    ok: bool = True
    error: str = ""


# ── singleton state ───────────────────────────────────────────────────────

_engine_records: dict[str, EngineMemoryRecord] = {}


def register_engine(engine_id: str, vram_mb: int) -> None:
    """Register an engine's expected VRAM footprint (called by EnginePool)."""
    if engine_id in _engine_records:
        _engine_records[engine_id].vram_mb = vram_mb
        return
    _engine_records[engine_id] = EngineMemoryRecord(engine_id=engine_id, vram_mb=vram_mb)


def unregister_engine(engine_id: str) -> None:
    _engine_records.pop(engine_id, None)


def touch_engine(engine_id: str) -> None:
    """Mark *engine_id* as recently used (LRU bookkeeping)."""
    rec = _engine_records.get(engine_id)
    if rec:
        rec.touch()


def mark_unloaded(engine_id: str) -> None:
    """Remove a loaded engine from accounting (after actual unload)."""
    _engine_records.pop(engine_id, None)


# ── hardware queries ────────────────────────────────────────────────────

def _list_visible_gpus() -> list[tuple[str, str]]:
    """Return ``[(index, uuid), ...]`` for GPUs visible to this process
    (container-local numbering).  Empty list = nvidia-smi failed / no GPU."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode != 0:
            return []
        rows: list[tuple[str, str]] = []
        for line in r.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] and parts[1]:
                rows.append((parts[0], parts[1]))
        return rows
    except Exception:
        return []


def resolve_gpu_index() -> int | None:
    """Resolve the container-local nvidia-smi index of the inference GPU.

    Precedence (J3 design §2.0):
      1. ``GOLD_TEAM_GPU_UUID`` set → reverse-lookup by UUID (compose CDI
         pinning is UUID-expressed, so this is renumbering-immune);
      2. exactly one visible GPU → that index (CDI single-card containers
         are always renumbered to 0 — the root cause of the old bug);
      3. multiple visible GPUs without UUID → ``DEFAULT_GPU_INDEX`` fallback
         + loud ERROR (missing config must not be silent).

    Returns ``None`` when the card cannot be identified (no visible GPU, or
    a configured UUID that matches nothing) — callers must treat that as
    fail-closed, never as "card is free".
    """
    global _resolved_gpu_index
    if _resolved_gpu_index is not None:
        return _resolved_gpu_index

    gpus = _list_visible_gpus()
    uuid_env = os.environ.get(_GPU_UUID_ENV, "").strip()

    if uuid_env:
        for idx, uuid in gpus:
            if uuid.lower() == uuid_env.lower():
                _resolved_gpu_index = int(idx)
                logger.info("GPU index resolved via %s=%s → container index %s",
                            _GPU_UUID_ENV, uuid_env, idx)
                return _resolved_gpu_index
        _log_error_throttled(
            "uuid-miss",
            "%s=%s matches none of the %d visible GPU(s) %s — GPU queries "
            "fail-closed (can_allocate=False); fix the UUID or unset it",
            _GPU_UUID_ENV, uuid_env, len(gpus), [u for _, u in gpus],
        )
        return None

    if len(gpus) == 1:
        _resolved_gpu_index = int(gpus[0][0])
        logger.info("Single visible GPU → container index %s (CDI single-card)", gpus[0][0])
        return _resolved_gpu_index

    if not gpus:
        _log_error_throttled(
            "no-gpu",
            "nvidia-smi reports no visible GPU — GPU queries fail-closed "
            "(can_allocate=False); set %s=1 only to restore legacy fail-open",
            _FAIL_OPEN_ENV,
        )
        return None

    # Multiple visible GPUs and no UUID pin — fall back loudly: in a
    # CDI-renumbered container DEFAULT_GPU_INDEX may point at the wrong card.
    _log_error_throttled(
        "multi-gpu",
        "%d GPUs visible and %s unset — falling back to DEFAULT_GPU_INDEX=%d, "
        "which may not be the pinned card; set %s to the CDI-pinned UUID",
        len(gpus), _GPU_UUID_ENV, DEFAULT_GPU_INDEX, _GPU_UUID_ENV,
    )
    return DEFAULT_GPU_INDEX


def _failed_status(reason: str) -> GPUStatus:
    """Query-failure result — fail-closed unless the fail-open hatch is set.

    The old code translated "cannot see the card" into "the card is empty";
    that is exactly the bug J3-B fixes.  Query failure must read as REFUSE.
    """
    if _fail_open_enabled():
        logger.warning("nvidia-smi query failed (%s) — %s=1 fail-open active, "
                       "fabricating fully-free VRAM", reason, _FAIL_OPEN_ENV)
        return GPUStatus(total_mb=VRAM_TOTAL_MB, used_mb=0, free_mb=VRAM_TOTAL_MB)
    return GPUStatus(total_mb=VRAM_TOTAL_MB, used_mb=0, free_mb=0, ok=False, error=reason)


def _query_nvidia_smi(gpu_index: int | None = None) -> GPUStatus:
    """Query VRAM usage of *gpu_index*.

    ``gpu_index=None`` (the default) resolves via :func:`resolve_gpu_index`;
    an explicit index is honoured as-is (tests / multi-GPU callers).
    """
    if gpu_index is None:
        gpu_index = resolve_gpu_index()
        if gpu_index is None:
            return _failed_status("GPU index unresolvable (no visible GPU or UUID mismatch)")
    try:
        # memory.used, memory.total
        r = subprocess.run(
            ["nvidia-smi", "-i", str(gpu_index),
             "--query-gpu=memory.used,memory.total,name",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode != 0:
            err = (r.stderr or "").strip().splitlines()
            detail = err[0][:200] if err else f"returncode={r.returncode}"
            return _failed_status(f"nvidia-smi -i {gpu_index}: {detail}")
        parts = [p.strip() for p in r.stdout.strip().split(",")]
        used_mb = int(parts[0]) if parts else 0
        total_mb = int(parts[1]) if len(parts) > 1 else VRAM_TOTAL_MB
        gpu_name = parts[2] if len(parts) > 2 else ""
        return GPUStatus(
            total_mb=total_mb,
            used_mb=used_mb,
            free_mb=max(0, total_mb - used_mb),
            gpu_name=gpu_name,
            gpu_index=gpu_index,
        )
    except Exception as e:
        return _failed_status(f"nvidia-smi exception: {e}")


def get_gpu_vram_usage(gpu_index: int | None = None) -> dict[str, Any]:
    """Return ``{"total_mb", "used_mb", "free_mb", "gpu_name", "degraded"}``.

    Degraded (query failed / index unresolvable): ``degraded=true`` and null
    readings — never fabricated numbers.
    """
    s = _query_nvidia_smi(gpu_index)
    if not s.ok:
        return {
            "degraded": True,
            "total_mb": s.total_mb,
            "used_mb": None,
            "free_mb": None,
            "gpu_name": s.gpu_name,
        }
    return {
        "degraded": False,
        "total_mb": s.total_mb,
        "used_mb": s.used_mb,
        "free_mb": s.free_mb,
        "gpu_name": s.gpu_name,
    }


def can_allocate(require_mb: int, gpu_index: int | None = None) -> bool:
    """True if *require_mb* can fit after reserving VRAM_RESERVE_MB.

    Fail-closed (J3 §2.0): a failed/unresolvable query returns False —
    "cannot see the card" must mean "do not allocate", never "all green".
    """
    s = _query_nvidia_smi(gpu_index)
    if not s.ok:
        _log_error_throttled(
            "can-allocate",
            "can_allocate(%d MB) FAIL-CLOSED: GPU query failed (%s) — refusing; "
            "set %s=1 only to restore legacy fail-open",
            require_mb, s.error or "unknown", _FAIL_OPEN_ENV,
        )
        return False
    return s.free_mb >= require_mb + VRAM_RESERVE_MB


def get_active_engines() -> list[dict[str, Any]]:
    """Return currently-loaded engines sorted by last-used (oldest first = LRU head)."""
    now = monotonic()
    return [
        {
            "engine_id": r.engine_id,
            "vram_mb": r.vram_mb,
            "loaded_at": r.loaded_at,
            "last_used_at": r.last_used_at,
            "idle_seconds": round(now - r.last_used_at, 1),
        }
        for r in sorted(_engine_records.values(), key=lambda r: r.last_used_at)
    ]


def auto_evict(require_mb: int, gpu_index: int | None = None) -> list[str]:
    """Evict LRU engines until *require_mb* (+reserve) can be allocated.

    Returns list of evicted engine IDs (callers must perform actual unload).
    Degraded readings (J3-B) skip eviction entirely — an eviction decision
    based on a blind query would unload live engines for no verified gain.
    """
    evicted: list[str] = []
    s = _query_nvidia_smi(gpu_index)
    if not s.ok:
        _log_error_throttled(
            "auto-evict",
            "auto_evict(%d MB) skipped: GPU query degraded (%s) — no basis to evict",
            require_mb, s.error or "unknown",
        )
        return evicted
    # work on a snapshot sorted LRU → MRU
    snapshot = sorted(_engine_records.values(), key=lambda r: r.last_used_at)
    for rec in snapshot:
        if can_allocate(require_mb, gpu_index):
            break
        evicted.append(rec.engine_id)
        mark_unloaded(rec.engine_id)
        logger.info("GPU auto-evict: unloaded '%s' (%d MB)", rec.engine_id, rec.vram_mb)
    return evicted


def force_unload_engine(engine_name: str) -> bool:
    """Remove engine from accounting. Returns True if it was tracked."""
    if engine_name in _engine_records:
        mark_unloaded(engine_name)
        return True
    return False
