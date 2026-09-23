"""KAP GPU 提交闸 — 本地 GPU 任务上卡前等待 KAP GPU1 空闲 (J3-C, 设计 §2.1).

gold-team 引擎容器由容器内 docker CLI spawn 且 ``--gpus device=1`` 恒落宿主
GPU1 (container_manager.py), 与 KAP 的算力池同卡。KAP 侧零改动 — 本闸只读
KAP 的观测端点 ``GET {KAP_GPU_QUEUE_URL}`` 作为协议载体:

    GPU1 忙 = 四条保守 OR (宁误判忙多等, 不误判闲撞卡):
      ① holders["1"] != null                — 有引擎持锁
      ② waiters[] 含 gpuIndex=1             — 有排队 waiter
      ③ ugq.pending[].eligibleGpus ∋ 1      — UGQ 有待派项瞄准 GPU1
      ④ packLedger.perGpu["1"].claimedMiB>0 — 打包账本有声明显存

    轮询 10s / 单次请求 timeout 2s / 等待上限 GOLD_TEAM_KAP_GATE_MAX_WAIT_SEC
    (默认 900s < TASK_TIMEOUT_SEC 960s, 保证 worker 级超时先掐闸)。

失效方向全部 fail-open (可用性不级联):
    - GOLD_TEAM_KAP_GATE=0            → 闸整体关闭, 基线行为
    - KAP 不可达                      → WARN (限频) 立即放行
    - 等待超时                        → 放行 + ERROR + waited_on_kap 标记
URL 口径错 = 恒不可达 = 恒 fail-open (退化为不开闸, 不会死锁)。
"""
from __future__ import annotations

import asyncio
import logging
import os
from time import monotonic
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ── defaults ────────────────────────────────────────────────────────────
DEFAULT_KAP_GPU_QUEUE_URL = "http://172.17.0.1:10588/api/production/gpu-queue"
# 宿主网关口径同 COMFYUI_HOST (docker-compose.v9.yml 同族)。

POLL_INTERVAL_SEC = 10.0        # 轮询间隔 = 双侧同时启动的碰撞窗口上界
REQUEST_TIMEOUT_SEC = 2.0       # 单次 GET timeout (内网 localhost 量级)
DEFAULT_MAX_WAIT_SEC = 900.0    # 等待上限 (< TASK_TIMEOUT_SEC 960s)

GATE_GPU_INDEX = 1              # 宿主 GPU1 — 引擎容器 --gpus device=1 恒落此卡

_GATE_ENV = "GOLD_TEAM_KAP_GATE"
_URL_ENV = "KAP_GPU_QUEUE_URL"
_MAX_WAIT_ENV = "GOLD_TEAM_KAP_GATE_MAX_WAIT_SEC"

# Rate limit for the unreachable-WARN (poll loop would spam every 10s otherwise)
_WARN_THROTTLE_SEC = 60.0
_last_unreachable_warn: float = 0.0


def gate_enabled() -> bool:
    """GOLD_TEAM_KAP_GATE 总闸 — 默认 "1" 开, "0" 关 (其余值按开处理)。"""
    return os.environ.get(_GATE_ENV, "1").strip() != "0"


def _max_wait_sec() -> float:
    raw = os.environ.get(_MAX_WAIT_ENV, "").strip()
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_MAX_WAIT_SEC
    except ValueError:
        logger.error("%s=%r not a number — using default %.0fs",
                     _MAX_WAIT_ENV, raw, DEFAULT_MAX_WAIT_SEC)
        return DEFAULT_MAX_WAIT_SEC


async def _fetch_snapshot(url: str) -> dict[str, Any]:
    """GET the gpu-queue observation endpoint, return parsed JSON.

    Raises on any transport/HTTP/parse failure — callers treat that as
    "KAP unreachable" (fail-open).
    """
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SEC) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.json()


def _gpu1_busy(data: Any) -> tuple[bool, list[str]]:
    """Four conservative OR checks against a gpu-queue snapshot's ``data``.

    Returns (busy, reasons).  Structural oddities (missing keys) read as
    NOT busy for that condition — the OR keeps the overall judgement
    conservative: any one positive signal means busy.
    """
    if not isinstance(data, dict):
        return False, []
    gpu = str(GATE_GPU_INDEX)
    reasons: list[str] = []

    # ① holders[gpu] != null — an engine holds the lock
    holders = data.get("holders")
    if isinstance(holders, dict) and holders.get(gpu) is not None:
        reasons.append(f"holders[{gpu}]={holders.get(gpu)}")

    # ② waiters[] contains gpuIndex — someone queued for the card
    waiters = data.get("waiters")
    if isinstance(waiters, list):
        for w in waiters:
            if isinstance(w, dict) and str(w.get("gpuIndex")) == gpu:
                reasons.append(f"waiter engine={w.get('engine')!r} queued on gpu {gpu}")
                break

    # ③ ugq.pending[].eligibleGpus ∋ gpu — a pending UGQ item targets the card
    pending = (data.get("ugq") or {}).get("pending") if isinstance(data.get("ugq"), dict) else None
    if isinstance(pending, list):
        for p in pending:
            if isinstance(p, dict) and gpu in [str(g) for g in (p.get("eligibleGpus") or [])]:
                reasons.append(f"ugq.pending engine={p.get('engine')!r} eligible on gpu {gpu}")
                break

    # ④ packLedger.perGpu[gpu].claimedMiB > 0 — packed engines claim VRAM
    per_gpu = ((data.get("packLedger") or {}).get("perGpu")
               if isinstance(data.get("packLedger"), dict) else None)
    if isinstance(per_gpu, dict):
        entry = per_gpu.get(gpu)
        if isinstance(entry, dict) and (entry.get("claimedMiB") or 0) > 0:
            reasons.append(f"packLedger.perGpu[{gpu}].claimedMiB={entry.get('claimedMiB')}")

    return bool(reasons), reasons


def _warn_unreachable_throttled(err: Exception) -> None:
    global _last_unreachable_warn
    now = monotonic()
    if now - _last_unreachable_warn < _WARN_THROTTLE_SEC:
        return
    _last_unreachable_warn = now
    logger.warning("KAP gpu-queue unreachable (%s: %s) — gate FAIL-OPEN, proceeding",
                   type(err).__name__, err)


async def wait_for_kap_gpu_free(
    task_id: str,
    *,
    wait: bool = True,
    poll_interval_sec: float | None = None,
) -> dict[str, Any]:
    """Block until KAP's GPU1 is free (or a fail-open path fires).

    Args:
        task_id: calling task's ID (logging/observability only).
        wait: True = poll up to the max wait (local GPU engines — the gate's
            real purpose).  False = single check, never wait (ComfyUI tasks:
            they merge with KAP inside ComfyUI's own queue; waiting would be
            double-queuing — 过闸不等待).
        poll_interval_sec: override POLL_INTERVAL_SEC (tests).

    Returns a result dict:
        outcome: "disabled" | "free" | "busy_pass" | "unreachable" | "timeout"
        waited_on_kap: True only on timeout (executor marks task metadata)
        reasons: why the card read busy (last observation)
        waited_sec: seconds spent waiting
    """
    started = monotonic()
    result: dict[str, Any] = {"waited_on_kap": False, "reasons": [], "waited_sec": 0.0}

    if not gate_enabled():
        result["outcome"] = "disabled"
        return result

    url = os.environ.get(_URL_ENV, "").strip() or DEFAULT_KAP_GPU_QUEUE_URL
    interval = poll_interval_sec if poll_interval_sec is not None else POLL_INTERVAL_SEC
    deadline = started + _max_wait_sec()

    while True:
        try:
            payload = await _fetch_snapshot(url)
            busy, reasons = _gpu1_busy(payload.get("data", payload) if isinstance(payload, dict) else payload)
        except Exception as e:  # transport / HTTP status / JSON parse
            _warn_unreachable_throttled(e)
            result["outcome"] = "unreachable"
            return result

        if not busy:
            result.update(outcome="free", waited_sec=round(monotonic() - started, 1))
            return result

        if not wait:
            # ComfyUI pass-through: observe, log, never hold the task.
            logger.info("[kap-gate] task %s: KAP GPU1 busy (%s) — ComfyUI pass-through, "
                        "not waiting (ComfyUI queue merges with KAP)",
                        task_id, "; ".join(reasons))
            result.update(outcome="busy_pass", reasons=reasons,
                          waited_sec=round(monotonic() - started, 1))
            return result

        if monotonic() >= deadline:
            # 显式声明「等不起」: 放行 + ERROR + 标记留对账线索 (kmc 侧可观测)
            logger.error("[kap-gate] task %s: KAP GPU1 still busy after %.0fs max wait "
                         "(%s) — FAIL-OPEN proceeding; collision risk accepted",
                         task_id, _max_wait_sec(), "; ".join(reasons))
            result.update(outcome="timeout", waited_on_kap=True, reasons=reasons,
                          waited_sec=round(monotonic() - started, 1))
            return result

        logger.info("[kap-gate] task %s: KAP GPU1 busy (%s) — waiting %.0fs (max %.0fs)",
                    task_id, "; ".join(reasons), interval, _max_wait_sec())
        await asyncio.sleep(interval)
