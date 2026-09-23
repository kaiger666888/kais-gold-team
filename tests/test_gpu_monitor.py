"""J3-B GPU 真值修复测试 — gpu_monitor fail-closed / resolve_gpu_index / comfyui profile.

设计锚点: docs/j3-priority-and-crossaccount-design.md §2.0
  - 假分支 fail-closed: _query_nvidia_smi 失败 → GPUStatus(ok=False);
    can_allocate → False; get_gpu_vram_usage → degraded + null 读数。
  - resolve_gpu_index: GOLD_TEAM_GPU_UUID 反查 / 单卡自动 / 多卡兜底+ERROR。
  - GOLD_TEAM_GPU_FAIL_OPEN=1 逃生口回退旧 fail-open。
  - comfyui.py profile vram_available_mb 启动取真值 (degraded → 0)。
"""
from __future__ import annotations

import pytest

import src.v6.gpu_monitor as gm
from src.v6.gpu_monitor import (
    DEFAULT_GPU_INDEX,
    VRAM_TOTAL_MB,
    _query_nvidia_smi,
    can_allocate,
    get_gpu_vram_usage,
    resolve_gpu_index,
)


class _FakeCompleted:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


@pytest.fixture(autouse=True)
def _reset_resolution_state(monkeypatch):
    """Isolate module-level resolution cache + ERROR throttle between tests."""
    monkeypatch.setattr(gm, "_resolved_gpu_index", None)
    monkeypatch.setattr(gm, "_last_error_at", {})


def _patch_smi(monkeypatch, *, listing: str = "", memory: str = "", rc: int = 0, exc: Exception | None = None):
    """Patch subprocess.run as seen by gpu_monitor, dispatching on the query field."""
    def fake_run(cmd, *args, **kwargs):
        if exc is not None:
            raise exc
        if "--query-gpu=index,uuid" in cmd:
            return _FakeCompleted(rc, listing)
        return _FakeCompleted(rc, memory)
    monkeypatch.setattr(gm.subprocess, "run", fake_run)


# ── 假分支 fail-closed (设计 §2.0 修复核心) ────────────────────────────────

def test_failed_query_returns_ok_false(monkeypatch):
    """returncode≠0 (容器内 -i 1 "No devices were found" 场景) → ok=False, 不编造空闲。"""
    _patch_smi(monkeypatch, memory="", rc=1)
    s = _query_nvidia_smi(gpu_index=1)
    assert s.ok is False
    assert s.free_mb == 0
    assert s.used_mb == 0
    assert s.error  # 原因留痕


def test_failed_query_exception_returns_ok_false(monkeypatch):
    """subprocess 抛异常 (无 nvidia-smi / 超时) → 同样 ok=False。"""
    _patch_smi(monkeypatch, exc=FileNotFoundError("nvidia-smi"))
    s = _query_nvidia_smi(gpu_index=1)
    assert s.ok is False


def test_can_allocate_fail_closed_on_blind_query(monkeypatch):
    """查询失败时 can_allocate 必须 False — "看不见卡"≠"卡是空的"。"""
    _patch_smi(monkeypatch, memory="", rc=1)
    assert can_allocate(1) is False
    assert can_allocate(23000) is False


def test_get_gpu_vram_usage_degraded_shape(monkeypatch):
    """degraded 输出: degraded=true, used/free=null — 不再恒报 free=24G。"""
    _patch_smi(monkeypatch, memory="", rc=1)
    info = get_gpu_vram_usage()
    assert info["degraded"] is True
    assert info["used_mb"] is None
    assert info["free_mb"] is None


def test_healthy_query_reports_truth(monkeypatch):
    _patch_smi(monkeypatch, listing="0, GPU-xxx", memory="1200, 24576, NVIDIA GeForce RTX 3090")
    info = get_gpu_vram_usage()
    assert info["degraded"] is False
    assert info["used_mb"] == 1200
    assert info["free_mb"] == 24576 - 1200
    assert info["gpu_name"] == "NVIDIA GeForce RTX 3090"
    # can_allocate 尊重 reserve (24576-1200=23376; 23376-2048 >= 21000)
    assert can_allocate(21000) is True
    assert can_allocate(22000) is False


# ── 逃生口 GOLD_TEAM_GPU_FAIL_OPEN=1 (默认关) ──────────────────────────────

def test_fail_open_env_restores_legacy_behaviour(monkeypatch):
    """=1 → 回退旧 fail-open: 失败报满额空闲, can_allocate 恒真 (回滚序列用)。"""
    monkeypatch.setenv("GOLD_TEAM_GPU_FAIL_OPEN", "1")
    _patch_smi(monkeypatch, memory="", rc=1)
    s = _query_nvidia_smi(gpu_index=1)
    assert s.ok is True
    assert s.free_mb == VRAM_TOTAL_MB
    # 旧世界语义: 假报 free=24576 → 22000+reserve 放行 (bug 即在此 — 看不见卡也放行)
    assert can_allocate(22000) is True


def test_fail_open_disabled_by_default(monkeypatch):
    monkeypatch.delenv("GOLD_TEAM_GPU_FAIL_OPEN", raising=False)
    _patch_smi(monkeypatch, memory="", rc=1)
    assert gm._fail_open_enabled() is False


# ── resolve_gpu_index 三层解析 (设计 §2.0 修复 1) ──────────────────────────

def test_resolve_by_uuid_env(monkeypatch):
    """GOLD_TEAM_GPU_UUID 设定 → 反查容器内 index (重编号免疫)。"""
    monkeypatch.setattr(gm, "_resolved_gpu_index", None)
    monkeypatch.setenv("GOLD_TEAM_GPU_UUID", "GPU-BBB")
    _patch_smi(monkeypatch, listing="0, GPU-AAA\n1, GPU-BBB\n2, GPU-CCC\n")
    assert resolve_gpu_index() == 1


def test_resolve_uuid_not_found_returns_none(monkeypatch):
    """UUID 配错 (容器看不见该卡) → None → fail-closed, 不静默指到别的卡。"""
    monkeypatch.setenv("GOLD_TEAM_GPU_UUID", "GPU-ZZZ")
    _patch_smi(monkeypatch, listing="0, GPU-AAA\n")
    assert resolve_gpu_index() is None
    # None 下查询 → ok=False → can_allocate False
    _patch_smi(monkeypatch, listing="0, GPU-AAA\n", memory="100, 24576, x", rc=0)
    assert can_allocate(100) is False


def test_resolve_single_visible_gpu(monkeypatch):
    """CDI 单卡容器 (重编号为 0) → 取该卡 index=0, 不再用宿主编号 1。"""
    monkeypatch.delenv("GOLD_TEAM_GPU_UUID", raising=False)
    _patch_smi(monkeypatch, listing="0, GPU-AAA\n")
    assert resolve_gpu_index() == 0


def test_resolve_multi_gpu_falls_back_to_default(monkeypatch):
    """多卡可见且未设 UUID → 兜底 DEFAULT_GPU_INDEX (响亮 ERROR 路径)。"""
    monkeypatch.delenv("GOLD_TEAM_GPU_UUID", raising=False)
    _patch_smi(monkeypatch, listing="0, GPU-AAA\n1, GPU-BBB\n")
    assert resolve_gpu_index() == DEFAULT_GPU_INDEX


def test_resolve_no_visible_gpu_returns_none(monkeypatch):
    monkeypatch.delenv("GOLD_TEAM_GPU_UUID", raising=False)
    _patch_smi(monkeypatch, listing="", rc=1)
    assert resolve_gpu_index() is None


def test_resolve_result_is_cached(monkeypatch):
    """解析成功后缓存 — 不必每次查询都跑两遍 nvidia-smi。"""
    monkeypatch.delenv("GOLD_TEAM_GPU_UUID", raising=False)
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(cmd[3] if len(cmd) > 3 else str(cmd))
        return _FakeCompleted(0, "0, GPU-AAA\n")
    monkeypatch.setattr(gm.subprocess, "run", fake_run)

    assert resolve_gpu_index() == 0
    assert resolve_gpu_index() == 0
    listing_calls = [c for c in calls if "index,uuid" in str(c)]
    assert len(listing_calls) == 1


def test_unresolvable_index_short_circuits_without_nvidia_smi_call(monkeypatch):
    """index 不可解析时 _query_nvidia_smi 直接 fail-closed (不再跑 -i None)。"""
    monkeypatch.setenv("GOLD_TEAM_GPU_UUID", "GPU-ZZZ")
    called = []

    def fake_run(cmd, *args, **kwargs):
        called.append(cmd)
        return _FakeCompleted(0, "0, GPU-AAA\n")
    monkeypatch.setattr(gm.subprocess, "run", fake_run)

    assert _query_nvidia_smi().ok is False
    # 只有 resolve 的 listing 调用, 没有走到 memory 查询
    assert all("memory.used" not in str(c) for c in called)


# ── auto_evict 伴生守卫: degraded 不驱逐 ──────────────────────────────────

def test_auto_evict_skipped_when_degraded(monkeypatch):
    """盲读不作为驱逐依据 — 不卸载在跑引擎。"""
    _patch_smi(monkeypatch, memory="", rc=1)
    gm.register_engine("fake-engine", 16000)
    try:
        assert gm.auto_evict(24000) == []
        assert gm.get_active_engines()  # 记录未被清掉
    finally:
        gm.unregister_engine("fake-engine")


# ── comfyui profile 启动真值 (设计 §2.0 修复 3) ───────────────────────────

def test_comfyui_primary_vram_available_from_truth(monkeypatch):
    """comfyui-primary profile 的 24576 硬编码 → 构造时取 nvidia-smi 真值。"""
    import src.v6.engines.comfyui as comfy
    monkeypatch.setattr(comfy, "get_gpu_vram_usage",
                        lambda: {"degraded": False, "total_mb": 24576,
                                 "used_mb": 1200, "free_mb": 23376, "gpu_name": "x"})
    engine = comfy.ComfyUIEngine(host="127.0.0.1", port=8188, engine_id="comfyui-primary")
    assert engine.capabilities.vram_available_mb == 23376
    assert engine.capabilities.vram_total_mb == 24576  # 声明容量不动


def test_comfyui_primary_degraded_takes_zero(monkeypatch):
    """degraded → 保守取 0, 触发路由降级路径而非假设空卡。"""
    import src.v6.engines.comfyui as comfy
    monkeypatch.setattr(comfy, "get_gpu_vram_usage",
                        lambda: {"degraded": True, "total_mb": 24576,
                                 "used_mb": None, "free_mb": None, "gpu_name": ""})
    engine = comfy.ComfyUIEngine(host="127.0.0.1", port=8188, engine_id="comfyui-primary")
    assert engine.capabilities.vram_available_mb == 0


def test_comfyui_fallback_profile_resolves_too(monkeypatch):
    """legacy 单引擎 fallback profile 同样取真值。"""
    import src.v6.engines.comfyui as comfy
    monkeypatch.setattr(comfy, "get_gpu_vram_usage",
                        lambda: {"degraded": False, "total_mb": 24576,
                                 "used_mb": 4576, "free_mb": 20000, "gpu_name": "x"})
    engine = comfy.ComfyUIEngine(host="127.0.0.1", port=8188)  # engine_id 默认 fallback
    assert engine.engine_id != "comfyui-primary"
    assert engine.capabilities.vram_available_mb == 20000


def test_comfyui_auxiliary_keeps_static_profile(monkeypatch):
    """auxiliary 在宿主 3060 Ti — 容器看不见, 静态 5500 不动 (不是这张卡的真值)。"""
    import src.v6.engines.comfyui as comfy
    monkeypatch.setattr(comfy, "get_gpu_vram_usage",
                        lambda: {"degraded": False, "total_mb": 24576,
                                 "used_mb": 0, "free_mb": 24576, "gpu_name": "x"})
    engine = comfy.ComfyUIEngine(host="127.0.0.1", port=8189, engine_id="comfyui-auxiliary")
    assert engine.capabilities.vram_available_mb == 5500


def test_comfyui_profile_dicts_not_mutated_across_instances(monkeypatch):
    """per-instance 拷贝 — 构造多个实例不污染模块级 profile 字典。"""
    import src.v6.engines.comfyui as comfy
    monkeypatch.setattr(comfy, "get_gpu_vram_usage",
                        lambda: {"degraded": False, "total_mb": 24576,
                                 "used_mb": 0, "free_mb": 21000, "gpu_name": "x"})
    comfy.ComfyUIEngine(host="127.0.0.1", port=8188, engine_id="comfyui-primary")
    assert comfy._ENGINE_PROFILES["comfyui-primary"]["vram_available_mb"] is None
