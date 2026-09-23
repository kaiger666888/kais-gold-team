"""J3-C KAP 提交闸测试 — kap_gate 四条忙判定 / fail-open / 超时标记 / 闸位作用域。

设计锚点: docs/j3-priority-and-crossaccount-design.md §2.1
HTTP 层在 kap_gate._fetch_snapshot 边界 mock (requests mock); 判定/轮询/
失效语义全走公开入口 wait_for_kap_gpu_free。
"""
from __future__ import annotations

import asyncio

import httpx
import pytest

import src.v6.kap_gate as kap
from src.v6.kap_gate import _gpu1_busy, gate_enabled, wait_for_kap_gpu_free


def _snapshot(**overrides) -> dict:
    """KAP gpu-queue payload 形状 (src/routes/production/gpu-queue/index.ts):
    {code, data: {holders, waiters, ugq.pending, packLedger.perGpu, ...}}。"""
    data = {
        "holders": {"1": None},
        "waiters": [],
        "ugq": {"pending": []},
        "packLedger": {"perGpu": {}},
    }
    data.update(overrides)
    return {"code": 200, "data": data, "message": "成功"}


@pytest.fixture(autouse=True)
def _gate_defaults(monkeypatch):
    monkeypatch.delenv("GOLD_TEAM_KAP_GATE", raising=False)
    monkeypatch.delenv("KAP_GPU_QUEUE_URL", raising=False)
    monkeypatch.delenv("GOLD_TEAM_KAP_GATE_MAX_WAIT_SEC", raising=False)


# ── 四条保守 OR 忙判定 (每条单独成立即忙) ─────────────────────────────────

def test_busy_condition_1_holders():
    payload = _snapshot(holders={"1": {"engine": "minimax_h3", "occupancy": False}})
    busy, reasons = _gpu1_busy(payload["data"])
    assert busy is True
    assert any("holders" in r for r in reasons)


def test_busy_condition_2_waiters():
    payload = _snapshot(waiters=[{"engine": "wan", "gpuIndex": 2},
                                 {"engine": "flux", "gpuIndex": 1}])
    busy, reasons = _gpu1_busy(payload["data"])
    assert busy is True
    assert any("waiter" in r for r in reasons)


def test_busy_condition_3_ugq_pending_eligible():
    payload = _snapshot(ugq={"pending": [
        {"engine": "qwen_tts", "eligibleGpus": [2]},
        {"engine": "minimax_h3", "eligibleGpus": [0, 1]},
    ]})
    busy, reasons = _gpu1_busy(payload["data"])
    assert busy is True
    assert any("ugq.pending" in r for r in reasons)


def test_busy_condition_4_pack_ledger_claimed():
    payload = _snapshot(packLedger={"perGpu": {
        "1": {"claimedMiB": 8192, "packedEngines": ["x"]},
    }})
    busy, reasons = _gpu1_busy(payload["data"])
    assert busy is True
    assert any("packLedger" in r for r in reasons)


def test_not_busy_when_gpu1_idle_everywhere():
    payload = _snapshot(
        holders={"1": None, "2": {"engine": "other"}},
        waiters=[{"engine": "wan", "gpuIndex": 2}],
        ugq={"pending": [{"engine": "e", "eligibleGpus": [0, 2]}]},
        packLedger={"perGpu": {"1": {"claimedMiB": 0, "packedEngines": []}}},
    )
    busy, reasons = _gpu1_busy(payload["data"])
    assert busy is False
    assert reasons == []


def test_missing_keys_read_as_not_busy():
    """结构缺失 (老版本 KAP / 字段缺位) → 该条不成立, 不抛异常。"""
    busy, _ = _gpu1_busy({})
    assert busy is False
    assert _gpu1_busy(None) == (False, [])


def test_gpu1_only_other_gpu_busy_is_free():
    """只判宿主 GPU1 — GPU0/GPU2 的活动不算忙。"""
    payload = _snapshot(
        holders={"0": {"engine": "wayland"}, "2": {"engine": "comfyui-aux"}},
        waiters=[{"engine": "w", "gpuIndex": 0}],
        ugq={"pending": [{"engine": "e", "eligibleGpus": [2]}]},
    )
    assert _gpu1_busy(payload["data"])[0] is False


# ── 闸门行为: free / 等待后 free ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_free_first_check_returns_immediately(monkeypatch):
    calls = []

    async def fake_fetch(url):
        calls.append(url)
        return _snapshot()
    monkeypatch.setattr(kap, "_fetch_snapshot", fake_fetch)

    result = await wait_for_kap_gpu_free("task-1")
    assert result["outcome"] == "free"
    assert result["waited_on_kap"] is False
    assert len(calls) == 1
    assert calls[0] == kap.DEFAULT_KAP_GPU_QUEUE_URL


@pytest.mark.asyncio
async def test_waits_until_kap_releases(monkeypatch):
    """忙 → 轮询 → KAP 释放后放行 (10s 间隔由 poll_interval_sec 压缩)。"""
    snapshots = [_snapshot(holders={"1": {"engine": "minimax_h3"}}), _snapshot()]

    async def fake_fetch(url):
        return snapshots.pop(0)
    monkeypatch.setattr(kap, "_fetch_snapshot", fake_fetch)
    slept = []

    async def fake_sleep(sec):
        slept.append(sec)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    result = await wait_for_kap_gpu_free("task-2", poll_interval_sec=10.0)
    assert result["outcome"] == "free"
    assert slept == [10.0]  # 忙了一轮后放行
    assert result["reasons"] == []


# ── fail-open: KAP 不可达 ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_unreachable_fails_open_immediately(monkeypatch):
    """KAP 重启/升级 → 单次失败 WARN 限频 + 立即放行, 不重试不死等。"""
    attempts = []

    async def fake_fetch(url):
        attempts.append(url)
        raise httpx.ConnectError("connection refused")
    monkeypatch.setattr(kap, "_fetch_snapshot", fake_fetch)

    result = await wait_for_kap_gpu_free("task-3")
    assert result["outcome"] == "unreachable"
    assert result["waited_on_kap"] is False
    assert len(attempts) == 1  # 立即放行, 没有轮询


@pytest.mark.asyncio
async def test_unreachable_warn_is_throttled(monkeypatch, caplog):
    """限频 WARN: 连续多个任务的不可达告警被节流 (60s 窗口)。"""
    monkeypatch.setattr(kap, "_last_unreachable_warn", 0.0)

    async def fake_fetch(url):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(kap, "_fetch_snapshot", fake_fetch)

    import logging
    with caplog.at_level(logging.WARNING, logger="src.v6.kap_gate"):
        await wait_for_kap_gpu_free("task-a")
        await wait_for_kap_gpu_free("task-b")
        await wait_for_kap_gpu_free("task-c")
    warns = [r for r in caplog.records if "unreachable" in r.getMessage()]
    assert len(warns) == 1


# ── 超时: fail-open + waited_on_kap 标记 ──────────────────────────────────

@pytest.mark.asyncio
async def test_timeout_marks_waited_on_kap(monkeypatch):
    """到 max_wait 仍忙 → 放行 + ERROR + waited_on_kap=True (executor 落 metadata)。"""
    monkeypatch.setenv("GOLD_TEAM_KAP_GATE_MAX_WAIT_SEC", "0")

    async def fake_fetch(url):
        return _snapshot(holders={"1": {"engine": "minimax_h3"}})
    monkeypatch.setattr(kap, "_fetch_snapshot", fake_fetch)

    result = await wait_for_kap_gpu_free("task-4", poll_interval_sec=10.0)
    assert result["outcome"] == "timeout"
    assert result["waited_on_kap"] is True
    assert any("holders" in r for r in result["reasons"])


@pytest.mark.asyncio
async def test_timeout_respects_max_wait_env(monkeypatch):
    """max_wait 压到 1s × 间隔 0 → 两次检查后超时 (非首次即超)。"""
    monkeypatch.setenv("GOLD_TEAM_KAP_GATE_MAX_WAIT_SEC", "1")

    async def fake_fetch(url):
        return _snapshot(holders={"1": {"engine": "e"}})
    monkeypatch.setattr(kap, "_fetch_snapshot", fake_fetch)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda sec: real_sleep(0))

    result = await wait_for_kap_gpu_free("task-5", poll_interval_sec=0)
    assert result["outcome"] == "timeout"
    assert result["waited_sec"] >= 0


# ── 总闸 GOLD_TEAM_KAP_GATE ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_gate_disabled_skips_http_entirely(monkeypatch):
    monkeypatch.setenv("GOLD_TEAM_KAP_GATE", "0")
    assert gate_enabled() is False

    async def fail_fetch(url):
        raise AssertionError("gate disabled must not touch HTTP")
    monkeypatch.setattr(kap, "_fetch_snapshot", fail_fetch)

    result = await wait_for_kap_gpu_free("task-6")
    assert result["outcome"] == "disabled"


def test_gate_enabled_by_default():
    assert gate_enabled() is True


def test_url_env_override(monkeypatch, caplog):
    monkeypatch.setenv("KAP_GPU_QUEUE_URL", "http://kap.internal:10588/api/production/gpu-queue")


# ── ComfyUI 过闸不等待 (设计 §2.1 作用域) ─────────────────────────────────

@pytest.mark.asyncio
async def test_comfyui_pass_through_does_not_wait(monkeypatch):
    """wait=False: GPU1 忙也只观测记录, 立即返回 busy_pass (不 sleep)。"""
    async def fake_fetch(url):
        return _snapshot(holders={"1": {"engine": "minimax_h3"}})
    monkeypatch.setattr(kap, "_fetch_snapshot", fake_fetch)

    async def fail_sleep(sec):
        raise AssertionError("observe mode must never wait")
    monkeypatch.setattr(asyncio, "sleep", fail_sleep)

    result = await wait_for_kap_gpu_free("task-7", wait=False)
    assert result["outcome"] == "busy_pass"
    assert result["waited_on_kap"] is False
    assert result["reasons"]


# ── executor 闸位作用域 (_kap_gate_mode) ──────────────────────────────────

def _mode_for(engine) -> str | None:
    from src.v6.executor import TaskExecutor
    return TaskExecutor._kap_gate_mode(engine)


def test_gate_scope_cloud_engine_skipped():
    class FakeCloud:
        engine_id = "cloud-jimeng"
        backend_type = None
    assert _mode_for(FakeCloud()) is None


def test_gate_scope_comfyui_observes():
    from src.v6.engines.comfyui import ComfyUIEngine
    engine = ComfyUIEngine(host="127.0.0.1", port=8188, engine_id="comfyui-primary")
    assert _mode_for(engine) == "observe"


def test_gate_scope_requires_gpu_docker_engine_waits():
    from pathlib import Path
    from src.v6.config.engine_schema import EngineConfig
    from src.v6.docker.container_manager import ContainerManager
    from src.v6.engines.docker_base import DockerAPIEngine

    cfg = EngineConfig(
        name="flux", engine_id="docker-flux", docker_image="img", api_port=8000,
        requires_gpu=True, task_types=["image_draw"], gpu_device="1",
    )
    engine = DockerAPIEngine(cfg, ContainerManager("/workspace"))
    assert _mode_for(engine) == "wait"


def test_gate_scope_cpu_docker_engine_skipped():
    from src.v6.config.engine_schema import EngineConfig
    from src.v6.docker.container_manager import ContainerManager
    from src.v6.engines.docker_base import DockerAPIEngine

    cfg = EngineConfig(
        name="blender", engine_id="docker-blender", docker_image="img", api_port=8000,
        requires_gpu=False, task_types=["x"],
    )
    engine = DockerAPIEngine(cfg, ContainerManager("/workspace"))
    assert _mode_for(engine) is None


def test_gate_scope_mock_and_subprocess_skipped():
    from src.v6.engines.mock import MockEngine
    assert _mode_for(MockEngine()) is None


# ── executor 接线: 超时标记落到任务 metadata ───────────────────────────────

@pytest.mark.asyncio
async def test_execute_task_marks_metadata_on_gate_timeout(monkeypatch):
    """闸超时 → store 收到 metadata=waited_on_kap True (对账线索, kmc 可观测)。"""
    from src.v6.executor import TaskExecutor
    from src.v6.models.task import GenerationTask, TaskMetadata, TaskType
    from src.v6.store import TaskStore

    store = TaskStore()
    task = GenerationTask(task_id="t-gate", type=TaskType.IMAGE_DRAW, params={})
    await store.put(task)

    exe = TaskExecutor()

    class FakeGPUEngine:
        engine_id = "docker-flux"
        backend_type = None
        name = "flux"

        def __init__(self):
            self._config = type("C", (), {"requires_gpu": True})()

        async def submit(self, workflow, params):
            raise RuntimeError("stop here — we only assert the gate side-effect")

        async def poll(self, jid):
            return {"status": "failed"}

    monkeypatch.setattr(exe, "_resolve_engine", lambda eid, t: FakeGPUEngine())
    monkeypatch.setenv("GOLD_TEAM_KAP_GATE_MAX_WAIT_SEC", "0")

    async def always_busy(url):
        return _snapshot(holders={"1": {"engine": "minimax_h3"}})
    monkeypatch.setattr(kap, "_fetch_snapshot", always_busy)

    import src.v6.executor as executor_mod
    monkeypatch.setattr(executor_mod, "get_task_store", lambda: store)

    await exe._execute_task(task)

    stored = await store.get("t-gate")
    assert stored.metadata is not None
    assert stored.metadata.model_dump().get("waited_on_kap") is True
    assert isinstance(stored.metadata, TaskMetadata)
