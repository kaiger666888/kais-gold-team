"""UPSCALE → KAP kisr 全链测试 (1207 GAN 超分退役, 工单 §1-T3).

HTTP 层在 kisr_client._submit_job / _fetch_job 边界 mock (禁真网络, 同
kap_gate._fetch_snapshot 边界口径), executor 侧经 _execute_task 全链驱动
(store 真源 TaskStore, 输出根 monkeypatch 隔离真盘)。覆盖:

  ① 正常提交+轮询+落盘   queued→running→succeeded, multipart 字段口径,
                         PNG bytes 落 TaskOutputs 契约位, metadata 带 job_id
  ② token 缺失 fail-closed  error 写明 GOLD_TEAM_KAP_TOKEN, 零 HTTP 调用
  ③ KAP error 透传       终态 failed / 提交被拒 — KAP 原文 + job_id 进 error
  ④ scale 参数映射       upscale_factor 1/2/4 → multipart scale 字段 (缺省 4)
  ⑤ engine=comfyui_upscale 逃生口  仍走旧 GAN workflow, 零 KAP 调用
"""
from __future__ import annotations

import base64
import os

import pytest

import src.v6.executor as executor_mod
import src.v6.kisr_client as kisr
from src.v6.executor import TaskExecutor
from src.v6.models.task import GenerationTask, TaskStatus, TaskType
from src.v6.store import TaskStore

PNG_BYTES = b"\x89PNG\r\n\x1a\n kisr-test-fake-bytes"
B64_PNG = base64.b64encode(PNG_BYTES).decode()


# ── HTTP 层 mock (记录提交字段; 轮询序列可编程) ───────────────────────────

class FakeKisrKAP:
    """kisr_client HTTP 边界 mock — _submit_job/_fetch_job 换桩。"""

    def __init__(self, poll_statuses=("succeeded",), submit_error=None):
        self.submits: list[dict] = []
        self.polls: list[str] = []
        self.poll_statuses = list(poll_statuses)
        self.submit_error = submit_error

    async def _submit_job(self, base, token, image_path, scale):
        self.submits.append({"base": base, "token": token,
                             "image_path": image_path, "scale": scale})
        if self.submit_error:
            raise kisr.KisrError(self.submit_error)
        return "job_kisr_001"

    async def _fetch_job(self, base, token, job_id):
        self.polls.append(job_id)
        status = self.poll_statuses.pop(0) if self.poll_statuses else "succeeded"
        entry = {"job_id": job_id, "status": status}
        if status == "succeeded":
            entry["result"] = {"imageBase64": B64_PNG, "width": 4096,
                               "height": 2160, "elapsedMs": 88_000, "scale": 4}
        elif status == "failed":
            entry["error"] = "COMBO 拒绝: upscale model 已退役"
        return entry


# ── fixtures / 基建 ──────────────────────────────────────────────────────

@pytest.fixture
def png_file(tmp_path):
    p = tmp_path / "in.png"
    p.write_bytes(PNG_BYTES)
    return str(p)


@pytest.fixture
def kisr_env(monkeypatch):
    """kisr env 默认态 — token 在位; 轮询间隔缩到 1ms (不真 sleep 5s)。"""
    monkeypatch.setenv("GOLD_TEAM_KAP_TOKEN", "test-token")
    monkeypatch.delenv("GOLD_TEAM_KAP_BASE", raising=False)
    monkeypatch.delenv("GOLD_TEAM_KISR_TIMEOUT_SEC", raising=False)
    monkeypatch.setattr(kisr, "POLL_INTERVAL_SEC", 0.001)


class FakeEngine:
    """闸位 = None 的假引擎 — 记录 engine.submit 调用 (kisr 路径必须为零)。"""

    engine_id = "comfyui-auxiliary"
    backend_type = None
    name = "fake-aux"

    def __init__(self, poll_result=None):
        self.submitted_workflows = []
        self._poll_result = poll_result or {"status": "failed",
                                            "error": "kisr path must not poll engine"}

    async def submit(self, workflow, params):
        self.submitted_workflows.append(workflow)
        return "fake-job"

    async def poll(self, engine_job_id):
        return self._poll_result

    async def get_output(self, engine_job_id):
        return {"outputs": []}


def _executor_with_store(monkeypatch, engine: FakeEngine):
    store = TaskStore()
    exe = TaskExecutor()
    exe._running = True  # 逃生口走公共 poll 循环 (while self._running)
    monkeypatch.setattr(exe, "_resolve_engine", lambda eid, t: engine)
    monkeypatch.setattr(executor_mod, "get_task_store", lambda: store)
    return exe, store


async def _run_upscale(exe, store, task_id, params):
    task = GenerationTask(task_id=task_id, type=TaskType.UPSCALE, params=params)
    await store.put(task)
    await exe._execute_task(task)
    return await store.get(task_id)


# ── ① 正常提交 + 轮询 + 落盘 ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_kisr_happy_path_submit_poll_write(monkeypatch, tmp_path, png_file, kisr_env):
    kap = FakeKisrKAP(poll_statuses=("running", "succeeded"))
    monkeypatch.setattr(kisr, "_submit_job", kap._submit_job)
    monkeypatch.setattr(kisr, "_fetch_job", kap._fetch_job)
    monkeypatch.setattr(executor_mod, "_UPSCALE_OUTPUT_ROOT", str(tmp_path / "out"))

    engine = FakeEngine()
    exe, store = _executor_with_store(monkeypatch, engine)
    stored = await _run_upscale(exe, store, "t-kisr-1", {"image": png_file})

    assert stored.status == TaskStatus.COMPLETED
    out_path = os.path.join(str(tmp_path / "out"), "t-kisr-1", "upscaled.png")
    assert stored.outputs.image == out_path
    with open(out_path, "rb") as f:
        assert f.read() == PNG_BYTES

    # multipart 提交口径: base 默认宿主网关 + Bearer token + engine=kisr + scale 缺省 4
    assert kap.submits == [{"base": "http://172.17.0.1:10588",
                            "token": "test-token",
                            "image_path": png_file, "scale": 4}]
    # 轮询走完 queued→running→succeeded 序列 (running 非终态 → 再 poll)
    assert kap.polls == ["job_kisr_001", "job_kisr_001"]
    # 不落 engine.submit 公共收集器 (KAP 返回 base64 而非 ComfyUI artifact)
    assert engine.submitted_workflows == []
    # metadata 可对账: job_id + 模型名
    md = stored.metadata.model_dump()
    assert md.get("kisr_job_id") == "job_kisr_001"
    assert md.get("model_name") == "kandinsky-imagesr2"


# ── ② token 缺失 fail-closed ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_missing_token_fail_closed(monkeypatch, tmp_path, png_file):
    monkeypatch.delenv("GOLD_TEAM_KAP_TOKEN", raising=False)
    monkeypatch.setattr(executor_mod, "_UPSCALE_OUTPUT_ROOT", str(tmp_path / "out"))

    kap = FakeKisrKAP()
    monkeypatch.setattr(kisr, "_submit_job", kap._submit_job)
    monkeypatch.setattr(kisr, "_fetch_job", kap._fetch_job)

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_upscale(exe, store, "t-kisr-2", {"image": png_file})

    assert stored.status == TaskStatus.FAILED
    # error 写明配置项名 (fail-closed 禁静默降级)
    assert "GOLD_TEAM_KAP_TOKEN" in stored.error
    # 零 HTTP 调用 — 缺 token 根本不出网
    assert kap.submits == [] and kap.polls == []


# ── ③ KAP error 透传 ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_kap_terminal_failed_error_passthrough(monkeypatch, tmp_path, png_file, kisr_env):
    kap = FakeKisrKAP(poll_statuses=("failed",))
    monkeypatch.setattr(kisr, "_submit_job", kap._submit_job)
    monkeypatch.setattr(kisr, "_fetch_job", kap._fetch_job)
    monkeypatch.setattr(executor_mod, "_UPSCALE_OUTPUT_ROOT", str(tmp_path / "out"))

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_upscale(exe, store, "t-kisr-3", {"image": png_file})

    assert stored.status == TaskStatus.FAILED
    # KAP 原文 + job_id 都在 error 里 (禁吞错)
    assert "COMBO 拒绝: upscale model 已退役" in stored.error
    assert "job_kisr_001" in stored.error
    assert stored.outputs is None or stored.outputs.image is None


@pytest.mark.asyncio
async def test_kap_submit_rejected_error_passthrough(monkeypatch, tmp_path, png_file, kisr_env):
    kap = FakeKisrKAP(
        submit_error="kisr submit rejected: HTTP 400 — scale must be an integer (1|2|4)")
    monkeypatch.setattr(kisr, "_submit_job", kap._submit_job)
    monkeypatch.setattr(kisr, "_fetch_job", kap._fetch_job)
    monkeypatch.setattr(executor_mod, "_UPSCALE_OUTPUT_ROOT", str(tmp_path / "out"))

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_upscale(exe, store, "t-kisr-3b", {"image": png_file})

    assert stored.status == TaskStatus.FAILED
    assert "HTTP 400" in stored.error
    assert "1|2|4" in stored.error


# ── ④ scale 参数映射 ─────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("factor", [1, 2, 4])
async def test_scale_mapping(monkeypatch, tmp_path, png_file, kisr_env, factor):
    kap = FakeKisrKAP()
    monkeypatch.setattr(kisr, "_submit_job", kap._submit_job)
    monkeypatch.setattr(kisr, "_fetch_job", kap._fetch_job)
    monkeypatch.setattr(executor_mod, "_UPSCALE_OUTPUT_ROOT", str(tmp_path / "out"))

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_upscale(exe, store, f"t-kisr-s{factor}",
                                {"image": png_file, "upscale_factor": factor})

    assert stored.status == TaskStatus.COMPLETED
    assert kap.submits[0]["scale"] == factor


@pytest.mark.asyncio
async def test_scale_defaults_to_4(monkeypatch, tmp_path, png_file, kisr_env):
    kap = FakeKisrKAP()
    monkeypatch.setattr(kisr, "_submit_job", kap._submit_job)
    monkeypatch.setattr(kisr, "_fetch_job", kap._fetch_job)
    monkeypatch.setattr(executor_mod, "_UPSCALE_OUTPUT_ROOT", str(tmp_path / "out"))

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_upscale(exe, store, "t-kisr-sd", {"image": png_file})

    assert stored.status == TaskStatus.COMPLETED
    assert kap.submits[0]["scale"] == 4


# ── ⑤ engine=comfyui_upscale 逃生口 ──────────────────────────────────────

@pytest.mark.asyncio
async def test_comfyui_upscale_escape_hatch_keeps_gan_workflow(monkeypatch, tmp_path, png_file, kisr_env):
    kap = FakeKisrKAP()
    monkeypatch.setattr(kisr, "_submit_job", kap._submit_job)
    monkeypatch.setattr(kisr, "_fetch_job", kap._fetch_job)
    monkeypatch.setattr(executor_mod, "_UPSCALE_OUTPUT_ROOT", str(tmp_path / "out"))

    engine = FakeEngine(poll_result={"status": "completed", "progress": 100.0})
    exe, store = _executor_with_store(monkeypatch, engine)
    stored = await _run_upscale(exe, store, "t-kisr-5",
                                {"image": png_file, "engine": "comfyui_upscale"})

    # 逃生口走旧公共路径完成 (engine.submit → poll → get_output)
    assert stored.status == TaskStatus.COMPLETED
    assert len(engine.submitted_workflows) == 1
    # 旧 GAN workflow 原样 (回滚锚 — 权重退役后实跑会撞 COMBO 校验, 属预期)
    workflow = engine.submitted_workflows[0]
    classes = [n.get("class_type") for n in workflow.values() if isinstance(n, dict)]
    assert classes == ["LoadImage", "UpscaleModelLoader", "ImageUpscaleWithModel", "SaveImage"]
    assert workflow["2"]["inputs"]["model_name"] == "4x-UltraSharp.pth"
    # 零 KAP 调用 — 逃生口与 kisr 路径互斥
    assert kap.submits == [] and kap.polls == []
