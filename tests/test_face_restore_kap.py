"""FACE_RESTORE → KAP postprocess enhance 全链测试 (工单二 T1/T3).

旧链 build_face_restore_workflow 系 GAN 放大冒名已死 — FACE_RESTORE 默认
改投 KAP enhance (真 codeformer)。HTTP 层在 kap_postprocess._submit_enhance
/ _fetch_status / _download_image 边界 mock (禁真网络, 同 kisr
_submit_job/_fetch_job 边界口径), executor 侧经 _execute_task 全链驱动
(store 真源 TaskStore, 输出根 monkeypatch 隔离真盘)。覆盖:

  ① 正常提交+轮询+下载+落盘   pending→done, multipart 字段口径, 产物落
                             TaskOutputs 契约位, metadata 带 promptId
  ② token 缺失 fail-closed  error 写明 GOLD_TEAM_KAP_TOKEN, 零 HTTP 调用
  ③ KAP error 透传          终态 failed / 提交被拒 — KAP 原文 + promptId 进 error
  ④ steps 参数覆盖          params.steps="codeformer,kisr_x4" → multipart steps
                            字段 (缺省 codeformer)
  ⑤ engine=comfyui_face_restore 逃生口  仍走旧 GAN workflow, 零 KAP 调用
"""
from __future__ import annotations

import os

import pytest

import src.v6.executor as executor_mod
import src.v6.kap_postprocess as kap
from src.v6.executor import TaskExecutor
from src.v6.models.task import GenerationTask, TaskStatus, TaskType
from src.v6.store import TaskStore

PNG_BYTES = b"\x89PNG\r\n\x1a\n kap-enhance-test-fake-bytes"
ARTIFACT_URL = "http://172.17.0.1:8188/view?filename=codeformer_out.png"


# ── HTTP 层 mock (记录提交字段; 轮询序列可编程) ───────────────────────────

class FakeKapKAP:
    """kap_postprocess HTTP 边界 mock — _submit_enhance/_fetch_status/
    _download_image 换桩。"""

    def __init__(self, poll_statuses=("done",), submit_error=None,
                 done_images=None):
        self.submits: list[dict] = []
        self.polls: list[str] = []
        self.downloads: list[str] = []
        self.poll_statuses = list(poll_statuses)
        self.submit_error = submit_error
        self.done_images = done_images if done_images is not None else [
            {"filename": "codeformer_out.png", "url": ARTIFACT_URL}]

    async def _submit_enhance(self, base, token, image_path, steps):
        self.submits.append({"base": base, "token": token,
                             "image_path": image_path, "steps": steps})
        if self.submit_error:
            raise kap.KapEnhanceError(self.submit_error)
        return "prompt_kap_001"

    async def _fetch_status(self, base, token, prompt_id):
        self.polls.append(prompt_id)
        status = self.poll_statuses.pop(0) if self.poll_statuses else "done"
        entry = {"promptId": prompt_id, "status": status}
        if status == "done":
            entry["images"] = self.done_images
        elif status == "failed":
            entry["error"] = "CodeFormer 权重加载失败 (facerestore_models)"
        return entry

    async def _download_image(self, url, token, base=""):
        self.downloads.append(url)
        return PNG_BYTES


# ── fixtures / 基建 ──────────────────────────────────────────────────────

@pytest.fixture
def png_file(tmp_path):
    p = tmp_path / "in.png"
    p.write_bytes(PNG_BYTES)
    return str(p)


@pytest.fixture
def kap_env(monkeypatch):
    """KAP env 默认态 — token 在位; 轮询间隔缩到 1ms (不真 sleep 5s)。"""
    monkeypatch.setenv("GOLD_TEAM_KAP_TOKEN", "test-token")
    monkeypatch.delenv("GOLD_TEAM_KAP_BASE", raising=False)
    monkeypatch.delenv("GOLD_TEAM_KISR_TIMEOUT_SEC", raising=False)
    monkeypatch.setattr(kap, "POLL_INTERVAL_SEC", 0.001)


class FakeEngine:
    """闸位 = None 的假引擎 — 记录 engine.submit 调用 (enhance 路径必须为零)。"""

    engine_id = "comfyui-primary"
    backend_type = None
    name = "fake-primary"

    def __init__(self, poll_result=None):
        self.submitted_workflows = []
        self._poll_result = poll_result or {"status": "failed",
                                            "error": "enhance path must not poll engine"}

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


async def _run_face_restore(exe, store, task_id, params):
    task = GenerationTask(task_id=task_id, type=TaskType.FACE_RESTORE, params=params)
    await store.put(task)
    await exe._execute_task(task)
    return await store.get(task_id)


# ── ① 正常提交 + 轮询 + 下载 + 落盘 ──────────────────────────────────────

@pytest.mark.asyncio
async def test_enhance_happy_path_submit_poll_download_write(
        monkeypatch, tmp_path, png_file, kap_env):
    fake = FakeKapKAP(poll_statuses=("running", "done"))
    monkeypatch.setattr(kap, "_submit_enhance", fake._submit_enhance)
    monkeypatch.setattr(kap, "_fetch_status", fake._fetch_status)
    monkeypatch.setattr(kap, "_download_image", fake._download_image)
    monkeypatch.setattr(executor_mod, "_FACE_RESTORE_OUTPUT_ROOT", str(tmp_path / "out"))

    engine = FakeEngine()
    exe, store = _executor_with_store(monkeypatch, engine)
    stored = await _run_face_restore(exe, store, "t-fr-1", {"image": png_file})

    assert stored.status == TaskStatus.COMPLETED
    out_path = os.path.join(str(tmp_path / "out"), "t-fr-1", "face_restored.png")
    assert stored.outputs.image == out_path
    with open(out_path, "rb") as f:
        assert f.read() == PNG_BYTES

    # multipart 提交口径: base 默认宿主网关 + Bearer token + steps 缺省 codeformer
    assert fake.submits == [{"base": "http://172.17.0.1:10588",
                             "token": "test-token",
                             "image_path": png_file, "steps": "codeformer"}]
    # 轮询走完 running→done 序列 (running 非终态 → 再 poll)
    assert fake.polls == ["prompt_kap_001", "prompt_kap_001"]
    # 产物按 status 面给到的 URL 下载
    assert fake.downloads == [ARTIFACT_URL]
    # 不落 engine.submit 公共收集器 (KAP 返回产物 URL 而非 ComfyUI artifact)
    assert engine.submitted_workflows == []
    # metadata 可对账: promptId + 模型名 (steps 回显)
    md = stored.metadata.model_dump()
    assert md.get("kap_prompt_id") == "prompt_kap_001"
    assert md.get("model_name") == "kap-enhance:codeformer"


# ── ② token 缺失 fail-closed ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_missing_token_fail_closed(monkeypatch, tmp_path, png_file):
    monkeypatch.delenv("GOLD_TEAM_KAP_TOKEN", raising=False)
    monkeypatch.setattr(executor_mod, "_FACE_RESTORE_OUTPUT_ROOT", str(tmp_path / "out"))

    fake = FakeKapKAP()
    monkeypatch.setattr(kap, "_submit_enhance", fake._submit_enhance)
    monkeypatch.setattr(kap, "_fetch_status", fake._fetch_status)
    monkeypatch.setattr(kap, "_download_image", fake._download_image)

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_face_restore(exe, store, "t-fr-2", {"image": png_file})

    assert stored.status == TaskStatus.FAILED
    # error 写明配置项名 (fail-closed 禁静默降级回已退役 GAN 路径)
    assert "GOLD_TEAM_KAP_TOKEN" in stored.error
    # 零 HTTP 调用 — 缺 token 根本不出网
    assert fake.submits == [] and fake.polls == [] and fake.downloads == []


# ── ③ KAP error 透传 ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_kap_terminal_failed_error_passthrough(monkeypatch, tmp_path, png_file, kap_env):
    fake = FakeKapKAP(poll_statuses=("failed",))
    monkeypatch.setattr(kap, "_submit_enhance", fake._submit_enhance)
    monkeypatch.setattr(kap, "_fetch_status", fake._fetch_status)
    monkeypatch.setattr(kap, "_download_image", fake._download_image)
    monkeypatch.setattr(executor_mod, "_FACE_RESTORE_OUTPUT_ROOT", str(tmp_path / "out"))

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_face_restore(exe, store, "t-fr-3", {"image": png_file})

    assert stored.status == TaskStatus.FAILED
    # KAP 原文 + promptId 都在 error 里 (禁吞错)
    assert "CodeFormer 权重加载失败 (facerestore_models)" in stored.error
    assert "prompt_kap_001" in stored.error
    assert stored.outputs is None or stored.outputs.image is None


@pytest.mark.asyncio
async def test_kap_submit_rejected_error_passthrough(monkeypatch, tmp_path, png_file, kap_env):
    fake = FakeKapKAP(
        submit_error="KAP enhance submit rejected: HTTP 400 — image file is required")
    monkeypatch.setattr(kap, "_submit_enhance", fake._submit_enhance)
    monkeypatch.setattr(kap, "_fetch_status", fake._fetch_status)
    monkeypatch.setattr(kap, "_download_image", fake._download_image)
    monkeypatch.setattr(executor_mod, "_FACE_RESTORE_OUTPUT_ROOT", str(tmp_path / "out"))

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_face_restore(exe, store, "t-fr-3b", {"image": png_file})

    assert stored.status == TaskStatus.FAILED
    assert "HTTP 400" in stored.error
    assert "image file is required" in stored.error


# ── ④ steps 参数覆盖 ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_steps_param_override(monkeypatch, tmp_path, png_file, kap_env):
    fake = FakeKapKAP()
    monkeypatch.setattr(kap, "_submit_enhance", fake._submit_enhance)
    monkeypatch.setattr(kap, "_fetch_status", fake._fetch_status)
    monkeypatch.setattr(kap, "_download_image", fake._download_image)
    monkeypatch.setattr(executor_mod, "_FACE_RESTORE_OUTPUT_ROOT", str(tmp_path / "out"))

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_face_restore(exe, store, "t-fr-4", {
        "image": png_file, "steps": "codeformer,kisr_x4"})

    assert stored.status == TaskStatus.COMPLETED
    assert fake.submits[0]["steps"] == "codeformer,kisr_x4"
    assert stored.metadata.model_dump().get("model_name") == "kap-enhance:codeformer,kisr_x4"


@pytest.mark.asyncio
async def test_steps_defaults_to_codeformer(monkeypatch, tmp_path, png_file, kap_env):
    fake = FakeKapKAP()
    monkeypatch.setattr(kap, "_submit_enhance", fake._submit_enhance)
    monkeypatch.setattr(kap, "_fetch_status", fake._fetch_status)
    monkeypatch.setattr(kap, "_download_image", fake._download_image)
    monkeypatch.setattr(executor_mod, "_FACE_RESTORE_OUTPUT_ROOT", str(tmp_path / "out"))

    exe, store = _executor_with_store(monkeypatch, FakeEngine())
    stored = await _run_face_restore(exe, store, "t-fr-4b", {"image": png_file})

    assert stored.status == TaskStatus.COMPLETED
    assert fake.submits[0]["steps"] == "codeformer"


# ── ⑤ engine=comfyui_face_restore 逃生口 ─────────────────────────────────

@pytest.mark.asyncio
async def test_comfyui_face_restore_escape_hatch_keeps_gan_workflow(
        monkeypatch, tmp_path, png_file, kap_env):
    fake = FakeKapKAP()
    monkeypatch.setattr(kap, "_submit_enhance", fake._submit_enhance)
    monkeypatch.setattr(kap, "_fetch_status", fake._fetch_status)
    monkeypatch.setattr(kap, "_download_image", fake._download_image)
    monkeypatch.setattr(executor_mod, "_FACE_RESTORE_OUTPUT_ROOT", str(tmp_path / "out"))

    engine = FakeEngine(poll_result={"status": "completed", "progress": 100.0})
    exe, store = _executor_with_store(monkeypatch, engine)
    stored = await _run_face_restore(exe, store, "t-fr-5",
                                     {"image": png_file, "engine": "comfyui_face_restore"})

    # 逃生口走旧公共路径完成 (engine.submit → poll → get_output)
    assert stored.status == TaskStatus.COMPLETED
    assert len(engine.submitted_workflows) == 1
    # 旧 GAN workflow 原样 (回滚锚 — 权重退役后实跑会撞 COMBO 校验, 属预期)
    workflow = engine.submitted_workflows[0]
    classes = [n.get("class_type") for n in workflow.values() if isinstance(n, dict)]
    assert classes == ["LoadImage", "UpscaleModelLoader", "ImageUpscaleWithModel", "SaveImage"]
    assert workflow["2"]["inputs"]["model_name"] == "4x-UltraSharp.pth"
    # 零 KAP 调用 — 逃生口与 enhance 路径互斥
    assert fake.submits == [] and fake.polls == [] and fake.downloads == []
