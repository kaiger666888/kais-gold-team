"""KAP kisr 超分客户端 — UPSCALE 任务默认执行路径 (Kai 1207 令, GAN 退役收尾).

两枚 GAN 权重 (4x-UltraSharp / RealESRGAN_x4plus) 已移出 ComfyUI
upscale_models — LoadImage→UpscaleModelLoader 工作流必撞 COMBO 校验
fail-fast, UPSCALE 默认改投 KAP jobs 统一任务面 (engine=kisr,
kandinsky-imagesr2 GGUF Q8 sidecar :8140):

    POST {GOLD_TEAM_KAP_BASE}/api/production/jobs
        multipart: engine=kisr, scale=<1|2|4>, image=@<本地文件>
        Authorization: Bearer <GOLD_TEAM_KAP_TOKEN> (必填 — 缺失
        fail-closed, 禁静默降级回已退役 GAN 路径)
        受理: HTTP 200 信封 {code, data:{job_id, status:"queued", engine}}
    GET  {GOLD_TEAM_KAP_BASE}/api/production/jobs/{job_id}
        data.status: queued → running → succeeded (result.imageBase64 =
        PNG bytes 原样 base64, 另有 width/height/elapsedMs)
        终态失败 = failed / canceled / orphaned (error 透传禁吞)

轮询 5s / 总超时 GOLD_TEAM_KISR_TIMEOUT_SEC (默认 300 — kisr ×4 懒加载
首单实测 88s, 3 倍余量)。对接先例同 kap_gate (J3-C) — 但方向相反:
kap_gate 只读 KAP 观测端, 本模块是 KAP 的提交方。HTTP 层测试 mock 点 =
``_submit_job`` / ``_fetch_job`` (同 kap_gate._fetch_snapshot 边界口径)。
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
from time import monotonic
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ── defaults ────────────────────────────────────────────────────────────
DEFAULT_KAP_BASE = "http://172.17.0.1:10588"   # 宿主网关口径同 kap_gate/J3-C
JOBS_PATH = "/api/production/jobs"
ENGINE_NAME = "kisr"

POLL_INTERVAL_SEC = 5.0        # 轮询间隔 (工单 §1-T1)
REQUEST_TIMEOUT_SEC = 30.0     # 单请求 timeout (LAN 量级, 上传含图片字节)
DEFAULT_TIMEOUT_SEC = 300.0    # 总超时 — ×4 懒加载首单实测 88s, 3 倍余量

_BASE_ENV = "GOLD_TEAM_KAP_BASE"
_TOKEN_ENV = "GOLD_TEAM_KAP_TOKEN"
_TIMEOUT_ENV = "GOLD_TEAM_KISR_TIMEOUT_SEC"

# KAP jobs 面终态失败集合 (_store.ts TERMINAL_STATUSES 去 succeeded;
# orphaned = KAP 重启丢转发进程 — 结果再也不会回来, 如实按失败收)
_FAILURE_TERMINAL_STATUSES = {"failed", "canceled", "orphaned"}


class KisrError(RuntimeError):
    """kisr 任务失败 — message 直接进 task.error (含 KAP 原文 + job_id)."""


def kap_base_url() -> str:
    """KAP base URL — env GOLD_TEAM_KAP_BASE, 默认宿主网关 10588。"""
    return os.environ.get(_BASE_ENV, "").strip().rstrip("/") or DEFAULT_KAP_BASE


def kap_token() -> str:
    """KAP Bearer token — env GOLD_TEAM_KAP_TOKEN (取值 = KAP 仓 .env KAP_ADMIN_TOKEN)。"""
    return os.environ.get(_TOKEN_ENV, "").strip()


def total_timeout_sec() -> float:
    """轮询总超时 — env GOLD_TEAM_KISR_TIMEOUT_SEC, 默认 300s。"""
    raw = os.environ.get(_TIMEOUT_ENV, "").strip()
    try:
        return max(1.0, float(raw)) if raw else DEFAULT_TIMEOUT_SEC
    except ValueError:
        logger.error("%s=%r not a number — using default %.0fs",
                     _TIMEOUT_ENV, raw, DEFAULT_TIMEOUT_SEC)
        return DEFAULT_TIMEOUT_SEC


def _envelope_data(resp: httpx.Response) -> Any:
    """KAP {code, data, message} 信封剥壳 — 无信封体则整包返回。"""
    try:
        body = resp.json()
    except ValueError:
        return None
    if isinstance(body, dict) and "data" in body:
        return body.get("data")
    return body


def _body_text(resp: httpx.Response) -> str:
    """响应体原文截断 (错误透传用, 禁吞错)。"""
    try:
        return resp.text[:500]
    except Exception:
        return "<unreadable body>"


async def _submit_job(base: str, token: str, image_path: str, scale: int) -> str:
    """POST /api/production/jobs (multipart) → data.job_id。

    失败 (HTTP 4xx/5xx / 缺 job_id) raise KisrError, KAP message 原文透传。
    """
    with open(image_path, "rb") as fh:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SEC) as client:
            resp = await client.post(
                f"{base}{JOBS_PATH}",
                data={"engine": ENGINE_NAME, "scale": str(scale)},
                files={"image": (os.path.basename(image_path), fh,
                                 "application/octet-stream")},
                headers={"Authorization": f"Bearer {token}"},
            )
    if resp.status_code >= 400:
        raise KisrError(
            f"kisr submit rejected: HTTP {resp.status_code} — {_body_text(resp)}")
    data = _envelope_data(resp)
    job_id = data.get("job_id") if isinstance(data, dict) else None
    if not job_id:
        raise KisrError(f"kisr submit response missing job_id — {_body_text(resp)}")
    return str(job_id)


async def _fetch_job(base: str, token: str, job_id: str) -> dict[str, Any]:
    """GET /api/production/jobs/{job_id} → data 剥壳 entry (在途或终态)。"""
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SEC) as client:
        resp = await client.get(
            f"{base}{JOBS_PATH}/{job_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
    if resp.status_code == 404:
        raise KisrError(f"kisr job {job_id} not found on KAP (可能已被清理)")
    if resp.status_code >= 400:
        raise KisrError(
            f"kisr poll failed for job {job_id}: HTTP {resp.status_code} — "
            f"{_body_text(resp)}")
    data = _envelope_data(resp)
    if not isinstance(data, dict):
        raise KisrError(
            f"kisr poll response malformed for job {job_id} (no data object) — "
            f"{_body_text(resp)}")
    return data


async def upscale_via_kisr(
    image_path: str,
    scale: Any,
    *,
    task_id: str = "",
    poll_interval_sec: float | None = None,
) -> dict[str, Any]:
    """提交 kisr 超分 job 并轮询到终态。

    Args:
        image_path: 本地图片文件路径 (multipart image=@ 上传)。
        scale: 放大倍率 (1|2|4; 非法值由 KAP 400 fail-loud 透传)。
        task_id: 调用方任务 ID (logging/observability only)。
        poll_interval_sec: override POLL_INTERVAL_SEC (tests)。

    Returns:
        {"png_bytes": bytes, "job_id": str, "width": int|None,
         "height": int|None, "elapsed_ms": int|None, "scale": int}

    Raises:
        KisrError: token 缺失 (fail-closed, error 写明配置项名) / 图片文件
            缺失 / 提交被拒 / 轮询超时 / KAP 终态失败 (error 透传) /
            传输错误 / imageBase64 解码失败。
    """
    token = kap_token()
    if not token:
        raise KisrError(
            f"UPSCALE via kisr requires {_TOKEN_ENV} (KAP Bearer token, "
            f"取值 = KAP 仓 .env KAP_ADMIN_TOKEN) — fail-closed, "
            f"不降级回已退役 GAN 路径")
    if not image_path or not os.path.isfile(image_path):
        raise KisrError(f"UPSCALE image file not found: {image_path!r}")
    try:
        scale_i = int(scale) if scale else 4
    except (TypeError, ValueError):
        raise KisrError(f"invalid upscale_factor: {scale!r} (must be 1|2|4)") from None

    base = kap_base_url()
    interval = poll_interval_sec if poll_interval_sec is not None else POLL_INTERVAL_SEC
    timeout = total_timeout_sec()
    started = monotonic()

    try:
        job_id = await _submit_job(base, token, image_path, scale_i)
        logger.info("[kisr] task %s: job %s accepted (scale=%s, image=%s)",
                    task_id or "-", job_id, scale_i, os.path.basename(image_path))

        while True:
            entry = await _fetch_job(base, token, job_id)
            status = str(entry.get("status", ""))
            if status == "succeeded":
                result = entry.get("result") or {}
                b64 = result.get("imageBase64") or ""
                if not b64:
                    raise KisrError(
                        f"kisr job {job_id} succeeded but result.imageBase64 empty")
                try:
                    png_bytes = base64.b64decode(b64)
                except (ValueError, TypeError) as e:
                    raise KisrError(
                        f"kisr job {job_id} imageBase64 decode failed: {e}") from e
                out = {
                    "png_bytes": png_bytes,
                    "job_id": job_id,
                    "width": result.get("width"),
                    "height": result.get("height"),
                    "elapsed_ms": result.get("elapsedMs"),
                    "scale": result.get("scale", scale_i),
                }
                logger.info(
                    "[kisr] task %s: job %s succeeded (%sx%s, %.1fs elapsed, %d bytes)",
                    task_id or "-", job_id, out["width"], out["height"],
                    (out["elapsed_ms"] or 0) / 1000.0, len(png_bytes))
                return out
            if status in _FAILURE_TERMINAL_STATUSES:
                raise KisrError(
                    f"kisr job {job_id} terminal failure (status={status}): "
                    f"{entry.get('error') or 'no error text from KAP'}")
            if monotonic() - started >= timeout:
                raise KisrError(
                    f"kisr job {job_id} not terminal after {timeout:.0f}s "
                    f"(last status={status!r}) — check {_TIMEOUT_ENV}")
            await asyncio.sleep(interval)
    except httpx.HTTPError as e:
        raise KisrError(
            f"kisr transport error: {type(e).__name__}: {e}") from e
