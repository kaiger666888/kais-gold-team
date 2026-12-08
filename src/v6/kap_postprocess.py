"""KAP postprocess enhance 客户端 — FACE_RESTORE 任务默认执行路径 (工单二 T1).

FACE_RESTORE 旧链 build_face_restore_workflow 实质 = GAN 放大冒名 (内部就是
LoadImage→UpscaleModelLoader→ImageUpscaleWithModel, 无真正 face restore
节点), GAN 权重已退役 → 链已死。真 codeformer 权重在 KAP 侧
(/data/models/comfyui/facerestore_models/codeformer.pth), 2026-12-06 C6 枪3
实测 steps=codeformer,kisr_x4 → done — 默认改投 KAP postprocess enhance 面:

    POST {GOLD_TEAM_KAP_BASE}/api/production/postprocess/enhance
        multipart: steps=<逗号步串, 默认 codeformer>, image=@<本地文件>
        Authorization: Bearer <GOLD_TEAM_KAP_TOKEN> (必填 — 缺失 fail-closed,
        禁静默降级回已退役 GAN 路径)
        受理: HTTP 200 信封 {code, data:{promptId, status:"pending", steps}}
    GET  {GOLD_TEAM_KAP_BASE}/api/production/postprocess/status?promptId={id}
        data.status: pending → running → done (data.images[].url 下载产物)
        终态失败 = failed / error (error 原文透传禁吞)。unknown 非终态 —
        comfy 臂受理早期 /history 与 /queue 都可能暂查不到, 立判失败会误杀,
        交总超时兜底。
    注意 status 路径是 /postprocess/status (不是 /enhance/status, 404 坑
    工单 §0 已踩)。

轮询 5s / 总超时复用 GOLD_TEAM_KISR_TIMEOUT_SEC (默认 300 — 同 kisr 口径,
codeformer+kisr_x4 二合一与 ×4 超分量级相当)。env 取值/信封剥壳/超时解析
直接复用 kisr_client (同 token 同 base, 抽公共零复制 — 工单 §1-T1 授权)。
HTTP 层测试 mock 点 = ``_submit_enhance`` / ``_fetch_status`` /
``_download_image`` (同 kisr _submit_job/_fetch_job 边界口径)。
"""
from __future__ import annotations

import asyncio
import logging
import os
from time import monotonic
from typing import Any

import httpx

from src.v6.kisr_client import (
    _TOKEN_ENV,
    _body_text,
    _envelope_data,
    kap_base_url,
    kap_token,
    total_timeout_sec,
)

logger = logging.getLogger(__name__)

# ── defaults ────────────────────────────────────────────────────────────
ENHANCE_PATH = "/api/production/postprocess/enhance"
STATUS_PATH = "/api/production/postprocess/status"   # 禁 /enhance/status — 404

POLL_INTERVAL_SEC = 5.0        # 轮询间隔 (工单 §1-T1)
REQUEST_TIMEOUT_SEC = 30.0     # 单请求 timeout (LAN 量级, 上传含图片字节)
DEFAULT_STEPS = "codeformer"   # FACE_RESTORE 默认 = 只修复; 修复+放大二合一由
                               # task.params.steps="codeformer,kisr_x4" 覆盖

# KAP enhance status 面终态失败集合 — failed (KAP 任务表投影) + error
# (ComfyUI status_str 原样透传, status.ts 不做映射)。
_FAILURE_TERMINAL_STATUSES = {"failed", "error"}


class KapEnhanceError(RuntimeError):
    """KAP enhance 任务失败 — message 直接进 task.error (含 KAP 原文 + promptId)."""


async def _submit_enhance(base: str, token: str, image_path: str, steps: str) -> str:
    """POST /api/production/postprocess/enhance (multipart) → data.promptId。

    失败 (HTTP 4xx/5xx / 缺 promptId) raise KapEnhanceError, KAP 原文透传。
    """
    with open(image_path, "rb") as fh:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SEC, trust_env=False) as client:
            resp = await client.post(
                f"{base}{ENHANCE_PATH}",
                data={"steps": steps},
                files={"image": (os.path.basename(image_path), fh,
                                 "application/octet-stream")},
                headers={"Authorization": f"Bearer {token}"},
            )
    if resp.status_code >= 400:
        raise KapEnhanceError(
            f"KAP enhance submit rejected: HTTP {resp.status_code} — {_body_text(resp)}")
    data = _envelope_data(resp)
    prompt_id = data.get("promptId") if isinstance(data, dict) else None
    if not prompt_id:
        raise KapEnhanceError(
            f"KAP enhance submit response missing promptId — {_body_text(resp)}")
    return str(prompt_id)


async def _fetch_status(base: str, token: str, prompt_id: str) -> dict[str, Any]:
    """GET /api/production/postprocess/status?promptId={id} → data 剥壳 entry。"""
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SEC, trust_env=False) as client:
        resp = await client.get(
            f"{base}{STATUS_PATH}",
            params={"promptId": prompt_id},
            headers={"Authorization": f"Bearer {token}"},
        )
    if resp.status_code >= 400:
        raise KapEnhanceError(
            f"KAP enhance poll failed for promptId {prompt_id}: HTTP {resp.status_code}"
            f" — {_body_text(resp)}")
    data = _envelope_data(resp)
    if not isinstance(data, dict):
        raise KapEnhanceError(
            f"KAP enhance poll response malformed for promptId {prompt_id} "
            f"(no data object) — {_body_text(resp)}")
    return data


def _rewritable_artifact_url(url: str) -> bool:
    """产物 URL host 与 KAP base 不同网段 (如 ComfyUI 内网名 comfyui-primary:8188)
    而 gold-team 容器不在该网络 — 需重写为宿主网关 172.17.0.1:port。"""
    from urllib.parse import urlparse
    try:
        artifact_host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    return artifact_host in {"comfyui-primary", "comfyui-secondary",
                             "comfyui-auxiliary", "localhost", "127.0.0.1"}


def _artifact_url_fallback(url: str, base: str) -> str:
    """把产物 URL 的 host:port 换成 KAP base 的 host (172.17.0.1) — ComfyUI
    :8188 在宿主有端口映射, gold-team 容器只能走宿主网关。"""
    from urllib.parse import urlparse, urlunparse
    parsed = urlparse(url)
    base_parsed = urlparse(base)
    return urlunparse(parsed._replace(netloc=f"{base_parsed.hostname}:{parsed.port or 8188}"))


def _download_image_log(netloc_from: str, netloc_to: str) -> None:
    logger.info("artifact URL host rewrite: %s -> %s", netloc_from, netloc_to)


async def _download_image(url: str, token: str, base: str = "") -> bytes:
    """下载 data.images[].url 产物 (ComfyUI /view 或 kisr 投影产物 URL)。

    ComfyUI 内网名 URL (comfyui-primary:8188) gold-team 容器不可达 (不在该
    docker 网络) — 自动重写为宿主网关 host (KAP base 的 host, 端口保留)。"""
    from urllib.parse import urlparse as _urlparse
    if base and _rewritable_artifact_url(url):
        rewritten = _artifact_url_fallback(url, base)
        logger.info("artifact URL host rewrite: %s -> %s",
                    _urlparse(url).netloc, _urlparse(rewritten).netloc)
        url = rewritten
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SEC,
                                 follow_redirects=True, trust_env=False) as client:
        resp = await client.get(url, headers={"Authorization": f"Bearer {token}"})
    if resp.status_code >= 400:
        raise KapEnhanceError(
            f"KAP enhance artifact download failed: HTTP {resp.status_code} — {url}")
    return resp.content


async def enhance_via_kap(
    image_path: str,
    steps: Any,
    *,
    task_id: str = "",
    poll_interval_sec: float | None = None,
) -> dict[str, Any]:
    """提交 KAP postprocess enhance job 并轮询到终态、下载产物。

    Args:
        image_path: 本地图片文件路径 (multipart image=@ 上传)。
        steps: 逗号分隔步串 — 默认 codeformer (只修复); codeformer,kisr_x4 =
            修复+放大二合一。非法值由 KAP 400 fail-loud 透传。
        task_id: 调用方任务 ID (logging/observability only)。
        poll_interval_sec: override POLL_INTERVAL_SEC (tests)。

    Returns:
        {"image_bytes": bytes, "prompt_id": str, "image_url": str,
         "steps": str, "elapsed_ms": int}

    Raises:
        KapEnhanceError: token 缺失 (fail-closed, error 写明配置项名) / 图片
            文件缺失 / 提交被拒 / 轮询超时 / KAP 终态失败 (error + promptId
            透传) / 传输错误 / done 但产物 URL 缺失或下载失败。
    """
    token = kap_token()
    if not token:
        raise KapEnhanceError(
            f"FACE_RESTORE via KAP enhance requires {_TOKEN_ENV} (KAP Bearer "
            f"token, 取值 = KAP 仓 .env KAP_ADMIN_TOKEN) — fail-closed, "
            f"不降级回已退役 GAN 路径")
    if not image_path or not os.path.isfile(image_path):
        raise KapEnhanceError(f"FACE_RESTORE image file not found: {image_path!r}")
    steps_str = str(steps or "").strip() or DEFAULT_STEPS

    base = kap_base_url()
    interval = poll_interval_sec if poll_interval_sec is not None else POLL_INTERVAL_SEC
    timeout = total_timeout_sec()
    started = monotonic()

    try:
        prompt_id = await _submit_enhance(base, token, image_path, steps_str)
        logger.info("[kap-enhance] task %s: promptId %s accepted (steps=%s, image=%s)",
                    task_id or "-", prompt_id, steps_str, os.path.basename(image_path))

        while True:
            entry = await _fetch_status(base, token, prompt_id)
            status = str(entry.get("status", ""))
            if status == "done":
                images = entry.get("images") or []
                url = str((images[0] or {}).get("url", "")) if images else ""
                if not url:
                    raise KapEnhanceError(
                        f"KAP enhance promptId {prompt_id} done but "
                        f"data.images[].url empty")
                image_bytes = await _download_image(url, token, base=base)
                elapsed_ms = int((monotonic() - started) * 1000)
                logger.info(
                    "[kap-enhance] task %s: promptId %s done (%d bytes, %.1fs elapsed)",
                    task_id or "-", prompt_id, len(image_bytes), elapsed_ms / 1000.0)
                return {
                    "image_bytes": image_bytes,
                    "prompt_id": prompt_id,
                    "image_url": url,
                    "steps": steps_str,
                    "elapsed_ms": elapsed_ms,
                }
            if status in _FAILURE_TERMINAL_STATUSES:
                raise KapEnhanceError(
                    f"KAP enhance promptId {prompt_id} terminal failure "
                    f"(status={status}): {str(entry.get('error') or entry)[:500]}")
            if monotonic() - started >= timeout:
                raise KapEnhanceError(
                    f"KAP enhance promptId {prompt_id} not terminal after "
                    f"{timeout:.0f}s (last status={status!r}) — check "
                    f"GOLD_TEAM_KISR_TIMEOUT_SEC")
            await asyncio.sleep(interval)
    except httpx.HTTPError as e:
        raise KapEnhanceError(
            f"KAP enhance transport error: {type(e).__name__}: {e}") from e
