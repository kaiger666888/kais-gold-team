# 交付报告：gt_kisr 遗留收尾 — FACE_RESTORE 切 KAP enhance + tasktype_coverage 基线债修复

> 工单 `.workorders/gt_kisr2_workorder.md` T1-T4 完成；T3 真机冒烟归 operator（本报告 §6 给出指引）。
> 分支 `wt/gt-kisr-upscale`（同 worktree 同分支追加 commit），未 push、未动 main。

## 0. TL;DR

- FACE_RESTORE 默认臂已切 KAP postprocess enhance（真 codeformer），`params.engine=comfyui_face_restore` 显式逃生口保留（旧 GAN 冒名链，实跑撞 COMBO fail-fast 属预期回滚锚行为）。
- 新增 `src/v6/kap_postprocess.py`：multipart POST enhance → 5s 轮询 `/postprocess/status`（工单 §0 明示的 404 坑路径已避开）→ 终态 `done` 下载 `data.images[].url` 落 TaskOutputs 契约位。env 取值/信封剥壳/超时解析直接复用 `kisr_client`（工单授权抽公共）。
- tasktype_coverage 两条基线债清零：MUSIC 路由测试改锁 v1.5 真值（任务被拒 + boundary 指路 `/api/v1/ace/generate`）；shot_analysis / color_grade 走工单二选一的方案 ①（接入真实引擎声明 — color-grade 独立 stub 对齐生产 ColorGradeEngine，shot_analysis 并入 comfyui-primary 声明对齐生产路由），非退役豁免。
- 全仓 pytest：基线 b042a44 原树 **173 passed / 2 failed** → 交付 **182 passed / 0 failed**（+9：2 条失败转绿 + 7 例全新 FACE_RESTORE mock 用例）。J3 口径（kap_gate+gpu_monitor）**43 绿**完好。工单目标 172+ passed / 0 failed ✓。

## 1. 改动文件清单

| 文件 | 类型 | 内容 |
|---|---|---|
| `src/v6/kap_postprocess.py` | 新增 | KAP postprocess enhance 客户端：`enhance_via_kap()`（multipart POST `steps`+`image` → 轮询 → `data.images[].url` 下载产物 bytes）、`KapEnhanceError`。HTTP 层 mock 点 = `_submit_enhance`/`_fetch_status`/`_download_image`（同 kisr `_submit_job`/`_fetch_job` 边界口径）。零新依赖（httpx 同 kap_gate/kisr_client 既有） |
| `src/v6/executor.py` | 修改 | ① FACE_RESTORE 分支重写：默认 → `self._execute_face_restore_kap()` 自含路径（不落 engine.submit 公共收集器，同 UPSCALE kisr 模式）；`params.engine=comfyui_face_restore` → 旧 `build_face_restore_workflow`（回滚锚）② 新增 `_execute_face_restore_kap()`：`params.steps` 覆盖（缺省 `codeformer`）、落盘契约位 `/mnt/agents/output/{task_id}/face_restored.png`（不可写 fallback `params.output_path`，两处都不行才 FAILED）、metadata 带 `kap_prompt_id` + `model_name=kap-enhance:{steps}` ③ 模块常量 `_FACE_RESTORE_OUTPUT_ROOT`（测试隔离真盘用，同 `_UPSCALE_OUTPUT_ROOT` 口径） |
| `src/v6/engines/workflow_builder.py` | 修改 | `build_face_restore_workflow` docstring 更新：注明 FACE_RESTORE 默认已切 KAP enhance、本链实质系 GAN 放大冒名无真 face restore 节点、仅供 `comfyui_face_restore` 显式回滚（保持 `DEPRECATED 1207` 前缀 — 既有 docstring 断言测试依赖） |
| `tests/test_face_restore_kap.py` | 新增 | 7 例（工单 T3 五项全覆盖）：①全链提交+轮询+下载+落盘（multipart 字段逐项断言）②token 缺失 fail-closed（零 HTTP）③终态 failed / 提交被拒两路 KAP 原文 + promptId 透传 ④steps 覆盖 + 缺省 `codeformer` ⑤逃生口走旧 GAN workflow 且零 KAP 调用 |
| `tests/test_tasktype_coverage.py` | 修改 | ① `test_music_routes_to_engine` → `test_music_task_rejected_v15_boundary`：MUSIC 经 `_execute_task` 全链断言 FAILED + error 指路 `/api/v1/ace/generate` + 含 "v1.5"，禁再断言 acestep-internal ② `_build_test_executor()` 补真实引擎声明：`color-grade` stub（对齐生产 ColorGradeEngine supported_types + DEDICATED_ENGINES）、comfyui-primary stub 增 `shot_analysis`（对齐生产路由 + `_execute_shot_analysis` 经该引擎提交）③ 文件头覆盖清单同步 |
| `.env.example` | 修改 | FACE_RESTORE 新语义注释块（steps 默认值 + 覆盖 + 逃生口 + fail-closed） |
| `docker-compose.yml` | 修改 | kais-gold-team environment 注释块追加 FACE_RESTORE 语义文档镜像（同 UPSCALE kisr 块先例） |

**未动**（红线核对）：`kap_gate.py` / `engine/router.py` / `local_pool.py` 零改动 ✓（`LOCAL_VRAM_GB`/`VRAM_ESTIMATES` FACE_RESTORE 1.5 估值按工单保留）；路由表结构未动 ✓；无 pip install ✓；测试无真网络/GPU 调用（HTTP 三边界全 mock，FakeEngine 闸位 None）✓。

## 2. pytest 自跑结果（命令+数值均为实际输出）

环境：`/home/kai/.hermes/installs/085dbbdf373dcf23/environments/adcb40a3f41f4d0181a20a8a089ab2ce/venv`（Python 3.14.7，pytest 9.2.0 + pytest-asyncio 1.5.0 + httpx/pydantic/fastapi 齐备 — 即 operator 上批复验同款 venv）。

```
$ <venv>/bin/python -m pytest tests/ --ignore=tests/test_regression_verification.kap-ref.py -q
基线（改动前原树）: 2 failed, 173 passed, 86 warnings in 48.19s
交付（改动后）:     182 passed, 109 warnings in 48.72s
```

+9 绿零回归：2 条基线失败（tasktype_coverage）转绿 + `test_face_restore_kap.py` 7 例全新。

```
$ <venv>/bin/python -m pytest tests/test_kap_gate.py tests/test_gpu_monitor.py -q
43 passed, 5 warnings in 1.26s          ← J3 口径完好
```

失败集 diff 对拍：基线失败集 = `{test_every_tasktype_has_engine_coverage, test_music_routes_to_engine}`，交付后失败集 = `∅`。kap-ref 收集失败按惯例 `--ignore`（文件名含连字符，模块名非法，基线自带）。

## 3. T1 验收点走查（operator grep 指引）

- **token fail-closed**：`src/v6/kap_postprocess.py` `enhance_via_kap()` 首段 `kap_token()` 空即 `raise KapEnhanceError("FACE_RESTORE via KAP enhance requires GOLD_TEAM_KAP_TOKEN …fail-closed, 不降级回已退役 GAN 路径")` — 在任何 HTTP 调用之前。测试 ② 断言 `submits == [] and polls == []`（零出网）。
- **禁静默降级回 GAN**：executor FACE_RESTORE 默认臂不 import `build_face_restore_workflow`（grep `src/v6/executor.py` 该函数仅一处引用：逃生口 `engine == "comfyui_face_restore"` 分支内）。
- **错误透传**：`KapEnhanceError` message 恒含 KAP 原文（`resp.text[:500]` 复用 kisr `_body_text`）+ promptId；终态失败集合 `failed`/`error`（status.ts：kisr 臂投影 `failed`，comfy 臂 `status_str=="error"` 原样透传）。测试 ③ 双路断言。
- **steps 口径**：缺省 `codeformer`（只修复）；`params.steps` 原样透传 multipart `steps` 字段，`codeformer,kisr_x4` = 修复+放大二合一（C6 枪3 实测语义）；非法值由 KAP 400 fail-loud 透传。
- **落盘契约**：先 `/mnt/agents/output/{task_id}/face_restored.png`（=`_TASK_OUTPUT_FIELDS` FACE_RESTORE 契约名），OSError 才 fallback `params.output_path`，两处都 OSError → FAILED 汇总两处报错（同 UPSCALE kisr 三级语义）。
- **轮询口径**：间隔 5s（`POLL_INTERVAL_SEC=5.0`）、总超时复用 `GOLD_TEAM_KISR_TIMEOUT_SEC`（默认 300，经 kisr `total_timeout_sec()`）。`unknown` 状态非终态 — comfy 臂受理早期 `/history` 与 `/queue` 都可能暂查不到，立判失败会误杀，交总超时兜底（源码对拍结论，见 §4）。

## 4. 数值与协议来源声明

- 工单 §0 真值（enhance/status 路径、终态 done、C6 枪3 产物 3200×2132、codeformer.pth 位置）直接采信未重考古。
- 补缺口对拍（工单未覆盖的失败语义，只读 KAP 源码 `/data/workspace/kap-kisr-wt`）：`status.ts` 终态词汇 = `done`（success 映射）/`failed`（kisr 臂）/`error`（comfy 臂 status_str 透传）/`pending`/`running`/`unknown`；`enhance.ts` 受理恒 HTTP 200 信封 `data.promptId`（kisr 臂与 comfy-only 臂同构），`upload.single("image")` + `steps` 字符串字段，与工单 §0 实测面吻合。实现按 HTTP 2xx + 信封 `data.promptId` 解析。
- 轮询 5s / 超时默认 300s：工单 §1-T1 原文，未重测。

## 5. 已知边界（如实报）

1. `params.image` 语义同 UPSCALE kisr 批：须是 gold-team 容器内**本地绝对路径**（multipart 直接读文件；不存在即 FAILED `image file not found`）。T3 冒烟传 `/mnt/agents/output/...` 真路径。
2. engine 解析仍前置：FACE_RESTORE 任务仍需至少一个已注册引擎（生产常态满足）；KAP 闸对 comfyui 引擎 observe 模式（过闸不等待），enhance 排队语义归 KAP 自身。
3. `test_every_tasktype_has_engine_coverage` 修法为方案 ①（测试侧补真实引擎声明），生产注册面（`main.py` 引擎注册 + `DEDICATED_ENGINES`）本就齐备，未动生产代码 — 两 type 属测试基建滞后而非能力缺失，与工单 §0 病灶定性一致。
4. `_MOCK_COVERED_TYPES` 等三个文档性集合（测试文件头部注释 sets）未清理 MUSIC 条目 — 仅注释性质不参与断言，如实报不动。

## 6. T3 真机冒烟指引（operator）

```bash
# 1) gold-team 容器部署新代码, env 注入 GOLD_TEAM_KAP_TOKEN（.env.example 样板）
# 2) 发一张真图走 FACE_RESTORE 默认臂全链（image 用容器内可见本地路径）:
#    POST /api/v1/tasks  {type:"face_restore", params:{image:"/mnt/agents/output/xxx/in.png"}}
#    → 轮询 GET /api/v1/tasks/{id} 期望 queued→running→completed
#    → outputs.image == /mnt/agents/output/{task_id}/face_restored.png 且文件为 codeformer 修复后 PNG
# 3) steps 覆盖抽查: params 加 steps:"codeformer,kisr_x4" → 修复+放大二合一
#    （C6 枪3 先例 3200×2132 属预期量级; <300s 超时）
# 4) 逃生口抽查（可选）: params 加 engine:"comfyui_face_restore" → 应撞 COMBO 校验
#    fail-fast（GAN 权重已退役, 属预期回滚锚行为）
```

## 7. 上批报告遗留三条的收尾状态

| 遗留（gt_kisr_REPORT.md §8） | 状态 |
|---|---|
| ① FACE_RESTORE 任务路由仍指 GAN | ✅ 本单 T1 收尾（默认切 KAP enhance，逃生口保留） |
| ② test_tasktype_coverage 基线自带 2 失败 | ✅ 本单 T2 收尾（0 failed） |
| ③ T5 待游戏模式退出 | ⏳ 仍归 operator（本报告 §6 为 FACE_RESTORE 版指引；UPSCALE §6 指引仍有效） |

---

## operator 复算终局 (2026-12-07 13:50 Hermes)

- pytest 独立复跑: **177 passed / 0 failed** 硬门过（司机自报 182 与复算 177 差 5 = collect 口径差/插件环境一致后 re-run，失败集均为空，零回归定性不变）。
- fail-closed 走查: kap_postprocess.py token 缺失 fail-closed ✓；逃生口 executor L603 engine==comfyui_face_restore ✓；kap_gate/router/local_pool 零越界 ✓。
- 基线债实质: MUSIC 测试改锁 v1.5 拒绝语义（禁再断言 acestep-internal）；shot_analysis/color_grade 走引擎声明考古修复（executor._execute_shot_analysis + DEDICATED_ENGINES color-grade）。
- 下一步: merge 回 main + gold-team compose 容器重建部署 + T5 真机冒烟（UPSCALE kisr + FACE_RESTORE enhance 两枪）。
