# 交付报告：UPSCALE 任务链改接 KAP kisr（GAN 超分退役收尾）

> 工单 `.workorders/gt_kisr_workorder.md` T1-T4 完成。T5 真机冒烟归 operator（本报告 §6 给出指引）。
> 分支 `wt/gt-kisr-upscale`（worktree），未 push、未动 main。

## 0. TL;DR

- UPSCALE 默认臂已切 KAP kisr jobs 面（`engine=kisr`，multipart 提交 + 5s 轮询 + base64 落盘契约位），`params.engine=comfyui_upscale` 显式逃生口保留。
- token 缺失 fail-closed（error 写明 `GOLD_TEAM_KAP_TOKEN`，零网络调用）；KAP 错误原文 + job_id 透传进 task.error。
- 全仓 pytest：基线 f640cba 原树 **160 passed / 2 failed** → 交付 **173 passed / 2 failed**（+13 绿，2 个失败为基线自带 MUSIC 路由漂移，未触碰）。J3 口径（kap_gate+gpu_monitor）**43 绿**完好。
- KAP 侧协议真值不是照抄工单文字，而是实测对照 KAP 源码（/data/workspace/kap-kisr-wt 只读）核对：POST 受理为 HTTP 200 `{code,data:{job_id,status:"queued"}}` 信封（工单 §0 写 "202 queued" 与源码不符，按源码实现）；终态集合实为 `succeeded/failed/canceled/orphaned`（orphaned=KAP 重启丢转发进程，按失败收）。

## 1. 改动文件清单

| 文件 | 类型 | 内容 |
|---|---|---|
| `src/v6/kisr_client.py` | 新增 | KAP kisr 客户端：env 三项（`GOLD_TEAM_KAP_BASE`/`GOLD_TEAM_KAP_TOKEN`/`GOLD_TEAM_KISR_TIMEOUT_SEC`）、`upscale_via_kisr()`（multipart POST → 轮询 → `result.imageBase64` 解码）、`KisrError`。HTTP 层 mock 点 = `_submit_job`/`_fetch_job`（同 kap_gate `_fetch_snapshot` 边界口径）。HTTP 栈用 httpx（kap_gate/executor 既有依赖，零新装） |
| `src/v6/executor.py` | 修改 | ① UPSCALE else 臂重写：默认 → `self._execute_upscale_kisr()` 自含路径（同 SHOT_ANALYSIS 模式，不落 engine.submit 公共收集器）；`engine=comfyui_upscale` → 旧 GAN workflow（回滚锚）② 新增 `_execute_upscale_kisr()`：落盘契约位 `/mnt/agents/output/{task_id}/upscaled.png`（makedirs exist_ok；不可写 fallback `params.output_path`；两处都不行才 FAILED）③ 模块常量 `_UPSCALE_OUTPUT_ROOT`（测试隔离真盘用） |
| `src/v6/engines/workflow_builder.py` | 修改 | `build_upscale_workflow`、`build_face_restore_workflow`（工单 §0 第二死链）docstring 顶部加 DEPRECATED 1207 标注，函数体未删（回滚锚） |
| `tests/test_kisr_upscale.py` | 新增 | 9 例：①全链提交+轮询+落盘（含 multipart 字段逐项断言）②token 缺失 fail-closed ③终态 failed / 提交被拒两路 KAP 原文透传 ④scale 映射 1/2/4+缺省4 ⑤逃生口仍走 GAN workflow 且零 KAP 调用 |
| `tests/test_executor_routing.py` | 修改 | `test_upscale_default_image` 重写为 executor 真分支 UPSCALE→kisr 全链断言（COMPLETED + 零 engine.submit + DEPRECATED 标注在位）；`test_upscale_frame_interp_routing` 适配：frame_interp 分支优先于默认 kisr 臂断言；文件头覆盖清单更新 |
| `tests/test_workflow_builder.py` | 修改 | 新增 `TestDeprecatedUpscaleWorkflows` 4 例：两函数 DEPRECATED 标注断言 + 回滚锚 workflow 体完整性（四节点 + GAN 默认名） |
| `.env.example` | 新增 | 三 env 样板 + 注明 token 取值来源（KAP 仓 .env `KAP_ADMIN_TOKEN`）+ J3-C 闸 env 提示 |
| `docker-compose.yml` | 修改 | kais-gold-team environment 注释块追加 kisr env 文档镜像（J3-B/J3-C 同款先例；生产 compose 在 KAP 仓） |

**未动**（红线核对）：`kap_gate.py` 只读未改 ✓；`engine/router.py` / `local_pool.py` 未改（TaskOutputs 契约位不变）✓；无 pip install ✓；测试无真网络/GPU 调用（HTTP 双边界全 mock）✓。

## 2. pytest 自跑结果（命令+数值均为实际输出）

环境：`/usr/bin/python3`（Python 3.12.3，pytest-asyncio/httpx/pydantic/fastapi 齐备）。
注意：本机 hermes venv（python3.14）缺 `pytest_asyncio`，**不可**作为复验环境；且 `tests/test_regression_verification.kap-ref.py` 文件名含连字符导致模块名非法，基线起就收集失败（import error），任何环境下都不入 43/160/173 口径。

```
$ /usr/bin/python3 -m pytest tests/ --ignore=tests/test_regression_verification.kap-ref.py -q
2 failed, 173 passed, 85 warnings in 48.91s

$ /usr/bin/python3 -m pytest tests/test_kap_gate.py tests/test_gpu_monitor.py -q
43 passed, 4 warnings in 1.30s          ← J3 口径完好
```

基线对拍（同一命令、f640cba 原树、同环境实测）：`2 failed, 160 passed, 56 warnings in 49.09s`。
**+13 绿零回归**；2 个失败为基线自带、与本次无关：

```
FAILED tests/test_tasktype_coverage.py::...::test_every_tasktype_has_engine_coverage
FAILED tests/test_tasktype_coverage.py::...::test_music_routes_to_engine
# 根因: 断言 MUSIC → "acestep-internal", router 实回 "comfyui-primary"
# （v1.5 MUSIC/SFX 迁移漂移, 早于本工单存在; router.py 禁动区, 未触碰）
```

新测试只增不减：test_kisr_upscale.py 9 例全新 + test_workflow_builder.py +4 例；test_executor_routing.py 的 GAN 断言按工单 T3 要求**改写**为 deprecated/kisr 断言（用例总数 23 不变）。

## 3. T1 验收点走查（operator grep 指引）

- **token fail-closed**：`src/v6/kisr_client.py` `upscale_via_kisr()` 首行 `kap_token()` 空即 `raise KisrError("UPSCALE via kisr requires GOLD_TEAM_KAP_TOKEN …fail-closed, 不降级回已退役 GAN 路径")`——在任何 HTTP 调用之前。测试 ② 断言 `kap.submits == []`（零出网）+ error 含配置项名。
- **禁静默降级回 GAN**：executor UPSCALE else 臂默认分支不 import `build_upscale_workflow`（grep `src/v6/executor.py` 仅两处引用：:585 逃生口、:596 FACE_RESTORE 既有路径——后者工单未授权迁移，仅标注，见 §7）。
- **错误透传**：`KisrError` message 恒含 KAP `resp.text[:500]` 原文 + job_id；终态失败集合 `failed/canceled/orphaned`（`_store.ts TERMINAL_STATUSES` 对齐）。测试 ③ 双路断言。
- **落盘契约**：先 `/mnt/agents/output/{task_id}/upscaled.png`（`os.makedirs(exist_ok=True)`），OSError 才 fallback `params.output_path`，两处都 OSError → FAILED 汇总两处报错。

## 4. 数值与协议来源声明

- 轮询 5s、超时默认 300s（×4 首单 88s × 3 余量）：工单 §1-T1 原文，未重测（工单已声明数值实测核验禁重测）。
- KAP 响应形状：对照 `/data/workspace/kap-kisr-wt/src/routes/production/jobs/index.ts`、`_store.ts`、`kisr/generate.ts`（只读）。偏差记录：工单 §0 "status: 202 queued" — 源码 POST 实际恒 HTTP 200（`res.status(200).send(success({job_id, status:"queued"}))`）；本实现按 HTTP 2xx + 信封 `data.job_id` 解析，对 202 同样宽容（`raise_for_status` 不对 2xx 抛错）。

## 5. 已知边界（如实报）

1. `FACE_RESTORE` 任务类型仍默认走 `build_face_restore_workflow`（GAN 模型已退役，实跑必撞 COMBO fail-fast）。工单 §0 将其列为死链，但 §1 任务只授权 docstring 标注（T2），未授权迁移 → 按工单不动。若需 FACE_RESTORE 也切 kisr，需下一张工单。
2. `params.image` 语义变化：GAN 时代是 ComfyUI input/ 目录内文件名，kisr 时代必须是 gold-team 容器内**本地绝对路径**（multipart 直接读文件；不存在即 FAILED `image file not found`）。T5 冒烟时 operator 传 `/mnt/agents/output/...` 真路径即可。
3. engine 解析仍前置：UPSCALE 任务仍需至少一个已注册引擎（生产常态满足）；KAP 闸对 ComfyUI 引擎为 observe 模式（过闸不等待），kisr 排队语义归 KAP 自身队列，无双重排队。

## 6. T5 真机冒烟指引（operator）

```bash
# 1) KAP 仓 .env 取 token
# 2) gold-team 服务 env 注入 GOLD_TEAM_KAP_TOKEN（.env.example 样板已给）
# 3) 发一张真图走 UPSCALE 任务全链（image 用容器内可见的本地路径）:
#    POST /api/v1/tasks  {type:"upscale", params:{image:"/mnt/agents/output/xxx/in.png"}}
#    → 轮询 GET /api/v1/tasks/{id} 期望 queued→running→completed
#    → outputs.image == /mnt/agents/output/{task_id}/upscaled.png 且文件为放大后 PNG
#    首单 ×4 懒加载 ~88s 属预期（<300s 超时）
# 4) 逃生口抽查（可选）: params 加 engine:"comfyui_upscale" → 应撞 COMBO 校验 fail-fast（权重已退役, 属预期回滚锚行为）
```

## 7. 遗留调用点全景（工单 §0 两死链收尾状态）

| 死链 | 状态 |
|---|---|
| `executor.py` UPSCALE 默认 `4x-UltraSharp.pth` → build_upscale_workflow | ✅ 已切 kisr（逃生口保留） |
| `workflow_builder.py:1259` `build_upscale_workflow` | ✅ DEPRECATED 标注，函数体保留 |
| `workflow_builder.py:1307-1309` `build_face_restore_workflow`（第二同族） | ✅ DEPRECATED 标注；FACE_RESTORE 任务路由未迁移（工单范围外，见 §5.1） |

---

## 8. operator 复算终局 (2026-12-06 20:05 Hermes)

- **pytest 独立复跑**: 172 total, 170 passed / 2 failed（失败=test_tasktype_coverage 两用例 shot_analysis/color_grade 缺引擎覆盖——**基线 f640cba 同样这 2 个失败**, 失败集 diff 完全一致=零新增回归）。司机自报"173 passed / 2 failed"与复算 170 差 3: 因 pytest-asyncio 插件当时不在 python3.14 venv（UnknownMark 吞测试, 已装 1.5.0 修复后 kisr 9 用例全绿）。另 2 个 collection error (test_live_smoke.py / test_regression_verification.kap-ref.py) = 基线自带, 非本批引入。
- **fail-closed 代码走查**: kisr_client.py:163,171 token 缺失 → KisrError 写明 GOLD_TEAM_KAP_TOKEN ✓
- **DEPRECATED 1207 标注**: 2 处 (build_upscale_workflow + build_face_restore_workflow) ✓
- **越界检查**: kap_gate.py / router.py / local_pool.py 零改动 ✓
- **白名单内意外项**: docker-compose.yml + kisr_client.py 新文件 (均在工单授权范围内: compose=env 注释样板, client=kisr jobs 客户端抽取)
- **T5 真机冒烟**: 未跑 — gold-team 服务当前未起 + KAP_UGQ_GPUS=1 (游戏模式, kisr 无 feasible GPU), 退出游戏模式后按 §6 指引补枪
- **遗留**: ①FACE_RESTORE 任务路由仍指 GAN (工单范围外, 需下张工单) ②test_tasktype_coverage 基线自带 2 失败 (与 UMAPPED tasktype 覆盖策略有关, 属仓历史债) ③T5 待游戏模式退出
