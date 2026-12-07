# 工单二：gt_kisr 遗留收尾 — FACE_RESTORE 切 KAP enhance + tasktype_coverage 基线债修复

> 承接工单一（gt_kisr_workorder.md，已交付 7414dfd+b042a44：UPSCALE 已切 kisr）。本单收两条遗留，继续在**同一 worktree 同一分支** `wt/gt-kisr-upscale` 追加 commit。T1-T2 你执行；T3 真机冒烟归 operator 禁碰。红线 §3 全文必读。

## §0 背景真值（已考古实证，禁重考古）

- FACE_RESTORE 旧链 `build_face_restore_workflow`（workflow_builder.py）**实质=GAN 放大冒名**：内部就是 LoadImage→UpscaleModelLoader(默认 4x-UltraSharp.pth)→ImageUpscaleWithModel→SaveImage，无真正 face restore 节点（docstring 自认 "mtb face enhance only supports..." 已废）。GAN 权重已退役 → 该链已死。
- 真 codeformer 权重在 `/data/models/comfyui/facerestore_models/codeformer.pth`，且 **KAP postprocess enhance 链已实装 codeformer 步骤**（2026-12-06 C6 枪3 实测：`steps=codeformer,kisr_x4` → done，产物 3200×2132）。
- KAP enhance API 面（实测路径）：`POST {base}/api/production/postprocess/enhance`（Bearer 同 kisr；multipart 或 JSON，字段 `steps`+`image` 本地路径）→ 返回 `promptId` → 轮询 `GET {base}/api/production/postprocess/status?promptId={id}` → 终态 `done`，`data.images[].url` 下载产物。注意 status 路径是 `/postprocess/status`（不是 `/enhance/status`，404 坑已踩过）。
- tasktype_coverage 两条基线债病灶：
  - `test_music_routes_to_engine`：断言 MUSIC→acestep-internal，但 v1.5 已摘除 MUSIC 托管（router.py L19-21 注释 + executor 拒绝逻辑）→ 测试停在旧语义。
  - `test_every_tasktype_has_engine_coverage`：shot_analysis / color_grade 无引擎声明 supported_types，但仓内**有** build_shot_analysis_workflow 和 color_grade.py / color_grade_cxsz.py 引擎文件——属声明缺失而非能力缺失（司机自行考古确认每个 type 该接哪/engine 还是入退役豁免名单）。

## §1 任务

### T1 FACE_RESTORE 切 KAP enhance 链
- executor.py FACE_RESTORE 分支（L595-607）：默认改走 KAP enhance：
  - 复用 `GOLD_TEAM_KAP_BASE`/`GOLD_TEAM_KAP_TOKEN`（kisr_client.py 已有取值逻辑，抽公共或加 postprocess client 均可）
  - steps 默认 `codeformer`；`task.params.steps` 可覆盖（如 `codeformer,kisr_x4`=修复+放大二合一）
  - 轮询间隔 5s、超时复用 `GOLD_TEAM_KISR_TIMEOUT_SEC`（默认 300）
  - 产物下载落 TaskOutputs 契约位（executor.py L37 `{"image": "face_restored.png"}`）
  - 失败：FAILED 透传 KAP error + promptId，禁吞错
  - 逃生口：`task.params.engine == "comfyui_face_restore"` 显式时走旧 build_face_restore_workflow（回滚锚，fail-fast 属预期）
  - token 缺失 fail-closed 同工单一标准
- workflow_builder.py `build_face_restore_workflow` docstring 更新：注明 FACE_RESTORE 默认已切 KAP enhance，本函数仅供显式回滚。

### T2 tasktype_coverage 基线债修复（全仓 pytest 应达 0 failed）
- `test_music_routes_to_engine`：改锁 v1.5 真值——MUSIC 任务应被拒（FAILED + boundary 提示指向 /api/v1/ace/generate），禁再断言 acestep-internal。
- `test_every_tasktype_has_engine_coverage`：考古 shot_analysis / color_grade 后二选一：①接入真实引擎声明（color_grade 有引擎文件；shot_analysis 有 workflow builder——查这些引擎的 supported_types 补声明）②确属已退役 type 则入测试的退役豁免名单（带注释指向退役语义）。修完这两条，全仓 pytest 目标 **172+ passed / 0 failed**（基线 170 passed/2 failed，你交付后必须 0 failed）。

### T3 测试
- 新增 FACE_RESTORE mock 用例（禁真网络）：①happy path ②token 缺失 fail-closed ③KAP error 透传 ④steps 参数覆盖 ⑤逃生口走旧 workflow
- 改动后全仓 pytest：**0 failed 硬门**（含修复 T2 两条）。

### T4 配置增量
- .env.example / docker-compose.yml 注释块补 FACE_RESTORE 新语义说明（steps 默认值+逃生口）。

## §2 禁做
- 禁动 kap_gate.py / router.py 路由表结构 / local_pool.py（LOCAL_VRAM_GB 里 FACE_RESTORE 1.5 估值可不动）
- 禁跑真 GPU/真 KAP/真网络调用（T3 归 operator）
- 禁 pip install 新依赖

## §3 红线
- 禁改测试期望迁就实现错；禁跳过失败测试；禁 git push；禁动 main。
- pytest 0 failed 才算完；报告数值必须来自实际命令输出。

## §4 验收（operator 复算）
pytest 全量独立复跑 0 failed + 失败集 diff 法对拍 + FACE_RESTORE fail-closed/逃生口代码走查 + T3 真机冒烟（operator：gold-team 容器部署新代码后真图全链）。
