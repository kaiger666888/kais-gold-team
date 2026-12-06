# 工单：kais-gold-team v6 UPSCALE 任务链改接 KAP kisr（GAN 超分退役收尾）

> 你是 gold-team 平台老司机。本文件=完整工单+指令，逐任务 T1→T4 执行（T5 真机冒烟归 operator，你禁跑任何 GPU/网络生成调用）。交付=worktree 内 commit（分任务或单 commit 均可）+ 报告落 `.workorders/gt_kisr_REPORT.md`（改动文件清单+pytest 自跑结果）。红线 §3 全文必读。

## §0 背景（拍板=Kai 1207 令「Kandinsky-ImageSR 全面替代所有超分放大引擎」）

- KAP 已完成 kisr 收编（merge 3a54a5cd 已上 main）：sidecar :8140（模型 kandinsky-imagesr2，GGUF Q8），KAP jobs 面 `POST /api/production/jobs`（`engine=kisr`, `scale`∈{1,2,4}, multipart `image=@...`，Bearer token）+ 轮询 `GET /api/production/jobs/{job_id}` → `status: 202 queued → running → succeeded`，成功后 `result.imageBase64`（PNG 完整字节 base64）+ `result.width/height/elapsedMs`。
- 两 GAN 权重（4x-UltraSharp.pth / RealESRGAN_x4plus.pth）已退役移出 ComfyUI upscale_models——任何 LoadImage→UpscaleModelLoader 工作流现在会 fail-fast（COMBO 校验拒绝）。
- 本仓两处死链（考古实证）：
  - `src/v6/executor.py:577,590` UPSCALE 任务默认 `task.params.get("upscale_model_name", "4x-UltraSharp.pth")` → build_upscale_workflow → :8188 ComfyUI（必撞校验拒绝）
  - `src/v6/engines/workflow_builder.py:1259(build_upscale_workflow),1309(第二个同名族函数)` 硬编码 GAN 模型名
- 仓内已有 KAP 对接先例可循：`src/v6/kap_gate.py`（KAP_GPU_QUEUE_URL=http://172.17.0.1:10588/...，env 开关+轮询+timeout 模式）。

## §1 任务

### T1 executor UPSCALE 分支切 KAP kisr jobs 面（核心）
- `TaskType.UPSCALE` 分支：替换 build_upscale_workflow 路径，改为提交 KAP jobs：
  - URL 从 env `GOLD_TEAM_KAP_BASE`（默认 `http://172.17.0.1:10588`）
  - token 从 env `GOLD_TEAM_KAP_TOKEN`（必填；缺失时任务 FAILED 且 error 写明配置项名，fail-closed 禁静默降级回 GAN 路径）
  - 提交：multipart POST `/api/production/jobs`，字段 `engine=kisr`、`scale=<task.params.upscale_factor or 4>`、`image=@<本地文件>`
  - 轮询：`GET /api/production/jobs/{job_id}`，间隔 5s、总超时 env `GOLD_TEAM_KISR_TIMEOUT_SEC`（默认 300——kisr ×4 懒加载首单实测 88s，给 3 倍余量）
  - 成功：base64 解码落盘到 TaskOutputs 契约位 `/mnt/agents/output/{task_id}/upscaled.png`（写盘前 `os.makedirs(exist_ok=True)`；如果该路径不可写，fallback 到 task.params 显式 output 路径——两处都不行才 FAILED）
  - 失败：task FAILED 且 error 带 KAP 返回的 error 原文+job_id（禁吞错）
- 保留 `task.params.get("engine")` 逃生口：显式传 `engine=comfyui_upscale` 时走旧 GAN workflow（供回滚），默认 kisr。

### T2 workflow_builder 退役标注
- build_upscale_workflow 及同族函数：docstring 顶部加 `DEPRECATED 1207: GAN 超分已退役，UPSCALE 任务默认走 KAP kisr（见 executor.py）；本函数仅供 engine=comfyui_upscale 显式回滚`。函数体不删（回滚锚）。

### T3 测试
- `tests/` 现有 upscale 相关用例全量适配（test_workflow_builder.py 里 GAN 断言改为 deprecated 路径断言；test_executor_routing.py 补 UPSCALE→kisr 路由断言）
- 新增：mock KAP（monkeypatch http 层，禁真网络）覆盖 ①正常提交+轮询+落盘 ②token 缺失 fail-closed ③KAP 返回 error 透传 ④scale 参数映射（1/2/4）⑤engine=comfyui_upscale 逃生口仍走旧 workflow
- 全仓 pytest 基线 43 绿（f640cba），交付时必须 ≥43 绿且零回归（新测试只增不减）

### T4 配置增量
- `.env.example`（如无则 README/docs 配置节）补三 env：GOLD_TEAM_KAP_BASE / GOLD_TEAM_KAP_TOKEN / GOLD_TEAM_KISR_TIMEOUT_SEC，注明取值来源（token=KAP 仓 .env KAP_ADMIN_TOKEN）

## §2 禁做（越界即返工）
- 禁动 kap_gate.py（J3-C 现役闸，只准读它学模式）
- 禁动 src/v6/engine/router.py / local_pool.py 的 UPSCALE 路由表（TaskOutputs 契约位不变）
- 禁跑真 GPU/真 KAP 提交/真网络调用的验证（T5 归 operator）
- 禁 pip install 新依赖（stdlib urllib 已够，kap_gate 同款）

## §3 红线
- 禁改测试期望来迁就实现错；禁跳过失败测试；禁 git push；禁动 main 分支（在 worktree 分支干）
- pytest 全绿才算完；报告数值必须来自你实际跑的命令输出，禁编造

## §4 验收（operator 复算，禁信自报）
tsc/pytest 独立复跑 + 改动文件白名单对拍 + fail-closed 分支代码走查（grep token 缺失路径）+ T5 真机冒烟：operator 发一张真图走 gold-team UPSCALE 任务全链。
