# π0.5 ManiSkill20869：最新重组1600套件评估

2026-11-16T00:32:22.757783+00:00 用户授权L20模型＋L20仿真，对outputs/1116-pi-maniskill/20869最终EMA权重评估。源20870次更新/2epoch，官方pi05_base初始化，无Sidecar/Guide/PatchWAM。使用原export/eval/load_policy.py、原ManiSkill quantile norm/tokenizer/原生JAX/OpenPI，不转成OpenWAM，不加载Piper统计。源transfer67文件SHA及CPU51数组恢复已通过；本轮GPU验证单列。

## 数据/协议

configs/maniskill_eval_current.json指向datasets/maniskill_diagnostic_selected70_full1600_20261114，8任务×Clean/HardRandom各100，共1600。原suite SHAe9ef34e45513d9b3678d2b4a4bb9270f61fdbb8b264af49333fdbc00115eef7b。原plan case/seed/语言/scene/600maxsteps/20Hz/控制/成功标准保持，只有模型适配改变；此为含70个按模型结果筛选替换场景的诊断集，不能称无偏官方benchmark，不重新按Pi05结果选seed。

绝对robot_base TCP xyz/columnRot6D/gripper10D，模型padding32/输出32×10；front→base、wrist→left_wrist、零第三视角maskFalse，原模型224resize和原统计由policy transforms完成。剥除仅OpenWAM训练模板前缀，保留原raw task instruction供Pi05训练分布；不修改场景prompt本体。

32步执行后重规划、10去噪；不保存视频。单WebSocket会话有独立32动作队列和episode key0，每32次action请求才调用一次policy.infer，提前成功结束沿用原rollout；reset清空队列＋恢复独立RNG。共享模型串行lock只保护infer和policy._rng，绝不跨会话串动作。

## 部署/实现

L20 GPU1完整JAX模型，XLA预分配关闭；原OpenPI环境/remote-home/jinminghao/openpi/.venv/bin/python。仿真使用原maniskill-eort-v1环境和scripts/maniskill_frozen_rollout.py，仅L20 GPU0/2/3/4按空间最多24路，端口27300–27323，每个独立会话。GPU7和RoboTwin GPU5/6模型、4090原队列均保留。

只增加run私有pi05_adapter.py、serve_pi05.py和launch_eval.py，后者从已验frozen_suite runner复用，只替换原OpenWAM部署/loader部分，环境/统计/重试/身份检查仍原代码。CPU两项核心测试通过：camera/mask/rawprompt、32action队列/跨会话RNG/reset；1600 CHECK_ONLY通过。不为通过而跳GPU验证：两个真实fixture检查有限32×10、固定noise重复完全相同、JAX GPU。

输出outputs/maniskill_eval/pi05_20869_selected1600_exec32_l20_20261116/run，启动PID2498124。status.json看实际阶段，server_manifest.validation.json为GPU证据，server_manifest.json只在验收通过并监听后出现；workers/batch*/run/episodes.jsonl保存原每case身份/seed/成功/steps，最终summary.json必须1600唯一case。模型SHA来源为根SHA256SUMS清单的SHA（字段checkpoint_manifest_sha256），不能冒称单safetensors SHA。当前仅发起加载，尚不称已GPU通过/已出成功率；通过后自动启动sim。

## 2026-11-16T00:33:22.803751+00:00 运行环境路径修正
第一次在启动模型前失败（0推理/0rollout）：共享openpi/.venv/bin/python链接的/root/.local/share/uv/cpython不存在于本容器。复用已运行Piper Pi05同一解释器miniconda3/envs/rosbag_humble/bin/python和共享openpi/.venv/lib/python3.11/site-packages＋openpi/src＋openpi-client路径，不安装/升级/下载依赖。原run保留为run.failed_before_model_start，启动PID2498541取代2498124，当前run重新独立写出。此修复不改变模型/数据/采样预算，GPU首推理验收仍待。

## 2026-11-16T01:17:06.532285+00:00 GPU真实验收与评估收尾

实际JAX GPU两fixture均有限32×10，固定key0重复完全相同，10去噪/32执行/两有效图+dummy maskfalse；首次JIT检查31.22秒，第二fixture重复两次合计.555秒，不作为纯单次推理耗时。环境入口修复后正常24路仿真推进，当前1598/1600，成功1561，active1；这是中间结果，不称最终100每条件。原首次启动错误日志与未开始模型的run.failed_before_model_start保留，不混入统计。

## 2026-11-16T01:18:12.958819+00:00 完整评估结束

01:17:19 UTC完成全部1600，1563成功=97.6875%；Clean790/800=98.75%，HardRandom773/800=96.625%。1600原始结果唯一、与冻结plan的id/task/condition/split/domain/seed全相同，16条件均100，独立final_identity_audit.json passed。模型/worker由正常launcher finally自动释放，不影响RoboTwin服务。

|Task|Clean%|HardRandom%|
|---|---:|---:|
|lift_peg_upright|98|93|
|pick_cube|99|99|
|pick_cuboid|98|98|
|pick_sphere|99|94|
|place_sphere|100|99|
|pull_cube|99|96|
|push_cube|100|100|
|stack_cube|97|94|

同一新版诊断suite上此前重组Sidecar20872为1572/1600=98.25%，本Pi05低9成功/.5625pp；Baseline20872此前重组1549/1600=96.8125%，本Pi05高14成功/.875pp。历史两模型为旧未变1530结果＋新70结果重组，不冒充三份同时新跑1600。该套件按旧Sidecar优胜筛过70，不能用上述排序证明无偏泛化优劣。
