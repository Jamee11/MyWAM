# Aloha checkpoint评测覆盖清单

核对：2026-11-11T15:03:42.776793+00:00。范围为近期本地Aloha主线目录及评测根目录checkpoint/experiment/deployment记录，不把无记录等同于远端从未有人测试。

## 本地权重存在，未找到评测记录

|方案|checkpoint|状态|
|---|---|---|
|旧Grounding Guide|outputs/1106-grounding-guide-sidecar/checkpoint_step_20000.safetensors|无对应速测/完整评测记录|
|增强Baseline|outputs/1106-baseline+aug/checkpoint_step_20000.safetensors|无对应速测/完整评测记录|
|PatchWAM C2R ramp100|outputs/sidecar/aloha50_patchwam_c2r_ramp100_10epochs_20261027T144939Z/F_patchwam_ramp100/runs/2026-10-27_14-57-15/checkpoint_step_36000.safetensors|无对应评测记录|
|同上|同目录checkpoint_step_40000.safetensors|无对应评测记录|

## 其他未测/未完成

- outputs/1102-3stageall-10epoch：三阶段监督最终21480训练完成，但本地没有safetensors；配套文件已回传，当前transfer/status.json 2026-11-11 15:03UTC waiting_for_ssh / SSH master unavailable，不能称已经具备本地评测权重。旧README读取权限问题不能当当前SSH阻塞的唯一原因。
- PatchWAM C2R ramp100 32000：sequence_status明确cancelled_before_simulation（2026-10-31用户改测其他权重）；没有模型rollout，当前原source目录未保留32000文件。
- 增强Baseline15000/21480、旧Guide10000、XA等已有完整30速测，但并非均有完整100；Baseline21480补测中止38条件不当全套。
- 最新1110-gradient-recovery 15000/20000/21480三份均已全50任务双域30条完成，不是没测；21480正在补70形成100。
- 原Full21480/32k与PatchWAM最终42960等完整100结果见COMPLETE100_EVALUATION_SUMMARY_20261111.md。

没有为此次清单自动启动新评测，当前21480补70保持；后续若为主表优先补齐最强baseline全100，为找中间最佳点可先看旧Guide20000和Baseline20000。
