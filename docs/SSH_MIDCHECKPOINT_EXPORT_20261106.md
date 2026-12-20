# SSH 训练中间 checkpoint 评估导出 — 2026-11-06

更新时间：2026-11-06T10:32:47.063970+00:00。

用户要求回传原版增强 baseline 与 Grounding 引导 Sidecar 的约 3 万 microsteps 中间 checkpoint，排除训练 state 大文件。现已通过既有认证 SFTP 会话下载到指定的两个独立目录，逐个源文件校验 SHA256 完成。

## 计数与实验口径

两组均选择 `checkpoint_step_15000.safetensors`。文件名记录 optimizer updates：15000 updates × acc2 = 30000 microsteps，保留原名，未改成 checkpoint_step_30000。

两组均为 4×A100、batch32/rank、acc2、global256、LR1e-4、10 epoch 计划、BF16、PatchWAM 增强。Baseline 不启用 Sidecar；Grounding 配置启用 grounding_guided_read（strength=.5、uniform_mix=.5），其 joint 之前另有 Sidecar 2K 预热。

这些都是旧的、未应用 GAS mean 修复的冻结源作业；不属于新提交的修复版训练。导出的是中间模型，并非最终21480更新模型。回传和文件校验不构成模型性能结论。

## 导出结果

| 实验 | 源作业 | 本地目录 | 权重 bytes | 源文件 SHA256 通过数 | 下载时间 | 平均速度 |
|---|---:|---|---:|---:|---:|---:|
| 原版 OpenWAM + PatchWAM | 1310914 | `outputs/1106-baseline+aug` | 24,813,767,464 | 16 | 8.75 min | 45.10 MiB/s |
| Grounding 引导 Sidecar + PatchWAM | 1310504 | `outputs/1106-grounding-guide-sidecar` | 24,862,363,126 | 17 | 9.06 min | 43.63 MiB/s |

下载时间首包包含配套小文件；两包串行下载约18分钟，校验与第二包传输重叠。

### 原版 OpenWAM + PatchWAM

源：`/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/baseline_patchwam_job1310914/runs/2026-11-03_17-12-00`。

权重 SHA256：`878f0915da2cb48a3caddd43e335e2eeff5ba2d05ca7466156f14c4aacdc0e2d`。

2089 tensors，其中 Sidecar 0 个。完整校验完成于 `2026-11-06T10:23:38.326144+00:00`。

### Grounding 引导 Sidecar + PatchWAM

源：`/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_read_job1310504/joint/runs/2026-11-03_19-50-22`。

权重 SHA256：`43ed631218dca24b3e311ed2412d3a5d03f7a44fbcb2df06d2357d0ef177b8f9`。

2229 tensors，其中 Sidecar 140 个。完整校验完成于 `2026-11-06T10:31:37.290015+00:00`。

## 文件范围与验证

每包均包含模型 safetensors、原始 config.yaml、保存完成标记、normalization_stats.npy、完整本地 UMT5 tokenizer，以及关键模型/trainer/训练配置/sbatch 源码快照。Grounding 额外包含 relational_sidecar_contract.json。部署模板从现有 configs/deploy_relational_sidecar.yaml 原样复制，README 提供显式指定目录和 checkpoint 文件名的启动命令。训练配置保留源字节，不重写其中历史路径。

源 checkpoint 通过项目内 hardlink 固定，避免 trainer 后续清理旧 checkpoint 破坏传输；远端生成 SHA256SUMS，SFTP 下载到 .partial，待 `get` 返回后本地逐文件 SHA256、尺寸、safetensors header/连续 offsets/80D encoder-decoder、Sidecar tensor 数、原始训练配置、离线 tokenizer、EEF20 stats 有限性均通过，才原子更名。

两组 normalization_stats.npy 与 tokenizer 四文件逐字节一致，仍在各自目录保留完整副本。未传 optimizer、scheduler、ZeRO shards、RNG state，也未传其他 checkpoint 或训练 metrics 大日志。

每包的 transfer/source_inventory.json、transfer/remote_SHA256SUMS、SHA256SUMS、transfer/verification.json、transfer/timing.json 与 README.md 保留核对依据。当前无 .partial，SFTP 已返回空闲提示符。未启动评测服务、GPU模型重载或闭环评测，未修改或重启任何训练任务。

## 下一步

用对应目录做 weights-only 评估；比较两组时统一任务清单、seed、去噪与 cache 设置。Grounding 多出的预热预算以及旧 GAS 语义需在实验结论中说明。本包不含训练 state，不能据此精确恢复优化器轨迹。
