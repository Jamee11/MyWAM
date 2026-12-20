# Minham/mywam 权重上传交接

这是本地交接文档。下表包含原始权重路径、训练步数和归档来源，整个文档只留在本地。

## 当前状态

- 目标为 Hugging Face 公共模型仓库 [Minham/mywam](https://huggingface.co/Minham/mywam)。2026-12-04 查询远端文件树，HEAD 为 `1314319fb7ee8c750076ac084ec54a016beaf974`，仅有两组完整的 Aloha baseline 权重及配套文件，权重大小和 SHA-256 与校验回执一致。
- 当前清单共 **11 组，已完成 2 组，剩余 9 组**。余下权重合计 **223.57 GB**，含配套文件约 **223.76 GB**，为待提交文件的完整大小。实际网络传输量取决于 Hugging Face 后端可以复用多少已有数据。
- 按用户要求，2026-12-03 14:29 UTC 已停止上传、试传及后台调度。2026-12-04 本地复查未见相关进程，未恢复上传。暂停前代理线路确认过一个约 57 MB 的 Xet 分块，之后又出现超时。该分块不构成一份已上传的权重。
- 下面 11 组是当前 `archive.py` 的已落实清单，包含 Aloha 3 组、Piper 4 组、ManiSkill3 4 组。早期对话另提过自研 Aloha C+R。论文的标准 RoboTwin 主结果为 Aloha C2R 的 76.37%，论文摘要中的 C+R 结果对应 Piper 和 ManiSkill3。当前清单没有自研 Aloha C+R 或已确认的源权重。**若也要发布，应先从原始评测记录确认权重和对应配套文件，再加入清单**。当前 9 个待上传组未计入这一候选项。参见 [本地论文](../papers/final.pdf)。

## 完整清单

本地路径均相对于 `/remote-home/jinminghao/OpenWAM/`。每个 HF 目录中的权重文件名统一为 `checkpoint.safetensors`。

| HF 目标目录 | 原始权重位置（本地交接用） | 状态 |
|---|---|---|
| `newWAM/RoboTwin-Aloha-C2R` | `outputs/1106-standard-c2r-15000-grounding-guide-sidecar/checkpoint_step_15000.safetensors` | 待上传，之前试传过 |
| `baseline/RoboTwin-Aloha-C2R` | `Minham/newwam` 中的 `baseline/RoboTwin-Aloha-C2R/checkpoint_step_10740.safetensors` | 已提交并校验 |
| `baseline/RoboTwin-Aloha-C+R` | `Minham/newwam` 中的 `baseline/RoboTwin-Aloha-C+R/checkpoint_step_118655.safetensors` | 已提交并校验 |
| `newWAM/RoboTwin-Piper-C2R` | `outputs/1117-clean-piper-sidecar/checkpoint_step_5705.safetensors` | 待上传 |
| `baseline/RoboTwin-Piper-C2R` | `outputs/robotwin_eval/piper_clean_baseline5705_tworeplicas_20261116T225237Z/checkpoint/checkpoint_step_5705.safetensors` | 待上传 |
| `newWAM/RoboTwin-Piper-C+R` | `outputs/piper_sidecar/midtrain_patchwam_2epochs_20261102T101245Z/runs/2026-11-02_10-18-00/checkpoint_step_20000.safetensors` | 待上传 |
| `baseline/RoboTwin-Piper-C+R` | `outputs/piper_baseline/full_train_colorjitter_2epochs_20261109T125111Z/retry_attempts/001/runs/2026-11-10_12-06-11/checkpoint_step_10976.safetensors` | 待上传 |
| `newWAM/ManiSkill3-C2R` | `outputs/1117-maniskill-clean-sidecar/checkpoint_step_10420.safetensors` | 待上传 |
| `baseline/ManiSkill3-C2R` | `outputs/maniskill_baseline/foundation_clean_colorjitter_2epochs_20261115T004844Z/attempts/002/runs/2026-11-15_07-59-11/checkpoint_step_5210.safetensors` | 待上传 |
| `newWAM/ManiSkill3-C+R` | `outputs/maniskill_sidecar/midtrain_patchwam_1epoch_20261031T184131Z/runs/2026-10-31_18-46-16/checkpoint_step_20872.safetensors` | 待上传 |
| `baseline/ManiSkill3-C+R` | `outputs/maniskill_baseline/archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04/checkpoint_step_20872.safetensors` | 待上传 |

已完成的两组 Aloha baseline 来自 `Minham/newwam@82a208d1a2b9544e79aadcba2423cb0195535306` 的服务端文件复制。其上游分别为 `OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Clean2Random@9bb966823547bc959800b45e9bb4005e9c2a3db3` 和 `OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full@04b96af53eeeb111c64631f822efcbb82f4b186e`。续传时只需读取并核验这两组。

## 发布规则

1. **目标与命名**。写入 `Minham/mywam`，目录只用 `newWAM/` 和 `baseline/`，保留表中任务及设置名。权重固定用 `checkpoint.safetensors`。README 只写公开称呼和对应任务。提交说明用中性目录名，例如 `Add newWAM/RoboTwin-Piper-C2R`。原模型名、训练步数、epoch、实验名、训练设置和本地路径均留在本地。
2. **历史**。只提交新仓库的发布文件，旧仓库 `Minham/newwam` 仅作已归档来源。不要把旧 Git 历史、分支、标签或旧命名带到新仓库。发布前检查待提交文件名、README、运行配置及可读取的权重元数据，避免先发布敏感信息再改名。
3. **每组配套文件**。提交对应的 `normalization_stats.npy`、仅含推理所需信息的 `config.yaml`、最小 `README.md`，以及 `tokenizer/google/umt5-xxl/` 下的 `special_tokens_map.json`、`spiece.model`、`tokenizer.json`、`tokenizer_config.json`。本地清单有 `relational_sidecar_contract.json` 的组保留去除 `provenance` 后的运行契约，已有上游许可证随对应归档保留。配置保留部署与模型结构所需字段，包括相机布局、输入和动作表示及归一化约定。不要直接上传训练原始配置、日志、优化器状态、评测记录或整个运行目录。
4. **网络与认证**。下载继续用项目配置的 `https://hf-mirror.com`，未经用户批准勿回退官方源。向 Hugging Face 提交走官方写入 API，并使用现有的认证配置或安全注入凭据。避免在命令行参数、日志、交接文件或提交中泄露 token、签名 URL。保留已有续传缓存。
5. **完工验收**。逐目录核对远端文件名和大小。权重及 LFS 文件比对远端 SHA-256，普通 Git 文件与清单的 blob ID 比对。匹配的文件跳过，发现同名文件内容不同先记录并核对来源。按整组文件完成提交并写出 `*.verified.json` 后计为完成。进程存活、客户端发送字节或 Xet 分块确认只代表传输阶段。最后核对仓库文件树与清单，记录最终 revision。

## 续传入口与历史故障

- 工作目录为 `outputs/transfers/hf_mywam_robotwin_20261203/`。其中 `archive.py` 管理 11 组映射、部署文件准备、单组提交和校验，`run.py` 管理全量队列。`*.inventory.json` 是各组文件名、大小和哈希清单，`*.verified.json` 是已完成回执，`status.json` 记录暂停状态，`route_recovery.json` 和 `transfer_recovered.log` 可用于排查网络。
- 当前服务器旧 Xet 直连路径反复超时。改用已有代理后曾确认一块约 57 MB 的数据，随后两路再次超时。新版客户端的对象存储试传未取得已确认的完整分块。上一轮没有得到稳定上传路径或可信 ETA。换机器时可以从共享盘直接读取同一份权重。先跑一组，观察持续的服务端分块确认及最终提交，再扩大并发。历史切换脚本绑定了旧 PID，不适合作为续传入口。
- 恢复时优先使用下面的单组入口，示例为最先尝试的 Aloha C2R。请在决定续传的 session 中执行。若换机器，`UPLOAD_PY` 改为该机器能导入 `huggingface_hub`、`hf_xet`、`requests`、`yaml` 的 Python。用 `run.py` 恢复全量时，显式设置 `MYWAM_UPLOAD_LIMIT=1` 或 `2`，沿用已验证的网络环境，避免回到默认九路并发及旧直连配置。

```bash
cd /remote-home/jinminghao/OpenWAM
UPLOAD_PY=/remote-home/jinminghao/miniconda3/bin/python
UPLOAD_DIR="$PWD/outputs/transfers/hf_mywam_robotwin_20261203"
"$UPLOAD_PY" -u "$UPLOAD_DIR/archive.py" 'newWAM/RoboTwin-Aloha-C2R'
```
