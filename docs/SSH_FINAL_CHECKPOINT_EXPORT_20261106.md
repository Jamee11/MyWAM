# SSH 两组最终10epoch checkpoint回传 — 2026-11-06 UTC

记录时间：2026-11-06T18:40:36.245898+00:00。用户明确要求修复接续作业启动bug，并将两组最终checkpoint经SFTP回传到原有指定目录，排除训练state大文件。

## 完成结果

两个源作业均COMPLETED/0:0：原版1310914于北京时间2026-11-06 23:15:51结束；Grounding1310504于2026-11-07 02:19:19结束。四rank最终均21480 optimizer updates / 42960 microsteps，最终指标有限。Grounding在joint10epoch前另外完成过2K预热。

| 实验 | 本地目录 | 最终权重 bytes | 源文件SHA256通过数 | SFTP下载分钟 | 平均MiB/s |
|---|---|---:|---:|---:|---:|
| 原版 OpenWAM + PatchWAM | `outputs/1106-baseline+aug` | 24,813,767,464 | 16 | 8.60 | 45.85 |
| Grounding 引导 Sidecar + PatchWAM | `outputs/1106-grounding-guide-sidecar` | 24,862,363,126 | 17 | 8.89 | 44.46 |

### 原版 OpenWAM + PatchWAM

源：`/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/baseline_patchwam_job1310914/runs/2026-11-03_17-12-00`。

最终：`outputs/1106-baseline+aug/checkpoint_step_21480.safetensors`。

SHA256：`1d0a3eddf7f2f48ada848026a3e02fb37fa8b927280751b6c58eeaaad47a975c`。

完整核验于 `2026-11-06T18:31:56.411693+00:00` 通过，2089 tensors，其中Sidecar 0个；本地已经正式更名，不存在.partial。

### Grounding 引导 Sidecar + PatchWAM

源：`/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_read_job1310504/joint/runs/2026-11-03_19-50-22`。

最终：`outputs/1106-grounding-guide-sidecar/checkpoint_step_21480.safetensors`。

SHA256：`815a49bb92c23e9e7f7ae558e89a2ab9fddf8edc52944fad5e52098db326a8ba`。

完整核验于 `2026-11-06T18:37:58.739989+00:00` 通过，2229 tensors，其中Sidecar 140个；本地已经正式更名，不存在.partial。

## 文件与核验边界

两包保留原15000中间权重、完成标记、原始训练config、EEF20 normalization_stats.npy、UMT5 tokenizer四文件、关键源码/训练配置/sbatch provenance；Grounding保留relational_sidecar_contract.json。最终21480只新增权重、marker与独立transfer/step21480清单/校验证据。共有配套文件按最终远端SHA清单再次核对一致，复用本地既有文件，不覆盖配置或切换现有15000评测服务。

源最终权重先检查complete marker、文件大小和safetensors header长度，再在项目内hardlink固定，远端生成SHA256；SFTP下载到.partial，待get结束后本地逐文件SHA256、尺寸、连续tensor offsets、80D encoder/decoder、Sidecar数量/配置、离线tokenizer与归一化有限性均通过后原子发布正式文件名。根SHA256SUMS合并保存15000与21480两份权重的校验项，分别19/20项；旧transfer记录未覆盖。README顶部指明最终首选，文末提供显式ckpt-name=21480启动命令，15000说明作为历史保留。

未传optimizer/scheduler/ZeRO/RNG大训练state，也未传其他中间checkpoint。未进行最终GPU模型重载或闭环评测，不从完成/文件校验推断成功率提升。两模型仍来自旧GAS实现；不能称为新的GAS平均修复实验。

## 启动bug与新作业

1318230在acc1结果落盘后，因Accelerate.end_training已经销毁通信组、探针又显式destroy_process_group而失败，未进入正式训练。只移除重复清理一行，先本地再同步新GAS snapshot，备份旧脚本并核对SHA/语法及实际Accelerate源码。模型/生产trainer/GAS helper/LR/global256/预热计入总10epoch配方不变，旧原版和Grounding不改。

替代作业1319438已于UTC18:13:43提交mhan0035、4GPU、不固定节点，保留完整GAS数值验证后才正式训练的链路。截至下列审计仍PENDING/Resources，尚未运行四卡复验或生产step，不把代码修复称数值复验证明。分区两个节点的16卡在18:22只读查询时均被其他作业占用；没有操作其他人的作业或另起重复训练。

作业审计时间：`2026-11-06T18:39:29.191276+00:00`。

```text
1310504|COMPLETED|0:0|3-13:54:29|2026-11-03T12:24:50|2026-11-07T02:19:19
1310914|COMPLETED|0:0|3-06:07:59|2026-11-03T17:07:52|2026-11-06T23:15:51
1318230|FAILED|1:0|00:00:55|2026-11-06T23:15:51|2026-11-06T23:16:46
1319438|PENDING|0:0|00:00:00|Unknown|Unknown
1319438|PENDING|0:00||(Resources)
```

证据：两包transfer/step21480/{source_inventory.json,remote_SHA256SUMS,verification.json,status.json,timing.json}、根SHA256SUMS；启动修复记录outputs/patchwam_gasfix_setup_20261106/{cleanup_fix_resubmission.json,failed1318230_acc1.log,failed1318230_acc1.json,final_jobs_status_20261106.json}。下一步等待新作业资源和四卡梯度复验/真实step，不重复提交；最终模型可按README显式选择21480评估。
