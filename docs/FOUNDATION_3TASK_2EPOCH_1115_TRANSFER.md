# Foundation预热1K→三任务2epoch最终权重回传

2026-11-15：用户指定目标 `/remote-home/jinminghao/OpenWAM/outputs/1115-foundation+2epoch+maniskill3tasks`。

源作业1334951第一组：Foundation衍生Clean Sidecar1K权重初始化，pick_cube、pull_cube、push_cube三任务6000条train，Guide＋PatchWAM，4×32×acc2/global256，修正梯度累积平均，重新建立optimizer/scheduler并训练2epoch，不重复主干延迟更新预热。7136次更新，最终文件名14272计microsteps。最后四rank步数一致，05:25:22 CST保存完成；文件24862363126bytes，header/data_offsets长度及140个Sidecar参数检查通过。与之后同allocation从midtrain开始的第二组分开。

源文件：
`/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/maniskill_sidecar/three_task_init_ablation_job1334951/foundation_warmup1k/runs/2026-11-14_00-53-49/checkpoint_step_14272.safetensors`

远端导出目录 `OpenWAM/transfers/1115-foundation+2epoch+maniskill3tasks/payload/`，权重硬链接固定，配套文件复制快照。只包含最终权重、config/tokenizer/normalization/contract、四rank及训练日志、实际launch/Slurm快照、manifest和冻结训练源码；不传optimizer、accelerator state、训练HDF5、第二组权重。

复用已用过的SFTP下载器，通过SFTP-34先传权重再配套，`.partial`支持续传，目标完整SHA一致后原子发布。源清单与逐文件校验保存于目标`transfer/`，根`SHA256SUMS`供之后评估前核查。

当前处于源端SHA和传输阶段；最终是否完成以`transfer/status.json`和`transfer/verification_summary.json`为准，不能以本段说明当作已完整回传。GPU推理/闭环性能未验证，不删除远端源文件。

## 2026-11-14T22:30:18UTC（11-15 06:30 CST）：回传完成

目标21个源文件共24,957,181,388bytes全部SHA一致；最终checkpoint_step_14272.safetensors为24,862,363,126bytes，SHA256 `1b29f1f3d6d523c9b13c61dba036a74dde959dac3dd2666c427ef3e71b3f2795`。safetensors header/data_offsets长度及140个Sidecar参数通过，四rank最终14272micro/7136updates一致，tokenizer存在、normalization可加载、无.partial。根SHA256SUMS、README_EVAL和transfer/verification_summary.json已落地。完整权重和eval文件均在用户指定目录，不含大state或训练HDF5；未运行GPU推理/闭环评估，未删除远端源。

## 2026-11-14T23:05:46.095061+00:00：中间10000补传完成

同Foundation预热1K→三任务2epoch run的checkpoint_step_10000.safetensors已SFTP回传至用户原指定目录，24862363126bytes，SHA256 `6521a9571c1c4667f554d78c6ca700848217b259a778dbe67c60e7a48edf98a8`与源端完全一致，header140个Sidecar参数及完整长度通过；编号10000计microsteps，对应5000次更新、约1.401epoch。复用根config/tokenizer/norm/contract及完整训练日志，未重传optimizer/state。现同目录10000与最终14272均完整，无.partial，根README_EVAL及SHA256SUMS已更新，明确指定评估权重文件；证明位于transfer/step10000/verification_summary.json。未运行GPU评估，未删除远端源文件。
