# Midtrain三任务权重回传


## 2026-11-16T07:37:42.574051+00:00：Midtrain三任务两轮最终14272与10000回传
用户指定outputs/1116-from-midtrain-maniskill3tasks，补充包含10000。源job1334951/midtrain56892/runs/2026-11-15_05-29-30，四rank14272/7136且pair complete；实际launch中midtrain56892明确映射checkpoints/maniskill_midtrain56892/checkpoint_step_56892.safetensors，其header已有140个Sidecar张量。因此为加载已有Midtrain Sidecar继续三任务两轮，非随机Sidecar初始化、非Foundation1K那组。4×32acc2/global256，train6000含Clean/Randomized、Guide+PatchWAM、fresh optimizer/scheduler。10000微步对应5000更新约1.40epoch，最终14272对应完整2epoch。
复用既有SFTP显式inventory/SHA256/.partial续传，先最终权重与评估资产再10000，不传state、不删除远端。后台完成后出具TRANSFER_COMPLETE.json和SHA256SUMS；目前未宣称回传完成。


## 2026-11-16T09:41:58.673186+00:00：三任务Midtrain两份权重回传验收完成
本地outputs/1116-from-midtrain-maniskill3tasks：14272最终与10000中间权重及tokenizer/norm/config/contract/四rank metrics/launch/训练log共18源文件全部SHA256匹配，均发布正式文件，无未完成partial；TRANSFER_COMPLETE.json记录完成UTC2026-11-16T08:18:01.732309+00:00。未传optimizer/state，没有GPU评估结论。最新训练状态以实时队列/日志为准，此记录只确认回传完整。
