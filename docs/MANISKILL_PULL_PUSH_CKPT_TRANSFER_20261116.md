# 双任务Sidecar权重回传


## 2026-11-16T00:53:41.533229+00:00：pull/push两任务4000和5168回传
用户指定本地outputs/1116-maniskill-2task-sidecar。实查远端原run两权重各24862363126字节，四rank均micro5168/optimizer2584/epoch0，恢复进程status.complete及exit0，因此是Midtrain56892→pull_cube+push_cube完整train4000的1epoch，非2epoch。1331386取消前已完成训练保存；之前按执行中状态描述终止可能有时间差，此次以最终权重/四rank/exit为准。用户自行在SSH终端删除了原accel_state_step_4000，不再依赖其存在，也不复制训练state。
回传采用既有认证SFTP窗口、明确源文件清单、先5168再评估资产最后4000、.partial断点续传、源和目标SHA256及safetensors EOF结构校验后重命名正式文件。新后台3379261；源全文件摘要准备中，未宣称回传完成。目录内README说明1epoch、4000微步=2000更新、5168微步=2584更新；评估tokenizer/norm/contract/config/四rank metrics/原启动与恢复日志一起传回。


## 2026-11-16T01:09:38.938340+00:00：双任务最终5168回传完成，用户取消4K
outputs/1116-maniskill-2task-sidecar中最终checkpoint_step_5168.safetensors及tokenizer、归一化、config、contract、四rank loss/metrics与启动/恢复日志共19个源文件均已校验源端SHA256并发布正式文件；完整1epoch/2584optimizer更新。用户明确不传4000，已精准停止3379261/3379263/3380959并Ctrl-C中断正在传的4000，认证SFTP会话保留。未完成partial保留4629594112字节，未删除、不纳入SHA256SUMS和评估；不再自动续传。TRANSFER_COMPLETE.json和transfer/verification_summary.json记录final-only范围，源20文件inventory保留审计。没有GPU/闭环评估结论。
