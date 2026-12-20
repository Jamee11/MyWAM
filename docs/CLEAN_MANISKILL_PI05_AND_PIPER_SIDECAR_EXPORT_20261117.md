# 最新 Clean ManiSkill π0.5 与 Clean Piper Sidecar 最终权重回传

验收时间：2026-11-17T00:49:36.336482+00:00。按用户要求先ManiSkill，验收后Piper；仅最终权重及评估必要配套/少量日志，无中间ckpt、optimizer/train_state，无源文件删除。所有源文件逐个目标侧SHA256一致，完成后确认无partial。

## π0.5 Clean ManiSkill

本地 `outputs/1117-pi05-clean-maniskill/5207`，源作业1341930，Clean4000/8任务、2epoch、官方pi05_base起点、标准π0.5，无Sidecar/Guide/PatchWAM。5208次更新，0起始最终标签5207；最终于CST2026-11-17 08:23保存完。46源文件共12452928383 bytes，含EMA params、assets/norm、tokenizer、manifest和日志/launch。CPU恢复51 arrays/3353433872参数，tokenizer、normalization及输入变换通过，详见transfer/verification_summary.json；未运行GPU推理/闭环评估。

传输初段复用旧脚本的ROOT固定路径被发现，暂停控制器待当前SFTP块结束，将仅本轮新产生5207目录同文件系统rename到用户指定目录，已下载字节保留续传；旧20869实验未改。修正及来源见transfer/path_correction.json。

## Clean Piper Sidecar

本地 `outputs/1117-clean-piper-sidecar/checkpoint_step_5705.safetensors`，源作业1341926，Foundation衍生预热500后新优化器完整联合5epoch，Clean Piper、Sidecar+Grounding Guide+PatchWAM、修复梯度累积。最终11410micro/5705 optimizer updates，四rank完成，safetensors header/EOF通过。12源文件共24905993852 bytes；配套tokenizer、normalization_stats.npy、config.yaml、contract、metrics和launch/log。未回传warmup/5000权重和训练state。

两目录均有SHA256SUMS及TRANSFER_COMPLETE.json。以上为文件完整性/CPU恢复验收，不是成功率结果；下一步使用各目录配套norm/tokenizer按既有评估协议测试，不混用其他实验归一化。


## 2026-11-17T02:08:39.494874+00:00：Clean ManiSkill 5207与5210的步数差异核查

同一Clean4000 manifest共666699有效起点窗（sum(record.steps)），global batch256。OpenWAM ManiSkillArchiveDataset.__len__按epoch_alignment256上取整到666880，每epoch2605更新，联合2epoch5210更新（10420micro）；补181窗/epoch。OpenPI ArchiveDataset不补齐，TorchDataLoader drop_last=True，每epoch2604完整batch，对应显式num_train_steps=5208，丢75窗/epoch（shuffle下并非固定遗漏同一集合）。OpenPI训练for step in range(num_train_steps)，保存用循环0起始step，故最终目录5207代表已完成5208次更新。

实际相差2次更新/512样本呈现，约0.0384%的联合训练预算；不是少训练一轮，也不能将编号直接当更新次数。仅核查数据加载/预算，未进行性能因果比较；严格训练量对照应另行统一尾批策略，当前已完成实验不改写。证据：openwam/dataloader/maniskill_archive.py；openpi/examples/openwam/archive_dataset.py；openpi/src/openpi/training/data_loader.py(drop_last)；openpi/scripts/train.py(range及save step)；本地两个实验launch/最终训练metrics。
