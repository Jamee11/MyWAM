# 1331386：Piper Sidecar结束后接标准π0.5 ManiSkill


## 2026-11-13T08:22Z：1331386 Piper完成后接标准π0.5 ManiSkill2epoch

用户授权在当前72h allocation内顺序接训，不重启Piper、不改模型/损失/数据。运行中的slot已经启动，因此新增独立登录节点watcher，复用已验Pi05 ManiSkill launch与累积入口；每60秒等job RUNNING及Piper default_exit_code=0、该实际run最终checkpoint_step_10976存在且大小合理，再发起不带overlap的4GPU/24CPU srun。Piper失败/最终权重缺失/分配结束则报错并不自动换实验；正常Pi05退出后原batch继续等待至原deadline。使用flock防止同监督并发启动。

官方pi05_base全参→ManiSkill train16K/2671589窗，标准Pi05不带Sidecar/Guide/PatchWAM；4×16×acc4/global256、FSDP4/BF16、20870更新、LR2.5e-5/1000warmup/cosine2.5e-6、EMA.999，沿用梯度平均。原生Orbax每5000更新及最终保存train_state/params/assets，keep1/keep_period=None。新实验maniskill_2epoch_job1331386_effective256。resume必须有finalized完整state；仅恢复优化器/Adam计数/EMA/模型/step，不承诺DataLoader/RNG逐样本连续；未保存的更新无法恢复。

本地及目标ready/失败/缺最终权重/只启动一次模拟通过，目标真实入口--check-only确认16K/20870/16acc4及路径，包SHA24ee53561bf8f9077700ad37cf48ef057d9cf47b9587216ce5c8bc6da6e62010一致。08:22:13UTC激活watcher2047923，存活且Waiting for Piper。原重复ManiSkill排队1336778挂起JobHeldUser，并仅停止已确认cmdline的watcher3612399；作业号保留，未取消。1334951继续hold，1335509不改。当前quota688GB/1024GB，未来state/权重保存峰值需观察，未删除任何旧产物。

新增文件先落本地openpi/setup_reports/job1331386_maniskill_after_piper_20261113/{launch.sh,watch.py,test_watch.py,install_remote.py}再SFTP至同相对路径；remote_activation.json留存。监督依赖登录节点存活，节点重启后需重新启动watch.py；正常SSH断开不影响detached进程。真实ManiSkill GPU模型初始化、吞吐、最终完整state及闭环效果仍待Piper结束后验证。72h时限从原分配开始继续计时，不会重置。详见docs/PI05_MANISKILL_AFTER_PIPER_JOB1331386_20261113.md。

## 目标路径和查看

远端OpenPI根目录：`/home/mingfeihangroup/xiaoming/projects/openpi`。

- 接续监督/日志：`setup_reports/job1331386_maniskill_after_piper_20261113/watch.py`、`watcher.log`、`watcher.pid`。
- 实际srun日志：同目录`srun.log`；结束写入`exit.json`。
- 实际训练尝试：`setup_reports/maniskill_acc4_job1331386/latest_attempt.json`指向attempt/recipe/train.log，尚未启动时不存在。
- 最新完整state：`checkpoints/finetune/pi05_openwam_maniskill/maniskill_2epoch_job1331386_effective256/<step>/{train_state,params,assets}`。
- 激活记录：同目录`activation.json`，已回传本地remote_activation.json。

恢复时先确认已有训练step退出，再在现有/新的四卡分配中执行；本例只适用于原1331386仍有剩余时限：

```bash
srun --jobid=1331386 -N1 -n1 -c24 --gres=gpu:4 --immediate=60 \
  bash /home/mingfeihangroup/xiaoming/projects/openpi/setup_reports/job1331386_maniskill_after_piper_20261113/launch.sh \
  --exp-name maniskill_2epoch_job1331386_effective256 --resume
```

上述resume保持总目标20870更新，不重新加两epoch；无完整state会拒绝恢复，不能把失败目录覆盖或冒充已恢复。若需从base重试，传新的--exp-name以保留旧记录。

用户之后若要恢复1336778备用排队，可`scontrol release 1336778`；旧watcher已经停用，恢复排队不会自动再次启动同一ManiSkill训练。若登录节点watcher因重启丢失，可在确认旧watcher已退出、没有ManiSkill step正在运行后用nohup重新发起watch.py；不要在已有Pi05运行时重复手动接训。
