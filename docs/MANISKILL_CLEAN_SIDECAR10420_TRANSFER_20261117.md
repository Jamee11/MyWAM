# Clean ManiSkill Sidecar最终权重回传


## 2026-11-16T19:25:22.552072+00:00：Clean ManiSkill Sidecar10420最终回传
用户指定outputs/1117-maniskill-clean-sidecar，随后明确没有中间则只回传最终。源1339462/sidecar_guide/runs/2026-11-16_06-04-53，Foundation衍生Clean1K预热初始化、Clean4000/8任务联合2epoch、Guide+PatchWAM/修复GAS，四rank10420micro/5210updates。最终CST02:50:55保存；02:50:56日志明确因keep_last_k_ckpts=1清理10000中间权重，指定run/检查点/transfers未发现同实验备份；不拿其他实验同名权重替代。用户已撤回中间需求，最终-only为当前完整回传范围。
复用既有SFTP .partial、源目标SHA256和safetensors EOF校验；同时传tokenizer/norm/config/contract/四rank metrics/训练log/launch，无optimizer/state，不删除任何文件，不动当前测速。尚未宣称回传完成。测速仍running，尚无最终最快结论。


## 2026-11-16T19:29:27.471969+00:00：最终10420已开始传输，避免SFTP双控制器竞争
源清单已完成，最终checkpoint_step_10420通过现有SFTP窗口约48MiB/s正常回传，.partial可续传；用户已撤回10000需求。当前回传controller3462945。测速报告fetcher3457571在尚未开始报告下载时精准重启为3462944，并为两个控制器加入同一outputs/transfers/.sftp34.lock互斥，防止报告与ckpt并发操作同一交互连接；锁退出自动释放，测速GPU进程不受影响，不删除未完成文件。


## 2026-11-16T20:32:29.894473+00:00：完整测速与Clean Sidecar回传验收
1339462测速13worker全部exit0，117种设置各100热测、11700样本，无未启动候选；63源文件SHA核验已回本地outputs/a100_wam_speed_job1339462。最终派生比较见README_FINAL_COMPARISON.md与FINAL_COMPARISON_METRICS.json，原始summary/worker文件不改。绝对最快中位：Foundation52.496ms/native/1step、完整Sidecar56.157ms/full_autotune/1step、Sidecar-Off53.350ms/native/1step，均未通过同设置eager数值检查；检查通过的任意步数最快中位分别90.968ms/100.555ms/91.835ms，均1step/eager。少步/cache闭环质量未评，不将原始最快写成等价/同成功率速度。完整表/P95/min/检查定义已记录，下一步先看同预算编译误差与配对评估，不静默放宽检查。
Clean ManiSkill最终10420及tokenizer/norm/config/contract/四rank metrics/launch/log共15源文件已SHA一致回outputs/1117-maniskill-clean-sidecar，TRANSFER_COMPLETE.json存在；用户只要最终，不再找/传已清理10000，无state、无GPU评估结论。
