# Gradient Recovery21480 Grounding Guide Full10速测


## 2026-11-10T19:58:31.540469+00:00：Gradient Recovery21480最终ckpt排在20k之后
用户指定同目录checkpoint_step_21480.safetensors，complete marker step21480/24862363126 bytes一致，新独立目录outputs/robotwin_eval/grounding_gradient_recovery21480_full10_all50_30ep_20261110。复用20k全部100task/domain原native30计划、Eager/cache.99max3/denoise10/sync32/CFG1/EEF20与三视图384×320、fixed_v1、官方expert/RT/动作预算/成功及不存视频。GUIDE开启strength.5/uniform_mix.5，三tap7/15/23检查沿用serve_checked；不是refine-off或Sidecar-off。21480optimizer/42960micro，旧warmup训练梯度历史限制不变。
新24session端口63700–63723，L20 GPU0完整单卡模型/4090动态最多24会话；GPU7不动。handover.py先hash并CPU预载，CUDA放置等待原20k state=complete且100condition result.complete；停止原父监督再核对PID/startticks释放原GPU0模型，写handover许可后新模型继续GPU加载/Guide和动作重复/两端wire，才启动新独立4090队列。旧20k未结束时不暂停它、不占新24GiB GPU权重；不改共享架构或训练代码。原20k results/logs全保留，无重用模型动作canonical或任务成功结果。model部署检查仍按已有实现，未追加新专家筛seed验收。
当前20k87/100条件完整，新21480仅准备/CPU预载排队，不能称已rollout。并发数以4090实际容量为准，模型原生session隔离/有效前缀恢复不变。


## 2026-11-11T02:36:26.327386+00:00：20k速测已完成
2026-11-10 22:04UTC全100条件/3000条完成，2278/3000=75.9333%；Clean1326/1500=88.4%，Random952/1500=63.4667%。相对同系列15k的75.8333%为+0.10pp（Clean -0.0667pp/Random +0.2667pp），基本持平，不声称显著增益。原始state/comparison/jobs均保留。21480已于22:05自动接续，GPU0模型/Guide验证/24端口两端wire后正式运行；当前2739/3000有效，81完整条件阶段均值77.9835%，不是最终。ManiSkill baseline当前1106/1600阶段72.6944%，24路进程/模型均正常，未最终覆盖，不能直接与旧完整73.125%比较。下一步完成两组收尾，按同条件/同case汇总完整结果。


## 2026-11-11T06:49:11.599031+00:00：21480速测全部完成，百条补测继续
速测100条件/3000条：2287/3000=76.2333%；Clean1330/1500=88.6667%，Random957/1500=63.8%。同系列20k75.9333%、15k75.8333%，分别+0.30pp/+0.40pp，幅度小不称显著增益。补70当前有效2057/7000，加原3000合5057/10000；18条件已补齐100，1433/1800=79.6111%，原相同18条件30条79.2593%，仅+0.3519pp；该子集不当全50任务最终成绩。23路补测运行，无调度错误，继续全量并在末尾独立核查100唯一seed。
