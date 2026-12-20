# Gradient Recovery21480 Guide补齐每条件100条


## 2026-11-11T03:07:38.093106+00:00：Gradient Recovery21480补70，利用空余4090立即启动
用户要求每条件续70补齐100，并明确不等全30轮结束，只要空余GPU可放下即派发。新目录outputs/robotwin_eval/grounding_gradient_recovery21480_supp70_20261111，前缀为同ckpt的grounding_gradient_recovery21480_full10_all50_30ep_20261110；SHA1f915c23ffaa0acc4dc30cb7c4f9e312e68a638d463a0b340ae03243d7701027。50任务×双域×(30+70)=10000，新增7000。所有前缀均fixed_v1，因此无需旧历史两条件独立重跑100；全部100条件保留自己的30条。每个条件30条完整且seed唯一后，从最后实际accepted_seed+1继续官方expert筛选70，合并查100唯一seed；不是硬编码100030。

复用现有单卡GPU0、24个637xx Guide Full10/Eager/cache.99max3/sync32/CFG1服务，不重载、不新部署模型、不改训练/模型/RT/预算/成功。不存视频。只对24端口做只读ping，复用已有Guide强度.5/mix.5/taps7,15,23验收，禁止在活跃前缀端口reset/predict验收污染rollout。当前91前缀完成/9在途且无queued，保留低9端口给前缀retry，补测只用高端口且排除所有仍被前缀占用的端口；前缀未完成数单调<=9保证重试总有低端口可用。前缀全完成后自动释放全部24端口给补测。

4090按实际空闲>=6144MiB派发、跨队列实际进程计数max3sim/GPU，启动期间预留6144MiB，复用native已完成episode前缀恢复，错误前完整条目保留，不重复整个任务。首次已实际启动8路补测，原9路速测不动，合17路；source现91完整前缀已查scene/seed/30→70不重复，7000新条/3000前缀计数正确。进度/comparison/final_independent_audit复用成熟脚本（scope已改为all100 native30+70）。分段30/70的语言池/RNG边界仍不同于单进程native100，结果应表述为续测合并100，不宣称逐bit等价于原生一次100。

新增轻量模型监督交接：前缀自己的父监督结束后才adopt原服务，补测完成前保持模型失活检测/沿用已有加载、动作验证和队列恢复；正常情况下不重启。旧adopt PID消失只能记录255/identity失效而非确切信号，后续由自身Popen启动的服务才记录真实退出码。GPU7限制仅L20保留，此次4090GPU7仍沿用既有评测许可。ManiSkill其他进程不动。


## 2026-11-11T06:49:11.599031+00:00：21480速测全部完成，百条补测继续
速测100条件/3000条：2287/3000=76.2333%；Clean1330/1500=88.6667%，Random957/1500=63.8%。同系列20k75.9333%、15k75.8333%，分别+0.30pp/+0.40pp，幅度小不称显著增益。补70当前有效2057/7000，加原3000合5057/10000；18条件已补齐100，1433/1800=79.6111%，原相同18条件30条79.2593%，仅+0.3519pp；该子集不当全50任务最终成绩。23路补测运行，无调度错误，继续全量并在末尾独立核查100唯一seed。


## 2026-11-12完整收尾核查

2026-11-12T02:00:11.572527+00:00：state于11月11日20:01:54UTC complete/100条件；native30+70汇总7619/10000=76.19%，Clean4437/5000=88.74%，Random3182/5000=63.64%。对比原30速测2287/3000=76.2333%，变化-0.0433个百分点。report.py最后断言失败，comparison停在99条件，不能将该陈旧99条件报表当最终成绩。已定位前缀30的resume metadata checkpoint_sha256为null，非发现另一个不匹配的权重SHA；尾70元数据SHA正常。独立audit_completed_20261112.py重新检查200份native结果、accepted seeds、成功数、渲染错误和100唯一互斥seed，原生resume source hash继续验证；不回填/伪造历史缺失SHA，不跳过已知非空SHA不匹配。结果写completed_results_independent_20261112.json，是否全部通过以实际输出为准，保留run级身份而非逐prefix SHA完整性的限制。原state/原report不改。

2026-11-12独立复核已实际通过：200份native30/70终态、成功数、accepted seeds、续跑source hash及每条件100唯一seed全部一致，最终7619/10000。100份prefix30 resume元数据SHA均为null，身份仅有run级deployment/canonical记录，此限制保留；未伪造补填。
