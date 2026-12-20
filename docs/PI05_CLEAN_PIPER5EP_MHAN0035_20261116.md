# π0.5 Clean Piper五轮


## 2026-11-16T00:39:06.540674+00:00：π0.5 Clean Piper5epoch新四卡固定16h与1331386取消
用户明确立即终止1331386已启动pull/push续训并释放；已scancel该job，测速等待PID274753、本地fetch3367604精准停止；不删中间权重/state。1334951三任务继续，最终保存校验后自动释放逻辑保持。新Pi05 Clean Piper：1988条35任务291884窗，4×16acc4/global256，5×floor(291884/256)=5700更新，原生最终index5699；官方pi05_base初始化、无Sidecar/Guide/PatchWAM，Clean专用quantile stats，使用新weights-only原生params/assets入口。固定16h四卡mhan0035，不固定节点，训练退出后allocation保留到时限、可替换训练入口；估约12h，当前申请是新作业不是变更1341926。


## 2026-11-16T00:41:10.818897+00:00：1341930合并π0.5两个Clean实验
用户要求同一新作业顺序Piper5epoch→ManiSkill2epoch，并明确保留1339462后接的另一份π0.5 ManiSkill，不取消该接续。复用刚提交1341930，PENDING时仅改名pi05-clean-pair/时限26h，不取消重提、不改SubmitTime/EligibleTime/Priority/Nice/资源。4A100有效batch256，两个实验分别从官方pi05_base初始化，独立optimizer/scheduler和独立job输出，绝不接Piper权重续训ManiSkill；各自仅存EMA params和norm assets，原生keep1不留state。预计两项合计23h，申请26h。1331386已CANCELLED（08:38:40 CST），原测速等待/本地fetch停止，旧文件保留；1334951完成释放计划不变。


## 2026-11-16T00:45:46.510782+00:00：最终部署与实验队列实证
1339462：当前Sidecar不重启，实际Bash脚本fd255位置1930、inode9371196620保持，未读尾部已切至Pi05 Clean ManiSkill2epoch；activation证明记录于transfers/pi05_clean1339462_20261116/activation.json。Clean4000/8任务、真实8窗口适配、Clean单独quantile统计、原生EMA params/assets写读测试通过，不保存train_state，GPU训练尚未开始。
1341930：仍同一新job，固定26h四卡sleep batch已通过scontrol write batch_script核实；默认监督601746实为waiting_for_allocation，入口scripts/cluster/pi05_clean_pair_job1341930.sh，可编辑/替换训练step且无需scancel allocation，正常/失败均保留到时限。Pi05 Piper Clean1988/35任务5700更新→Pi05 ManiSkill Clean4000/8任务5208更新；两者独立官方pi05_base初始化和Clean专属norm、不串接权重，仅params/assets。Piper35真实窗口适配和norm/数据SHA核验通过；ManiSkill520步LR预热、Piper570步，沿用现有make_config的min(1000,total//10)，峰值2.5e-5/cosine到2.5e-6、EMA.999。约23h，申请26h；尚无这两个新Pi05实验GPU吞吐/完成结果。
截至CST08:44：1331386已CANCELLED、续训/测速皆停；1334951 midtrain三任务6808/7136更新、结束验证后释放；1339462 Sidecar663/5210后接Pi05 ManiSkill；1341926已运行、Clean Piper warmup6/500后完整joint5epoch5705updates（不是Pi05）；1336778 GPU-8A100继续PENDING、24h，默认Clean ManiSkill Sidecar1K权重联合2epoch单实验；1341930 PENDING/Resources。原其他训练及旧state未改/未删。
本地7项接续/固定allocation测试、原生CPU weights-only checkpoint写入/读回与覆盖/resume拒绝测试通过，远端同一checkpoint测试通过。部署/READY/activation收据已SFTP回本地outputs/transfers对应目录。
