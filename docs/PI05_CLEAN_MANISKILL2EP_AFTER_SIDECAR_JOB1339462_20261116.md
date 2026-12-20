# 1339462 Sidecar后接π0.5 Clean ManiSkill


## 2026-11-16T00:36:20.746920+00:00：1339462第二阶段改π0.5 Clean ManiSkill2epoch，仅存推理权重
用户明确替换尚未启动的Clean baseline，当前Sidecar trainer/参数/保存保持不动。1339462 job-only continuation在当前Sidecar最终10420保存核对之后exec π0.5 launcher；其他job及1336778 Sidecar-only行为保留。实时检查计算节点Bash2943739脚本fd255当前pos1930，修改只允许保持该前缀和inode后原位更新尚未读取的尾部，不能依赖替换路径改变已执行shell；部署须再次验证fd位置。
π0.5官方pi05_base→Clean4000/8任务/666699窗，4×16×acc4/global256，2×floor(666699/256)=5208更新，最终目录5207；标准模型、无Sidecar/Guide/PatchWAM，BF16/FSDP4、原LR2.5e-5 cosine/EMA.999，Clean专用quantile stats从原始Clean训练transition计算，禁止复用full16K统计的manifest证明。新opt-in train_weights_only_accum入口仅覆盖当前进程checkpoint manager/save，保存原生Orbax EMA params/assets，无train_state，不改变已有完整状态入口；不支持完整状态resume、不删除旧state。新Piper1341926原已关闭state。预计本次Pi05约11h，原72h allocation保留。
验证：新增真实CPU Orbax存/读EMA与norm资产、拒绝resume/overwrite与覆盖旧目录；远端Clean数据/native适配/统计与入口CPU检查、运行中shell前后证据待执行。不得宣称第二阶段已经GPU开训。


## 2026-11-16T00:41:10.818897+00:00：1341930合并π0.5两个Clean实验
用户要求同一新作业顺序Piper5epoch→ManiSkill2epoch，并明确保留1339462后接的另一份π0.5 ManiSkill，不取消该接续。复用刚提交1341930，PENDING时仅改名pi05-clean-pair/时限26h，不取消重提、不改SubmitTime/EligibleTime/Priority/Nice/资源。4A100有效batch256，两个实验分别从官方pi05_base初始化，独立optimizer/scheduler和独立job输出，绝不接Piper权重续训ManiSkill；各自仅存EMA params和norm assets，原生keep1不留state。预计两项合计23h，申请26h。1331386已CANCELLED（08:38:40 CST），原测速等待/本地fetch停止，旧文件保留；1334951完成释放计划不变。


## 2026-11-16T00:45:46.510782+00:00：最终部署与实验队列实证
1339462：当前Sidecar不重启，实际Bash脚本fd255位置1930、inode9371196620保持，未读尾部已切至Pi05 Clean ManiSkill2epoch；activation证明记录于transfers/pi05_clean1339462_20261116/activation.json。Clean4000/8任务、真实8窗口适配、Clean单独quantile统计、原生EMA params/assets写读测试通过，不保存train_state，GPU训练尚未开始。
1341930：仍同一新job，固定26h四卡sleep batch已通过scontrol write batch_script核实；默认监督601746实为waiting_for_allocation，入口scripts/cluster/pi05_clean_pair_job1341930.sh，可编辑/替换训练step且无需scancel allocation，正常/失败均保留到时限。Pi05 Piper Clean1988/35任务5700更新→Pi05 ManiSkill Clean4000/8任务5208更新；两者独立官方pi05_base初始化和Clean专属norm、不串接权重，仅params/assets。Piper35真实窗口适配和norm/数据SHA核验通过；ManiSkill520步LR预热、Piper570步，沿用现有make_config的min(1000,total//10)，峰值2.5e-5/cosine到2.5e-6、EMA.999。约23h，申请26h；尚无这两个新Pi05实验GPU吞吐/完成结果。
截至CST08:44：1331386已CANCELLED、续训/测速皆停；1334951 midtrain三任务6808/7136更新、结束验证后释放；1339462 Sidecar663/5210后接Pi05 ManiSkill；1341926已运行、Clean Piper warmup6/500后完整joint5epoch5705updates（不是Pi05）；1336778 GPU-8A100继续PENDING、24h，默认Clean ManiSkill Sidecar1K权重联合2epoch单实验；1341930 PENDING/Resources。原其他训练及旧state未改/未删。
本地7项接续/固定allocation测试、原生CPU weights-only checkpoint写入/读回与覆盖/resume拒绝测试通过，远端同一checkpoint测试通过。部署/READY/activation收据已SFTP回本地outputs/transfers对应目录。
