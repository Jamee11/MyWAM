# Piper Sidecar16000补70与Baseline10000速测

2026-11-13T03:14:53.330446+00:00，用户要求追加Baseline10000速测，并将Sidecar16000已有每条件30条补齐100。按用户最后硬件说明：两组模型均L20、两组仿真均4090。

## Sidecar16000补70

原33任务双域30速测已完成且逐条复核通过：Clean891/990=90.0%，Random873/990=88.1818%，1764/1980=89.0909%。快照prefix30_state.json固定这66个条件，每条件记录真实accepted_seeds、成功数与原输出路径。

66×70=4620新增，加原1980组成6600。每条件continuation_seed=原最后实际接受seed+1，例如beat_block_hammer Clean100058/Random100054，不写死100030。继续官方expert筛选；最终每条件检查原30与新70共100个唯一、不交叉seed。

复用仍存活的原GPU4主体/GPU2 T5模型和64000–64023会话，不重载。原权重SHA8a42f4d5c164fff499aff8a197adc86ae30b30c87c2fd2641e750db7afa4dd04及canonical/reference/pool PID、原模型FullSidecar/Guide关闭验证已核对；仅ping检查后建立独立SSH反向隧道至4090，不在活跃会话做reset/predict探针。

Piper私有native入口复用现有native_episode_resume，先安装native恢复，再安装此前Aloha已用的continuation_adapter，将eval_policy的st_seed改为本条件续接值；原生test_num仍70、语言池70、原expert/RT/成功/预算不变，不把30条当新70。相同场景fixed_v1，不需要历史两异常Random条件替换。新尾部state带真实checkpoint_sha256，避免旧空SHA元数据报告断言问题。

注意：前30是在L20仿真，新70在4090；分段语言池/Python RNG边界与单进程native100不逐bit等价。报告称native30+70合并100，不能称完整单硬件一次100严格配对。每个新70错误前完整条目和RNG来源继续保留恢复，不重跑整个条件。

目录outputs/robotwin_eval/piper_sidecar16000_supp70_4090_20261113。eval/state.json为新70进度，comparison.json为已整组补齐100的条件平均及全部有效进度；最终final_independent_audit.json重新验证native70、原30已审计、100唯一seed。

## Baseline10000速测

checkpoint：outputs/piper_baseline/full_train_colorjitter_2epochs_20261109T125111Z/retry_attempts/001/runs/2026-11-10_12-06-11/checkpoint_step_10000.safetensors；10000 optimizer/micro、约1.82epoch，原Foundation初始化/ColorJitter/无Sidecar无Guide，不能加载成另一个Sidecar20k。

同33任务双域30共1980。CPU预载新10000后才释放已结束Sidecar20000闲置GPU3完整模型（该20000的1980结果已独立复核1756成功=88.6869%）；原16000服务保持供补70。新Baseline完整单卡GPU3、64200–64223端口；两Piper native fixture重复/有限动作、无Sidecar及完整cache参数核对后才起4090仿真。

目录outputs/robotwin_eval/piper_baseline10000_33tasks30_4090_20261113；status.json区分CPU加载/GPU交接/实际运行，eval/state.json/summary.json为正式30条结果。

## 统一参数与资源调度

两组均Eager+DiT cache .99/max3、10denoise、sync32、CFG1、三视图384×320、原各自stats/EEF20→80、双臂Piper0.6、官方expert/RT/成功预算、fixed_v1、不保存视频；不改共享训练/模型/Piper/Aloha默认入口。

复用原run私有动态调度器，仅增加跨两队列实际native进程可见性及启动180秒预留；使用已存在/proc CUDA_VISIBLE_DEVICES与start_ticks，实际空闲>=6144MiB、跨队列每卡最多3sim。已有进程GPU上下文/显存已计入NVML，不停止外部作业。

补70初始最多8路，Baseline速测可使用其余全部余量（最多24槽）；避免70条长队列占满后让速测等数小时。Baseline全部66条件完成后，报告进程自动将补70上限升至24，按实际剩余显存填满，无需重启仿真或模型。这不是总并行仅8路，也不是保证24路都能放下。

启动时Sidecar16000补测已有8路真实进程，continuation_seed.json确认实际边界；Baseline10000尚在CPU加载，实际GPU验证与首rollout待完成。原30结果、Baseline10976完整6600结果不修改，训练初始化/增强/GAS/预算和硬件对比边界保留。


## 实际启动验收

2026-11-13T03:17:15.645996+00:00：Sidecar16000补70的8路已真实产生新rollout，EPISODE_RESUME language_pool=70、生效续接边界与first accepted seed证据已逐路查看；原30与新seed无交集，当前59新增/4620，合2039/6600。
Baseline10000于03:15:54UTC GPU3完整单卡模型实际通过两原生输入重复/有限32×20/无Sidecar/cache10步验证，642xx24端口跨机检查通过，已启动4090动态队列；源Sidecar20000已完成闲置GPU3服务在新10000 CPU加载完成后正常释放，证据其model_released_for_baseline10000.json。两队列按实际GPU余量协同，待Baseline全完成补70自动扩容。


启动并发复核：跨队列实际/proc计数可见，但同一控制器选择GPU到Popen exec可见之间有短窗口，初次批量派发部分卡为4路而非3；实际为补70八路+Baseline十路，共18路，不能声称严格3/card。按用户允许启动失败重试的偏好保留已启动进程，不为固定上限强制中断；GPU6当时仅373MiB余量，若渲染/显存异常只重试未完成前缀。已备份当前实际运行源码piper_dynamic.initial_runtime_20261113.py并记录SHA；未来启动版增加本控制器assigned但尚未exec可见的pending计数，当前进程没有热补丁，不将源码更新谎称已生效。


2026-11-13T12:06:48.293340+00:00：Baseline10000全66条件1980条完成并native/退出码/seed/恢复来源独立复核通过，1774/1980=89.5960%；各域结果见final_independent_audit.json。16000补70扩容标记实际max_active24，当前37条件补齐100/合3320/3700=89.7297%，新增3362/4620，原1980合5342/6600；仍未全部完成，不把37条件均值称全33任务最终。
