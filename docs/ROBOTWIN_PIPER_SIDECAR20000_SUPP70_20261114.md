# Piper旧Sidecar20000：保留原30条，续70补齐每条件100

用户要求在L20部署旧20000权重、4090尽快并行补齐33任务双域各100条。

独立输出：`outputs/robotwin_eval/piper_sidecar20000_supp70_4090_20261114`。
原30条：`outputs/robotwin_eval/piper_sidecar20000_l20_to4090_33tasks30_20261112`，66条件/1980条完整、1756成功=88.6869%，独立审计passed，原始结果不覆盖。

权重源：`outputs/piper_sidecar/midtrain_patchwam_2epochs_20261102T101245Z/runs/2026-11-02_10-18-00/checkpoint_step_20000.safetensors`，10000 optimizer updates/20000 microsteps，原全Piper2epoch run中间权重。Full Sidecar、Guide关闭。

## 补测方式

每个task/mode从原30条最后实际accepted seed＋1开始，继续原生官方expert过滤直到新70条完成，不用固定100030、不复用其他checkpoint的seed列表。原30条完整snapshot与每条件prefix30_successes、prefix30_accepted_seeds、continuation_seed均留存，最终检查30＋70共100个唯一seed且互不重叠。

新增66×70=4620条，完成后与原1980合计6600。单个新70异常仍复用已有native有效episode前缀，只补缺失；不因中断整条件从头重跑。复用已完成16000补70的continuation_adapter、native_episode_resume、queue_contract及report_and_expand；不改官方RoboTwin源码、成功判据、RT、expert检查或动作预算。

须披露：这是native30＋native70的分段合并，语言生成池和RNG边界与一次原生100不同，不能冒充逐条完全一致的单次原生100。用户此前已采用同样16000补测方案；本次同协议续上。

## 推理与资源

- 与原20000速测保持相同Eager＋DiT cache .99/max_skips3、10denoise/32执行、原Piper EEF20/80D槽0:10和34:44、wxyz/原norm/三图布局。保持Guide关闭，不为这次补测擅自换FFN或增加Guide。
- 新服务直接复用原serve_checked.py、deploy.yaml、reference_checkpoint_actions.json，在相同两个原生fixture上要求输出有限、重复一致并与原20000 canonical actions逐元素相同，之后才发布服务。
- 原GPU3上的Baseline10000正式评估已完整结束，核对PID1366778/start ticks/所属run后仅TERM这份自有闲置模型，保留全部成绩。新20000完整单卡复用GPU3，原20000同样曾在GPU3单卡成功部署（当时torch reserved约23.36GiB），避免多余分卡差异。
- 64600–64623独立端口，经反向SSH供4090使用；动态队列上限24slot，每卡全局最多3个已有RoboTwin simulator，按空余显存及启动预留派发。24是上限，不是宣称实际已启动24路。
- 不保存视频；GPU7、ManiSkill18000续跑和其他进程保持。原Piper/ManiSkill结果不删除。

## 启动与查看

模型1696475、L20 GPU3已实际启动加载；自动启动器在model_ready及跨机chunk通过后启动4090，无需用户再操作。

- replica0/server.log、replica0/sidecar_validation.json、eager_validation/result.json：原20000动作一致性与Sidecar/Guide配置检查。
- model_ready.json、wire_validation.json、launch.log：服务/跨机/真实派发。
- eval/state.json：新70进度；这里的均分只对应新70，不是最终合并100。
- comparison.json：只对完整100条件算已完成子集均值，同时列combined_valid_progress/6600；未完整条件不算0。
- final_independent_audit.json：新70原生日志重验、恢复证据、100唯一seed与最终覆盖。

后续先确认真实首rollout与各continuation_seed、没有重复原30，最终再和16000/21952/Baseline10976共同33任务双域100结果对照。训练量/是否Guide/初始化/增强均应标清，不能仅凭一次平均差归因Sidecar单模块。


### 实际启动确认 2026-11-14T11:05:00.648526+00:00

GPU3完整单卡模型已就绪；两个原生fixture的Eager/cache重复检查及与原20000 canonical动作逐元素相同检查通过，Full Sidecar/Guide关闭、10步去噪确认。4090跨机24端口与32步chunk往返通过。远端队列PID978660已实际派发15路任务，正在初始化仿真；此刻尚无新增完整rollout，不把初始化进程数称为有效吞吐。实际命令逐条件携带原30最后seed＋1，例如beat_block_hammer Clean100054/Random100058，均新70条、eval_video_log=False。后续按空余显存动态接续，原1980保留。


### 2026-11-14T19:25:59.588780+00:00：完整补测结束并独立审计通过
原1980＋新增4620共6600，66条件均满100且seed disjoint/unique审计passed（17:55:06UTC）。总5921/6600=89.7121%；Clean2988/3300=90.5455%；Random2933/3300=88.8788%。新增70独立4165/4620=90.1515%，不是最终合并均分。相对原30的1756/1980=88.6869%提升1.0253pp；保持30＋70分段语言池/RNG披露，不称单次native100。结果comparison.json和final_independent_audit.json。
