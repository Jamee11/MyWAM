# Aloha10 五组消融低成功率与规划器故障诊断

更新时间：2026-11-19T04:13:50.491589+00:00

## 已确认的主要错误：四元数顺序遗漏

旧实验 `outputs/robotwin_eval/aloha10_stage2995_five100_20261118` 从通用 `benchmarks/robotwin/policy_config.yml` 生成策略配置，漏掉官方仿真必需的 `source_quaternion_order: wxyz`。接口默认 xyzw。这是新建评测配置的错误，不能归因训练不足或模型消融。此前正确Piper策略显式有wxyz，此次切回Aloha时错误复用了未显式设置的通用模板。

官方 `robot.py::_trans_endpose` 用 `transforms3d.quaternions.mat2quat` 返回wxyz；训练 `LiteRoboTwinSource._read_eef_actions` 显式重排为xyzw再转Rot6D。接口 `_extract_eef_proprio` 只有设置wxyz才重排，`eval` 下发动作也只有设置wxyz才将输出xyzw转回官方wxyz。因此同时破坏了输入状态姿态和输出目标姿态。不是小数精度误差。

对相同10任务各真实训练episode0首帧运行原训练读取函数与实际客户端函数：修正后20D状态最大绝对误差0；旧客户端Rot6D最大偏差约1.02。原标签经动作转换往返：旧接口各臂旋转偏差约120.004–120.014度，修正后最大0.000004975度。证据 `outputs/robotwin_eval/aloha10_stage2995_five100_20261118_wxyz_corrected_20261119/quaternion_contract_evidence.json`。这是编码/接口数值验证，不替代闭环性能验证。

旧服务fixture检查直接使用正确的预制payload调用engine，并验证形状、重复和stage hook，绕过了仿真客户端的状态/动作转换，所以之前passed不覆盖本错误。今后该类迁移必须包含实际训练reader→client→动作往返检查。共享默认模板与模型核心未修改，仅五组独立配置显式wxyz并在controller启动断言。

## 第二个已确认故障：并行启动容量未跨组共享

Deep attempt1的首个异常是Curobo warmup CUDA OOM，GPU44.52GiB只剩2.94MiB，申请2MiB失败；后续reset再报Robot无left/right_planner，这是初始化失败的后果。五个私有controller各自根据同一显存快照派发，并只统计本组加载中的实例，造成同卡重复派发。

修正为五组共享fcntl保护的启动容量记录，180秒内每个新实例预留6144MiB预算，并统计五组共同的运行实例；A100只模型，4090/L20仿真，原RT/专家seed/判据/预算/动作32步/去噪10步/缓存不变。并发初始各4路、L20各2路验证闭环，数值/少量闭环确认后恢复动态并行。

## 结果隔离与恢复

旧仿真/调度已按准确脚本路径终止，五A100模型和用户要求保留的Piper服务未退出。旧结果、日志保留，`INVALIDATED.json`明确不得用于模型比较；全部旧episode不续接至正确结果。

修正后独立目录 `outputs/robotwin_eval/aloha10_stage2995_five100_20261118_wxyz_corrected_20261119`，各20条件×100条=2000/权重，总10000条；保留相同任务、官方native seed组0和unseen。五组04:12重新启动，controller406473/406486/406499/406512/406525。当前闭环首条仍待完成，不能宣称成功率已经恢复。


### 2026-11-19T04:17:22.887280+00:00：修复后的首批闭环验证与并行恢复
修正后最新2026-11-19T04:17:08.843278+00:00真实闭环共10条/10成功，主要来自Full/Shallow/Deep首批任务，尚不能代表10任务最终成功率。新目录所有client日志截至本次检查无Traceback、无OOM。数值证据与首批闭环恢复共同支持四元数接口错误是旧低分的主要原因；训练收敛好坏仍需正确完整评测，不能预先保证最终分数。已将五组private runtime total_simulators从4提至20（全部20条件），L20每组允许16；跨组共享6144MiB启动预算/180秒记录及实际显存约束仍保留，4090优先，不改推理或标准评估逻辑。后续正式数据只来自wxyz_corrected_20261119。


### 2026-11-19T07:02:02.446923+00:00：正确wxyz评测进度
有效完成3861/10000，当前调度46路。baseline 570/622（91.6399%）；full 958/1123（85.3072%）；shallow 589/672（87.6488%）；middle 569/670（84.9254%）；deep 667/774（86.1757%）。Clean/Random和任务覆盖尚不同，不能按raw总均值排名。回顾最新attempt可见少量历史OOM/render错误已返回队列，无当前running条件含这些基础设施错误；并非声明整个窗口零错误。专家策略在部分候选seed有target_pose/IndexError后继续筛选，按原生协议保留。旧xyzw数据仍全部排除。


### 2026-11-19T07:10:13.031583+00:00：共同完成样本比较
五组相同task/mode/seed交集349条，Clean319、Random30；各组依次baseline/full/shallow/middle/deep：baseline: 333/349=95.4155%; full: 329/349=94.2693%; shallow: 335/349=95.9885%; middle: 335/349=95.9885%; deep: 331/349=94.8424%。五组相同seed并不代表语言相同：本轮journal严格相同seed+instruction五方交集为0，未核对场景hash，故仅是共同seed覆盖比较，不称完全同输入配对。equal-prefix同条件同数量458条（Clean420/Random38），五组均完整100的条件仅adjust_bottle Clean和beat_block_hammer Clean，共200，非完整双域结论。Random仅30，小差异最多几条，不能提前排名。


### 2026-11-19 07:33 UTC 并发调度恢复
当前五份2995权重均在正确wxyz队列中，07:33统计4359/10000。首选GPU达到共享限制时，原调度器直接结束该轮调度。仅在本实验私有调度器中改为依次尝试可用GPU，L20第7路仅在扣除已有启动预算后仍有8 GiB时允许。五个调度器滚动接管，现58路（L20 49、4090 9），原有结果前缀与模型服务保留。后续组件/辅助监督权重未在本地五组权重目录或交接结果中发现。
