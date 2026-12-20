# Piper Sidecar＋Guide 1epoch最终10976速测

用户先要求接在π0.5完整评估之后，随后明确“可以并行启动就尽快启动，如果有显存剩余”。因此本轮已直接启动模型加载和自动仿真启动器，**无需等待π0.5全部结束**。

## 权重与范围

权重：`outputs/1114-piper-sidecar-guide-1epoch/checkpoint_step_10976.safetensors`。传输与CPU检查已通过，20源文件SHA一致；midtrain56892初始化、完整Piper35任务训练1epoch、10976 microsteps/5488 optimizer updates，Guide和PatchWAM开启，GAS mean修复。不是旧Piper21952/16000权重，也不是targeted8训练。

独立输出：`outputs/robotwin_eval/piper_guide1epoch10976_33tasks30_20261114`。

与既有Piper速测对齐：同33任务（完整列表experiment.json），每任务Clean30＋Randomized30，66条件/1980条；暂不评测已知基础设施异常的另外2任务。原生官方连续候选seed从100000开始、专家过滤，保留RT、Piper几何、fixed_v1、动作预算和成功判据。实际acceptedseed与语言逐条记录，不强制复用上轮已导致中断的参考acceptedseed清单，也不声称跨模型严格逐条配对。

## 推理与部署

- Full Sidecar全部三tap/Read/Write保留，Guide strength0.5、uniform_mix0.5，不做reset/off消融。
- 同训练Piper绝对EEF20，wxyz→column-Rot6D、模型80维槽0:10/34:44；原始三相机经原OpenWAM 384×320画布，自己的训练norm/config/tokenizer随权重部署。
- 10步去噪，32步生成并执行；cache0.99/max_skips3＋FFN compile，不关闭Sidecar或Guide换取速度。
- 模型当前L20 GPU2主体、GPU0 T5（逻辑cuda0/cuda1），复用已经用于Guide模型的分卡placement。启动时GPU2约18.9GiB、GPU0约16.8GiB空闲；GPU7不动。
- 两个既有Piper真实fixture验证有限32×20、FFN对eager、Guide实际三tap调用和先前grounding传递；验证通过才发布服务。复用check_sidecar_fast_runtime.validate_server，不再加另一套重复验证框架。
- 64500–64523独立24会话端口，经同SSH反向转发供4090使用；与π0.5 644xx池独立。
- 4090动态调度考虑所有已运行Piper仿真和最近启动预留，按实际空余显存启动，每卡全局最多3路，不挤掉π0.5进程。每个实验24slot是上限，不等于实际并发。
- 不保存视频。失败只带已完成有效前缀续跑，不重跑整条件；不改原训练、共享模型、Aloha或其他Piper实验入口。

## 启动与结果

2026-11-14：模型加载1595963，自动启动器1595964已后台运行。当前处于加载/Guide与加速验证阶段，尚不能把启动当成功率。通过后自动启动4090队列，不需要用户再次执行命令。

- server.log、grounding_validation.json、validation/result.json：模型和Guide/FFN实际验证。
- model_ready.json、wire_validation.json：24会话与跨机chunk检查。
- launch.log、eval/state.json：实际派发/任务进度及完整条件分数。
- eval/jobs/.../episode_journal.jsonl：原生seed、指令、成功与恢复证据。

下一步先确认首个真实rollout、显存和错误日志，完成后与同33任务旧Piper Sidecar、Baseline及π0.5分别比较。训练量/初始化/Guide/数据增强都有差异，不把总体变化归因于Guide单一因素；cache是近似加速，不能标成无损。全1980条完整之前仅报当前完成样本与明确的完整条件子集。

实际启动补充：模型加载和Piper真实fixture Guide/FFN验证通过，自动启动器已完成24端口与跨机chunk验证，REMOTE_QUEUE_STARTED 707590，4090新队列确已启动，不再只是等待加载。原Pi05评估并行保留。具体并发和episode以eval/state.json为准。

2026-11-14 07:11UTC：逐原生有效episode前缀汇总428/1980=21.62%，351成功=82.01%，Clean251/303=82.84%、Random100/125=80%；7条件完整、14仿真运行、无已耗尽重试条件。当前任务覆盖不均，不作为最终平均或与完整Baseline直接比较。

2026-11-14 08:02UTC：有效episode前缀840/1980=42.42%，695成功=82.74%；Clean425/507=83.83%、Random270/333=81.08%。20条件完整，其他仍运行/排队/基础设施重试。相同20个完整条件共600条：Guide494/600=82.33%，旧Baseline10000 533/600=88.83%，低6.50pp；同任务条件不等于逐条acceptedseed配对，且Guide1epoch/5488updates与Baseline10000约1.82epoch不同，不能将差距纯归因模块。当前没有观察到总体优势，待完整1980后再汇总。

2026-11-14约08:35UTC：1176/1980=59.39%，993成功=84.44%；Clean561/651=86.18%，Random432/525=82.29%，32条件完整、16运行。任务覆盖仍不均，不把相对先前部分样本的均分变化解释成模型性能随时间提高。

## 最终完整结果（2026-11-14 10:41UTC复核）

66/66条件1980/1980完整，1696成功=85.6566%；Clean870/990=87.8788%，Random826/990=83.4343%。各条件native result完整、30acceptedseed严格递增唯一、最终client均0，final_independent_audit.json passed。旧Baseline10000相同33任务双域30为1774/1980=89.5960%，当前Guide低3.9394pp（Clean低3.7374pp，Random低4.1414pp）。候选协议相同但acceptedseed非严格配对，Guide为1epoch/5488optimizer，Baseline10000约1.82epoch；不能据此纯归因Guide或Sidecar。
