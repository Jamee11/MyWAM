# FastWAM-Joint＋EA20k：完整去噪核心编译结果

完成记录：2026-11-16T23:26:31.887761+00:00。用户最新指示“测完吧”；当前两个模式实际已完成，未追加新模型或新训练。

模型：**FastWAMJoint＋EA-RSIG v3，旧自训20k**。权重：`/remote-home/jinminghao/4DWAM-EA-RSIGv3/FastWAM/evaluate_results/robotwin/joint_ea_step020000_20261014T121611Z/checkpoint/step_020000.pt`。它是原训练权重的评估硬链接副本，非官方发布的first-frame Fast-WAM权重。

硬件：单张A100 GPU5，BF16、B1、10步/CFG1、384×320、5视频帧路径、40×14 qpos、seed0；两输入取同一真实Aloha episode的0/16帧，T5缓存。20次热测/设置。GPU5另有两份已驻留Pi05服务，保留且不干预；两次pmon抽样其他两PID无活跃SM采样，仍不冒充独占测量。进程allocator上限55%，不预分配。

编译边界为_predict_joint_noise：视频/动作pre_dit＋完整MoT（包含EA）＋post_dit；没有关闭EA/减少去噪/改变mask。fullgraph=True/dynamic=False，尝试reduce-overhead/default。严格整图成功，graph_breaks为空；计数器reduce-overhead unique_graphs1，default后累计2。不能仅凭mode名称断言所有操作都已CUDA Graph捕获，复杂数算子codegen警告保留。

| 设置 | p50 ms/块 | P95 ms/块 | 同设置Eager数值检查 | 最大动作分量差 |
|---|---:|---:|---|---:|
| eager_no_velocity_cache | 576.931 | 583.735 | True | 0.00000000 |
| eager_velocity_cache | 246.348 | 317.653 | True | 0.00000000 |
| fullgraph_reduce-overhead | 302.015 | 303.449 | False | 0.01585129 |
| fullgraph_reduce-overhead_velocity_cache | 142.123 | 143.781 | False | 0.01585129 |
| fullgraph_default | 302.737 | 303.705 | False | 0.01585129 |
| fullgraph_default_velocity_cache | 142.154 | 144.092 | False | 0.01585129 |

reduce-overhead首次完整调用88.58s，default70.66s，均不计入热延迟。所有动作有限且shape40×14；同设置eager参考在两个fixture重复逐元素相同。数值检查atol=.005/rtol=.01对每次/两个fixture执行，四组compiled均未通过，最大原生qpos动作分量差.0158513，不能按XYZ毫米解读。compiled+cache相对的是同cache eager；cache本身近似，不与无cache10严格等价。

**结论：完整核心编译实际可运行，10步延迟577→302ms（约1.91×），cache10从246→142ms（约1.73×）。但这是有数值偏差的加速候选，不是已验证无损/同成功率部署。此次不切换任何正式服务或评价配置，也不再追加其他编译trick。**

## 官方时间和编译方式

论文v1与作者Issue34：190ms是RTX5090D V2实物384×320口径，包含T5，未预计算文本/未offload，未用torch.compile或CUDA Graphs。https://github.com/yuantianyuan01/FastWAM/issues/34 ，https://arxiv.org/html/2603.16666v1 。

当前官方README另报RTX4090 190→110ms、H20 470→210ms，含文本/VAE，LIBERO默认compile_action_infer=true；原论文与新版README硬件/版本口径不同，不能把190全部当作同次测试。https://github.com/yuantianyuan01/FastWAM 。观察head7faa71108368fbb3b6885649f112af607427a2d4。

官方新实现编译视频prefill和动作denoise两个完整tensor核心（fullgraph/reduce-overhead），Joint另有_joint_denoise_core与重构的tensor-only MoT接口，不是只编译逐层FFN，也不是我们的velocity cache移植。我们旧分支没有新开关，今回只是旧Joint＋EA核心的torch.compile实验，不声称已移植/复现官方最新端到端方案。

## 资产与边界

原始数据：`/remote-home/jinminghao/4DWAM-EA-RSIGv3/FastWAM/evaluate_results/full_core_compile_a100_20261116T231816Z/results.json`、progress.json、benchmark.log、complete.json；官方四文件源码与哈希：FastWAM/evaluate_results/official_compile_source_20261117。
GPU3/4 Piper Clean5705两个baseline服务保持等待SSH评估；编译测速进程正常结束、GPU5测试占用释放，原先其他模型不动。未运行闭环、未使用官方原版checkpoint，不能用本次数据宣称FastWAM原论文A100复现或模块因果收益。
