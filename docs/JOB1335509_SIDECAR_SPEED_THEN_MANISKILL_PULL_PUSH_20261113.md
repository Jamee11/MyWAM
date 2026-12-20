# 当前allocation顺序接续：Sidecar测速与pull/push训练

## 2026-11-13：1335509 π0.5后接Sidecar A100测速与pull_cube+push_cube1epoch（部署中）

用户明确要求充分利用当前36h四卡allocation：原π0.5完全结束后先测我们完整Grounding Guide Sidecar最快推理，再从midtrain56892在pull_cube+push_cube完整train4000上训1epoch（用户撤回pick_cube）。原1334951三任务双初始化2epoch消融保持，1331386当前Piper/之后Pi05 ManiSkill不动。新subset仅同目录manifest引用既有RGB/numeric和原train-only归一化，不新增大数据，661355窗口补齐661504=2584optimizer/5168micro；同Guide/PatchWAM、修复GASmean、bs32acc2/global256、fresh optimizer/scheduler，主干延迟0；沿用LR1e-4/sidecar5e-5/cosine5%warmup/100step WAM过渡。每1000更新保存完整state、keep1及最终权重（因本轮不足5K需有中间恢复点），最近state预计micro4000，最终5168非最终fullstate。不承诺跨修改bs/acc逐样本恢复。

测速使用远端Foundation→Clean1K Guide Sidecar自包含权重（用户允许任意同结构训练起点），完整三tap读/写、Guide强度.5实际probe，BF16/单A10080G/batch1/32action，实际pull/push RGB画布与当前proprio，不喂辅助真值，不使用Pi05结构。保留真实10steps无velocity cache主指标及cache.99max3近似指标；另列20/5/3/1去噪和prompt cache冷热，少步精度未知不能当同质量提升。测试Eager/既有FFN/Sidecar compile/整forward reduce-overhead，CPU建模并发最多2个以适配240G内存、四卡分配内各策略独立进程；总20分钟上限，包括初始化/编译，已完成trial随时落盘。超时会停止本次worker及子进程，随后接训；失败原因真实保存，最快值仅限本次实际测得，并非理论极限。计时CUDA同步，包含engine完整generate/文本/VAE/去噪/CPU动作，不含相机IO/网络/图像解码。32/秒是chunk摊销动作数，不是闭环反馈频率。

新增benchmark_sidecar_a100.py、job1335509_speed_then_pull_push.py、launch_maniskill_pull_push_job1335509.sh、train_maniskill_pull_push_midtrain_1epoch配置与2项接续mock测试，通过Pi05失败不启动与测速失败仍接训练。原模型/训练器不改，代码新增后部署独立.experiments/sidecar_speed_then_pull_push_20261113。目标deadline北京时间11-14 12:05:36不变；预计训练9.5h，Pi05约01:35结束，余量紧，初始化/编译/保存/吞吐波动可能导致未完成，不能为利用时间牺牲正常checkpoint。真实GPU测速、最快数值、该两任务首更新与完整恢复仍待执行。

π0.5 10000评估权重已远端hardlink固定并SHA清单完成，源71文件约12.46GB，按用户请求SFTP回传outputs/1113-pi05-piper/10000，CPUrestore后发布STEP10000_CHECKPOINT.json；不使用最终LATEST指针。为避免同一SFTP pane竞争，暂SIGSTOP原最终fetch轮询3109344，step10000控制器3112926在finally恢复该进程，最终导出410112仍远端正常等训练结束。未暂停训练，5000参数与当前评估保留。source代码快照差异采用独立名字。

## 远端接续已激活

2026-11-13T17:10:20UTC，后台watcher582534已存活、等待1335509原Pi05 exit.json returncode0。接续不修改原Slurm存储batch、不取消/重提job、不抢正在训练GPU；全部GPU步骤都在1335509原allocation里新建顺序srun，不使用overlap。两任务真实CPU reader、Hydra模型source config合并/主干500→0、实际launch --cfg job路径和1epoch/acc2/state每2000micro配置通过；2项mock接续检查通过。

测速完整三tap/Guide.5、两真实task观测、uncached与cached各自Eager10动作参考；同10steps编译输出allclose(atol.005,rtol.01)不通过不会进入fastest10候选，cache本身近似差异另列。reduced5/3/1结果只报告速度/动作差异，不附带质量保证。benchmark最多20分钟，两个建模worker并发以限制CPU峰值；程序普通失败仍接训，不把未完成编译称通过。脚本编译/数值增强在Pi05结束前增量同步到项目与独立代码目录，原已启动watcher会在后续srun重新读取更新版本。

远端OpenWAM根下：

- `outputs/a100_sidecar_speed_job1335509/watcher.log`、`status.json`：顺序进度。
- 同目录`summary.json`：测得最快10步/无cache10步/任意去噪设置的结果，包含每项原始6次热计时、p95、min、cache与质量边界。
- 同目录`{eager,ffn,sidecar,full_default}/progress.json|result.json`及各log：逐项结果、编译超时/错误记录。
- 同目录`srun_benchmark.log`、`benchmark_exit.json`、`srun_training.log`、`training_exit.json`。
- 同目录`checkpoint/`：Foundation Clean1K完整Sidecar推理快照，硬链接不新增24GB，保留完整tokenizer/norm/config。
- 训练产物：`outputs/maniskill_sidecar/pull_push_midtrain_1epoch_job1335509/runs/<timestamp>/`，最终`checkpoint_step_5168.safetensors`。完整state每1000更新，keep1，tokenizer/norm/config/contract/metrics随run保存。
- 激活：`transfers/job1335509_speed_then_pull_push_20261113/activation.json`；实际入口/配置在同目录。

若训练因原36h时限结束而未跑完，原run内最近完整accel_state_step_*可恢复，保持同2任务/bs32acc2以及num_epochs1总目标，不能重新加1epoch；恢复需先按现有训练入口传finetune=null、resume_ckpt_path=原run而非state子目录。尚未产生真实此run的GPU更新或state，不能提前保证一定在剩余时间内结束。

### 10000权重回传完成与接续监督实证

π0.5 step10000源71文件12,463,966,838bytes已全部SHA256一致，CPU原生Orbax恢复51数组3,353,433,872参数、tokenizer、Piper20维quantile与三图输入预处理通过，路径outputs/1113-pi05-piper/10000；证据transfer/step10000/{status.json,verification_summary.json,cpu_validation.log}，默认5000不变。step控制器结束后finally会SIGCONT原final fetch轮询，继续最终10973自动导出/回传，不暂停Pi05训练。

1335509后续远端watcher582534实际持续输出WAITING_FOR_PI05_SUCCESS；北京时间01:13时Pi05约10.8K/10974、剩约21分钟，当前quota574/1024GB。部署导入检查DEPLOY_IMPORTS_OK torch2.7.1+cu128通过；两任务真实reader/解析与actuallaunch已过。接续仍GPU未验，不虚报最快速度。后续完整state与其他并行训练的写入峰值需持续观察，总quota限制未改变。

## 已实测：北京时间2026-11-14约02:01

Pi05已成功完成，最终10973=10974更新已在本地outputs/1113-pi05-piper/10973，68源文件12,463,880,009bytes全部SHA一致，CPU51数组/3,353,433,872参数、tokenizer/norm/input transforms通过，LATEST_CHECKPOINT.json已发布，5000/10000均保留。

测速四进程eager/ffn/sidecar/full_default均exit0，共28trials；结果已回传outputs/a100_sidecar_speed_job1335509/summary.json。单A100、BF16、batch1、Guide.5完整Sidecar三tap、无未来video解码、32动作输出、热prompt：FFN编译10steps无velocity缓存中位0.835948s（p95.842911s、对Eager同设置maxabs0）；FFN编译10steps cache.99/maxskip3中位0.347489s（p95.350838s），该次10steps跳过6步，输出相对无cache10steps maxabs.10546875，因此是近似加速，不能宣称等效无损。1step full_default最低中位.056646s、min.056591s，动作差异.1796875，质量未评。chunkHz分别1.196/2.878/17.653，32倍仅动作位置吞吐，不是反馈Hz。每variant记录6次热计时、冷编译、cache和编译同设置数值检查；这是两个真实任务观测下实测最快，不是所有硬件/任务理论极限，也未跑闭环。

接续后pull_cube+push_cube1epoch已经在1335509/gnode05四卡实际训练，01:50:08四rank DeepSpeedEngine就绪，02:01约87/5168micro（43/2584updates）、loss.1422、约7.17s/micro，无OOM/NaN退出。预计仍需约10h，job约剩10h04m，完成时间非常接近原12:05:36deadline；保留每1000更新完整state，不承诺一定赶在时限内final。原1334951三任务双初始化实验也已分配gnode06；原1331386仍运行。此次仅监督与记录，不改训练数学/时限/停止其他任务。
