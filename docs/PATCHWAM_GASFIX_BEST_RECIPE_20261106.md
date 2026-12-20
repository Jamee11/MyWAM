# 修复梯度平均后复跑最高分PatchWAM训练配方

2026-11-06，用户明确授权本地修复、同步SSH服务器并再提交训练，随后确认基础Sidecar+PatchWAM（无Grounding引导/XA/三阶段完整监督），以及从Foundation按最高分流程完整重跑、预热计入总10epoch。

## 为什么保持acc和学习率

本地acc2成绩高于H100 acc1，不构成“acc越大越好”的单因素证据：训练起点、是否重置optimizer/scheduler、预热是否计入10epoch、WAM解冻LR ramp以及修复前GAS求和等均不同。修复后的累积应近似恢复相同全局batch的均值梯度；不靠增大acc模拟旧缺陷。此次4×batch32×acc2/global256，主干/Action1e-4、Sidecar5e-5不变，5%标准LR warmup+cosine；仅纠正平均缩放，保留原配方。

## 两种历史流程的确切区别

最高分76.20%（30条/条件）的实际source：
`outputs/sidecar/aloha50_patchwam_c2r_ramp100_10epochs_20261027T144939Z/F_patchwam_ramp100/runs/2026-10-27_14-57-15/checkpoint_step_42960.safetensors`。
其plan.json、真实config和warmup trainer_state均核对：Foundation起点，同一run总10epoch21480参数更新/42960micro，前2000更新全反传但只更新Sidecar，随后保持原optimizer、scheduler、counter继续联合19480更新。解冻后WAM额外100更新从当时scheduled LR的10%升至100%，Sidecar原LR不做这项ramp。没有2K结束后重载/重置optimizer。名称C2R指增强方案，本轮起点仍是Foundation，不是官方下游C2R权重。

74.83%的Original Full则来自重载原2K权重、新optimizer/scheduler/counter、再联合完整10epoch，两阶段合计多2000次更新。不能将本次21480编号当作少训于旧42960，前者按optimizer、后者按micro编号。

远端现有warmup2K文件`outputs/sidecar/grounded_read_job1310504/warmup/runs/2026-11-03_12-29-11/checkpoint_step_2000.safetensors`（24,862,363,126字节、2229 tensors，marker/头长度匹配）确实存在，但仅weights，没有本次所需连续optimizer状态；且其预热仍为旧累积语义。本轮按用户第二次选择，从Foundation重新建立Sidecar并在同run完成修正后的预热和joint，不载入这份旧2K。

## 本地与远端实现

本地先前已获授权加入官方版本条件helper；本轮复用，不重复叠加实现。唯一trainer计算改变仍是：

```python
loss = losses['total']
self.accelerator.backward(scale_loss_for_backward(self.accelerator, loss))
```

仅受影响DeepSpeed0.18.3–0.19.5且GAS>1时除GAS；日志loss、相对EA权重、acc1和其他后端/已修复版本不二次缩放。DeepSpeed/Accelerate保持0.18.9/1.15.0，不合入加速或修改共享环境。模型、数据读取、PatchWAM、相机、80D动作、normalization保持原审计合同。

独立配置`train_sidecar_patchwam_gasfix_4gpu_10epochs`继承最佳配方，保留backbone_warmup2000、wam_ramp100、原EA监督；训练总21480更新，前2K计入其内。每5000更新及最终导出weights，保留最近2份，不写optimizer大state；同一次进程内的优化器状态保留到训练结束，不因不写state而重置。

目标根`/home/mingfeihangroup/xiaoming/projects/OpenWAM`，复用.venv、现有Foundation与50任务2500条Clean；源码独立`.experiments/patchwam_gasfix_20261106`，交付`transfers/patchwam_gasfix_20261106`，输出`outputs/sidecar/patchwam_gasfix_job<jobid>`。以两份当前已部署实验共用的旧归档为基底，只覆盖GAS helper/trainer和本轮配置/测试/入口，避免混入其他并行开发。既有1310504/1310914快照与作业保留。

## 验证与资源衔接

CPU23项通过（4.11秒），包括GAS1/2/4累计梯度与full-batch均值、版本边界/不重复缩放、原scheduler与指标日志、与最佳配方逐字段对比、数值检查失败拒绝放行；此前本地helper CPU验证也保留。SBATCH语法和Python编译检查通过。

新Slurm作业仅分区mhan0035/GPU4/CPU32，不绑定节点。为保持本线程实验同时最多8卡，使用`afterany:1310914`等较早结束的原版实验释放4卡后再启动；这只是资源衔接，新实验不读取前序输出，所以不以其训练成功为数据依赖。

同一新作业先在自己分配的四卡运行小模型DeepSpeed0.18.9/ZeRO2/BF16对照：固定权重及global256样本，分别acc1、旧acc2、修复acc2/acc4；与生产一样绕过engine.forward。通过safe_get_full_grad在真实engine.step前采集完整裁剪前梯度，并比较一步AdamW更新。预期旧acc2约2倍、修复acc2/4约1倍（相对L2容差3%）；其他版本按helper是否已内建平均判断。使用小通信bucket控制探针开销，不复现大模型吞吐。只有实际数值检查通过才进入正式训练；失败则整个作业退出，保留各case日志/JSON，不抢占其他任务。

当前四卡数值测试尚待该作业获得资源，不能将CPU单测写成真实分布式验证；修复后的闭环成功率也未测。旧最高分仍是旧实现下的真实结果，不预言修复后必然更高。


## 已部署并提交：1318230

2026-11-06 02:31:09 UTC（北京时间10:31），唯一实际作业1318230已提交mhan0035/4GPU/CPU32，ReqNodeList和ExcNodeList均null，当前PENDING/Dependency，依赖afterany:1310914。新作业从Foundation154000开始，同run前2000仅更新Sidecar、随后联合19480，总21480更新/42960micro；acc2/global256、LR1e-4/5e-5及WAMramp100保持。旧1310504/1310914仍RUNNING，未重复提交或停止旧任务。

代码包1,677,998字节，SHA256 `daf535acf6f75d353ea98fd8aaa650c43162beae2de463c304e036560e22dd0c`；目标638源文件逐个SHA通过，远端同23项CPU测试通过（30.40秒）。根工程较老，只备份后新增helper并改trainer import/唯一backward调用，未整体替换旧trainer；前SHA6573e526...18f82b3、后95127e30...6ddfac25，helper SHA6ddf44b2...31076cf，两份正在训练的快照trainer SHA保持。原文件备份位于target transfers/patchwam_gasfix_20261106/root_before，环境版本未升级。

实际源码`.experiments/patchwam_gasfix_20261106`，输出`outputs/sidecar/patchwam_gasfix_job1318230`，日志项目根`slurm-openwam-patchwam-gasfix10ep-1318230.out/.err`。目标交付目录保留submission.json/target_validation.json/root_patch.json/target_tests.log/job_state.txt/queue.txt/source_verification.log；本地证据outputs/patchwam_gasfix_setup_20261106。

真实四卡数值对照是作业获资源后的首步，目前未执行；只有gradient_check/verification.json通过才会启动正式10epoch训练。CPU BF16对探针固定样本的独立算术检查（非DeepSpeed/GPU）相对误差acc2约0.00156、acc4约0.00070，说明该fixture数值容差合理，不当作分布式实证。新训练启动、完整保存与效果仍待验证。


## 2026-11-06T18:18:22.326160+00:00：原作业完成、GAS前置探针清理失败与重新提交

1310914已在北京时间2026-11-06 23:15:51正常完成（COMPLETED/0:0），四rank最终21480更新/42960micro，最终checkpoint24,813,767,464 bytes、complete标记和safetensors结构长度一致。原接续1318230于23:15:51启动，55秒后FAILED/1:0；正式模型训练尚未开始，acc1.json已生成。直接根因是Accelerate1.15.0 end_training()已销毁通信组，probe又调用torch.distributed.destroy_process_group()，四rank均pg is not None断言。

仅移除scripts/cluster/check_grad_accumulation.py中重复清理的一行，保留barrier/end_training；先在本地修改，再经SFTP同步GAS独立snapshot（root无原脚本，不新增）。远端原文件备份before_cleanup_fix_20261106.py，修正版SHA256 13a55711bf482a48d0fd124b7ecb72c4f3013898f08b1c087dc94fd22ab508b6；语法/实际Accelerate清理源码核对通过。未改变生产trainer、loss平均helper、模型/数据、LR/batch或预热/总10epoch配方。

2026-11-06T18:13:43Z重新提交唯一替代作业1319438，4GPU/mhan0035/不固定节点，当前PENDING/Priority，不再等待已完成的baseline；旧失败作业和日志保留。完整四卡GAS1/旧2/修复2/4梯度/一步更新验证仍在启动链中，不跳过门槛；当前尚未重跑成功或出现生产step，不能把本地语法通过称数值验证成功。证据outputs/patchwam_gasfix_setup_20261106/cleanup_fix_resubmission.json和failed1318230_acc1.log/json。

用户随后明确要求通过SFTP补回两组最终21480权重，到原来的outputs/1106-baseline+aug和outputs/1106-grounding-guide-sidecar；保留已回传15000，不传训练state。最终权重使用独立transfer/step21480记录，不覆盖15000审计记录；完成后合并SHA256SUMS。


### 2026-11-06T18:40:36.245898+00:00：两组最终21480导出完成，替代作业仍等待资源

1310914/1310504均COMPLETED/0:0、21480更新/42960micro，最终权重分别SFTP回传到outputs/1106-baseline+aug和outputs/1106-grounding-guide-sidecar，16/17项源文件SHA通过并去除.partial；保留15000与旧审计，不传训练state，README补最终部署命令。未启动最终GPU评测。1319438截至2026-11-06T18:39:29.191276+00:00仍PENDING/Resources，四卡数值复验与生产训练均尚未开始；bug修复范围只重复清理调用，不改变任何训练配方。详见docs/SSH_FINAL_CHECKPOINT_EXPORT_20261106.md。
