# Aloha最高分模型与Piper两模型训练差异核对

核对时间：2026-11-12T14:34:15.042870+00:00

## Aloha最高分

已扫描本地全50任务×双域的完整comparison结果；30条速测最高与100条完整最高均为旧1106 Grounding Guide15000。

权重：outputs/1106-grounding-guide-sidecar/checkpoint_step_15000.safetensors。
速测：2309/3000=76.9667%，Clean89.9333%、Random64.0%。完整100：7637/10000=76.37%，Clean88.94%、Random63.8%；final_independent_audit passed。

- 完整Sidecar，taps7/15/23、15tokens、latent512、8heads，action conditioning开启；无refine/write/token reset消融，无XA。
- Grounding Guide训练与评估均开启。enabled=true/strength0.5/uniform_mix0.5；训练ramp1000更新，eval实际强度0.5；部署探针确认首tap无前序grounding，后两tap使用上tap模型预测grounding，不传GT。
- Foundation起点，先2000 optimizer预热，再weights-only重新加载、新optimizer/scheduler联合训练；15000指joint optimizer更新/30000micro，约6.98 joint epoch，是10epoch计划的中间点；之前另2K，不应称已经训练完整10epoch。
- 4卡×每卡32×acc2=global256；WAM/Action LR1e-4、Sidecar5e-5，AdamW betas.9/.95、wd.01、maxnorm1、BF16、5%warmup+cosine。
- PatchWAM p.8开启（photometric/style/fourier，background off），独立ColorJitter关闭。
- Action/Video权重各1，EA scale.5，ground.025/relation.01/plan.05/deep-supervision.1；辅助共享梯度scale1，无辅助退火/heads-only。
- 源作业1310504是旧GAS累积实现，不属于后来GAS均值修复模型。不能把Guide15000与其他版本的分差只归Guide。
- 评估Full10/Eager/cache.99max3/sync32/CFG1/三视图384×320/EEF20→80、不存视频，官方expert/RT/成功/预算保持。完整100多数native30+70，两历史异常Random条件独立修复100，分段RNG和场景边界保留。

## Piper当前Baseline和旧Sidecar

|项目|Baseline10976|Sidecar21952|
|---|---|---|
|训练起点|官方Foundation154000|我们多仿真1epoch Sidecar midtrain56892|
|Piper微调epoch|2|2|
|Piper optimizer更新|10976|10976，文件21952是microsteps|
|batch|4卡×64×acc1=256|4卡×32×acc2=256|
|架构|原joint_self_attn，无Sidecar|joint_self_attn_relational_sidecar，完整Sidecar|
|Grounding Guide训练|无|未配置，源码默认false，未开启|
|Grounding Guide评估|无|未开启，旧入口没有Guide override|
|Grounding/Relation/Plan辅助头|无，auxiliary=false|有，EA scale.5及常规ground/relation/plan/deep supervision|
|PatchWAM|关闭|开启，p.8|
|ColorJitter|开启，B/C/S各.2，hue0|关闭|
|WAM/Action LR|1e-4|1e-4|
|Sidecar LR|不适用|5e-5|
|单独Piper Sidecar预热|无|backbone/isolation warmup均0，接midtrain直接joint|

共同Piper数据：archive_v2 manifest，robotwin_piper train/selected_for_midtrain，共9566episode/35任务；EEF20映射到80D的0:10和34:44；min-max、384×320、video stride4、33frames，训练冻结T5/VAE，BF16/ZeRO2、LR5%warmup+cosine。Piper两epoch预算相同不代表全部训练预算相同，旧Sidecar已先做混合midtrain、见过Piper数据。源码快照未完整保留Piper旧trainer，本轮不额外断言其GAS均值细节；acc不同只按配置报告，不能称等同于LR翻倍。

本次Baseline评估对齐旧PiperEager/cache.99max3/10denoise/sync32、不存视频；选旧双域均完整33任务做6600条，而不是全35任务。旧Sidecar此子集87.2727%（Clean87.7576/Random86.7879）；Baseline仍在运行，不在此固定阶段分数。

Grounding辅助预测头与Grounding Guide读取偏置不是同一个开关；旧Piper有前者、没有后者。当前对照同时涉及初始化/增强/结构/辅助损失，不能据成功率之差单独归因Sidecar。

依据：三份checkpoint旁config.yaml；Piper source spec.json；旧Guide导出README/provenance；Grounding15000两replica guidance_validation；完整comparison/final audit；代码relational_sidecar.py默认guided_read_enabled=false及eval强度逻辑。
