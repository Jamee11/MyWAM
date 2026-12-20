# 本地ManiSkill Foundation直接初始化权重核对（2026-11-13）

依据各run实际config.yaml中的finetune_ckpt_path、num_epochs、增强/Sidecar字段，以及本地现存safetensors长度核对；不只依据目录名。只读检查训练/权重，无模型或数据修改，无新评测。

| run | 初始化 | 数据与配方 | 本地现存权重 |
|---|---|---|---|
| outputs/maniskill_baseline/archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04 | Foundation154000 | 完整16K/8任务，baseline无Sidecar，2epoch，ColorJitter开/PatchWAM关，bs64acc1 | 18000、20000、20872 |
| outputs/maniskill_sidecar/joint_20261019T222758Z/2026-10-19_22-33-43 | Foundation目录，新增Sidecar | 早期6任务6000条；配置10epoch，增强关闭，bs32acc2 | 29645、33880（约第7/8轮末）；评估目录另保留25410 |
| outputs/maniskill_baseline/six_task_bs64_10epochs_20261017T050252Z/runs/2026-10-17_05-16-28 | Foundation目录 | 早期6任务，baseline，无增强，配置10epoch，bs64acc1 | 18000、20000、21180；评估副本另有14000 |
| outputs/1112-maniskill-2epoch-guide/unused_clean_warmup1k | Foundation，经源sbatch确认 | Clean-only Sidecar预热1000optimizer，不是完整训练，不是后续41744初始化 | 1000 |

最近正在回传的41744和已回传30000，源为midtrain56892→ManiSkill Guide+PatchWAM2epoch；原midtrain_patchwam_1epoch的16000/20000/20872和1109续训也不是Foundation直接微调。

不能把旧6任务Sidecar或ColorJitter baseline与新16K Guide+PatchWAM当作只差初始化的严格消融。未找到与新完整16K/Guide/PatchWAM两轮全配方相同、直接Foundation初始化且完整跑完的本地Sidecar模型；单独Clean1K只是预热。各文件的存在/大小和配置已核对，本轮未做全量SHA或GPU评估。
