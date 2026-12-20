# SSH用户超过20GiB的存储条目（2026-11-08）

只读盘点，无删除。扫描总占用742.73GiB，与当时quota742.7GiB一致；扫描后新midtrain权重上传会使配额动态增加。du默认按inode仅计一次，已扫描大权重硬链接别名，当前所列大文件nlink=1。父子目录不能相加；本次未把目录与其内部权重重复相加。

主要独立目录：OpenWAM/transfers244.49、OpenWAM/outputs116.33、incoming83.07、ckpts62.72、用户datasets41.89、DiT4DiT39.93、OpenWAM/datasets37.13、OpenWAM/data33.14、DiT4DiT_chunkrelative29.64（GiB）。

transfers内四组eval_export_{10000,15000,20000,21480}各46.31GiB，共185.24GiB，仍保存旧Baseline/Grounding八份已经回传本地的权重。原outputs内旧副本被清理不等于移除transfers中的最后保留链接，因此这些185GiB仍实际计费，不是统计重复。是否继续保留这些模型由用户决定，未擅自删除。

已经解包并验证的ManiSkill train16k.tar36.09GiB与source20872.tar23.17GiB合计59.26GiB，是优先可核对清理的传输暂存，不属于训练时必须读取的展开文件；本次仅标识，未删除。incoming约83GiB为旧交付暂存，也需逐包确认用途，不能直接清空。新midtrain56892上传/后续解包另需空间，不包含在此扫描快照中。

## 超过20GiB的单个文件

| 实际分配GiB | 链接数 | 完整路径 |
|---:|---:|---|
| 36.09 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/maniskill_continue20872_train16k.tar` |
| 23.17 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/maniskill_continue20872_source20872.tar` |
| 23.15 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_gasfix_warmstart_job1320628/runs/2026-11-07_17-38-56/checkpoint_step_5000.safetensors` |
| 23.15 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/aloha50_isolated2k_20261021T082433Z/2026-10-21_16-37-25/checkpoint_step_40000.safetensors` |
| 23.15 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/aloha50_isolated2k_20261021T082433Z/2026-10-21_16-37-25/checkpoint_step_42960.safetensors` |
| 23.15 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_read_job1310504/warmup/runs/2026-11-03_12-29-11/checkpoint_step_2000.safetensors` |
| 23.15 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_20000_20261107/grounding/checkpoint_step_20000.safetensors` |
| 23.15 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_15000_20261106/grounding/checkpoint_step_15000.safetensors` |
| 23.15 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_10000_20261107/grounding/checkpoint_step_10000.safetensors` |
| 23.15 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_21480_20261106/grounding/checkpoint_step_21480.safetensors` |
| 23.15 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/checkpoints/maniskill_source20872/checkpoint_step_20872.safetensors` |
| 23.11 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/baseline_clean50/2026-10-15_21-25-35/checkpoint_step_10740.safetensors` |
| 23.11 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_20000_20261107/baseline/checkpoint_step_20000.safetensors` |
| 23.11 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_15000_20261106/baseline/checkpoint_step_15000.safetensors` |
| 23.11 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_10000_20261107/baseline/checkpoint_step_10000.safetensors` |
| 23.11 | 1 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_21480_20261106/baseline/checkpoint_step_21480.safetensors` |
| 23.11 | 1 | `/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors` |
| 21.84 | 1 | `/home/mingfeihangroup/xiaoming/incoming/sidecar_isolated_20261021/openwam_sidecar_aloha50_data.tar.gz` |
| 21.78 | 1 | `/home/mingfeihangroup/xiaoming/incoming/OpenWAM/openwam_official_clean50_with_legacy_ea_labels.tar.gz` |

## 超过20GiB的目录（含父子层级，不能直接相加）

| GiB | 路径 |
|---:|---|
| 742.73 | `/home/mingfeihangroup/xiaoming` |
| 532.54 | `/home/mingfeihangroup/xiaoming/projects` |
| 462.72 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM` |
| 244.49 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers` |
| 116.33 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs` |
| 93.07 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar` |
| 83.07 | `/home/mingfeihangroup/xiaoming/incoming` |
| 62.72 | `/home/mingfeihangroup/xiaoming/ckpts` |
| 46.45 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/aloha50_isolated2k_20261021T082433Z` |
| 46.45 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/aloha50_isolated2k_20261021T082433Z/2026-10-21_16-37-25` |
| 46.31 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_15000_20261106` |
| 46.31 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_20000_20261107` |
| 46.31 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_21480_20261106` |
| 46.31 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_10000_20261107` |
| 41.89 | `/home/mingfeihangroup/xiaoming/datasets` |
| 40.33 | `/home/mingfeihangroup/xiaoming/incoming/OpenWAM` |
| 39.93 | `/home/mingfeihangroup/xiaoming/projects/DiT4DiT` |
| 39.84 | `/home/mingfeihangroup/xiaoming/projects/DiT4DiT/checkpoints` |
| 37.13 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/datasets` |
| 37.13 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/datasets/maniskill_train16k_rgb_only_20261107` |
| 36.12 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/datasets/maniskill_train16k_rgb_only_20261107/rgb` |
| 33.25 | `/home/mingfeihangroup/xiaoming/datasets/robotwin2_official_clean_ea_rsig_v3_4350_wrist020_schema5_20261015` |
| 33.14 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/data` |
| 33.08 | `/home/mingfeihangroup/xiaoming/datasets/robotwin2_official_clean_ea_rsig_v3_4350_wrist020_schema5_20261015/raw` |
| 33.08 | `/home/mingfeihangroup/xiaoming/datasets/robotwin2_official_clean_ea_rsig_v3_4350_wrist020_schema5_20261015/raw/aloha` |
| 32.87 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/data/clean50` |
| 29.64 | `/home/mingfeihangroup/xiaoming/projects/DiT4DiT_chunkrelative_20261009` |
| 23.38 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_read_job1310504` |
| 23.21 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_gasfix_warmstart_job1320628` |
| 23.21 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_gasfix_warmstart_job1320628/runs` |
| 23.21 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_gasfix_warmstart_job1320628/runs/2026-11-07_17-38-56` |
| 23.19 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_read_job1310504/warmup` |
| 23.19 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_read_job1310504/warmup/runs` |
| 23.19 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_read_job1310504/warmup/runs/2026-11-03_12-29-11` |
| 23.18 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_20000_20261107/grounding` |
| 23.18 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_21480_20261106/grounding` |
| 23.18 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_15000_20261106/grounding` |
| 23.18 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_10000_20261107/grounding` |
| 23.18 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/checkpoints` |
| 23.18 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/checkpoints/maniskill_source20872` |
| 23.13 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_20000_20261107/baseline` |
| 23.13 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_21480_20261106/baseline` |
| 23.13 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_15000_20261106/baseline` |
| 23.13 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/eval_export_10000_20261107/baseline` |
| 23.13 | `/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model` |
| 23.13 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/baseline_clean50` |
| 23.13 | `/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/baseline_clean50/2026-10-15_21-25-35` |
| 21.84 | `/home/mingfeihangroup/xiaoming/incoming/sidecar_isolated_20261021` |
