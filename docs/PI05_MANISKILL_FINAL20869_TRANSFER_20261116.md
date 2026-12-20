# π0.5 ManiSkill最终权重回传

2026-11-16：最终20869（累计20870次更新，EMA推理权重）已回传至outputs/1116-pi-maniskill。67个源文件共12,477,270,964字节，全部SHA256校验通过；CPU原生恢复51个数组、3,353,433,872参数，tokenizer、归一化和输入变换检查通过。未传optimizer/train_state。收据见该目录transfer/verification_summary.json与LATEST_CHECKPOINT.json。

模型为标准π0.5，不含Sidecar/Guide/PatchWAM。ManiSkill输入为机器人基座下绝对TCP xyz+rot6D+gripper，10维，模型padding32、预测32步；front/wrist两真实视角加被mask的第三视角。源实验位于远端openpi/checkpoints/finetune/pi05_openwam_maniskill/maniskill_2epoch_job1331386_effective256/20869。

此处仅确认文件完整和CPU加载，不代表GPU推理或闭环成功率已验证。下一步本地评估使用README_EVAL.md和eval/load_policy.py，并保持相同动作/归一化契约。
