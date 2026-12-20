# Baseline20872真机5901切换

用户2026-11-16明确要求停止原始Sidecar20872，切换Foundation起点ColorJitter baseline2epoch。源outputs/maniskill_baseline/archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04/checkpoint_step_20872.safetensors；独立重算SHA256 2f2029a96873c971737a5e37dab367abaa8e55827aa9da6e7a6aa08d299757b3。源训练配置variant joint_self_attn、num_epochs2，非Sidecar；不能把同名20872混为原始/续训模型。

原1036667服务按命令行路径核验后仅TERM本PID，原父监督保留退出码。新目录outputs/real_robot/maniskill_baseline20872_split7_0_20261116T173116Z，新模型2858638/父2858632。GPU7主体/GPU0完整T5；0.0.0.0:5901；原token；10步BF16/CFG1/eager/no cache/原prompt与双视图；请求/动作协议仍openwam.maniskill.absolute_eef10.v1，32x10绝对base TCP/m/列6D/0闭1开。HTTP身份policy准确返回baseline。

复用archive_eval.prepare原函数生成独立部署投影，保留80D网络，stats选择前10维，unify_action_map前10槽，front/hand/None。仅部署副本dataloader.type改maniskill_absolute以走既有baseline normalizer；源训练config/stats/权重只读，权重硬链接，不就地改写。原config/stats副本留deployment/training_*。新start.sh直接传--policy baseline --split-text-encoder，不调用硬编码sidecar的split shell。

原clean/probe硬编码拒绝baseline，故生成私有infer_openwam_baseline.py（仅更改预期policy）、infer_openwam_baseline_probe.py（policy与默认期待SHA）；不覆盖现场已调参脚本。现场若继续infer_openwam.py，仅将result['policy'] != 'sidecar'改为!= 'baseline'，其他坐标/速度/夹爪设置保留。

验收acceptance.py后台实际回放两类真实归档观测和重复，要求health身份/GPU7,0/401、有限32x10、重复逐位一致、原图/JSON/响应精确落盘。对历史Sidecar差值仅标记difference不要求相等，非baseline正确性或闭环成绩。初次验收脚本hashlib.file_digest与项目Python不兼容已修为分块sha256，失败日志保留，未影响模型服务。当前加载中，最终以deployment_acceptance.json和health为准。

此前TCP/真实推面/视觉分布/失败恢复问题未决；原手眼矩阵不在当前动作链；不改动作转换或误加常数，不接机器人/发硬件命令。公网映射需现场使用当前服务器映射，未检验远端网络。

## 17:42 UTC：实际验收通过
新模型2858638/父2858632，GPU7主体/GPU0 T5，5901健康ready/baseline，身份SHA与源独立重算一致。三次HTTP输出有限32x10，重复逐元素一致、认证401/200与原图/请求/响应精确落盘通过；延迟1.181/1.120/.949秒。共享卡造成CPU加载及导入等待，未停止其他作业。首次HTTP验收遇现场并发409退出；只在离线验收脚本增加busy等待后重试通过，不修改在线服务拒绝陈旧请求行为。服务日志可见一个现场请求200，不推断现场实际动作或任务成功。
部署状态current_5901.json与baseline20872_current.json、deployment_status.json已写，旧original1epoch20872_gpu7_current.json仅历史记录。source_config/stats原文件未改；私有客户端副本只更改policy身份，现场infer_openwam.py需同样改检查，保留用户现场其他参数。
