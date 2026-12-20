# 更换夹爪与屏蔽腕图：部署判断及离线消融

2026-11-09T14:06:11.414569+00:00。用户说明当前无法解决腕部相机视角，询问尺寸不同的新夹爪与腕图mask能否改善。当前权重SHA 2ea5fdb5b9678cd8cbf3db1376b7cc9a1abf055b7dfbb74f26b3c274b01a85e7，5901原BF16/10步/CFG1/seed42配置不变。

## 当前判断

不同尺寸夹爪不是天然更好或更差。可能改善指尖接触/摩擦/开口适配，也会改变实际抓取中心、可达接触几何和图像中的形状/遮挡。当前失败发生在接近/定位阶段，未对准物体即空夹；因此没有证据认为只换夹爪能修复该主要问题。未经坐标/控制/视觉适配直接更换会引入新误差。

夹爪更换后的模型TCP应保持代表实际抓取中心，而非继续沿用旧指尖的105.4mm等工具链假设。应核对新link→抓取TCP变换及夹持轴朝向，在上报EEF和下发IK两方向一致应用；更新实际URDF/碰撞几何及质量/重心等工具配置，开合0闭1开与实际行程反馈正确对应。若只换Franka手指，官方libfranka说明更换手指后须重新做homing估计最大开口；若更换整个其他品牌夹爪则按实际驱动流程配置。本轮未执行任何校准、使能或运动。

官方资料：
- https://github.com/frankarobotics/libfranka/blob/main/include/franka/gripper_state.h （max_width与换指后homing）
- https://frankarobotics.github.io/libfranka/latest/classfranka_1_1Robot.html （end-effector transform与load接口）
- https://robot-mirage.github.io/ （不同夹爪/机器人视觉外形会影响迁移；几何对齐与视觉适配不是单纯换硬件）

## 当前训练是否学过腕相机缺失

读取当前训练config、PreparedSimDataset.__getitem__及PatchWAMVideoAugment/AppearanceRandomizer：ManiSkill使用front+wrist两有效视图，右下槽为黑色；PatchWAM按[True,True,len(views)==3]对有效视图做光照/风格/傅里叶等外观增强，未找到随机drop掉腕图的训练路径。不能把右臂相机本来缺失解释成腕相机可随意移除。

黑图不等于注意力忽略：像素仍经VAE进入联合视觉表示；本轮消融为保留原384×320多视图布局，仅将左下腕图来源替换为同分辨率RGB全黑。front、state、task、权重和推理参数完全保持；不改multiview开关、不把front拉伸覆盖全部画布、不改动作mask。真正按camera/token屏蔽注意力不是本次实验，也不能由黑图结果替代。

## 九次实际HTTP消融（未执行机器人）

选用前轮已保存的叠方块train/test各1episode，各初/中/后三窗口，共6窗口/2episode；另选真机13:38:11、13:39:42、13:41:09三帧。原始双图响应来自同一新权重的已保存结果，mask响应由当前服务实际重新生成，SHA逐次一致。

| 项目 | 保留腕图 | 腕图全黑 |
|---|---:|---:|
| 6仿真窗口对同一专家的XYZ RMSE均值 | 16.85mm | 21.77mm |
| 比原始RMSE更好的窗口 | — | 1/6 |

约+29.2%是这个小样本的RMSE变化，不是失败率变化。不同合理动作也可能偏离某条专家，因此不能由RMSE直接推抓取SR。

三帧真机mask前后XYZ轨迹RMS分别变化5.14/4.60/9.11mm；无真实物体XYZ GT，不能由变化量判断定位变好。13:39:42原始夹爪范围[-.0039,1.0039]包含末部闭合，mask后[.9902,.9980]全开；13:41:09原始全闭[-.0078,0]，mask后[.9922,1]全开。初态首步z位移从-15.58变-18.50mm，也未表现为消除下探。上述现象不支持直接把mask切为在线默认，但不证明所有真机场景保留错误视角一定更好。

## 建议

优先保留现硬件与原始图像作为对照，独立核对物体真实抓取点/TCP，避免同时换夹爪与关腕图后无法归因。不能调整相机安装时，可先检查软件图像方向/标定几何与目标可见区域；仅凭裁剪或桌面单应不能完整修复腕相机三维关系。

若决定最终只用front，更稳妥的是使训练/适配包含front-only或腕图随机缺失，再验收相同输入与闭环；不一定需要从头训练，但当前checkpoint直接置黑没有可靠收益证据。现有双视图权重可以做小范围配对消融研究，不能预设删掉腕图就会恢复定位。

## 证据与范围

outputs/analysis/maniskill_real_failure_20261109/mask_wrist_probe.py、mask_wrist_probe.log、wrist_mask_probe_results.json、wrist_mask_probes/；服务器原始mask请求记录exp_id=offline_wrist_mask_probe_20261109，不计入真机测试。9次离线预测已结束；未改5901配置、训练/模型/客户端或硬件，未运行任何机器人动作。更换夹爪尚无型号/尺寸/接触数据或实测，不能给出性能提升保证。
