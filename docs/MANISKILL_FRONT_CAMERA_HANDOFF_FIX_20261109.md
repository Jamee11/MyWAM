# 只推理/实际执行主相机不一致：对照与修复

2026-11-09T15:34:05.486446+00:00。用户确认未手动切相机，提供benchmarks/real_robot/infer_front.py和覆盖到infer_openwam_clean.py的真实现场执行脚本，并要求修复。实际现场运行名为infer_openwam.py。

## 证据与影响

15:23:59只推理为正面视角，15:24:27真实执行却为斜俯视主图；腕图基本同视角，EEF位置只差约0.004mm。实际执行的32点夹爪raw范围.4009–1.0391，按.5二值阈值闭14/开18，存在9次开闭切换，第8点就张开；首步位置已上移13.37mm。这与用户报告闭合中移动、未完全闭合又张开相容，但无夹爪宽度/执行时刻，不能证明真实完成闭合或唯一归因驱动。

固定真实执行的EEF、腕图、指令、checkpoint、seed及推理配置，仅换正面主图：夹爪变为全32闭合、0开闭切换（raw.0781–.1094），首步近原位[-.59,-4.82,+1.69]mm，末步抬升112.62mm；绝对XYZ轨迹RMS差43.46mm。原斜视输入重复逐元素一致。证明该case主图差异足以引起开闭/轨迹变化，不是实机成功率证明，也不能认定所有失败仅为相机原因。

## 原因与修改

提供的infer_front.py明确使用CompressedImage话题`/pc_arm/front_camera/color/image_raw/compressed`。现场执行适配器只from infer import Infer，并继承其主相机订阅；未在适配器中固定来源。只推理脚本默认直接订阅已验证正面话题，所以两入口可能不同。现场infer.py本体未提供，不能填写旧斜视话题的确切名称；两记录图像和用户未切相机的确认已经证明输入不一致。

修改infer_openwam_clean.py：新增FRONT_CAMERA_TOPIC常量；super初始化后销毁原cam_sub，清空_main_msg，重建正面CompressedImage订阅，启动打印实际话题和脚本路径。只推理脚本默认读取选定client的FRONT_CAMERA_TOPIC，并保存source_topics/打印话题。未更换整个父类为infer_front.Infer，避免连带引入其旧camera-delta控制逻辑或其他现场设置差异。

保留用户提供的ACTION_DT=.1（此前仓库为.5，现场本来就是.1）、32步、.5rad/s、原坐标/TCP/归一化/夹爪阈值与事件时序、任务文本/API/token；AST核对所有原有顶层设置以及除初始化相机/打印外各函数一致。原夹爪没有完成反馈/运动同时启动的问题仍未决，本次按用户要求只修相机，不混入等待/防抖/强制闭爪等行为改动。

## 验证与交付

10项离线测试通过，包括相机重绑/缓存清理/无构造期运动、原控制回归、只推理边界。原测试中.5秒/红色任务的固定断言更新为用户当前.1秒/橙蓝任务，不代表修改现场时间参数。

私有备份和交付：outputs/real_robot/front_camera_fix_20261109/，包含原文件.before（0600）、交付名infer_openwam.py、更新probe、QUICKSTART_ZH.md、openwam_front_camera_fix.zip（0600）、acceptance.json。现场配置可能含原token，不打印/不提交/不公开。

用户在真机原目录替换infer_openwam.py和probe并重启客户端；不改原infer.py/convert.py，不需运行infer_front.py。先只推理检查实际图，再按同布局单轮验证；当前服务器5901/权重/推理配置未改。修改版尚未在现场ROS验收，未操作机械臂。

独立模型对照证据outputs/analysis/maniskill_real_failure_20261109/front_handoff/results.json；user observation原图/响应仍在原服务记录目录。


## 2026-11-09T15:40:54.239930+00:00：修复后首条只推理现场观测

15:39:07 observe-only请求8afb155cef2246479b0e36ee3575da81已到达，主图确认为正面，腕图仍为部分橙块/桌面。输入EEF[.574022,.074553,.028433]m，指定新权重身份正确。32点第一点g=.515625为开，第2–32点g约.0195–.0273为闭，只有1次开→闭切换，没有反复张开。首点XYZ相对当前[-.074,-4.960,-2.850]mm，最低下探5.77mm，约第13点开始高于初始高度，末点抬升90.57mm。

当前起点相对15:17:06已确认参考高16.22mm，XY还相差约8mm。预测最低z仍比旧参考高10.45mm；若物体/桌面没变，尚可能未达到原抓取高度就闭合抬升，不能因开闭稳定就保证抓取成功。建议实际测试前回到已验证的近抓取参考姿态或重新核实当前物理抓取高度，不盲加下探偏置。

此条是probe记录，只验收该输入的正面图与预测；修复版真实执行主图、物理夹爪闭合完成及任务SR仍待验收。未进行模型请求干预、服务配置更改或硬件操作。证据outputs/analysis/maniskill_real_failure_20261109/front_fix_first_observe/summary.json。
