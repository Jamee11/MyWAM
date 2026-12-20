# ManiSkill 16K RGB-only training dataset

2026-11-07T10:05:53.362608+00:00：用户授权train-only精简数据已导出。

路径：/remote-home/jinminghao/OpenWAM/datasets/maniskill_train16k_rgb_only_20261107

实际16000条train、2671589窗口；两RGB HDF5 38257979190bytes、numeric396674533bytes，合计36.000GiB，另有manifest与清单/小文件。GPFS实际du为73GiB，分配粒度/文件系统开销使本地物理占用大于传输内容约36GiB，不能混用二者。

所有RGB使用HDF5 object copy保留原gzip/chunks，无有损重编码；每条结构及首尾chunk压缩payload检查，所有numeric SHA核对；独立普通文件，无源软硬链接。manifest重写media/numeric相对路径、大小、mtime，保留动作/状态/EA/相机/时间索引与归一化，原完整归档不改。val/test及其他仿真未带入，不能用于完整回放。

导出用时395.7秒，首次fork18条无进展保留partial，spawn12worker完成；导出脚本及tiny导出回归通过。独立32条分层图像/读取窗口验证正在运行，最终以本数据目录validation.json为准，不提前声明验证完成。报告后续更新。

使用：export MANISKILL_ARCHIVE_MANIFEST=/remote-home/jinminghao/OpenWAM/datasets/maniskill_train16k_rgb_only_20261107/manifest.ready.json

训练入口不改；上一轮直接读取旧checkpoint config的生成命令还需将dataloader.manifest_path设为本路径。迁移保留相对布局，mtime变化时须先验证media_sha256再重绑定新manifest媒体mtime。


2026-11-07T10:06:08.933072+00:00：最终独立验证通过：16000/train成员与原清单完全一致、2671589窗口；32条分层轨迹共192幅首/中/末相机帧逐像素一致，32个实际reader窗口的9帧拼图/动作/状态/mask/EA标签/指令一致，归一化字节一致。验证validation.json passed=true，状态validated_ready；关闭本次导出未验事项。无GPU训练/吞吐或完整replay验收，精简版不具完整回放数据。
