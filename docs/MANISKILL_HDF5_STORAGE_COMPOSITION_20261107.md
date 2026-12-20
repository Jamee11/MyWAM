# ManiSkill HDF5组成与训练迁移容量核查（2026-11-07）

时间：2026-11-07T09:53:27.990024+00:00。只读抽查，未改原数据或训练。

## 核心结论

分层抽查8任务×4类（base Clean、base Random、hard D、hard M）共32条train轨迹，均取该分层清单中点episode。分割图为int16、未压缩，约占样本文件90%–93%；RGB已经gzip压缩、约占4%–6%。主要容量不是训练图像或回放状态。因此完整HDF5并非训练迁移的最小内容。

当前PreparedSimDataset.__getitem__仅从media HDF5读取manifest camera_paths对应front_camera/rgb和hand_camera/rgb，动作/状态/EA标签来自单独numeric NPZ。depth/segmentation/env_states等在这个已prepared的训练读取过程中不访问；这些字段仍对重新构造监督和回放有价值，不代表可删除原始归档。

| 内容 | 32条实际磁盘数据占比 | 外推16000条train占用（GiB） |
|---|---:|---:|
| 两路分割图 | 91.13% | 658.15 |
| 两路RGB图像 | 4.55% | 32.57 |
| 两路深度图 | 3.41% | 24.63 |
| 仿真回放状态 | 0.17% | 1.20 |
| 原始action/机器人状态/GT与相机参数等 | 0.32% | 2.31 |
| HDF5元数据与存储开销 | 0.42% | 3.07 |

方法：各dataset用HDF5 get_storage_size统计真实压缩后数据空间，不使用数组nbytes冒充磁盘大小；文件大小减dataset storage为元数据/索引等开销。分层样本每类占比按该层所有manifest媒体文件大小加权外推。外推容量不是全16000文件逐dataset普查，尤其RGB压缩率随场景变化。

## 一条真实样本

lift_peg_upright/Clean：259个action、260帧观测；两相机RGB每路uint8[260,256,256,3]，gzip；depth每路int16[260,256,256,1]、gzip；segmentation同尺寸int16但未压缩。该文件75,003,669bytes（75.00MB），两RGB3,455,452bytes（3.46MB）、分割图68,157,440bytes（68.16MB）、深度2,872,119bytes（2.87MB）。单条示例与32条分层总体是不同统计口径。

字段包括：traj_0/actions原始7D控制动作；obs/agent/qpos/qvel；obs/extra中的TCP/目标pose、速度、质量、摩擦、颜色/扰动/接触力等；obs/sensor_param中的相机内外参；env_states中的actor和articulation状态；success/terminated/truncated。精确每字段shape/dtype/compression/chunks/logical_bytes/storage_bytes已存summary.json。

## 迁移建议

原train HDF5合计721.93GiB（manifest全量）。分层外推两RGB数据约32.57GiB，另有约0.37GiB动作/状态/标签NPZ。若另建仅RGB的lossless HDF5训练副本，预期为数十GiB量级，而非722GiB；可暂按40–50GiB预留，但必须完成导出才能得到确切大小。不要将样本外推当导出验收。

保持原RGB dataset路径/uint8内容/分辨率与时序，不做JPEG/H264有损重编码，不改变PatchWAM增强。为新副本生成独立训练manifest，更新media_size/media_mtime_ns等校验信息及split/train清单，保留numeric路径及其hash、normalization/动作合同；不能直接替换原文件而忽略现有accepted-media检查。训练侧可以继续复用现有reader接口，但必须验证首/中/末帧逐像素一致及真实窗口/标签合同。

原始完整数据保留，精简训练副本不提供完整仿真回放/重新生成GT能力。若目标同时是缩小完整归档，则可另行研究分割图无损压缩，但尚未实测压缩率或重打包，不能保证同样容量。

## 边界

本次仅完成32条结构/磁盘占用调查及训练调用路径核对；未导出精简副本，未逐帧视觉验证、未做新读写吞吐或新训练。文件metadata开销在重新打包后会变化。
