# ManiSkill16K实际图像与训练逻辑复核

时间：2026-11-07T17:47:46.643804+00:00（北京时间11月8日）；仅诊断，未修改模型、增强或提交中的训练方案。

## 数据与代码复核

远端独立snapshot430个文件对原交付SHA再次核对，仅已授权的Slurm时限10天→72h一行不同。train16000、2671589windows，补27至2671616，global256产生10436更新/20872micro；无val/test/其他source、media/numeric运行路径相对且所有文件存在，无source符号链接。16000 media尺寸/纳秒mtime均与源manifest一致；manifest与像素验证过的精简导出SHA相同；norm与源ManiSkill20872字节一致。此前全量归档和成员SHA、64个分层reader窗口已经通过；本轮不重复无意义36GB全量hash，补做元数据和代码变更审计。

源模型为已完成首轮ManiSkill20872，不是baseline/midtrain；weights-only/new optimizer/scheduler，标准5%LRwarmup+cosine。原Sidecar+PatchWAM/global256、LR1e-4/Sidecar5e-5、无额外2K、无Grounding保持；GAS helper已在真实训练backward入口且DS0.18.9时除acc2，已有四卡数值证明。每10000micro=5000更新保存、不写训练state，最终20872，独立输出。15CPU配置/GAS测试再次通过。没有发现迁移导致的数据范围、计数、norm或代码快照错误；未把CPU检查当完整GPU重载/更新验收，1320986尚在排队。

## 新图像检查

本次实际运行既有ManiSkillArchiveDataset，4任务pick_cube/place_sphere/stack_cube/lift_peg_upright×baseClean/hardD共8条轨迹，首/中/末×front/hand共48幅图与原source_h5逐像素一致。原始uint8RGB直读，无JPEG/BGR转码问题。实际9帧输入由start+[0,4,8,12,16,20,24,28,32]取样，pick_cube两域时间序列目视运动连续，无全黑坏帧或明显错序。上front/左下hand/右下缺失相机黑槽，384×320固定拼接，与旧输入合同一致；缩放允许原固定宽高比例变化，未新增裁剪。PatchWAM只改图像，抽查action/proprio/EA targets/actionmask/prompt与未增强样本逐元素一致。

已目视检查Clean、Hard两页四列对照（front、hand、reader原始拼图、PatchWAM后输入）及时间序列。手相机目标很近/夹爪遮挡是源数据视角，不是精简版错配；Hard域额外干扰物源中即有。原像素一致与映射一致不代表逐条证明机器人动作或物体GT物理正确。

## 新发现：颜色指令与外观增强的语义风险（未解决）

全量43种prompt中42种、14000/16000条episode明确引用目标颜色。源图像颜色与对应任务示例一致；但现有PatchWAM包含hue、独立RGB style均值/方差、color_temperature和Fourier外观变化，逐view独立随机，prompt不变。对照图确实可见强偏色/视角色差，因此可能弱化或冲突于颜色grounding。不能由平均RGB差直接判定每一张颜色类别都已改变，也不能据此推断既有SR无效；但不能再笼统声称训练输入完全无语义风险。

这是沿用旧PatchWAM配方已有的风险，不是数据压缩/SFTP迁移造成。当前不修改增强或任务，也不自动暂停/重投。若用户确认后续修改，最小方向为保持RGB压缩数据和既有模型/训练预算，针对颜色指令减少或关闭改变颜色类别的增强，保留亮度/曝光/噪声/模糊等扰动；需要核对style/Fourier等也会改色，不能仅将hue设0就声称完全保色，且需要验证颜色语义和原时序一致性。调整未实施、效果未测。

图像和证据：outputs/analysis/maniskill_rgb16k_image_audit_20261108/{maniskill_base_contact_sheet.png,maniskill_hard_contact_sheet.png,maniskill_base_timeline.png,maniskill_hard_timeline.png,result.json,color_instruction_risk.json}。
