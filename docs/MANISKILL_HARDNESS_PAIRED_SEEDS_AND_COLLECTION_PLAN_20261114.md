# ManiSkill：当前难度、Sidecar优势seed与每任务新增100条困难数据建议

2026-11-14。只做代码/数据/已完成评估的分析与设计，未修改环境、训练或采集器，未启动新增800条采集。

## 结论

当前Baseline20872在完整HardRandom test上989/1000=98.9%，难度已接近该模型天花板；即使另一个模型100%，可提升空间也仅1.1个百分点。需要新困难集，但应增加与目标—末端—目标区关系相关的有效难度，不能按“只保留我方胜出的seed”制造优势。当前证据没有证明Guide普遍擅长抗干扰。

最新完整且可配对的主比较为Guide41744（完整Sidecar＋Guide）对Baseline20872，双方10去噪、执行32步、同1600 case/seed；旧8步73.125%模型不是本表模型，不能混用。

## 当前HardRandom究竟加了什么

依据冻结archive内运行源码：

- `datasets/multisim_sidecar_archive_v2_20261025/replay/DiT4DiT/examples/ManiSkill3/franka_hard10k_envs.py`：按hard_index实例化2–4个带碰撞的动态干扰物；sphere/box/cylinder/cuboid四类。M同时有目标外观、相机与腕相机的小变化；D/M均有该Hard类自己的桌面颜色和光照变化。
- `plan_franka_hard10k.py::profile`：数量按(2,3,4,3,4)循环，桌面8种颜色；形状、数量、桌面类型由固定profile索引相关联，train/test复用这些类型，并非训练未见asset库。
- `franka20k_envs.py::_initialize_episode`：XY范围[-.22,.22]×[-.24,.24]采样，干扰物中心距离目标、目标区和此前干扰物中心均大于.085m。这里是中心距离，不是表面/手爪通行间隙；不排除整个未来动作路径，所以也不能说所有干扰都没有物理影响。
- 多数有色目标任务的干扰物名义颜色按目标color ID依次错开；peg保留红蓝朝向色块，不是专门设计的同色同形目标混淆。
- CameraV2故意减小相机扰动：M front最大约5mm、局部XYZ旋转约0.3/1/1度，腕部最大约1mm/0.5度；无需把“hard”名称理解成所有因素都极端。
- 当前extra标签只预留4个干扰物槽；直接改成6–10个会越界或漏标，需要同步版本化obs/EA/schema与验证，不是只调一个数量参数。

相对Clean：共同1600清单中800/800 HardRandom都有干扰物，800 Clean没有新增clutter。每任务100条Hard，2/3/4干扰物分别20/40/40条；总计160/320/320条。刚补的200 hard也都有干扰物，但Sidecar还未测这200条，不能把Baseline1000与Sidecar800混作配对。

“新干扰物”需要区分：相对Clean确实增加了物体；相对训练，这些4种几何形状和桌面色族没有显式asset-disjoint划分，不能称真正未见物体泛化。

## 同seed下谁成功、谁失败

逐条核对id/task/condition/split/domain/seed，1600项完全匹配。实际结果：

- 双方成功1566；Guide独有成功3；Baseline独有成功21；双方失败10。
- Guide总1569/1600=98.0625%，Baseline1587/1600=99.1875%。Guide的3条独有成功全部是HardRandom；Baseline独有成功包括11条Clean、10条HardRandom。

|Task|有干扰物的Hard条数|Guide成功/Baseline失败|Baseline成功/Guide失败|双方失败|
|---|---:|---:|---:|---:|
|lift_peg_upright|100|2|6|3|
|pick_cube|100|0|3|3|
|pick_cuboid|100|1|5|0|
|pick_sphere|100|0|2|0|
|place_sphere|100|0|0|0|
|pull_cube|100|0|3|3|
|push_cube|100|0|0|0|
|stack_cube|100|0|2|1|
|合计|800|3|21|10|

### 三条Guide独有成功的初始场景

|Task|Seed|Domain|干扰物|桌面|目标到最近干扰物XY中心距离|Guide步数|Baseline|
|---|---:|---|---|---|---:|---:|---|
|lift_peg_upright|1207001100|D|sphere+box，2个|warm_white|16.1cm|230|600步失败|
|lift_peg_upright|1207501600|M|sphere+box+cylinder，3个|ivory|16.1cm|239|600步失败|
|pick_cuboid|1202501300|M|sphere+box+cylinder，3个|yellow_ochre|20.7cm|570|600步失败|

初始双相机图：`outputs/maniskill_eval/hardness_and_paired_analysis_20261114/guide_only_initial_views.png`。这是归档专家轨迹第0帧，也是评估恢复的初始场景，不是两模型的执行视频。图中不能看到模型为何失败。

可以成立的描述：3例均为有clutter的HardRandom；2例是peg姿态操作，1例是cuboid抓取搬运；无4-clutter优势样本。最近距离是中心量，peg较长，不能据此判断其端点附近一定宽敞；没有量化amodal遮挡比例，也不能将可见像素少直接称为严重遮挡。两例M、一例D不构成M富集证据，因为原800 Hard有75% M。

目前不能成立的因果说法：Sidecar一定避免了碰撞、识别了正确物体、在遮挡后恢复了跟踪。现有日志只有success和steps；Baseline都是600步未成功，不知道是抓取、朝向、放置、接触还是早期感知错误。尤其cuboid 570步才成功，接近600步预算，应先复核是否只是晚收敛或数值边界。

后续优先复跑这3例及同任务的反向失败例，少量保存模型执行视频和逐阶段TCP—object—goal距离、抓取/接触、目标身份切换；用相同初态/噪声和一致精度复核，另做无近似cache的小样本对照。只把环境标签用于分析，不能作为策略输入。当前Guide FFN和Baseline官方joint MoT编译层级不同，且有近似cache，不把3例正向结果强归因于某模块。

## 每任务新增100条：建议配额

推荐定义一个独立、版本化的RelationalHard套件，不覆盖原环境。先每任务额外20条pilot检查可解性/难度，再冻结正式100条/任务、共800条；pilot不混入最终测试。

|难度轴|每任务条数|构造方式|保持条件|
|---|---:|---|---|
|目标选择与相似干扰|25|同形/近色干扰物靠近目标，在RGB里形成有意义竞争；先用2–4物体|指令仍能唯一指向目标，不造不可辨认的同物同指令|
|目标—目标区布局重组|25|目标和goal的相对左右/远近/朝向改变；构造固定外观但目标或goal位置变化的反事实对|工作空间可达，原成功语义不变；goal仍可识别|
|接触与动作路径约束|20|杂物靠近手爪接近方向或搬运通路，peg抓取角度、堆叠/放置几何更敏感|专家存在可行路径，使用真实几何碰撞；不以直接缩紧判据伪造难度|
|可恢复的双视角遮挡|15|一路部分遮挡、另一路保留信息；加入新外观asset与相似轮廓|至少一路保留足够目标信息，不让两相机长期完全看不见目标|
|闭环扰动与恢复|15|初步使用目标1–3cm可控扰动、轻度滑移或质量/摩擦变化，要求重新估计关系|新版本事件/物理参数固定，专家从干预后的真实状态重规划并成功，记录完整状态|
|合计|100|8任务共800|同case评估所有模型|

这些条数是建议，不是已经采集的数据。各轴尽量分开控制，后续再测组合，避免同时叠加所有变化却不知道失败原因。

可以在pilot中调节到Baseline大致40–70%且专家约95%以上可重复完成的区间；这是诊断目标，不是强制筛选正式seed。不能只接受Baseline失败或Guide成功的episode。正式quota固定在难度profile上，专家失败重试仍保持该profile，避免筛着筛着变成容易数据。

### 每个任务的重点

- lift_peg_upright：抓取点/初始peg方向、临近障碍、轻度摩擦差异，保留朝向线索，检查抓稳后再立起。
- pick_cube/pick_cuboid/pick_sphere：目标与相似物的辨认、手爪接近方向、尺度/姿态变化；颜色词和形状词仍必须明确。
- place_sphere：goal位置变化、容器邻近障碍和放置姿态/间隙；几何可行，不能只降低成功距离阈值来增加失败。
- stack_cube：交换目标/底座相对位置，加入相似块，接触稳定性和放置方向；目标身份明确。
- push_cube/pull_cube：目标到goal的直接路径受干扰，需根据物体—障碍—goal关系调整；保留原成功语义，额外统计接触与扰动物体位移。

## 如何检验方法增益

关系建模假设应对应“物体/目标区改变后动作随关系正确变化，同时对无关背景变化保持稳定”。可以在100条内构造配对反事实场景，分别改变target、goal或干扰物，记录成功率与错误类型，而不是只让图像更花。

若这800条用于困难测试，不能用于训练或按测试结果选checkpoint。若用于训练增强，需要另留按物理family/asset隔离的测试集，并给Baseline同样新增数据、有效batch、optimizer更新数和相同训练初始化。Guide的microstep与Baseline的optimizer step不可直接按文件数字对齐。

先测Full、同checkpoint Guide-Off/Write-Off/Sidecar-Off，可判断分支是否在这些scene上产生作用；推理Off会有分布改变，不能等同于“训练时从未用Sidecar”的Baseline。正式模块归因仍需相同训练配方的架构消融。若新困难集上仍没有稳定改善，应修正训练或模块，而非继续按模型胜负筛选test。

建议同时报告逐task成功率、目标选错率、抓取失败、放置/朝向失败、碰撞/干扰物位移、恢复步数。每任务100条适合诊断，几个百分点的差异仍需更多独立场景/重复实验确认。

实施前应先用现成尚未纳入的500条基础随机test检查B/C/O等短板；它们不是当前HardRandom的同义词，尤其部分原始相机扰动比CameraV2更大。新采集必须保存RGB/深度/seg、真实几何/物理属性、相机外参、每步实际TCP与absolute controller command及时间戳；动态干预后不能继续把旧规划动作/旧状态错位写入标签。

## 技术来源与复现

本地分析脚本：`outputs/maniskill_eval/hardness_and_paired_analysis_20261114/analyze.py`。
运行：`/remote-home/jinminghao/miniconda3/envs/maniskill-eort-v1/bin/python <script>`（训练.venv没有matplotlib，绘图使用已有仿真环境，无安装/下载）。
输出包括paired_cases.csv/json、paired_summary.json、全部24个分歧case的初始布局特征、3个Guide独有成功case细节和初始图。

官方ManiSkill文档提供相机、物体外观/质量/摩擦和外力随机化接口，注意共享材质与state registry，随机化属性要正确写入可重放状态：https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/domain_randomization.html 。
合理分解物体/初态/指令/环境扰动的评估思路可参考LIBERO-PRO：https://arxiv.org/abs/2510.03827 。它不构成本项目新数据上一定有增益的证据。

## 训练中是否加入遮挡（配置/实际16000清单核对）

目前没有显式遮挡增强：Guide41744配置PatchWAM p=.8包含photometric/style/fourier，background.enabled=false；实现AppearanceRandomizer没有Cutout/RandomErasing/目标mask遮挡，空间envelope是频谱调制，不是贴遮挡块。Baseline20872只开ColorJitter，PatchWAM关闭。两者读取同16K原始训练scene：基础Clean4000，基础B/C/O/D/M各800，hard D2000/M6000。基础D/M1600＋hard8000共9600/16000=60%训练episode有物理干扰物，可能自然遮挡目标或受机械臂遮挡；有干扰物不等于发生遮挡，当前未统计逐相机可见比例或持续时间，不能说60%是遮挡数据。新严重遮挡评估是受控分布外测试，不能预设Sidecar获益；若训练增强应另采物理可解、至少一路保留信息的遮挡scene，保存可见性/阶段标注并与test按family隔离。
