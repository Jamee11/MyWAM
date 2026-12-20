# 用户真机结果柱状图（2026-11-15）

按用户给出的两份LaTeX表，分别绘制单臂/双臂分组柱状图，参考outputs/real_robot_summary (1).pdf。30个任务成功率均原样保留，5任务等权平均补算为单臂Pi0.5/OpenWAM-alpha/SuperWAM=16/20/60%，双臂22/23/70%。这是用户提供的真机汇总值，不替代项目原有仿真测试数据，也未声称本轮复核了原始真机episode。按所给均值，SuperWAM相对OpenWAM-alpha分别+40/+47个百分点，属于描述性差值，无试验次数或独立显著性证据。

采用一致零起点坐标/灰蓝绿配色/顶部图例/数值标签/Average浅背景，所有方法同宽柱，无3D、截断坐标或未提供的误差棒。两个独立PDF/SVG/600dpiPNG和一个共享图例并排版，目视检查完成；PDF单页、文字含SuperWAM、无Type3字体。复用现有dit4dit-robotwin2 Matplotlib3.10.8，不修改依赖或训练/评测数据。

数据、完整Python代码、验证和说明：outputs/analysis/real_world_bar_charts_20261115/；Overleaf副本papers/relac_cvpr2027/real_world_bar_charts_20261115/含include.tex及ZIP。后续若补充真实每任务试验次数/逐次结局，可再按正确分母计算区间；本次不作推断。


## 用户代码紧凑改版
按照用户新代码保留原数据/三色/一位小数/任务名换行，去掉Average框（无背景与分隔线），画布高度2.55→2.0英寸，图例改图内右上3行，缩小上下空白。两图统一规则，图例与所有柱/数值无重叠检查通过，PDF逐一核验18个数值标注且无Type3字体；均已目视检查。旧图不覆盖。新版outputs/analysis/real_world_bar_charts_compact_20261115，Overleaf同名目录，含PDF/SVG/600dpiPNG、Python与ZIP/include.tex。无实验数值或平均定义变更。


## 数值标注与柱宽微调（2026-11-15）
柱宽0.22→0.25，柱间空隙0.025→0.015，数值字号7.2加粗→6.3常规并居中。保持2.0英寸画布高度、图内图例与全部成功率不变。渲染检查通过：数值互不重叠、数值不遮挡相邻柱、图例不遮挡柱与数值；两张PDF各18个数值核对通过，无Type3字体。已目视检查。保留旧版；新版位于outputs/analysis/real_world_bar_charts_compact_v2_20261115/，Overleaf副本papers/relac_cvpr2027/real_world_bar_charts_compact_v2_20261115/，含Python、PDF/SVG/PNG与ZIP。


## 色盲友好与灰度区分改版（2026-11-16）
按用户要求只改三方法配色：π0.5浅灰#C7C7C7，OpenWAM-α为Okabe-Ito橙#E69F00，SuperWAM为Okabe-Ito蓝#0072B2。Pillow灰度亮度分别为[199, 162, 87]（0黑255白），彩色与灰度预览已目视检查。保留v2布局和全部数值；无数字/柱/图例碰撞，PDF数值与字体检查通过。新增独立outputs/analysis/real_world_bar_charts_colorblind_20261116/和Overleaf目录papers/relac_cvpr2027/real_world_bar_charts_colorblind_20261116/，含Python、PDF/SVG/600dpiPNG、灰度PNG、include.tex、验证与ZIP。旧版完整保留；本轮不形成新的实验结论。


## 浅色橙蓝绿与Times New Roman改版（2026-11-16）
按用户指定π0.5浅橙#E8C49A、OpenWAM-α雾蓝#90AEC6、SuperWAM灰绿#6E9277，降低饱和度并保持灰度亮度[202, 168, 132]的差异。数值6.3pt加粗且不重叠；所有PDF字体核对为真正Times New Roman常规/加粗/斜体嵌入，无替代字体或Type3。字体取自SourceForge Microsoft corefonts times32.exe，原始包SHA记录verification.json，字体文件不随论文图ZIP分发。保留紧凑布局与原实验数据，数值核验/图例和数字碰撞检查通过且已目视检查。输出outputs/analysis/real_world_bar_charts_pastel_times_20261116/，Overleaf同名目录，含Python、PDF/SVG/600dpiPNG、灰度预览和ZIP；不覆盖旧版、不形成新实验结论。


## 橙色加深、灰绿最浅（2026-11-16）
按用户要求保持模型颜色映射，π0.5改为深柔橙#BC8756，baseline雾蓝#90AEC6不变，SuperWAM改为最浅灰绿#C4D5C8。灰度亮度[145, 168, 206]，Times New Roman与加粗数值/布局/全部数据不变；无碰撞检查、PDF数值和实际嵌入字体核验通过，彩色预览已目视检查。新增outputs/analysis/real_world_bar_charts_lightgreen_times_20261116/，Overleaf同名目录含Python、PDF/SVG/600dpiPNG、灰度图与ZIP。所有旧版保留，无新实验结论。
