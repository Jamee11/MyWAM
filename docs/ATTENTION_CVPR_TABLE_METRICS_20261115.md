# Attention常用指标补全与CVPR单列表格（2026-11-15 UTC）

## 实验范围

只读复用原15任务的900次生成，3模型（官方C2R10740、Guide21480、midtrain56892），150轨迹/300窗口/2700 Action→current maps每模型。选10沿用既有排序，未为新指标重新选任务或选模型。训练档案数据，父15按SR优势、子10按PG优势事后选择，不是未见泛化实验。没有新增GPU推理，没有修改模型/训练/数据/核心评测。

每map使用原12×10 raw attention以及当前可见Object+Goal框联合区的网格中心二值标签。平均头/query的原生MoT map，不是Sidecar grounding head。3层×3去噪步先平均，2窗口/轨迹，再轨迹→task/domain，Clean/Randomized和任务等权。相同无效GT处理适用于三模型。NSS等指标不做最大最小拉伸或热图阈值调参。

## 定义、常用程度及边界

- Pointing Game：argmax落框；Hit@k：前k点至少一处落框；Precision@k：前k点中落框比例。固定k=3/5/10，完整保留，避免只展示最佳k。
- sMRR：首个落框点排名r的1/r。标准retrieval MRR的空间适配，不是公认视觉基准指标。
- AP：二值区域标签的平均精度；相同score分组累积precision/recall，非梯形PR-AUC，标准AP定义。AUROC：随机正例attention大于随机负例的概率，平分ties；不是人眼fixation AUC-Judd。
- IoU/F1：预测attention最高10%的cells（固定12/120点）与GT联合区域二值网格标签的交并比/F1；另报area-matched版本，预测点数=GT正例数，属于oracle面积控制诊断，不能称真实分割mIoU或max-box-accuracy。
- Box-NSS：mean_{i in R}[(a_i−mean(a))/std(a)]，零方差取0；Box-CC：attention与GT二值框mask的Pearson相关。它们适配了常见显著性NSS/CC，但没有人眼注视数据，不能直接称标准注视预测分数。NSS和CC并非独立证据，单map满足CC=NSS*sqrt(f/(1−f))。
- Box-SIM：min(p,q)之和，p为当前帧120cell attention归一化分布，q为框内均匀分布。Box-KL：KL(q||p)，p下限1e−12后重新归一化；这两项依赖“框内均匀”假设，不能声称GT为真实attention分布。中心mask mass=sum_R p，enrichment=mass/(|R|/120)。SIM在本数据与mass几乎等价，不作为两条独立证据。
- Entropy：−sum p log(p)/log120。只表示全局尖锐程度，低熵可能集中在错误位置，没有天然更优方向。
- 既有joint mass及area-overlap enrichment使用完整pixel框与面积重叠权重；新center-mask版本用于与排序评测保持相同离散标签，数值不应混用。

常见显著性指标来源：https://saliency.tuebingen.ai/evaluation.html
AP/AUC定义：https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html 和 https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
MRR：https://lightning.ai/docs/torchmetrics/stable/retrieval/mrr

sAUC/AUC-Borji/AUC-Judd需要人眼fixation数据，不能用物体框冒充该测试。Information Gain通常还需要冻结的注视baseline；未训练额外baseline或伪造fixation。Deletion/Insertion衡量干预后模型输出变化，需定义有意义的动作/成功评分和干预协议，不能由已有attention图计算；本次没有把输入遮挡等价为attention因果实验。LPIPS/FVD是视频/感知指标，不是attention定位指标，本轮未下载模型或混入此表。

## 覆盖与无效标签

原15每模型2700 maps中18张无positive center（2窗口、1条轨迹，框可能仍有像素）；选10也包含同一条。PG/MRR/Hit/Precision计零并保留全部150/100轨迹。AP/AUC/IoU/NSS/CC/SIM/KL在该条不可定义，按可定义窗口/轨迹平均，再对task/domain等权，实际149/99条有效轨迹、2682/1782张有效map。三模型完全同一GT/覆盖，详见coverage.csv。不得将NSS等表称全100轨迹有效分数。

## 全部结果（不同定义的指标不应相互当作独立确认）

### original15

|指标|官方C2R|Guide21480|Midtrain56892|Guide−官方|
|---|---:|---:|---:|---:|
|Pointing Game ↑|0.065185|0.123333|0.042222|+0.058148|
|sMRR ↑|0.257985|0.298315|0.253963|+0.040330|
|Hit@3 ↑|0.324444|0.355926|0.362593|+0.031481|
|Precision@3 ↑|0.141111|0.163333|0.155185|+0.022222|
|Hit@5 ↑|0.505556|0.478889|0.535185|-0.026667|
|Precision@5 ↑|0.182222|0.177037|0.208000|-0.005185|
|Hit@10 ↑|0.688148|0.721852|0.745185|+0.033704|
|Precision@10 ↑|0.205778|0.198037|0.231741|-0.007741|
|AP ↑|0.254951|0.271722|0.266852|+0.016772|
|AUROC ↑|0.762599|0.778817|0.776844|+0.016218|
|IoU, top 10% ↑|0.127072|0.127288|0.142497|+0.000216|
|F1, top 10% ↑|0.205319|0.207075|0.229351|+0.001756|
|IoU, area-matched ↑|0.133809|0.137775|0.142961|+0.003966|
|F1, area-matched ↑|0.206820|0.210227|0.218864|+0.003407|
|Box-NSS ↑|0.325328|0.411564|0.376162|+0.086236|
|Box-CC ↑|0.079170|0.099084|0.096467|+0.019915|
|Box-SIM ↑|0.083506|0.075090|0.070767|-0.008416|
|Box-KL ↓|2.911936|3.136875|3.300104|+0.224938|
|Center-mask spatial mass ↑|0.083539|0.075095|0.070839|-0.008444|
|Center-mask enrichment ↑|0.965555|0.879671|0.807627|-0.085884|
|Normalized entropy (no preferred direction)|0.721838|0.613048|0.574933|-0.108790|

### selected10

|指标|官方C2R|Guide21480|Midtrain56892|Guide−官方|
|---|---:|---:|---:|---:|
|Pointing Game ↑|0.049444|0.133889|0.024444|+0.084444|
|sMRR ↑|0.227375|0.285029|0.221423|+0.057654|
|Hit@3 ↑|0.272778|0.316667|0.308333|+0.043889|
|Precision@3 ↑|0.108519|0.142963|0.112593|+0.034444|
|Hit@5 ↑|0.441667|0.421667|0.490000|-0.020000|
|Precision@5 ↑|0.149111|0.152444|0.172889|+0.003333|
|Hit@10 ↑|0.643333|0.687222|0.712222|+0.043889|
|Precision@10 ↑|0.175278|0.171722|0.194944|-0.003556|
|AP ↑|0.235301|0.257096|0.243719|+0.021795|
|AUROC ↑|0.769288|0.784840|0.781469|+0.015553|
|IoU, top 10% ↑|0.125658|0.126285|0.139118|+0.000628|
|F1, top 10% ↑|0.201711|0.204653|0.223252|+0.002942|
|IoU, area-matched ↑|0.117263|0.123844|0.124319|+0.006581|
|F1, area-matched ↑|0.182882|0.189064|0.193048|+0.006182|
|Box-NSS ↑|0.358825|0.486576|0.419033|+0.127751|
|Box-CC ↑|0.082638|0.112627|0.099588|+0.029988|
|Box-SIM ↑|0.067335|0.061822|0.056646|-0.005513|
|Box-KL ↓|3.044781|3.290705|3.463855|+0.245925|
|Center-mask spatial mass ↑|0.067335|0.061822|0.056646|-0.005513|
|Center-mask enrichment ↑|0.991790|0.910316|0.825768|-0.081474|
|Normalized entropy (no preferred direction)|0.719129|0.601693|0.565789|-0.117436|

## 结论与论文建议

前10最明显的是PG 4.944→13.389%（+8.444pp），其次Box-NSS .358825→.486576（+35.60%）/Box-CC .082638→.112627（+36.29%），sMRR .227375→.285029（+25.36%）。AP .235301→.257096（+9.26%），AUROC .769288→.784840（+0.015553）提升温和；固定10%阈值IoU .125658→.126285基本持平。Hit@5下降，Precision@10下降；不能只选k=3报告全部top-k改善。

原15 Box-NSS .325328→.411564、Box-CC .079170→.099084、AP .254951→.271722、AUROC .762599→.778817，同向但多数增益较选10小。前10Clean Box-NSS .498550→.641183，Random .219100→.331969，两域均正；这是描述性稳定性，不是独立验证。

SIM更低、KL更高、中心mask mass/enrichment更低。原有pixel-area joint mass也更低（2.45594%→2.36123%）。合理结论是Guide让关键区域有更显著的相对attention峰值/前端排名，但未让所有相关位置都获得更大总概率或更均匀覆盖。不能将低熵单独写成语义更正确，更不能由图推出Sidecar因果机制。

四指标主表保留table.tex中的PG+sMRR+目标SSIM+目标PSNR；如希望采用显著性领域更常用的公式，可使用table_nss.tex中的PG+Box-NSS+目标SSIM+目标PSNR。必须标注Box适配、99有效NSS轨迹及posthoc；不要把四项解释为四个互相独立证据。目标SSIM .692698→.744682、PSNR20.389293→22.751634dB，均100轨迹；未因补测attention改动视频分数。

单列tex/English分析与预览在papers/relac_cvpr2027/attention_table_20261115/。下一步确认性实验应在新轨迹上冻结任务、指标、层步及聚合，不在同一数据上继续挑选阈值/指标以最大化优势；本轮未启动该后续实验。
