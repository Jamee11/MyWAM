# Piper midtrain：11任务指令与物体统计（2026-11-06）

核查时间：2026-11-06T08:33:00.040925+00:00。实际midtrain manifest SHA256：`a96d7f13dcb243f9429303a667d76d02151098a83c2946d996a31b21bf4a07aa`，已与midtrain运行保存的`midtrain_data_contract.json`一致性核验。

统计仅取 `group=robotwin_piper`、`split=train`、`selected_for_midtrain != false`，包括普通Clean/DR与补采fresh。11任务共2988条，Piper整个train为9566条。每个episode的实际manifest prompt原文计一次，不对标点/大小写做归并；并列按manifest首次出现顺序。它不是完整instructions目录的候选句库，也不是window加权频率或独立物理family数。

任务物体大类根据选中episode的scene_info资产角色和归档任务代码确定；款式按不同base模型ID统计。方块及鼠标垫是任务代码生成几何，不能因scene_info未列资产ID而漏算。干扰资产类按object_type目录ID统计，不合并如`002_bowl`与`bowl`等同义资产库条目；不是103种严格语义类别。桌子/墙/机器人不计入任务物体。

| 任务 | Train条数/不同指令 | 任务物体类别与款式 | 干扰资产类数 | 前5条指令（episode次数） |
|---|---:|---|---:|---|
| beat_block_hammer | 280 / 246 | 2类：锤子、方块；锤1款，另有程序生成方块 | 96 | 1. Lift the plastic handle metal hammer, then beat the block. **（3）**<br>2. Grab the grippy handle hammer, then strike the block. **（3）**<br>3. Lift the yellow and black hammer grip and hit the block. **（3）**<br>4. Take the plastic handle metal hammer and strike the block **（3）**<br>5. Pick up the yellow and black hammer grip using the right arm, hammer the block. **（2）** |
| click_bell | 279 / 246 | 1类：铃；2款 | 99 | 1. Press the top center of the white dome bell on table. **（3）**<br>2. Press down the bell with black flat base's top center gently. **（3）**<br>3. Tap the simple hand bell with black stand's top center with the left arm. **（2）**<br>4. Tap the top center of the white and black colored bell. **（2）**<br>5. Use the left arm to press the white bell with black bottom's top section. **（2）** |
| grab_roller | 279 / 244 | 1类：擀面杖/滚筒；2款 | 100 | 1. Lift the wood roller off the table with arms. **（4）**<br>2. Use both arms to grip the light brown wooden roller tightly. **（3）**<br>3. Firmly grab the light brown wooden roller using arms. **（3）**<br>4. Lift the cylindrical roller with tapered ends off the table with both arms **（3）**<br>5. Pick up the solid wood roller from the table directly. **（2）** |
| pick_diverse_bottles | 266 / 266 | 1类：瓶子；16款 | 85 | 1. Catch the rounded bottom orange plastic bottle, then grab the Coca-Cola bottle too. **（1）**<br>2. Take hold of the bottle with rounded neck and the green bottle with indented base. **（1）**<br>3. Each arm should pick up one: the cylindrical bottle, then the medium-size plastic bottle. **（1）**<br>4. Use both arms to pick up the white bottle with blue accents and the drinking bottle with yellow label. **（1）**<br>5. Grab the bottle with flat sides and logo with one arm, the bottle holding liquid with the other. **（1）** |
| pick_dual_bottles | 276 / 270 | 1类：瓶子；2款 | 90 | 1. Lift bottle the smooth bottle with red lid, then bottle the bottle with rounded neck. **（2）**<br>2. Grab the long thin bottle and the green bottle with indented base one by one. **（2）**<br>3. Pick up the bottle with white neck and red top and the medium green bottle together. **（2）**<br>4. Grasp the Coca-Cola bottle and the bottle with rounded neck at the same time. **（2）**<br>5. Lift the narrow-necked bottle and the bottle with ridges near base together with both hands. **（2）** |
| place_bread_basket | 276 / 276 | 2类：面包、面包篮；各5款，共10款 | 97 | 1. Grab both the golden brown bread with braided design and the bread loaf with square shape, drop into the textured beige breadbasket. **（1）**<br>2. Take the bread with golden crust and the golden crusted bread slice, place them inside the beige breadbasket for holding bread. **（1）**<br>3. Pick the medium bread with rounded sides and the brown loaf and set them in the plastic breadbasket with mesh sides. **（1）**<br>4. Grab two breads the braided bread loaf and the slice-shaped bread and place in the smooth beige breadbasket. **（1）**<br>5. Place the doughy and soft bread and the square-shaped bread piece in the breadbasket made of woven wood using the dual arm **（1）** |
| place_container_plate | 271 / 269 | 3类：碗、杯、盘；4款碗、1款杯、1款盘 | 95 | 1. Use the bowl to place the container into the food plate **（2）**<br>2. Carry the ceramic bowl to the medium round flat plate and set it down. **（2）**<br>3. Position the container onto the food plate using the ceramic bowl. **（1）**<br>4. Position the container onto the greenish-gray flat dinner plate using the bowl for holding items. **（1）**<br>5. Use the small bowl with brown edge to grab the container and place it on the medium round flat plate. **（1）** |
| place_mouse_pad | 262 / 254 | 2类：鼠标、鼠标垫；3款鼠标、8种垫色 | 97 | 1. Lift the palm-fitting mouse and place it onto Cyan mat. **（2）**<br>2. Lift the the dark gray mouse and put it down onto the Yellow mat. **（2）**<br>3. Pick up the mouse with two buttons and wheel and move it to Green mat. **（2）**<br>4. Use the left arm to lift the the dark gray mouse and set it on the Gray mat. **（2）**<br>5. Grab the dark gray mouse and move it onto the Blue mat. **（2）** |
| shake_bottle | 272 / 265 | 1类：瓶子；20款 | 97 | 1. Use the left arm to lift and shake the rectangular bottle with cylindrical neck. **（2）**<br>2. Pick up the plastic bottle and shake it. **（2）**<br>3. Hold the plastic bottle steady, then shake it. **（2）**<br>4. Use the right arm to lift and shake the plastic bottle. **（2）**<br>5. Use the left arm to lift and shake the handheld bottle. **（2）** |
| stack_blocks_two | 260 / 67 | 1类：方块；红、绿2色 | 100 | 1. Set red block and green block at the center, stacking green block atop red block. **（12）**<br>2. Place red block in the center, then move green block there and stack green block on red block. **（10）**<br>3. Pick up red block and green block, set them at the center, then position green block above red block. **（10）**<br>4. Place red block and green block together at the center, then stack green block on top. **（9）**<br>5. Put red block in the center, then add green block above it. **（9）** |
| stack_bowls_two | 267 / 260 | 1类：碗；1款，场景中有两个碗 | 95 | 1. Use the arm to place the medium-sized bowl for holding food, then stack the bowl with shiny texture on top. **（2）**<br>2. Lift the blue bowl with slightly rounded base, lay it down, and stack the bowl with brown outer rim on top. **（2）**<br>3. Set the medium-sized bowl for holding food down, then add the small bowl with brown edge over it. **（2）**<br>4. Grab the blue bowl with slightly rounded base, then stack the dark inside bowl light blue outside on top. **（2）**<br>5. With the left arm, lift the bowl with shiny texture and stack the bowl with shiny texture using the right arm. **（2）** |

`pick_diverse_bottles`的266条和`place_bread_basket`的276条指令各只出现1次，表中5条为并列示例，没有明显高频前五。原文中少量语法和指代不自然表达照录，不作改写。

## 补采强随机化数据的路径

原始补采根目录（4000条包含Aloha和Piper，不是Piper单独4000条）：

```text
/remote-home/jinminghao/DiT4DiT/datasets/robotwin2_fresh_clutter_randomized_4000_20261014
```

当前OpenWAM自包含归档中的对应副本：

```text
/remote-home/jinminghao/OpenWAM/datasets/multisim_sidecar_archive_v2_20261025/native/robotwin_clutter
```

Piper轨迹位于 `episodes/piper__<task>__Randomized__new_*/seed_*/raw/`，HDF5在`raw/data/episode0.hdf5`，物体表在`raw/scene_info.json`，随机化来源在`FRESH_RANDOMIZED_PROVENANCE.json`与`piper_runtime_config.yml`。示例beat_block_hammer补采记录含10个桌面干扰物，配置开启背景/桌面杂物/灯光/桌高随机化；这批不是普通DR的简单复制。

Piper补采共2000条：train1602、val170、test228。以下稀有度分母是该Piper补采的全2000条（每类每episode最多计一次），并同时给出train1602中的出现次数。全部覆盖103个干扰资产目录类、492个class/index组合。

## 补采中的低频干扰物

| 资产ID | 全2000条出现次数 | Train1602条出现次数 |
|---|---:|---:|
| 054_baguette | 16 | 14 |
| 106_skillet | 30 | 24 |
| 008_tray | 42 | 34 |
| 007_shoe-box | 58 | 42 |
| 110_basket | 62 | 48 |
| 091_kettle | 69 | 59 |
| 053_teanet | 76 | 58 |
| hammer | 77 | 63 |
| 043_book | 79 | 56 |
| 041_shoe | 86 | 65 |
| 076_breadbasket | 88 | 72 |
| 052_dumbbell | 89 | 71 |
| 062_plasticbox | 90 | 76 |
| 089_globe | 94 | 73 |
| 082_smallshovel | 97 | 71 |
| 087_waterer | 99 | 81 |
| 018_microphone | 103 | 80 |
| 094_rest | 103 | 92 |
| 046_alarm-clock | 107 | 88 |
| 074_displaystand | 108 | 92 |

完整103类及示例episode路径见`outputs/analysis/piper_task_prompts_objects_20261106/fresh_clutter_categories.csv`。这些是场景干扰物，不应宣称模型已经学会操作全部103类。

## 补采train中新出现的任务物体款式

这里只与同任务的Piper普通train比较；不宣称在原预训练、Aloha、其他任务或val/test中都没有出现。

| 任务 | 补采train新增款式 | 含该款式的补采train条数 |
|---|---|---:|
| pick_diverse_bottles | 001_bottle/base17 | 1 |
| pick_diverse_bottles | 001_bottle/base9 | 3 |
| place_container_plate | 021_cup/base4 | 1 |
| shake_bottle | 001_bottle/base0 | 1 |
| shake_bottle | 001_bottle/base12 | 2 |
| shake_bottle | 001_bottle/base17 | 2 |
| shake_bottle | 001_bottle/base18 | 1 |
| shake_bottle | 001_bottle/base7 | 1 |

尤其place_container_plate：实际选中的训练目标不只有碗，还存在1条cup/base4；该任务是碗、杯、盘3类。瓶子任务也不能把“16/20款瓶子”误称为16/20个语义大类。

## 复查文件

- `outputs/analysis/piper_task_prompts_objects_20261106/summary.json`：完整统计、原始角色值、前五及window加权前五。
- `task_table.csv`：可直接用Excel查看的同表。
- `fresh_clutter_categories.csv`：103类干扰资产的完整频次和路径。
- `episode_scene_evidence.json`：2988条训练记录的prompt、scene文件及episode key，便于逐条复查。
- `analyze.py`：只读manifest和JSON元数据，不解码视频、不改数据、不占GPU。

验证：manifest与实际midtrain合同hash相同；Piper9566/train与补采2000、1602/train计数一致；ID唯一；全部2988 scene episode key存在；11任务资产款式数与角色去重结果断言通过。未对所有103类资产做视觉语义归并，也未逐帧验证可见性；出现次数表示scene_info记录存在。
