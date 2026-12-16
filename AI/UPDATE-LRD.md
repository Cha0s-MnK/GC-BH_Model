# GC-BH_Model · 第二阶段更新

基于已测试的 ZIP 源码和第二阶段后处理，终点 z = 1.99。保留现有物理参数与两套光度口径。本次整理未重新演化全部 1,970 棵树。

| 位置 | 主要变化 |
|---|---|
| src/main.py、config.py | 修正逐星团 Sérsic 抽样，向量化 Schechter 累积分布，按 halo 固定随机序列，支持先回放高红移再延伸。 |
| src/evo.py、sms.py | 跟踪 SMS 形成、风损失、入核、坍缩与 BH 接续。普通恒星、存活 SMS 和 BH 分账。外来沉积到合并时才生效，按当时可用轨道和沉积状态取样。 |
| src/run.py | 支持节点导出、完整 SMS 诊断、中央事件与运行元数据。GCBH_NODES、GCBH_GAS_VETO 仅在值为 1 时开启。优先读取 fixed_trees 与 TNG50 快照表，兼容旧文件名。 |
| src/sample_trees.py、Kong+2027b 的 PopulationWeights | 按后代质量分五层抽 24、18、12、6、3 棵，权重为各层 N/n。核对 ID、树文件、模拟、权重和总数。全样本默认单位权重，未提供权重的子集跳过数密度和 LF。 |
| plot/plot_Kong+2027b.py 的 run 和 profiles | 四分量旋转曲线及 NFW 独立积分核对、UV 孔径、宿主分布、并合史、活动 BH 数密度和 LF。导出逐 halo 贡献，重建吸积时间窗。原总速度已含 DM，本次增加显式校验。 |
| data/lrd、Kong+2027b 的 catalog | 汇总 9 篇工作共 81 个观测点，保留来源、红移、误差界及上限。附 BC03、滤光片和参考结果。 |
| Kong+2027b 的 lrd | 从第二阶段事件表重算分箱和场星贡献，绘制七页观测对比及场星图。Full 和 YSC + EMS + BH 分别选源。 |

## 使用

轻量包合并到仓库根目录，保留既有数据、FSPS 和其他脚本。完整包可单独解压。使用 Python 3.12，在根目录执行。前两条适用于两个包。

```bash
python -m pip install -r src/requirements-lrd.txt
python plot/plot_Kong+2027b.py --suite lrd --input-dir data/lrd/reference --plot-dir _plots_LRD
# 以下使用完整包
python src/tests/smoke_lrd.py
python plot/plot_Kong+2027b.py --suite lrd --plot-dir _plots_reduced
python plot/plot_Kong+2027b.py --out_dir data/lrd/kong_run --weights data/lrd/reference/weights.csv --plot-dir _plots_Kong
python plot/plot_Kong+2027b.py --suite profiles --input-dir _plots_Kong --plot-dir _diagnostics
```

## 重新运行 63 棵树

以下为独立重跑示例。sample_trees 要求新的输出目录。换用自己的样本时，请同时替换对应的树与权重。全样本去掉抽样步骤、--tree-dir 和 --weights。

```bash
python src/sample_trees.py --output _sample63
GCBH_REPLAY_Z=4 GCBH_NODES=1 GCBH_GAS_VETO=0 \
python src/run.py --seed 1212 --tree-dir _sample63 --output _run63 --N_S 2 --p2 7 --SMS \
  --Eddington-mode episodic --Eddington 2 --accretion-time 0.01 \
  --main_jobs 2 --satellite_jobs 1 --out_z 10,9,8,7,6,5,4,3,0 --final_z 1.99
python plot/plot_Kong+2027b.py --out_dir _run63 --tree-dir _sample63 --weights _sample63/weights.csv --plot-dir _plots_new
```

## 验证与边界

- 8 棵小树到 z = 1.99，共 509 个星团，数量闭合。重建的 63 棵树清单和权重与原文件一致，权重和为 1,970。抽样统计只代表所选后代母样本，主分支活动量与所有星系的 LRD 丰度须分开解释。
- 63 棵树使用已有输出复绘。7 张 Kong 数值表和 6 张 LRD 表与参考结果数值一致。最佳候选 halo 17，15,420 个速度点的 NFW 最大相对误差为 9.3 × 10⁻¹³。
- QSO1 图采用 Sérsic n = 2.2，演化用 n = 2。默认 BC03 1450 Å，超出金属丰度表时截至边界并警告。可用 --uv-library fsps 切回仓库原三套表，需保留 FSPS/。
- Kong 可读取新演化输出。LRD 图默认从历史测光事件重算汇总表，也可以指定现有汇总表。新物理模型还需重新生成恒星历史、合成测光、选源及稀有分支输入。此次未集成这段上游流程。未重测三份旧绘图脚本和可选 FSPS 路径。

## 仓库同步

将运行示例和口径写入根 README，合并依赖清单并保留 src/tests/。建议在 .gitignore 排除 _scratch/、_sample63/、_run63/、_plots*/、_reduced/ 和 __pycache__/。固定树、events/ 与 kong_run/ 建议独立存放，提交前核对数据分发许可。勿用整个目录替换已有 data/。
