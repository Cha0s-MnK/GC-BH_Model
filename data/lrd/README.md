# LRD 数据

- obs.csv 可用 python plot/plot_Kong+2027b.py --suite catalog 重建，默认写入绘图输出目录。编辑源表或脚本内的文献数值。source 记录 arXiv 编号及表图位置，Greene25 为图上读数。UV 18 点、光学 19 点、bolometric 27 点、BHMF 11 点、数密度 6 点。
- zl、zh 为红移边界。x 分别为 AB 星等、log10(L / erg s⁻¹)、log10(M / Msun) 或红移。phi 是线性共动密度，单位 cMpc⁻³，光度函数与质量函数另按每 mag 或每 dex 计。low、high 是绝对边界，limit 标记上限。不同选源和 bolometric correction 不可直接混合拟合。
- bc03.csv 为 BAGPIPES BC03/MILES 1450 Å 单位初始质量标定。filters/ 为合成测光透射曲线，fields.csv、qso.csv 为场深与目标测光输入。
- reference/ 为轻量复绘表。model.csv 中 Full 包括场星、全部星团来源恒星、EMS 及核 BH。YSC 仅保留年龄小于 10 Myr 的星团恒星并加入 EMS 和核 BH，按新光度重新选源。MPB 单列主分支。proxy 为 5 λLλ(5100 Å)。se 仅反映分层抽样误差。
- 完整包的 events/ 包含 5500 Å 场星表 events.csv.gz、5100 Å 光度函数表 opt.csv.gz、主分支贡献 contributions.csv、筛选各步的宿主贡献 funnel_hosts.csv 和单独核算的 rare.csv。事件权重及 funnel 数值按每百万 cMpc³ 计。lrd 模式固定使用第二阶段 f_Edd = 2，直接沿用 rare.csv，不重跑稀有分支。
- 完整包的 kong_run/ 只保留原 63 棵树绘图所需文件，已清除原机器树目录。它不能用于恢复模拟。以 AI/UPDATE-LRD.md 为运行说明。

## Kong+2027b 绘图入口

所有命令从仓库根目录执行。安装 src/requirements-lrd.txt。每个模式可以用 --plot-dir 指定独立输出目录。历史输入为解压后的目录，脚本不下载数据。无参数时复绘 paper 和 lrd，默认输出到 _plots_Kong+2027b/reference。下列命令按需要选用。

```bash
p=plot/plot_Kong+2027b.py
python "$p"
python "$p" --suite paper --plot-dir figures
python "$p" --suite lrd --events data/lrd/events --plot-dir _stage2
python "$p" --suite lrd --input-dir data/lrd/reference --plot-dir _frozen
python "$p" --suite catalog --plot-dir _catalog
python "$p" --suite progress --input-dir LRD_results --plot-dir _progress
python "$p" --suite paired --input-dir GC-BH-paired --plot-dir _paired
python "$p" --suite history --input-dir LRD-comparison --plot-dir _history
python "$p" --out_dir data/lrd/kong_run --weights data/lrd/reference/weights.csv --catalogue-root LRD-comparison/data --tree-dir LRD-comparison/data/fixed_trees --plot-dir _run
python "$p" --suite profiles --input-dir _run --plot-dir _profiles
```

| 模式 | 输入、处理与输出 |
|---|---|
| paper | tide/ 汇总表。三张论文图包括 Fig.03_LRD_LF.pdf 的两个 UV、光学和总光度函数面板。使用独立选源的 Full 与 YSC + EMS + BH。 |
| lrd | events/ 历史测光事件，重建观测表、加权分箱、贡献和抽样误差，输出 tables/、七页 LRD-observations.pdf 与 Field-stars.pdf。--input-dir 可指定已经汇总的目录。--obs 可替换这一组的观测表。 |
| catalog | 使用原始观测表和文献数据生成 obs.csv。 |
| progress | LRD_results.zip 的 5,807 棵树实验。使用 inventory.csv、birth.npz、intervals.npz 和 phot256.npz。加 --recompute 从 bands.npz 重算每段 256 点的测光。--ssp-fits 指定原始 BAGPIPES bc03_miles_stellar_grids.fits 可重建波段表。输出六页 LRD_progress.pdf 和四份 CSV。保留 3 Myr、6000 K、提前入核终止辐射、无 BH 和无场星的历史假设。 |
| paired | GC-BH-paired.zip 的历史输出，重建分支光度、comparison.png、threshold.png、EMS_hosts.pdf 和 UV 统计。仅重放旧数据，现行演化仍只允许核吸积。也能用 EMS_hosts.zip 的 abundance.csv 单独复绘宿主图。 |
| history | LRD-comparison.zip 中 results、obs、compare 和 stage2 目录，复绘场星时序、调查计数、稀有事件、Hα 等效宽度实验及 Fig.06_shell_LF.pdf。壳层图同时使用仓库中对应的历史 contributions.csv 和 weights.csv。 |
| run | --out_dir 指定模型输出。保留 --population-only、--rotation-only 和 --uv-library。--catalogue-root 可指定含 target_manifest_dark.csv 和 targets_z0_dark.json 的目录。所用目录须与树和权重匹配。示例为历史 63 棵树，统计采用 TNG50 母样本。 |
| profiles | 使用 run 的 allprofiles.npz、scores.csv 和 background.csv。生成 Fig.07_kinematics.pdf、Fig.08_DM.pdf 与 rankings/ 的有符号候选比较。--halo 可选择暗物质诊断目标。 |

各历史模式独立于新模拟。新参数下必须重新生成星族、分支和测光输入才能进行对应的选源比较。不能把历史汇总表直接标为新模型结果。
