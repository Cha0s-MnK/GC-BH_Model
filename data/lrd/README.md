# LRD 数据

- obs.csv 由 python plot/build_catalog.py 重建，脚本会覆盖该表。编辑源表或脚本内的文献数值。source 记录 arXiv 编号及表图位置，Greene25 为图上读数。UV 18 点、光学 19 点、bolometric 27 点、BHMF 11 点、数密度 6 点。
- zl、zh 为红移边界。x 分别为 AB 星等、log10(L / erg s⁻¹)、log10(M / Msun) 或红移。phi 是线性共动密度，单位 cMpc⁻³，光度函数与质量函数另按每 mag 或每 dex 计。low、high 是绝对边界，limit 标记上限。不同选源和 bolometric correction 不可直接混合拟合。
- bc03.csv 为 BAGPIPES BC03/MILES 1450 Å 单位初始质量标定。filters/ 为合成测光透射曲线，fields.csv、qso.csv 为场深与目标测光输入。
- reference/ 为轻量复绘表。model.csv 中 Full 包括场星、全部星团来源恒星、EMS 及核 BH。YSC 仅保留年龄小于 10 Myr 的星团恒星并加入 EMS 和核 BH，按新光度重新选源。MPB 单列主分支。proxy 为 5 λLλ(5100 Å)。se 仅反映分层抽样误差。
- 完整包的 events/ 包含 5500 Å 场星表 events.csv.gz、5100 Å 光度函数表 opt.csv.gz、主分支贡献 contributions.csv、筛选各步的宿主贡献 funnel_hosts.csv 和单独核算的 rare.csv。事件权重及 funnel 数值按每百万 cMpc³ 计。reduce_LRD 固定使用第二阶段 f_Edd = 2，直接沿用 rare.csv，不重跑稀有分支。
- 完整包的 kong_run/ 只保留原 63 棵树绘图所需文件，已清除原机器树目录。它不能用于恢复模拟。以仓库根目录 UPDATE-LRD.md 为运行说明。
