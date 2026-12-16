# GC-BH_Model 导航

更新于 2026-12-16。开发和发布统一使用 `main`。

| 想了解什么 | 从哪里开始 |
|---|---|
| 本次变了什么、哪些结果要重跑、当前基线 | [STATE.md](STATE.md) |
| 研究目标、物理约定、提交和交接要求 | [PROJ.md](PROJ.md) |
| 安装、命令行和输出 | [README](../README.md) · [依赖](../src/requirements-lrd.txt) |
| 目录和并合树准备、质量函数 | [dl](../dl/) · [HMF](../HMF/) |
| 形成、演化、分支合并、前身星 | [main.py](../src/main.py) · [evo.py](../src/evo.py) · [run.py](../src/run.py) · [sms.py](../src/sms.py) |
| 吸积对照实验 | [说明](PAIRED.md) · [运行](../src/runpair.sh) · [复现](../src/reproduce.sh) · [汇总](../plot/compare.py) · [诊断](../plot/diagnostic.py) |
| LRD 观测与历史测光 | [数据](../data/lrd/README.md) · [历史流程](UPDATE-LRD.md) · [绘图](../plot/plot_LRD.py) |
| QSO1 候选和旋转曲线 | [筛选](../plot/scan_qso1.py) · [比较](../plot/rotation_qso1.py) |
| 验证与历史命令 | [测试](../src/tests/) · [旧命令](history.md) |

维护者先读 STATE 和 PROJ。每次提交同步更新这三份中文文档，旧运行说明只用于复现历史结果。
