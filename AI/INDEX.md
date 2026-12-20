# GC-BH_Model 导航

更新于 2026-12-20。开发和发布统一使用 `main`。

| 想了解什么 | 从哪里开始 |
|---|---|
| 本次变了什么、哪些结果要重跑、当前基线 | [STATE.md](STATE.md) |
| 研究目标、物理约定、提交和交接要求 | [PROJ.md](PROJ.md) |
| 安装、命令行和输出 | [README](../README.md) |
| 目录和并合树准备、质量函数 | [dl](../dl/) · [HMF](../HMF/) |
| 形成、演化、分支合并、前身星 | [main.py](../src/main.py) · [evo.py](../src/evo.py) · [run.py](../src/run.py) · [sms.py](../src/sms.py) |
| 随机种子、完整 SMS 输出与默认 C 加速 | [运行选项](STATE.md#加速与复现) · [C 实现](../src/winds.c) · [验证](../src/tests/test_evolution.py) |
| 验证 | [测试](../src/tests/) |

维护者先读 STATE 和 PROJ。每次提交同步更新这三份中文文档，旧运行说明只用于复现历史结果。
