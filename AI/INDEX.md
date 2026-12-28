# GC-BH_Model 导航

2026-12-28 · 宿主历史、despike、离线转换及迁移命令见 [satellite 说明](../dl/SATELLITES.md)。

2026-12-24 · 使用 --SMS 时自动输出 nodes.csv，新增 descendant 列（整数子晕编号，-1 表示无后继）。保留原始形成质量、寿命、入核、轨道、分支及总光度，不放大 EMS。删除两个温度选项与 intrinsic_continua.npz。光谱与质量重分配在 GC-SMS_LRD 完成。旧历史可结合原并合树使用，无需仅为温度重跑。已检查 SMS 接口和质量边界，未运行新模拟。下文连续谱说明为历史行为。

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
