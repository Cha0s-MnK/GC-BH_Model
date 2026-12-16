# 项目约定

更新于 2026-12-16。

## 科学问题

从暗物质并合树出发，模拟星团形成、轨道衰减、解体、核星团组装和黑洞增长。用 A2744-QSO1 的有符号速度与 UV 约束检验 NSC + BH 模型。LRD 研究优先检验数密度随红移的演化，探索年轻星团贡献蓝端、碰撞产物贡献红端的假设。高光度尾部暂列次要目标。

## 物理与统计约定

- 运行基线见 [STATE](STATE.md)。改变物理假设或参数时记录理由、适用范围与受影响的结果。避免引入额外自由参数。
- 恒星、存活的碰撞产物和 BH 分账，坍缩只转换一次。区分预计坍缩时刻与实际入核事件，区分 1 pc 汇点和 6 pc 测量孔径。
- 吸积对照使用相同初始样本。合并前各分支独立计数，先按当前宿主合光。报告体积、抽样权重、红移覆盖与选择条件。单独标明本征光度、合成测光和观测选源。
- 保留原始观测、来源和历史结果。变更形成或演化后使用新的输出目录，禁止将旧表标为新模型结果。

## 每次提交的交接要求

1. 在 `main` 同步远端并检查工作区，保留用户未提交的修改。根目录只保留 [导航](INDEX.md) 中的六个目录和 README.md。
2. 修改相关代码和测试。更新脚本路径、命令和依赖，避免提交缓存、编译产物或大型模拟输出。
3. 同一次提交更新 AI/INDEX.md、AI/PROJ.md 和 AI/STATE.md。导航和约定未变时记录复核日期与范围。所有新功能都用中文写入 STATE，说明默认行为、启用方式、科学影响、是否需重跑、验证结果和限制。保留有用的历史记录。
4. 从仓库根目录执行相关测试，核对暂存差异和链接，验证推送后的远端版本。未运行的检查要说明原因。

## 最小验证

安装 `src/requirements-lrd.txt` 和 pytest 后执行以下命令。编译共享库后可同时验证加速路径。

```bash
gcc -O3 -ffp-contract=off -shared -fPIC src/winds.c -lm -o src/winds.so
python src/tests/test_paired.py
python -m pytest -q src/tests/test_sms_threshold.py src/tests/test_qso1.py
```

完整测试 `python src/tests/smoke_lrd.py` 需要另备匹配的 `data/target_manifest_dark.csv`、`data/fixed_trees/` 及其中的索引。配对实验另用仓库上一级的输入，详见 [PAIRED](PAIRED.md)。
