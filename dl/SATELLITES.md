# Satellite 的形成与宿主历史

两个模型的生产流程都自动计算完整 SubLink 历史，并在每条分支上先运行 despike，再做质量单调化。无需选择 satellite 模式。历史九列文件不能恢复真实的 descendant 链，必须从原始 HDF5 重新转换。不要把旧输出和新树混用。

## 同一棵树在两个问题上的用法

**何时触发形成或吸积**　先执行各数据集原有的分辨率和 first progenitor 条件，再按 MainLeafProgenitorID 分支，按快照由早到晚排序。参照[Chen 的公开实现](https://github.com/ybillchen/GC_formation_model/blob/2348fa167029c1190de2a9e9d42acb3c4747eb97/GC_formation_model/form.py#L272-L345)，对三个相邻的合格节点检查质量。若窗口内最大质量超过 10¹⁰ M☉ 且超过最小质量的十倍，跳过中间节点。首尾节点不参与剔除，所有窗口读取未经修改的质量。这里沿用本项目浮点质量和分辨率下限。这个判据可能同时过滤真实的快速变化，无法鉴别每个异常的物理起因。

其余节点按历史峰值单调筛选。每个保留节点的 first progenitor 重接到上一保留节点。GC formation 和 episodic BH accretion 都使用这份九列 .dat。峰下回升不额外触发。每条分支单独处理，不能跨分支做窗口过滤。

**GC 现在属于谁**　原始节点全部存入 fixed_trees/history/*.npz。包含被 despike 剔除的节点、质量下降期和低分辨率的过渡节点。宿主按原始 descendant 链转移，在接收分支首次接收该对象的快照生效。若合并晚于停止红移，GC 留在原分支。真实链接错误会报错。推进轨道时使用剔除异常值后的历史质量峰值和原始 spin。没有增加气体抑制、恒星剥离或额外的回升触发。

## 输出与检查

- 数据目录要一起保留 .dat、history 子目录和 id_lookup_large_dark.csv。历史文件保存配对 .dat 的 SHA-256，运行时检查。只拷贝 .dat 会报错。
- nodes.csv 自动导出截止红移范围内达到该数据集分辨率的节点。mh 是瞬时 SubhaloMass，mpeak 为排除异常点的历史峰值。despiked 表示窗口命中，formation_node 表示被形成树保留，实际出生事件请查 allcat 或 sms_birth.csv。
- 非形成节点沿用最近一次该分支已建模的恒星质量、金属丰度、气体和尺寸。尚无锚点时保留缺失值。DMO 树没有直接测得这些重子量。satellite 由当时的 SubfindID 和 GroupFirstSub 判断。位置单位为 ckpc/h。
- --satellite_jobs 只控制并行数。--ex-situ 只控制合并后轨道的放置方式。二者都不影响宿主选择。

## Virial 目录的离线更新

对于已有的 TNG50 或多盒 Virial 数据集，使用原始 500 个 DM 粒子门槛。保留原始 target_manifest_dark.csv 和 fixed_trees/id_lookup_large_dark.csv 的成员、编号与模拟盒。新输入放在平级的 fixed_trees_despiked，原数据不动。目标目录存在时会停止。

```bash
DATA=/lingshan/disk3/czkong/TNG50+100+300-1-Dark_Virial
python dl/rebuild_virial.py --data_dir "$DATA"
```

运行模型时在原命令中改用 `--tree-dir "$DATA/fixed_trees_despiked"`，并指定新输出目录。每个模拟盒需有对应的 snaps2redshifts_*.txt、sublink_full_dark 中的完整 HDF5。该入口要求 Virial 原始的 500 个 DM 粒子选择。对已指定其他质量下限的样本，使用原构建器。

## 其余数据集

- 标准 TNG50+100 工作流保留原质量或等效粒子数条件。沿用原有 --min_mass 和 --min_particle，重新执行 [下载说明](download.md) 的第三步，指定全新的 --out_dir。用该输出下的 fixed_trees。
- MinHalo12 三组分辨率试验仍由 dl/5_build_minhalo12_virial.py 构建，沿用实际 DM 粒子数或对应的质量门槛。运行前如需保留旧树，先单独备份。新版本直接验证 HDF5 与新树，旧版单调树不能作为逐字节基准。
- src/sample_trees.py 会一并复制抽样对象的完整历史。默认 data/fixed_trees 也必须是已转换的输入。
