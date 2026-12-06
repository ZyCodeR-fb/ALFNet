# PatchSTG 加梯度裁剪重训：测试结果（2026-12-03）

**来源**
- 训练计划 `67b3e9d8`：14次运行，只用训练集和验证集。
- 测试计划 `52414cb9`：15次评估，由 `scripts/test_patchstg_clip_20261203.py` 执行。
  - 12个主实验权重，沿用 `test_seeds_20261106` 的测试流程。
  - 3个长时域权重，沿用 `eval_metrla_horizons` 的配对测试流程。
- 汇总：本目录的 `summarize.py`。它只读取已保存的结果，不运行模型，也不打开数据集。

**完整性**
- 15次评估全部通过。测试前的验证回放都与训练时的表格完全一致，最大差为0。
- 三个长时域结果与 `cf13502e` 中旧 PatchSTG 的测试起点、调度、样本数和输入/目标哈希逐项一致。
- 汇总脚本用旧数据重算第一名格数，结果为121/132，与冻结的 `seeds_overview_20261110b` 一致。

**口径**
- 论文比较11个方法，不含 UIGNN。主表为测试集三种子（32/42/52）均值。
- “第一”指 ALFNet 的均值严格低于全部11个方法的均值。

## 1. 主实验（一小时，测试集，三种子均值）

| 数据集 | ALFNet 第一的格数（旧→新） | PatchSTG 新赢的格子 |
|---|---|---|
| METR-LA | 33 → 33 | 无 |
| PEMS-BAY | 28 → 30 | 无。旧 PatchSTG 赢的 Steady MAPE 和 Outage MAE 已收回 |
| PEMS04 | 30 → **25** | Steady RMSE（-0.05%）；Fault MAE、RMSE（-2.1%、-2.0%）；Outage MAE、RMSE、MAPE（-25.2%、-22.3%、-34.3%） |
| PEMS08 | 30 → 30 | 无 |

- 合计从121/132降到118/132，PEMS04 低于27/33。
- 括号中的百分比为 ALFNet 相对 PatchSTG 新均值的差距，负数表示 ALFNet 落后。
- LifeAvg 三项指标在四个数据集上仍然都是 ALFNet 最低。MAE 降幅仍为5.59%–14.95%，因为最强基线没有变化。
- PatchSTG 新的 LifeAvg MAE：METR-LA 4.972±0.210（旧5.310），PEMS-BAY 3.205（旧3.223），PEMS04 49.030（旧48.713），PEMS08 46.761（旧45.351）。

**论文中受影响的论断**（行号对应 `drafts/manuscript_v6_cn.md`）

| 位置 | 原论断 | 新结果 |
|---|---|---|
| 引言 l.29，4.2节 l.278，结论 l.410 | Join 与 Fault 三项指标在四个数据集上均最低 | Join 仍然成立。Fault 在 PEMS04 的 MAE 和 RMSE 上 ALFNet 排第二 |
| l.278 | Fault MAE 低4.57%–15.02% | METR-LA 4.29%，PEMS-BAY 10.90%，PEMS04 -2.09%，PEMS08 13.14% |
| l.278 | Steady MAE 与 RMSE 四个数据集均最低，MAE 低0.34%–4.32% | MAE 仍最低，降幅为0.53%–4.30%；PEMS04 Steady RMSE 排第二（-0.05%） |
| l.278 | 每类场景均位列前两名 | 仍然成立 |
| l.282 | METR-LA 的 Steady 与 Fault 最强方法是 STBP | 两者都变为 PatchSTG |
| 引言 l.29，l.302 | 每个阶段的 RMSE 都最低 | PEMS04 Outage RMSE 不再最低 |
| l.302 | METR-LA 与 PEMS08 六个阶段的 MAE 和 MAPE 均最低 | 仍然成立 |
| l.306 | Onset 与 Decay 三项指标全部最低，MAE 降幅4.59%–7.29%、4.40%–11.38% | 仍然全部最低；MAE 降幅变为2.85%–9.99%、0.31%–11.69% |
| l.306 | Outage RMSE 四个数据集均最低（2.29%–18.08%）；METR-LA、PEMS08 的 MAE 降幅为16.75%、17.86% | PEMS04 不再最低；METR-LA、PEMS08 的 MAE 降幅变为2.49%、13.53% |
| 引言第三段 | 由 `check_intro_baseline_tradeoff.py` 核对的区间 | Steady 最强基线有变化，需要重算 |
| 表1、表2、A1–A5 | PatchSTG 行和标记 | 需要重新生成 |

## 2. 长时域（METR-LA，种子32，6,342个配对起点）

| 时域 | PatchSTG 全窗口 LifeAvg MAE（旧→新） | ALFNet | 最强基线 | ALFNet 降幅（旧→新） | ALFNet 第一的格数 |
|---|---|---|---|---|---|
| 1小时 | 5.642 → 4.857 | 3.909 | MoGERNN | 15.21% → 15.21% | 33/33（不变） |
| 2小时 | 5.266 → 5.025 | 4.280 | Merlin → **PatchSTG** | 18.06% → 14.82% | 29/33（不变） |
| 4小时 | 4.970 → 5.133 | 4.484 | PatchSTG | 9.79% → 12.65% | 18/33（不变） |

- 新增两个时域合计仍为47/66。
- **导师的第一个问题已解决**：PatchSTG 的 LifeAvg MAE 现在随时域加长而上升（4.857、5.025、5.133）。
- **仍需注意**：PatchSTG 的 Fault 全窗口 MAE 仍随时域略降（4.114、3.978、3.837），Steady 为3.652、3.792、3.784。
  - 四小时模型前12步的 Fault 误差（约3.6到3.9）低于一小时模型。
  - 一小时模型来自种子32，其验证 LifeAvg MAE 为5.207，而种子42、52为4.972、4.784，可见种子32是三次中较弱的一次。
  - 长时域实验只有一个种子，因此这只能解释为种子波动，属于推断，不是已验证的结论。
- **导师的第二个问题仍然存在**：四小时 Steady、Fault 的 MAE 都是 PatchSTG 最低。
  - Steady：ALFNet 4.113，PatchSTG 3.784；Fault：ALFNet 4.204，PatchSTG 3.837。
  - 四小时模型逐步计算时，ALFNet 只在 Steady 的第1到3步领先，Fault 一步都没有领先；LifeAvg 在48步全部领先。
- 需要更新：l.290 和 l.292 的数字、表A9和表A10、图3。图3交由 Codex 重画。

## 3. 4.5、4.6、4.8节的代表基线（验证集，种子32）

时空主干组按种子32验证集 LifeAvg MAE 选出的代表基线有变化：

| 数据集 | 旧代表 | 新代表 |
|---|---|---|
| METR-LA | STGCN（5.269） | PatchSTG（5.207） |
| PEMS-BAY | STGCN（3.400） | PatchSTG（3.362） |
| PEMS04 | PatchSTG 旧权重（44.094） | STID（44.152），新 PatchSTG 为45.610 |
| PEMS08 | PatchSTG 旧权重 | PatchSTG 新权重（38.491） |

图5、图6及4.8节的配对干预分析需要对这一组重新运行。这些分析只用验证集。

## 文件

- `overview_patchstg_clip5.json`：按旧汇总规则（12个方法，含 UIGNN）计算的新旧第一名格数，并汇总每个数据集中 ALFNet 胜过 PatchSTG 的格数，以及长时域结果。
- `cells_patchstg_clip5.csv`：逐格数值，包括新旧 PatchSTG 和 ALFNet。
- `full_window.csv`、`lead_mae.csv`：与 `results_horizons_20261128` 同格式，PatchSTG 换为新结果。
