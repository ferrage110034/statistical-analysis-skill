---
name: statistical-analysis-interpreter
description: >
  Performs rigorous statistical analysis and result interpretation on research
  tables: descriptive statistics with 95% confidence intervals, assumption
  diagnostics (normality evidence, IQR outliers), evidence-based test selection
  (t-test / Mann-Whitney U / one-way ANOVA / Kruskal-Wallis), effect sizes
  (Cohen's d, eta-squared, epsilon-squared, rank-biserial r, Cramer's V) and a
  plain-language interpretation that separates statistical significance from
  practical importance. Every number is computed from the actual input and
  written to an auditable result.json plus a per-step audit log. Use when a
  challenge supplies a data table and requires descriptive/inferential statistics
  with effect sizes, confidence intervals and verifiable evidence.
---

# 统计分析与结果解读 Skill

## 用途

把一个"有组别、有数值"的科研数据表，变成一份可复核的统计分析结论：
描述统计（含 95% 置信区间）→ 假设诊断 → 依证据选检验 → 效应量 → 科学解读，
全程落盘，每一步都能被别人逐条复算。

一句话：**给结果，也给计算依据；把"显著"和"重要"分开说清楚。**

## 适用条件

- 输入是结构化表格（CSV / TSV / Excel / JSON），并附一份数据字典。
- 数据里存在一个低基数分组变量（2–10 个水平、每组 ≥5 行），用于组间比较；
  或至少存在连续数值字段与分类字段，用于描述统计与关联分析。
- 需要的是描述统计、组间比较、关联强度及其不确定性，而非预测建模。

## 不适用情况

- 没有可用的分组变量：Skill 不会强行把两个不同量纲的数值列做 t 检验，
  而是明确报告 `no_grouping_variable` 并只输出描述统计与假设诊断。
- 时间序列、纵向重复测量、生存分析、因果推断、机器学习调参：不在本 Skill 范围。
- 需要交互式可视化或多重插补的场景：本 Skill 只做确定性计算与文本报告。

## 调用方式

平台在运行期把输入放在 `/input/case.json`。推荐一条命令直接跑：

```
python scripts/stat_analysis.py \
  --case <case.json 路径> \
  --out  <输出目录>
```

脚本会从 `case.json` 读取 `case_id`、`data`、`dictionary` 与 `output_contract`；
`data`/`dictionary` 为相对路径时按 `case.json` 所在目录解析。需要覆盖时再显式传参：

```
python scripts/stat_analysis.py \
  --input      <数据表路径> \
  --dictionary <数据字典路径> \
  --config     <规则配置路径，可选；默认用 scripts/config.yaml> \
  --out        <输出目录> \
  --case-id    <案例标识> \
  --contract   <case.json，可选>
```

运行后产出（全部位于 `--out`）：

| 文件 | 说明 |
|------|------|
| `result.json` | 结构化主结果：case_id、输入标识、描述统计、假设诊断、方法选择、检验结果、效应量、不确定性、审计轨迹 |
| `diagnostics/<case>_assumptions.json` | 假设诊断明细与选检验的依据 |
| `interpretation/<case>_interpretation.md` | 面向科研人员的解读（六节：描述、假设、推断、效应量、解读、局限） |
| `audit/<case>_audit.jsonl` | 逐步骤审计日志（时间戳 + 动作 + 输入输出摘要），可逐条复算 |
| `report.md` | 紧凑版汇总报告，数字与上述 JSON 同源 |

## 关键流程

1. **读取与校验**：读表、读字典、读配置；记录行数、列名、字典覆盖情况。
   **同时读取平台下发的 `case.json`**：`response`/`factor` 决定主分析设计，
   `output_contract` 决定 `result.json` 必须包含哪些顶层字段。脚本会把契约声明的字段
   逐项对照结果，实算 `all_present`，并写入 `output_contract.present_fields` /
   `missing_fields`；无法产生的字段保留为显式 `null` 并如实列出，不自证。
   **字典按列名解析**，不是只读前两列：`语义`、`单位`、`合法取值范围`、
   `是否允许为 0`、`缺失编码`、`主键`、`检出限` 等列都会被识别并生效。
   未识别的列逐字保留在 `extra_columns` 下，不丢信息。
2. **描述统计**：每个数值字段给出 n / 缺失数与缺失率 / 均值 / 中位数 / SD /
   IQR / 偏度 / 峰度 / 95% CI；分类字段给出频数与类别数。
3. **假设诊断**：
   - **正态性分两层报告**。组间检验（t / ANOVA / Kruskal-Wallis）假定的是
     **组内**正态，不是合并样本的正态。三组各 10 行、组间相距 100 个标准差时，
     合并分布几乎必然非正态（峰度有理论下限 −1.5 / −2），按合并分布判定会把
     完全正常的实验数据误判为要用秩检验。因此本 Skill 同时给出
     `pooled_is_normal` 与 `within_groups`（逐因子、逐组），**选方法时以组内
     判定为准**，并写明用的是什么证据。
   - 无 SciPy 时标注 `skipped`，改用偏度/峰度启发式 **加分割点检测**：
     等权多峰分布的偏度近 0、峰度受 −1.5/−2 下界约束，单靠矩检验看不出来，
     所以额外检查排序后是否存在大间隙。该启发式不冒充 Shapiro-Wilk。
   - 分割点检测要求间隙同时满足两个条件：远大于相邻点间距（`>8×` 中位间距，
     排除普通抽样抖动），且**不小于该组标准差的 0.35 倍**。第二个条件是必需的：
     数据若被强烈舍入（如只存 2 位小数），相邻点间距极小，一个只占 0.17 个 SD
     的台阶也会被误判成"第二个峰"，从而把单峰偏态组错判为非正态。真正的双峰
     之间是凹谷，量级与 SD 相当（实测真实间隙约 1.6 SD，舍入假间隙 0.17 SD）。
   - **物理上不可能的值（超出字典声明范围）在每一个消费响应列的环节都被排除**，
     不只是描述统计：分组比较数组、组内正态性判定同样应用该掩码。否则一个
     `9999` 会把某组均值从 ~13 拉到 ~539，并把该组染成非正态，进而错误地
     改成秩检验。
   - **离群点优先用字典声明的物理上下限**（`physical_limits` / `bounds` /
     `min`+`max`）。IQR 1.5× 只在字典没给范围时使用，并标注
     `IQR 1.5x (no dictionary limits)`。字典声明 `allow_zero: false` 时，
     真值 0 单独计为 `zero_not_allowed_count`，不与缺失混同。
4. **选检验（依证据）**：
   - 2 组 + 组内近正态 → 独立样本 t 检验（**Welch**，方差不齐时自动调整自由度）
   - 2 组 + 非正态 → Mann-Whitney U（含结校正与连续性校正）
   - ≥3 组 + 组内近正态 **且方差齐性通过** → 单因素方差分析（ANOVA）
   - ≥3 组 + 上述任一不通过 → Kruskal-Wallis（含结校正）

   方差齐性门槛是**按族区分的**，这是关键：两组用的是 Welch t，它本就不假设
   方差齐性（只调整 df），因此两组分支**只由正态性决定**；把 Levene 当成两组的
   硬门槛会扔掉一个合法且更有功效的检验。≥3 组的合并方差 ANOVA 才真的要求
   方差齐性，故那里 Levene 仍是硬门槛。选择依据写入 `method_selection`，
   包含正态性证据来源与方差处理方式。
5. **多重比较**：表里所有合格因子构成**一个检验族**，统一做 Holm-Bonferroni
   校正。主分析因子按**列序**取第一个合格因子（确定性、可复核），其余因子
   全部在 `family` 里报告。不按“水平数最少”选主因子——那会让 2 水平的协变量
   顶替 3 水平的真实处理因素，把零对比当成结论。
6. **效应量**：Cohen's d（95% CI 用 t 临界值而非 z）、η²（ANOVA）、
   ε²（Kruskal-Wallis）、rank-biserial r（用**有向** U1，可正可负）、
   Cramér's V（仅当两列都**不是**候选因子时报告，并注明 `between` 列对）。
7. **解读**：按显著性分支生成解读，强调"显著 ≠ 重要"、置信区间含义、
   多重比较风险与因果限制。
8. **落盘**：`result.json` + 诊断 + 解读 + 审计日志 + 汇总报告。

## 数值实现说明（可核验）

- 全部核心统计量为纯 NumPy 实现，不依赖 SciPy；SciPy 存在时仅用于
  Shapiro-Wilk 正态性检验。
- 正态分位数用 erf-基 CDF 的二分求解（z(0.975)=1.9600，z(0.995)=2.5758）。
- **t 分布 CDF 用不完全贝塔函数精确计算**，t 临界值对精确 CDF 求根
  （t(0.975, df=1)=12.706、df=5=2.571、df=10=2.228、df=30=2.042）。
  早期版本用 √(df/(df−2)) 缩放后套正态分布，df 小时会低估尾部，
  把不显著结果算成"p<0.05"。
- 卡方尾概率用正则化上不完全伽马函数（Kruskal-Wallis 常在 df=2，
  立方根近似此时不可靠）；F 尾概率用不完全贝塔函数。
- 偏度用 Fisher-Pearson 校正 G1；峰度为校正 G2（正态 ≈ 0）。
- 结校正：Mann-Whitney 方差项与 Kruskal-Wallis H 都扣除
  Σ(t³−t) 贡献，否则离散或四舍五入数据会得到偏小的 p 值。
- 缺失编码（`-999`、`<LOD` 等）在数值转换**之前**映射为 NaN。
  早期版本先转数值再判缺失，哨兵值 −999 会被当成真实观测进入均值。

## 失败处理

- 文件不存在 / 无法解析 → 非零退出码，`[ERROR]` 输出，不写半成品结果。
- 字典缺失 → 允许继续，但字段语义退化为列名推断，并在报告中标注。
- 空表或全列缺失 → 输出空描述统计并给出 `warning` 状态（`status_reason`
  为 `empty_table` 或 `no_numeric_columns`），不静默跳过。
- 无可用分组变量 → `status=no_grouping_variable`，只做描述与假设诊断。
  每水平不足 5 行、或因子被数值编码、或唯一水平缺失，都会走到这里并写明原因。
- 单元格无法解析为数值 → 计为缺失并计入缺失率，不当作 0。
- 字典给出的范围非法（下限 > 上限）→ 忽略该范围并回退到 IQR，不强行使用。

## 最小调用示例（示意输出，非正式案例结果）

```
$ python scripts/stat_analysis.py --input demo.csv --dictionary data_dictionary.md \
    --config config.yaml --out ./out --case-id demo
[OK] demo: Analysis complete
  设计: 分组变量 `Group`（2 组）→ 响应变量 `Value`
  各组: A(n=5), B(n=20)
  方法: independent_t_test（组内正态，2 组；方差处理: welch）
  t = -30.1..., p<0.001（Holm 校正，检验族 1 项）
  cohens_d = -9.9...
```

> 以上为示例，正式运行以实际输入数据计算出的数字为准。

## 资源清单

- `README.md` — 使用说明、输入输出、关键统计规则、失败处理与限制。
- `scripts/stat_analysis.py` — 主分析脚本（Python 3.9+，依赖 numpy、pandas；scipy 可选）。
- `scripts/config.yaml` — 规则配置：置信水平、α、效应量阈值、缺失编码清单。
- `resources/data_dictionary.md` — 三个数据集（Concrete / Iris / Wine）的字段字典模板，
  含 `单位`、`合法取值范围`、`是否允许为 0` 等列，均会被解析并生效。
- `resources/interpretation_templates.md` — 各类检验与效应量的解读口径。
- `resources/report_template.md` — 质量报告模板。

## 维护信息

- 版本：1.3.0
- 依赖：Python 3.9+、numpy、pandas；scipy 可选（缺失时正态性检验降级并如实标注）
- 随机性：本 Skill 不做随机抽样或模拟，输出对同一输入完全确定
- 许可：仅用于本挑战的固定案例评测