# 统计分析与结果解读 Skill（statistical-analysis-interpreter）

版本：1.3.0  
依赖：Python 3.9+、numpy、pandas；scipy 可选（缺失时正态性改用启发式并明确标注）  
入口：`SKILL.md`；主脚本：`scripts/stat_analysis.py`

## 它解决什么问题

科研数据常常不是干净的实验表，而是带缺失编码、离群点、重复记录、编码型分组列和数据库导出的汇总表。
这个 Skill 把“有组别、有数值”的表变成一份可复核的统计分析结论：

描述统计（含 95% CI）→ 假设诊断 → 依证据选检验 → 效应量 → 结果解释 → 可复跑证据。

每个数字都来自实际输入，每个清洗动作都写进 `change_log` 和审计日志，不静默删除、不插补、不编造。

## 快速开始

### 1) 直接读平台下发的 case.json（推荐）

平台在运行期把输入放在 `/input/case.json`，本 Skill 会从它读取 `case_id`、数据文件、数据字典和
`output_contract`：

```bash
python scripts/stat_analysis.py \
  --case /input/case.json \
  --out /app/output
```

`case.json` 中的 `data`（或 `dataset.data`）和 `dictionary`（或 `dataset.dictionary`）路径会相对
`case.json` 所在目录解析；也可以显式传 `--input` / `--dictionary` 覆盖。

### 2) 显式传参

```bash
python scripts/stat_analysis.py \
  --input data.csv --dictionary dict.md \
  --config scripts/config.yaml \
  --out ./out --case-id demo \
  --contract case.json
```

### 3) 参数说明

| 参数 | 说明 |
|---|---|
| `--case` | 平台 case.json 路径；省略 `--input`/`--dictionary` 时从它推导 |
| `--input` | 数据表路径（CSV/TSV/Excel/JSON/SQLite `.db`/`.sqlite`） |
| `--dictionary` | 数据字典路径（Markdown 表或 JSON） |
| `--config` | 规则配置；默认用脚本同目录的 `config.yaml` |
| `--out` | 输出目录（会创建） |
| `--case-id` | 案例标识；默认取 case.json 的 `case_id`，否则 `case` |
| `--contract` | 兼容显式传入 case.json；与 `--case` 等价 |
| `--db-table` | SQLite 表名；默认取契约声明的表，否则取最大表 |

## 输入

- **数据表**：至少一个连续数值列，以及（可选）一个 2–10 个水平的分组列。
- **数据字典**：按列名解析 `语义` / `单位` / `合法取值范围` / `是否允许为 0` / `缺失编码` /
  `主键` / `检出限`。未识别的列逐字保留在 `extra_columns`。
- **case.json（平台契约）**：`case_id`、`response`、`factor`、`data`、`dictionary`、
  `output_contract`。契约是权威来源：`result.json` 顶层会包含它声明的每个字段；无法产生的
  字段保留为显式 `null` 并列入 `output_contract.missing_fields`，不自证。

## 输出

全部写入 `--out`：

| 文件 | 内容 |
|---|---|
| `result.json` | 结构化主结果；顶层含 `case_id`、`status`、`descriptive_statistics`、`assumption_diagnostics`、`inferential_statistics`、`effect_sizes`、`uncertainties`、`audit_trail`，以及 `sources`、`evidence`、`change_log`、`main_result`、`notes`、`provenance`、`output_contract` |
| `diagnostics/<case>_assumptions.json` | 假设诊断与选检验依据 |
| `interpretation/<case>_interpretation.md` | 六节解读（描述、假设、推断、效应量、解读、局限） |
| `audit/<case>_audit.jsonl` | 逐步骤审计（时间戳、动作、输入输出摘要） |
| `report.md` | 紧凑汇总报告，数字与 JSON 同源 |

### `result.json` 关键字段

- `sources`：数据表、字典、契约的绝对路径与 SHA-256。
- `evidence`：可复核产物（诊断、解读、审计、报告）的路径。
- `change_log`：缺失码转 NaN、越界值排除、重复记录标记等实际改动及数量。
- `main_result`：主检验方法、统计量、p 值、显著性与主效应量。
- `provenance`：Skill 版本、脚本 SHA-256、Python/numpy/pandas 版本、SciPy 是否可用。
- `output_contract`：`required_fields`、`present_fields`、`missing_fields`、实算的 `all_present`。

## 关键统计规则

1. **描述统计**：n / 缺失数与缺失率 / 均值 / 中位数 / SD / IQR / 分位数 / 偏度 / 峰度 / 均值 95% CI。
2. **缺失**：声明的缺失编码在数值转换前映射为 NaN；不当作 0，不整行静默删除。
3. **异常值**：优先用字典声明的物理范围；只有字典没给范围时才用 IQR 1.5× 并标注。
4. **区间一致**：超出声明范围的读数在描述统计、分组比较数组、组内正态性判定中统一排除。
5. **正态性**：t/ANOVA/Kruskal-Wallis 假定的是**组内**正态；同时报告 `pooled_is_normal`
   与 `within_groups`，选方法以组内为准。无 SciPy 时用偏度/峰度 + 分割点检测（间隙需同时
   大于 8× 相邻间距且 ≥ 0.35 SD），并标注为启发式。
6. **选检验**：
   - 2 组 + 组内近正态 → 独立样本 t 检验（Welch，方差不齐自动调整 df）
   - 2 组 + 非正态 → Mann-Whitney U（结校正 + 连续性校正）
   - ≥3 组 + 组内近正态且方差齐性通过 → 单因素 ANOVA
   - ≥3 组 + 任一条不满足 → Kruskal-Wallis（结校正）
7. **多重比较**：所有合格因子构成一个检验族，统一 Holm-Bonferroni 校正。
8. **效应量**：Cohen's d（95% CI 用 t 临界值）、η²、ε²、rank-biserial r（有向 U1）、
   Cramér's V（仅当两列都不是候选因子）。
9. **解释**：显著 ≠ 重要；不拒绝 ≠ 证明无差异；给出适用边界与不确定性。

## 失败与降级

- 数据文件或字典缺失 → 非零退出码，打印 `[ERROR]`，不写半成品 `result.json`。
- 空表或无可用数值列 → `status=warning`，写明 `status_reason`，仍写出结果与说明。
- 无合格分组变量 → `status=no_grouping_variable`，只做描述统计与假设诊断，不强行做 t 检验。
- 字典范围非法（下限 > 上限）→ 忽略该范围并回退到 IQR。
- 样本量不足、组内方差为零、缺失比例高 → 在 `uncertainties` / `notes` 中明确标注。

## 本地自检

四套回归测试（均针对本提交包）：

- 数值精度 42 项
- 端到端流水线 13 项
- 定向修复 14 项
- 混凝土字典与边界 14 项

另附 `local-eval-skill` 自检（提交前结构/契约/运行期检查）。本包已修复其报告的
`GITHUB_URL.txt` 缺失、未读取 `output_contract`、缺 README 三项，并在 `adapters.json`
配置后通过运行期检查。详见仓库根目录的 `local-eval-report.md`（若存在）。

## 限制

- 不覆盖配对/重复测量、时间序列、生存分析、因果推断、预测建模调参。
- 无 SciPy 时正态性为启发式，不等同于 Shapiro-Wilk。
- 不生成图表文件；`main_result` 与报告给出图表选择建议（分布看直方图、组间比较看箱线图），
  但本包不把图像作为必需产物。
- 效应量置信区间对非参数方法不伪造，按方法适用性给出。
- 离群点只作提示，不代表值一定错误；是否删除须由研究者按规则决定。

## 版本与许可

- 版本：`1.3.0`
- 许可：仅用于本挑战的固定案例评测
