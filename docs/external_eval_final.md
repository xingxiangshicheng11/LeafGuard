# 外部评估收尾说明（PlantDoc 为主，exam 查重后补充）

> 状态：收尾版（2026-12-02）。所有数值为真实运行与重算结果，未编造。
> 结论：**真正的跨域外部证据以 PlantDoc（2,561 张，从未参与训练）为准**；B 提供的 `exam` 外部集与本项目训练集（PlantWild）高度重叠，去重后仅作"同源近似外部"参考。

## 1. 背景
- B 构建了 `exam` 外部集共 **2,289 张 / 50 类**（`background` 统一记为 cluttered），并给出 `sha256 + dHash` 清单与逐图预测。
- A 用 `splits_combined/train.csv` + `val.csv`（65,503 张）对 exam 做精确（SHA-256）与近重复（dHash 9×8, 64-bit, Hamming）查重。

## 2. 查重结果
| 项 | 数量 | 占 2,289 |
|---|---|---|
| SHA-256 精确重复 | 0 | 0%（exam 图被重新编码，精确哈希查不出） |
| dHash 完全相同 (Ham=0) | 59 | 2.6% |
| dHash 近重复 Ham≤4（主判据） | **174** | 7.6% |
| dHash 近重复 Ham≤8（上限） | 282 | 12.3% |

- 命中几乎全部为 `data/plantwild/*` 训练图（如 squash/zucchini powdery mildew、corn rust、tomato blight 等），即 **exam 与训练集同源**。
- 明细：`results/_incoming_B/exam_B_20261202/dedup_report.csv`（2289 行，含 bucket/neighbor）。

## 3. 结果（原报 vs 去重后）
主口径 **Ham≤4**；Ham≤8 为敏感性上限。

### 3.1 完整外部集 exam_full
| 版本 | n | 剔除 | Accuracy | Macro-F1 | Macro-Recall | 类数 |
|---|---|---|---|---|---|---|
| 原报 | 2289 | 0 | 0.4093 | 0.3119 | 0.3450 | 50 |
| **去重 Ham≤4** | 2115 | 174 | **0.3901** | **0.3021** | **0.3315** | 50 |
| 去重 Ham≤8 | 2007 | 282 | 0.3797 | 0.2963 | 0.3267 | 49 |

### 3.2 训练量≥92 子集 exam_filtered
| 版本 | n | 剔除 | Accuracy | Macro-F1 | Macro-Recall | 类数 |
|---|---|---|---|---|---|---|
| 原报 | 1681 | 0 | 0.4420 | 0.4484 | 0.4223 | 23 |
| **去重 Ham≤4** | 1538 | 143 | **0.4233** | **0.4373** | **0.4082** | 23 |
| 去重 Ham≤8 | 1456 | 225 | 0.4114 | 0.4189 | 0.3883 | 23 |

- 说明：exam 原报 **40.93% / Macro-F1 31.19%** 含 59 张同图 + 174 张近重复（Ham≤4），**偏高**；去重后为 **39.01% / 30.21%**。
- per-class 指标与混淆矩阵：`results/_incoming_B/exam_B_20261202/final_external_eval.json`。

## 4. 结论与局限
- **真外部（跨域）**：PlantDoc 2,561 张，132 类模型 Macro-F1 ≈ **0.326**（见 `docs/domain_gap_analysis.md`），为外部泛化的主证据。
- **exam**：与训练集同源（PlantWild），并非独立外部；即使去重后也只宜称"同源近似外部/补充"，不能作为"跨数据集泛化"主结论。
- dHash≤8 可能含少量误报；Ham=0（59 张）为确定同图，Ham 1–4 为强近重复，故取 Ham≤4 为主口径。
- 不再采集新图（项目收尾），本文件即为 exam 的最终处理口径。

## 5. 复现
- 输入（B 提供）：`results/_incoming_B/exam_B_20261202/`（2,289 张 sha256+dhash、两份 predictions、两份 metrics）。
- 缓存：`results/_incoming_B/train_val_dhash.csv`（train+val 65,503 张 dHash）。
- 重算产物：`dedup_report.csv`、`final_external_eval.json`、`corrected_metrics_after_dedup.json`。
- 复算脚本逻辑：SHA-256 + dHash(9×8) → Hamming≤4 剔除 → 用逐图 true/pred 重算 Acc / Macro-F1 / Macro-Recall（labels=真实类）。
