# B 组交接说明

交付日期为 2026 年 11 月 29 日。本包供 C 组训练和评估四组模型，也供 D 组整理方法、验证证据和案例。沿用 A 确定的 Amazon ESCI 美国站小版本和按查询划分的数据。**正类是完全匹配 E，`y_true=1`。S、C、I 均为 0。** 早期 ABCD 手册中的 I 正类口径按本次确认的 E 正类口径更新。原始四类标签保留给错误分析。

## C 组从这里开始

| 模型 | 读取内容 | 说明 |
| --- | --- | --- |
| M0，BM25 基准 | `results/predictions/bm25_validation.parquet`、`bm25_test.parquet` | 用 `match_score` 做 E 方向的统一评估。另保留原始 BM25 分，可按查询进行搜索排序。 |
| M1，TF-IDF + 逻辑回归 | `data/processed/handoff_56/features_*.parquet` 的 `tfidf_cosine` | 只取这一列。 |
| M2，逻辑回归 | 同目录 56 列特征，按 `feature_columns_56.json` 的 `full` 顺序 | 用训练集拟合填补和缩放，再应用于验证与测试。 |
| M3，LightGBM | 与 M2 同一张表和同一列清单 | 可使用树的原生缺失分支。 |

训练、验证、测试分别有 **336,414、83,239、181,701** 条配对。对应的 `labels_train.parquet`、`labels_validation.parquet`、`labels_test.parquet` 已随包附带，含 `example_id`、`query_id`、`product_id`、`split`、`esci_label`、`y_true`。按 `example_id` 一对一连接。模型输入只取列清单，查询和商品编号用于分组和追溯，标签列用于训练与评价。

以下读取示例可从解压后的项目根目录运行。

```python
import json
from pathlib import Path

import pandas as pd

spec = json.loads(Path("results/models/feature_columns_56.json").read_text(encoding="utf-8"))


def load_split(split, model):
    files = spec["files"][split]
    features = pd.read_parquet(files["features"])
    labels = pd.read_parquet(files["labels"])
    rows = labels.merge(features, on="example_id", validate="one_to_one")
    if len(rows) != len(labels) or len(rows) != len(features):
        raise ValueError("Feature and label identifiers differ")
    columns = spec["simple"] if model == "M1" else spec["full"]
    return rows[columns], rows["y_true"], rows


x_train, y_train, train_rows = load_split("train", "M2")
x_validation, y_validation, validation_rows = load_split("validation", "M2")
```

B 已冻结 56 列输入并生成测试特征及 BM25 测试分。C 在验证集确定超参数、分类阈值和比较方案，再读取测试标签计算正式测试指标。BM25 的 `match_score` 在每个查询内由原始 BM25 名次转换，并列采用平均名次，单候选记 0.5。值越大表示相对匹配度越高。分类阈值和对应的 `y_pred` 由 C 统一生成。

## D 组使用的结果与口径

- 主任务是完全匹配。可以分列报告 S 可替代、C 互补、I 不相关。若用固定人力复核低分候选，BM25 的 `risk_score` 等于 `1 - match_score`。该分数可用于确定复核优先顺序，命中率需按统一的候选范围、预算和实际标签计算。
- 训练集 BM25 首五共 83,550 个位置，其中 E 有 44,691 个，占 53.49%。在同一候选池中，按标签计算的理论上限为 71,154 个 E，占 85.16%。38,859 个非 E 位置里，26,463 个位置已有 E 候选可替换，12,396 个位置受候选中的 E 数量限制。该上限衡量排序空间。[训练集首五诊断](results/tables/factor_pool_round2/training_candidate_headroom.csv)
- 56 列由原有 28 列和第一轮新增的标题对齐 8 列、约束证据 11 列、跨字段证据 9 列组成。固定验证比较中，逻辑回归 E 类 AP 从 0.6101 升至 0.6324，P@5 从 0.5788 升至 0.5954。LightGBM 的 E 类 AP 从 0.6276 升至 0.6531，P@5 从 0.5804 升至 0.5998。[第一轮验证结果](results/tables/factor_pool/block_assessment_validation.csv)
- 第二轮的候选标题邻域因子依赖完整候选列表，适合单独报告为重排实验。验证集 LightGBM 的 56 列 P@5 为 0.5998，单加 6 个邻域因子的 62 列版本为 0.6039，全部 78 列版本为 0.6054。62 和 78 列相对 56 列的 P@5 增量分别为 0.412 和 0.560 个百分点。复用验证集，区间未做多重比较校正。C、D 可将其写作补充验证证据。[第二轮验证说明](docs/factor_pool_round2.md)
- 验证集案例有 5 条高位非 E 配对和 5 条同查询的 E 对照。高位非 E 中，S、C、I 分别有 2、1、2 条。报告可结合原始标签呈现型号规格、否定条件、主商品与配件关系。[案例表](results/tables/handoff_b_error_cases.csv)

词面统计和目录词关联只在训练标题上拟合。语义列使用固定版本的英语 Model2Vec，权重、分词器、模型卡和许可随包附带。否定与商品角色使用文本启发式规则，适用范围和特征细节见三个方法文档。[基础特征](docs/features.md) · [第一轮拓展](docs/factor_pool.md) · [第二轮拓展](docs/factor_pool_round2.md)

## 文件与复现

| 位置 | 内容 |
| --- | --- |
| `data/processed/handoff_56/` | C 可直接使用的三套 56 列特征和对应标签快照。 |
| `results/models/feature_columns_56.json` | M1 单列清单、M2／M3 的有序列清单和各数据文件。 |
| `results/models/` | 拟合的 TF-IDF、BM25 统计、语义编码器及实验因子清单。 |
| `results/predictions/` | BM25 的验证、测试分数。原始 `bm25_score`、E 方向 `match_score` 和复核方向 `risk_score` 一并保留。 |
| `results/tables/` | 数据与质检、案例、EDA 和验证对照。 |
| `src/`、`config.yaml`、`requirements-features.txt` | 数据接口、特征生成、复现命令与依赖。 |

直接训练使用上述打包表和标签即可。包内还提供基础 28 列、两轮实验的特征产物与验证结果。若要从文本重建，请把 A 固定切分的 `pairs_train.parquet`、`pairs_validation.parquet`、`pairs_test.parquet` 放到 `data/processed/`。使用开发模式时再放入两份 `sample_*.parquet`。原始 ESCI 和 A 的完整文本配对表从 A 的数据工作区或按 [A 组数据说明](data/README.md) 获取，嵌入缓存由以下命令生成。

```powershell
python -m pip install -r requirements-features.txt
python -B -m src.features --mode formal --stage lexical
python -B -m src.features --mode formal --stage full
python -B -m src.baseline --mode formal --split validation
python -B -m src.factor_pool --mode formal
python -B -m src.features --mode formal --stage test
python -B -m src.baseline --mode formal --split test
python -B -m src.feature_handoff
```

若复跑探索性消融、目录词关联或候选邻域诊断，继续按各方法文档中的命令执行。正式交接验收和工作记录已随包提供。[56 列验收汇总](results/tables/handoff_56_quality.csv) · [B 组贡献与验收](docs/contributions.md)
