# 电商搜索相关性预测（ESCI + Home Depot）

本项目研究电商搜索中「关键词命中，但商品不完全符合需求」的错配问题。主数据为 Amazon ESCI 美国英语小版本，另用 Home Depot Product Search Relevance 做跨数据集验证。

## 两个数据集的共同口径

| 数据集 | 正类（完全匹配） | 负类 |
|---|---|---|
| ESCI | `esci_label == "E"`（`y_true=1`） | S 可替代 / C 互补 / I 不相关 |
| Home Depot | `relevance == 3`（`y_true=1`） | relevance < 3（1/2 档及平均分） |

## 四组实验（两套数据集相同）

| 编号 | 模型名 | 方法 |
|---|---|---|
| M0 | `bm25` | BM25 关键词匹配 + 查询内排名转换 |
| M1 | `lr_tfidf` | TF-IDF 余弦相似度 + 逻辑回归 |
| M2 | `lr_full` | 完整特征 + 逻辑回归 |
| M3 | `lightgbm_full` | 完整特征（与 M2 相同）+ LightGBM |

三组递进比较：M0→M1 检验简单监督方法，M1→M2 检验增加特征，M2→M3 检验同特征下非线性模型。

## 目录

```text
project_search_relevance/
├── README.md
├── requirements.txt
├── config.yaml
├── data/
│   ├── README.md          # 数据来源、下载与放置步骤
│   ├── raw/esci/          # ESCI 原始数据（过大，按说明自行下载）
│   └── processed/         # 清洗、切分、特征表（由脚本生成）
│       └── home_depot/    # Home Depot 配对、切分、特征
├── src/
│   ├── build_data.py      # A：ESCI 拼表、清洗、标签、按 query 切分
│   ├── build_home_depot.py# A：Home Depot 拼表、清洗、标签、切分
│   ├── features.py        # B：TF-IDF / BM25 / 词面 / 属性 / 语义特征
│   ├── baseline.py        # B：ESCI M0 BM25 打分
│   ├── home_depot_features.py # C：Home Depot 特征 + BM25（复用 B 的函数）
│   ├── models.py          # C：M1/M2/M3 训练、调参、阈值、预测（--spec 可选）
│   ├── evaluate.py        # C：四模型统一评价、PR 数据、特征重要性
│   └── ...
├── results/
│   ├── tables/            # 数据统计、模型比较、混淆矩阵、PR、特征重要性、错误案例
│   │   └── home_depot/    # Home Depot 对应表格
│   ├── predictions/       # 四模型验证与测试预测
│   │   └── home_depot/
│   └── models/            # 训练模型、阈值、参数、预处理器
│       └── home_depot/
└── docs/                  # 特征、实验与贡献记录
```

## 环境与安装

Windows + CPU，Python 3.13。安装固定依赖：

```bash
python -m pip install -r requirements.txt
```

## 数据获取

原始 ESCI 数据过大，不随仓库提交；Home Depot 原始包来自 Kaggle。下载与校验步骤见 [`data/README.md`](data/README.md)。

## 运行顺序

```bash
# 1. 数据：ESCI 清洗/切分（A）
python -m src.build_data --config config.yaml
python -m src.build_data --config config.yaml --stage split
python -m src.build_data --config config.yaml --stage publish

# 1b. 数据：Home Depot（A）
python -m src.build_home_depot --config config.yaml

# 2. 特征与 BM25 基准（B，ESCI）
python -m src.features --mode formal --stage lexical
python -m src.features --mode formal --stage full
python -m src.baseline --mode formal --split validation
python -m src.features --mode formal --stage test
python -m src.baseline --mode formal --split test
python -m src.feature_handoff

# 2b. 特征与 BM25（C，Home Depot）
python -m src.home_depot_features --config config.yaml --output-root _hd_out
# 把 _hd_out/features/*.parquet 拷回 data/processed/home_depot/，
# 把 _hd_out/results/* 拷回 results/{models,predictions}/home_depot/

# 3. 训练与统一评价（C）
python -m src.models --config config.yaml                              # ESCI
python -m src.evaluate --config config.yaml                            # ESCI
python -m src.models --config config.yaml --results-root _hd_out/results \
       --spec _hd_out/results/models/feature_columns.json              # Home Depot
python -m src.evaluate --config config.yaml --results-root _hd_out/results \
       --pairs-test data/processed/home_depot/pairs_test.parquet       # Home Depot
```

## 结果位置

| 内容 | ESCI | Home Depot |
|---|---|---|
| 四模型比较主表（测试） | `results/tables/model_comparison.csv` | `results/tables/home_depot/model_comparison.csv` |
| 四模型比较（验证） | `results/tables/model_comparison_validation.csv` | `results/tables/home_depot/model_comparison_validation.csv` |
| PR 曲线数据 | `results/tables/pr_points.csv` | `results/tables/home_depot/pr_points.csv` |
| 混淆矩阵 | `results/tables/confusion_matrices.csv` | `results/tables/home_depot/confusion_matrices.csv` |
| LightGBM 特征重要性 | `results/tables/feature_importance.csv` | `results/tables/home_depot/feature_importance.csv` |
| 调参记录 | `results/tables/tuning_results.csv` | `results/tables/home_depot/tuning_results.csv` |
| 阈值 / 参数 | `results/models/thresholds.json`、`best_parameters.json` | `results/models/home_depot/…` |
| 训练模型 | `results/models/lr_{tfidf,full}.joblib`、`lightgbm_full.joblib` | `results/models/home_depot/…` |
| 四组预测 | `results/predictions/{model}_{split}.parquet` | `results/predictions/home_depot/…` |

## 核心结果（测试集，主指标 AP）

**ESCI（56 列特征）**

| 模型 | AP | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| M0 BM25 | 0.5185 | 0.6098 | 0.4387 | 1.0000 |
| M1 TF-IDF+LR | 0.5090 | 0.6098 | 0.4387 | 1.0000 |
| M2 全特征+LR | 0.6258 | 0.6352 | 0.5032 | 0.8613 |
| M3 全特征+LightGBM | 0.6477 | 0.6419 | 0.5224 | 0.8322 |

**Home Depot（28 列基础特征，正类 relevance==3）**

| 模型 | AP | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| M0 BM25 | 0.2976 | 0.4229 | 0.2746 | 0.9191 |
| M1 TF-IDF+LR | 0.3549 | 0.4392 | 0.3049 | 0.7851 |
| M2 全特征+LR | 0.4975 | 0.5468 | 0.4508 | 0.6947 |
| M3 全特征+LightGBM | 0.5047 | 0.5524 | 0.4688 | 0.6722 |

说明：

- 主排序指标为 Average Precision（AP）。
- Home Depot 正类占比仅 25.6%（低于 ESCI 的 43.9%），且用 28 列基础特征（未包含 ESCI 的 factor_pool 扩充列），故绝对 AP 较低；两组数据的递进结论一致：**增加特征（M1→M2）增益最大，非线性模型（M2→M3）再有小幅提升**。
- ESCI 的 BM25 与 M1 的 `match_score` 为组内相对分数或单特征输出，其 F1 最优阈值为「全部判 E」（Recall=1），主要看 AP。详见 `docs/` 与 `HANDOFF_B.md`。
