# 电商搜索相关性预测（ESCI 完全匹配）

本项目研究电商搜索中「关键词命中，但商品不完全符合需求」的错配问题。使用 Amazon ESCI 美国英语小版本，主任务是判断每条「搜索词—商品」配对是否为**完全匹配（E）**。

- 正类口径：`y_true=1` 表示 E（完全匹配）；S、C、I 均为 `0`。
- 数据切分：训练 336,414 / 验证 83,239 / 测试 181,701 条配对，按 `query_id` 分组划分，官方测试集冻结用于最终评价。

## 四组实验

| 编号 | 模型名 | 方法 |
|---|---|---|
| M0 | `bm25` | BM25 关键词匹配 + 查询内排名转换 |
| M1 | `lr_tfidf` | TF-IDF 余弦相似度 + 逻辑回归 |
| M2 | `lr_full` | 56 列特征 + 逻辑回归 |
| M3 | `lightgbm_full` | 56 列特征（与 M2 相同）+ LightGBM |

三组递进比较：M0→M1 检验简单监督方法，M1→M2 检验增加特征，M2→M3 检验同特征下非线性模型。

## 目录

```text
project_search_relevance/
├── README.md
├── requirements.txt
├── config.yaml
├── data/
│   ├── README.md          # 数据来源、下载与放置步骤
│   ├── raw/esci/          # 原始数据（过大，按说明自行下载）
│   └── processed/         # 清洗、切分、特征表（由脚本生成）
├── src/
│   ├── build_data.py      # A：拼表、清洗、标签、按 query 切分
│   ├── features.py        # B：TF-IDF / BM25 / 词面 / 属性 / 语义特征
│   ├── baseline.py        # B：M0 BM25 打分
│   ├── models.py          # C：M1/M2/M3 训练、调参、阈值、预测
│   ├── evaluate.py        # C：四模型统一评价、PR 数据、特征重要性
│   └── ...
├── results/
│   ├── tables/            # 数据统计、模型比较、混淆矩阵、PR、特征重要性、错误案例
│   ├── predictions/       # 四模型验证与测试预测
│   └── models/            # 训练模型、阈值、参数、预处理器
└── docs/                  # 特征、实验与贡献记录
```

## 环境与安装

Windows + CPU，Python 3.13。安装固定依赖：

```bash
python -m pip install -r requirements.txt
```

## 数据获取

原始 ESCI 数据过大，不随仓库提交。下载与校验步骤见 [`data/README.md`](data/README.md)。

## 运行顺序

```bash
# 1. 数据：清洗、切分（A）
python -m src.build_data --config config.yaml            # clean
python -m src.build_data --config config.yaml --stage split
python -m src.build_data --config config.yaml --stage publish

# 2. 特征与 BM25 基准（B）
python -m src.features --mode formal --stage lexical
python -m src.features --mode formal --stage full
python -m src.baseline --mode formal --split validation
python -m src.features --mode formal --stage test
python -m src.baseline --mode formal --split test
python -m src.feature_handoff

# 3. 训练与统一评价（C）
python -m src.models --config config.yaml
python -m src.evaluate --config config.yaml
```

## 结果位置

| 内容 | 文件 |
|---|---|
| 四模型比较主表（测试） | `results/tables/model_comparison.csv` |
| 四模型比较（验证） | `results/tables/model_comparison_validation.csv` |
| PR 曲线数据 | `results/tables/pr_points.csv` |
| 混淆矩阵 | `results/tables/confusion_matrices.csv` |
| LightGBM 特征重要性 | `results/tables/feature_importance.csv` |
| 调参记录 | `results/tables/tuning_results.csv` |
| 阈值 / 参数 | `results/models/thresholds.json`、`best_parameters.json` |
| 训练模型 | `results/models/lr_tfidf.joblib`、`lr_full.joblib`、`lightgbm_full.joblib` |
| 四组预测 | `results/predictions/{model_name}_{split}.parquet` |

## 核心结果（测试集）

| 模型 | AP | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| M0 BM25 | 0.5185 | 0.6098 | 0.4387 | 1.0000 |
| M1 TF-IDF+LR | 0.5090 | 0.6098 | 0.4387 | 1.0000 |
| M2 全特征+LR | 0.6258 | 0.6352 | 0.5032 | 0.8613 |
| M3 全特征+LightGBM | 0.6477 | 0.6419 | 0.5224 | 0.8322 |

主排序指标为 Average Precision（AP）。BM25 与 M1 的 `match_score` 为组内相对分数或单特征输出，其 F1 最优阈值为「全部判 E」（Recall=1），因此二者主要看 AP；增加特征（M1→M2）与更换非线性模型（M2→M3）带来明确增益。详见 `docs/` 与 `HANDOFF_B.md`。
