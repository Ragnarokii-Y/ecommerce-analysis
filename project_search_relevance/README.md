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

## 从现有预测复算审核结果

以下命令均在 `project_search_relevance/` 运行。仓库已提供两套数据四个模型的 16 份正式预测，以及评价表和人工核查案例。快速路径无需原始文本或模型权重。安装上述依赖，使用微软雅黑或 Noto Sans CJK SC 等中文字体。Windows CPU 本地复算与测试预计 1–3 分钟，其中 10,000 轮重抽样约 67 秒。该耗时不含从原始数据训练。

```bash
python -m src.business_analysis
python -m src.query_bootstrap
python -m src.make_figures
python -m src.report_tables
python -m unittest discover -s tests -v
```

- `results/tables/audit_budget.csv` 为 0%–50% 的全批预算曲线。按匹配分升序、配对编号升序，审核数向上取整。broad 对应非完全匹配，I 仅用于 ESCI。零预算的精确率留空。
- `business_comparison.csv` 固定 20%，`audit_overlap.csv` 给出交集和各自独有名单的构成，`audit_cases.csv` 对照 B 的五组验证案例，`value_weights.csv` 给出每千次审核的 M3 减 M2 加权价值差。
- `cost_sensitivity.csv` 在验证集比较零审核及四模型各自的 1%、5%、10%、20%、30% 共 21 个选项，按成本、名额、模型编号依次升序。成本为审核量加遗漏量乘代价倍数。测试集每千条候选节约以零审核为基准。该分析扩展了初稿档位，已有测试集结果仅作回顾性评价。
- `query_bootstrap.csv` 在 ESCI 测试集按查询整组重抽样（种子 42，10,000 轮），同轮共享样本并重新截取名额。记录 20% 审核精确率差的百分点和 1% 专项 M3 在代价 2 下每千条候选的净节约。区间只反映查询构成波动。
- 制图和排表默认输出到 `results/figures/` 和 `results/tex_tables/`。可用 `--out` 指向 LaTeX 项目的 `figures/` 和 `tables/`。候选补足上限另需训练原始特征，见下文。
- 可核对 ESCI 综合 M3 在 36,341 个名额下命中 28,519 条，专项 M2 命中 12,378 条。代价 2 的专项 M3 / 1% 方案模拟成本 60,340，零审核成本 60,662。

## 从原始数据重建

先按 [数据说明](data/README.md) 放置两套原始数据。语义权重不随仓库提交，按 [冻结模型说明](docs/features.md) 下载并保留修订号。完整训练耗时受设备及特征缓存影响，本次计时只覆盖上述复算步骤。


```bash
python -m pip install huggingface_hub
hf download minishlab/potion-base-8M model.safetensors tokenizer.json --revision bf8b056651a2c21b8d2565580b8569da283cab23 --local-dir results/models/semantic_encoder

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
python -m src.factor_pool --mode formal
python -m src.features --mode formal --stage test
python -m src.baseline --mode formal --split test
python -m src.feature_handoff
python -m src.candidate_ceiling

# 报告中的 EDA、分组消融与五组案例（第二轮因子仅用于案例核查）
python -m src.feature_analysis --stage eda
python -m src.factor_assessment
python -m src.factor_pool_round2 --mode formal
python -m src.report_cases

# 2b. 特征与 BM25（C，Home Depot）
python -m src.home_depot_features --config config.yaml --output-root _hd_out

# 3. 训练、评价与归档
python -m src.models --config config.yaml
python -m src.evaluate --config config.yaml
python -m src.models --config config.yaml --results-root _hd_out/results --spec _hd_out/results/models/feature_columns.json
python -m src.evaluate --config config.yaml --results-root _hd_out/results --pairs-test data/processed/home_depot/pairs_test.parquet
python -m src.publish_home_depot --staging _hd_out
```

归档完成后运行上方“从现有预测复算审核结果”五条命令。训练集前五位的标签补足上限写入 `results/tables/candidate_ceiling.csv`，可通过 `python -m src.candidate_ceiling --handoff 路径` 指定已有的 56 列训练交接目录。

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
- Home Depot 测试集正类占比 26.79%（低于 ESCI 的 43.9%），且用 28 列基础特征（未包含 ESCI 的 factor_pool 扩充列）。两组数据的递进结论一致：**增加特征（M1→M2）增益最大，非线性模型（M2→M3）再有小幅提升**。
- ESCI 的 BM25 与 M1 的 `match_score` 为组内相对分数或单特征输出，其 F1 最优阈值为「全部判 E」（Recall=1），主要看 AP。详见 `docs/` 与 `HANDOFF_B.md`。
