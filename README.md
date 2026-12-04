# ecommerce-analysis

电商搜索相关性项目：研究「搜索词命中，但商品不完全符合需求」的错配问题。使用 Amazon ESCI（主数据）与 Home Depot（跨数据集验证）两组数据，通过 BM25、TF-IDF+逻辑回归、全特征逻辑回归、全特征 LightGBM 四组实验，分析监督学习、特征工程和非线性建模对完全匹配识别的作用。

完整代码、数据说明、复现步骤与结果见 [`project_search_relevance/README.md`](project_search_relevance/README.md)。

## 当前进度看板

| 成员 | 职责 | 状态 |
|---|---|---|
| A | 数据与复现（ESCI + Home Depot 清洗/切分、config、数据说明） | ✅ 完成 |
| B | 特征工程与 BM25（ESCI 56 列特征 + BM25 基准） | ✅ 完成 |
| C | 模型训练与统一评价（ESCI + Home Depot 四模型） | ✅ 完成 |
| D | 商业分析、出图与报告整稿 | ⏳ 待完成 |

### 四模型核心结果（测试集，主指标 AP）

| 模型 | ESCI AP（56 列特征） | Home Depot AP（28 列特征，正类 relevance==3） |
|---|---:|---:|
| M0 BM25 | 0.5185 | 0.2976 |
| M1 TF-IDF+LR | 0.5090 | 0.3549 |
| M2 全特征+LR | 0.6258 | 0.4975 |
| M3 全特征+LightGBM | 0.6477 | 0.5047 |

两套数据结论一致：**增加特征（M1→M2）增益最大，非线性模型（M2→M3）再小幅提升**。

> 注：Home Depot 正类占比 25.6%（低于 ESCI 的 43.9%），且使用 28 列基础特征（未含 ESCI 的 factor_pool 扩充列），故绝对 AP 较低；递进结论不受影响。
