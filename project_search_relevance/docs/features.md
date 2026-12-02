# B 组特征工程与 BM25 交接

本文记录初版 28 列和通用评分方法。正式交接以 [B 组交接说明](../HANDOFF_B.md) 中的 56 列为准。

供 C 训练和比较模型、D 撰写报告、A 汇总复现流程使用。

---

## 任务与数据

主任务是识别搜索词与商品是否完全匹配。ESCI 的 `y_true` 以 E 为正类，以 S、C、I 为负类。原始 `esci_label` 保留为错误分析字段，可区分替代品、配件和不相关商品。分工与产物采用手册第四节的安排，标签、分数方向和指标以本次确认的完全匹配口径为准。[ABCD 四人详细执行手册](../../ABCD四人详细执行手册.md) · [A 组数据说明](../data/README.md)

| 阶段 | 训练输入 | 验证输入 | 测试输入 |
| --- | --- | --- | --- |
| 开发 | `sample_train.parquet`，10,267 条、500 个查询 | `sample_validation.parquet`，2,097 条、100 个查询 | 开发流程仅使用训练和验证 |
| 正式 | `pairs_train.parquet`，336,414 条、16,710 个查询 | `pairs_validation.parquet`，83,239 条、4,178 个查询 | `pairs_test.parquet`，181,701 条、8,956 个查询，验证完成后生成特征与基准分 |

输入位于 `data/processed/`。按 A 固定的 `query_id` 划分使用各文件，用 `example_id` 一对一连接特征、标签和预测。同一套特征可以使用 Home Depot 的同名文本字段，跨数据集实验需单独定义训练统计和验收口径。[数据切分汇总](../results/tables/data_summary.csv)

```mermaid
flowchart LR
    accTitle: B 组特征交接流程
    accDescr: 从固定的配对训练集学习文本统计，使用验证集核查特征，冻结后生成测试特征和 BM25 分数。

    train["训练集商品标题"] --> statistics["拟合 TF-IDF 与 BM25"]
    statistics --> validation["训练和验证特征"]
    validation --> ablation["验证集分组与消融"]
    ablation --> freeze["冻结特征规则"]
    statistics --> test["测试特征与 BM25 分数"]
    freeze --> test
    validation --> handoff["特征表和列清单交给 C"]
    test --> handoff
```

## 特征计算与模型接口

### M0 的 BM25 分数

在去重后的训练标题上统计文档频率和平均长度，同一套训练统计用于训练、验证与测试候选标题。固定 `k1=1.5`、`b=0.75`，IDF 为 `log(1 + (N - df + 0.5) / (df + 0.5))`。每个不同查询词最多计一次，训练语料中未见的词跳过。保留 `bm25_score` 原始关键词匹配分。

对每个查询，按 `bm25_score` 降序计算名次 `r`，并列采用平均名次。候选数为 `m` 时，`match_score = (m - r) / (m - 1)`，只有一个候选时记为 `0.5`。`match_score` 越高越倾向 E，供 C 统一分类和评价方向。`risk_score = 1 - match_score`，供 D 从低匹配候选开始复核。排名分表示查询内的相对位置，若用于统一审核预算，在业务表中说明采用了相对名次。BM25 分类阈值由 C 在验证集确定。预测文件字段为 `model_name`、`example_id`、`query_id`、`product_id`、`split`、`esci_label`、`y_true`、`bm25_score`、`match_score`、`risk_score`。

### M1 的 TF-IDF 余弦相似度

从训练集抽取去重后的 `title_clean` 拟合向量器。查询和对应的标题复用同一个词表及 IDF，计算归一化向量的逐行点积。词权重为 `TF × IDF`，平滑 IDF 为 `log((1 + N) / (1 + df)) + 1`，其中 `N` 是训练标题文档数，`df` 是包含该词项的文档数。查询或标题没有词项进入词表时，余弦相似度为 `0`。M1 使用 `tfidf_cosine` 一列，逻辑回归由 C 训练。

词面特征使用 Unicode NFKC、大小写折叠和空白规范化，统一常见破折号及引号。分词保留词内的连字符、小数点和撇号。词频使用原始计数，词项包含单词和相邻双词，`min_df=2`、词表上限为 `50,000`。词表和 IDF 均来自规范化后去重的训练标题。

### M2 与 M3 的共同特征

两组模型读取同一特征表及有序列清单。`example_id` 用于连接，`query_id` 用于分组，`y_true` 与 `esci_label` 用于训练目标和评价。它们均应从模型输入列中排除。

首版覆盖词面匹配、查询约束与属性、语义及正文证据。查询级标记可以帮助模型比较不同查询的匹配难度。否定表达、型号和规格的配对级特征可以区分同一查询下的候选。正文相关列在无有效正文时保留缺失，缺失标记随表交付。C 在模型流水线中处理缺失值和缩放，拟合范围为训练集。

| 特征组 | 列 | 定义 |
| --- | --- | --- |
| 词面 | `tfidf_cosine`、`bm25_score` | 查询与标题的 TF-IDF 余弦及 BM25 原始分 |
| 词面 | `query_coverage`、`token_jaccard`、`title_len` | 查询词集合被标题覆盖的比例、查询与标题词集合的交并比、标题词元数 |
| 查询与属性约束 | `query_len`、`is_single_query`、`has_negation` | 查询词元数、单词查询标记、词表中的否定表达或 `non-` 前缀标记 |
| 查询与属性约束 | `negated_term_hit_title`、`negated_phrase_hit_title` | 标题命中任意被否定词元，以及标题是否在否定表达中命中同一短语。以否定词后的最多三个词元为候选短语，遇到常见边界词或新否定词时停止 |
| 查询与属性约束 | `bm25_x_negation` | `bm25_score × has_negation` |
| 查询与属性约束 | `query_has_number`、`query_number_coverage` | 是否有数字、查询数字集合被标题覆盖的比例 |
| 查询与属性约束 | `query_has_model_token`、`query_model_coverage` | 是否有同时含字母和数字的型号词元、查询型号集合被标题覆盖的比例。可解析为数字和单位的词元归入规格 |
| 查询与属性约束 | `query_has_unit_spec`、`query_unit_spec_coverage` | 是否有数字与单位组合、查询规格集合被标题覆盖的比例。单位别名统一，例如 `inch`、`inches` 和双引号归到 `in` |
| 查询与属性约束 | `query_mentions_brand`、`brand_missing`、`query_mentions_color`、`color_missing` | 查询是否连续命中商品品牌或颜色词元序列，以及 A 表中的对应缺失标记 |
| 语义与正文证据 | `title_repeat_ratio` | 标题词元数减不同词元数，再除以标题词元数 |
| 语义与正文证据 | `description_missing`、`bullet_missing`、`body_missing` | A 表中的详情、卖点和正文缺失标记 |
| 语义与正文证据 | `unsupported_title_ratio` | 同时未出现在查询和正文中的不同标题词元数，占不同标题词元总数的比例 |
| 语义与正文证据 | `semantic_q_title`、`semantic_q_body` | 查询与标题、查询与所选正文的向量余弦 |

比例分母为零时记为 `0`，正文缺失时 `unsupported_title_ratio` 与 `semantic_q_body` 记为缺失。`query_has_number` 等存在标记帮助 C 区分未提出约束与覆盖率为零的情况。全部模型特征以 `float32` 存储，标记取 `0` 或 `1`。

语义特征使用冻结的英语 Model2Vec `minishlab/potion-base-8M`，固定模型修订号 `bf8b056651a2c21b8d2565580b8569da283cab23`。每条文本最多取前 256 个模型词元，排除未知词元，对词元向量取均值并做 L2 归一化。向量为 256 维。正文语义优先读取清洗后的卖点，卖点缺失时使用详情。标题证据比例按完整清洗后的 `body_clean` 计算。[冻结模型说明](https://huggingface.co/minishlab/potion-base-8M/tree/bf8b056651a2c21b8d2565580b8569da283cab23)

## EDA、消融与报告口径

训练集探索以查询为分组单位，按否定、长句、单词、其他的优先级分组。长句按至少 8 个词计算。组内对比候选中非 E 的比例、BM25 前五中非 E 的比例，以及非 E 各类别的构成。各组占前五非 E 总数的比例用来判断问题规模。组内比率高表示该组的前五结果更易出现非 E，错误量还受该组查询规模影响。组内排序按分数降序，并列时按 `example_id` 升序截取前五。

验证集消融固定逻辑回归，依次使用词面特征、加入查询与属性约束、再加入语义及正文证据。三版均使用相同的超参数，缺失值填补、标准化和模型均只在正式训练集上拟合。AP 以 E 为正类。P@5 将每个查询取出的前五候选合并，计算其中 E 类的占比。R@5 的分母为相应范围内全部 E 类候选。查看总体及各组的变化，结合分组样本量判断证据。消融用于解释特征增量，四组主实验仍由 C 统一评价。

井号、特殊符号和 `source` 属于探索候选。`source` 用于描述数据集的查询来源，纳入线上特征前需确认实际使用时能否取得相同口径的字段。标题证据比例衡量文本覆盖，可结合案例阅读解释。

### 训练集发现

| 查询组 | 查询数 | 候选非 E 比例 | BM25 前五非 E 比例 | 对全部前五非 E 的贡献 |
| --- | ---: | ---: | ---: | ---: |
| 全部 | 16,710 | 56.81% | 46.51% | 100.00% |
| 否定 | 1,440 | 62.52% | 57.86% | 10.72% |
| 其余长句 | 278 | 64.20% | 51.01% | 1.82% |
| 其余单词 | 513 | 50.53% | 39.65% | 2.62% |
| 其他 | 14,479 | 56.00% | 45.54% | 84.84% |

BM25 前五结果中共有 38,859 条非 E，其中 S 有 24,573 条，C 有 4,061 条，I 有 10,225 条。否定组与长句组的前五非 E 比例高于总体，而其他查询因规模大，贡献了约 85% 的前五非 E。单词组在当前 E 口径下的前五非 E 比例低于总体。报告可据此描述哪些查询类型的首屏完全匹配更少，并说明错误量仍集中在规模大的其他组。[训练集 EDA 明细](../results/tables/feature_eda_train.csv)

短语匹配存在表达覆盖上的限制。例如 `without sugar` 与 `sugar free` 可以表达相近约束，当前否定短语的词面规则只识别词表和匹配窗口内的证据。品牌与颜色源字段可能包含较长的属性描述，短语命中特征随源文本质量变化。

### 验证集消融结果

| 逻辑回归输入 | 特征数 | 总体 E 类 AP | 总体 E 类 P@5 | 否定组 E 类 AP | 其余长句组 E 类 AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基础词面 | 5 | 0.5680 | 0.5385 | 0.5264 | 0.5343 |
| 加查询与属性约束 | 21 | 0.5934 | 0.5620 | 0.6156 | 0.5624 |
| 再加语义与正文证据 | 28 | 0.6101 | 0.5788 | 0.6283 | 0.5772 |

同一验证集上的整体 E 类 AP 随两个特征组依次增加，从 0.5680 升到 0.6101。第一步在 320 个否定查询上的 E 类 AP 提升 0.0892，第二步再提升 0.0126。其余长句组有 76 个查询，完整特征下的 E 类 AP 为 0.5772。报告可将改善归于这一轮加入的特征组合，并列出查询数来交代分组证据范围。M2 与 M3 保留同一份 28 列输入清单。[总体验证指标](../results/tables/feature_ablation_validation.csv) · [分组验证指标](../results/tables/feature_ablation_validation_groups.csv)

## 复现命令与交付文件

在包含 `config.yaml` 的项目根目录执行。已核对的环境为 Windows、Python 3.13.7 和 CPU。安装锁定版本的项目依赖。[B 组依赖清单](../requirements-features.txt)

```powershell
python -m pip install -r requirements-features.txt
```

语义计算在本地执行，模型文件随项目提供。若需要恢复模型文件，使用 Hugging Face CLI 下载固定版本，加载时程序校验两个文件的 SHA-256。[模型卡](../results/models/semantic_encoder/MODEL_CARD.md) · [模型许可](../results/models/semantic_encoder/MODEL2VEC_LICENSE)

```powershell
python -m pip install huggingface_hub
hf download minishlab/potion-base-8M model.safetensors tokenizer.json --revision bf8b056651a2c21b8d2565580b8569da283cab23 --local-dir results/models/semantic_encoder
```

开发样本先生成词面与约束特征、BM25 验证分，再验证完整特征。开发输出写入各自的 `development/` 子目录。

```powershell
python -B -m src.features --mode development --stage lexical
python -B -m src.baseline --mode development
python -B -m src.features --mode development --stage full
```

正式阶段重新从正式训练集拟合 TF-IDF 与 BM25。先生成词面特征和训练探索表，再生成完整特征和验证消融。完整阶段复用前一步的统计对象，并记录规则版本、模型版本和统计文件哈希。

```powershell
python -B -m src.features --mode formal --stage lexical
python -B -m src.baseline --mode formal
python -B -m src.feature_analysis --stage eda
python -B -m src.features --mode formal --stage full
python -B -m src.feature_analysis --stage ablation
```

冻结完整规则后，用现有统计对象生成测试特征与 BM25 测试分。

```powershell
python -B -m src.features --mode formal --stage test
python -B -m src.baseline --mode formal --split test
```

| 所在目录 | 文件 | 使用方与用途 |
| --- | --- | --- |
| `src/` | `features.py`、`baseline.py`、`semantic_features.py`、`feature_analysis.py` | A、B 复现特征和基准，C、D 核对产出逻辑 |
| `data/processed/` | `features_train.parquet`、`features_validation.parquet`、`features_test.parquet` | C 通过 `example_id` 连接对应配对表，按列清单取 M1、M2、M3 输入 |
| `results/models/` | `tfidf_vectorizer.joblib`、`bm25_statistics.json`、`feature_columns.json`、`semantic_encoder/` | A、B 复现拟合与转换，C 从列清单读取 `simple`、`full`、`groups` |
| `data/processed/embedding_cache/` | 每个集合的 `embeddings.npy`、`keys.parquet` 与 `metadata.json` | 本地缓存，按不同文本编码。`keys.parquet` 按向量顺序记录文本 SHA-256，元数据记录编码器与缓存指纹 |
| `results/predictions/` | `bm25_validation.parquet`、`bm25_test.parquet` | C 评估 M0，D 分析复核任务 |
| `results/tables/` | `feature_eda_train.csv`、`feature_ablation_validation.csv`、`feature_ablation_validation_groups.csv` | C、D 查看训练集分组和验证集消融 |

## 验收与交接

- 核对每份特征表 `example_id` 唯一，与 A 对应集合一一相等。BM25 文件保留查询编号，便于复核查询内排名和并列。
- 核对 TF-IDF 余弦和比例类特征在 `[0, 1]`，语义余弦在 `[-1, 1]`。记录缺失值来源，检查无无穷值。
- 按原始文本抽查否定、型号、品牌颜色、正文缺失和高 BM25 非 E 配对。对照分词和短语匹配规则复算关键列。
- C 用列清单读取 M1 及 M2/M3 的特征。D 用原标签分析非 E 构成，并使用分数方向计算复核工作点。

## 因子池扩充实验

基于这里的 28 列，新增 35 个候选因子，并使用固定训练集和验证集比较逻辑回归与 LightGBM。扩充因子表、评估结果和推荐输入详见[因子池实验](factor_pool.md)。
