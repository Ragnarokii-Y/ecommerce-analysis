# B 组候选因子池扩展与验证

主任务是识别查询与商品是否完全匹配。ESCI 的 E 为正类，S、C、I 均为负类。本轮以原有 28 列为基线，新增 35 个候选因子。标题对齐、约束证据和跨字段证据依赖单条查询与商品配对，共 28 个新增因子。候选组相对位置另有 7 个因子，依赖同一次查询的候选列表。全部启用时共 63 列。

沿用固定 ESCI 切分。开发样本用于检查流程。正式训练集有 336,414 条配对，验证集有 83,239 条配对。候选因子生成和评估的范围是训练集与验证集，两份数据均来自官方训练部分。[原 28 列交接说明](features.md)

## 一、标题对齐，8 列

同一标题可以覆盖查询中的词，却保留了错误的组合、词序或型号。此组补充词项重要度、方向性覆盖、短语位置及字符近似。字符层信息也能为拼写和单复数变体提供匹配证据。

| 因子 | 计算方法 |
| --- | --- |
| `title_idf_query_coverage` | 标题命中的不同查询词权重之和除以查询词总权重。用训练标题计算的 BM25 IDF。训练未见词的权重取该查询已知词中最大 IDF，全部未见时统一为 1。 |
| `title_token_precision` | 查询与标题的不同词交集大小，除以标题不同词总数。 |
| `title_query_bigram_coverage` | 查询的不同相邻有序词对中，同时在标题中相邻出现的比例。 |
| `title_query_ordered_pair_coverage` | 查询的不同相邻有序词对中，在标题中以相同先后顺序出现的比例，中间允许隔词。 |
| `title_query_phrase_hit` | 多词查询的整个词序列作为连续片段出现在标题时取 1。 |
| `title_prefix5_query_coverage` | 查询的不同词中，被标题前五个词覆盖的比例。 |
| `title_query_char3_coverage` | 给每个词添加起止边界，各取连续三字符片段。计算标题覆盖的不同查询片段数在全部不同查询片段中的比例。 |
| `title_query_exact` | 规范化分词后，标题与查询的完整词序列相同时取 1。 |

单词查询的相邻词对、带间隔词序和多词短语三列均取 0。标题或查询分词为空时，此组全取 0。[实现](../src/factor_alignment.py)

## 二、约束证据，11 列

完全匹配要求商品满足查询提出的约束。此组分别记录明确吻合、明确冲突和缺少可比较证据。设备本体和配件的区分也为 E 与 C 的边界提供信号。

| 因子 | 计算方法 |
| --- | --- |
| `unit_conflict_rate` | 对查询出现过的各类规范化单位，统计标题有同单位且数值集合完全不相交的单位占比。 |
| `unit_no_comparable_rate` | 查询的单位类别中，标题没有提供同类单位的比例。 |
| `device_version_match` | 从查询和标题中匹配 iPhone、Pixel、OnePlus、Galaxy 的版本模式。任一共同设备系列有相同版本时取 1。 |
| `device_version_conflict` | 至少有一个可比较的共同设备系列，并且所有共同系列的版本集合均不相交时取 1。 |
| `device_intent_accessory_title` | 查询包含设备词且未识别出配件类别，标题却识别出配件类别时取 1。 |
| `accessory_intent_device_title` | 查询识别出配件类别，标题出现设备词且未识别出配件类别时取 1。 |
| `accessory_type_match` | 查询与标题识别出至少一个相同配件类别时取 1。 |
| `title_explicitly_excludes_query_term` | 查询明确要求排除的对象，也被标题以否定或排除短语明确排除时取 1。 |
| `title_explicitly_includes_query_exclusion` | 查询明确要求排除的对象，却被标题以 `with`、`includes` 等包含表达明确列出时取 1。 |
| `pack_quantity_match` | 用 `pack of N`、`N packs`、`N pcs` 等成组表达提取数量，查询与标题的数量集合有交集时取 1。 |
| `pack_quantity_conflict` | 查询和标题均能提取成组数量，且两个集合没有交集时取 1。 |

单位以既有别名表归一，仅比较同类单位中的数值。设备与配件关系来自有限词表及局部词序，否定对象和包装量来自固定文本模式。各列反映有无当前规则可识别的文本证据。查询未提出可解析的对应约束时，相关列取 0。[实现](../src/factor_intent.py)

## 三、跨字段证据，9 列

商品标题通常较短，卖点和详情可补充规格、数字及完整短语。此组保留正文对匹配的独立补充量，并核查商品属性是否同时出现在搜索词和标题。

| 因子 | 计算方法 |
| --- | --- |
| `query_body_coverage` | 正文中出现的不同查询词数除以查询不同词总数。 |
| `body_idf_coverage` | 正文命中的查询词训练 IDF 之和除以查询中训练已见词的 IDF 总和。 |
| `body_only_idf_coverage` | 只计正文出现而标题没有出现的查询词，分母沿用训练已见查询词的 IDF 总和。 |
| `body_exact_query_phrase` | 规范化后的完整查询词序列连续出现在正文时取 1。 |
| `body_unit_spec_coverage` | 正文覆盖的不同查询数字与单位组合数，占查询规格组合总数的比例。 |
| `body_only_number_coverage` | 查询数字集合中，出现在正文且没有出现在标题的比例。 |
| `semantic_body_minus_title` | 使用已有冻结编码器的两项余弦分，查询与正文相似度减去查询与标题相似度。 |
| `brand_query_title_agreement` | 同一商品的品牌字段作为连续词序列同时出现在查询和标题时取 1。 |
| `color_query_title_agreement` | 同一商品的颜色字段作为连续词序列同时出现在查询和标题时取 1。 |

词面与规格使用 A 的完整清洗正文 `body_clean`。语义分复用原特征，语义正文优先使用卖点，卖点缺失时使用详情。正文缺失时前七列保留空值。比例分母为 0 时取 0，品牌或颜色字段为空时相应的同时命中标记取 0。[实现](../src/factor_pool.py)

## 四、候选组相对位置，7 列

同一个分数在不同查询里的含义可能不同。把单商品绝对分转换为查询内百分位、距最优分差和排名分歧，可为固定候选组内的重排提供额外信息。

| 因子 | 计算方法 |
| --- | --- |
| `query_candidate_count` | 当前查询的候选配对数。 |
| `bm25_query_percentile`、`tfidf_query_percentile`、`semantic_title_query_percentile` | 分别按 BM25、TF-IDF 和标题语义分在查询内从低到高取秩。百分位等于「秩减 1」除以「候选数减 1」。并列取平均秩，单候选取 0.5。 |
| `bm25_gap_to_query_best`、`semantic_title_gap_to_query_best` | 当前查询内对应分数的最大值减去该商品的原始分。 |
| `semantic_minus_bm25_percentile` | 标题语义百分位减去 BM25 百分位。正值表示语义排名更靠前。 |

这一组只使用当前查询候选的已有分数和数量。线上应用须能够获得完整候选列表，并按照与训练一致的召回与截断口径重算。单条配对独立打分时直接使用前三组。候选列表的构成会影响相对分和候选数，跨候选来源或候选规模时应另行验证。[实现](../src/factor_pool.py)

## 五、如何评估

- **个别因子筛查。** 用训练中位数填补缺失。在训练集比较按因子升序和降序得到的 E 类 AP，固定得分方向后才计算验证 AP。同时记录有效比例、非零比例、不同取值数和与现有特征的最大绝对 Pearson 相关。单因子 AP 衡量单独排序能力。稀疏的冲突标记可能只在少数配对上有用。高相关因子可能与原有列提供相似信息，增量价值由模型对照决定。
- **因子组增量对照。** 逻辑回归和 LightGBM 使用同一固定切分，分别跑原 28 列、原特征逐一增加四个候选组、原特征加全部三个配对组以及原特征加全部四组，共七个版本。逻辑回归用训练中位数填补、标准化和固定正则，可直接利用连续比例和显式构造的交互。LightGBM 使用原生缺失分支，可以学习阈值、非线性关系和组间交互。同一模型的各个版本使用固定超参数。
- **指标。** 配对层评价 E 类 AP。查询内评价前五完全匹配精确率和二值 NDCG@5。AP 汇总全体验证配对，受不同查询之间得分可比性影响。后两项按各查询先取前五，P@5 汇总实际前五位的命中数和位置数，NDCG@5 取查询平均。无 E 候选的查询按 0 计入 NDCG，并记录组内数量。计算前五指标时，同分按 `example_id` 升序处理。
- **稳定性与解释。** 排序增量的 95% 区间在同一验证集做成对查询 bootstrap，按查询整体重抽样。区间描述当前验证查询抽样下的波动。分组结果仍采用原先的否定、其余长句、其余单词、其他四组。逻辑回归标准化系数和树的分裂增益用于定位信号，判断是否保留优先看同模型的验证增量、适用场景和分组稳定性。[评估脚本](../src/factor_assessment.py)

## 六、正式验证结果

| 输入 | 列数 | 逻辑回归 E 类 AP | 逻辑回归 P@5 | LightGBM E 类 AP | LightGBM P@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原特征 | 28 | 0.6101 | 0.5788 | 0.6276 | 0.5804 |
| 加全部配对因子 | 56 | 0.6324 | 0.5954 | 0.6531 | 0.5998 |
| 再加候选组因子 | 63 | 0.6368 | 0.5963 | 0.6613 | 0.6001 |

单独加组时，标题对齐带来的 AP 增量最大，逻辑回归和 LightGBM 分别提升 0.0159 和 0.0180。跨字段证据分别提升 0.0074 和 0.0086。约束证据的全体验证增量较小，分别提升 0.0017 和 0.0022。否定查询组的 AP 分别从 0.6283 升至 0.6343、从 0.6500 升至 0.6568。此处每个增量以各自模型的原 28 列为参照。[分块总体结果](../results/tables/factor_pool/block_assessment_validation.csv) · [分块查询类型结果](../results/tables/factor_pool/block_assessment_validation_groups.csv)

与原 28 列相比，加到 56 列后 P@5 提升 1.66 和 1.94 个百分点。按查询重抽样的 95% 区间分别为 1.17 至 2.14 个百分点、1.45 至 2.45 个百分点。继续加候选组因子后，P@5 仅再增加 0.09 和 0.03 个百分点。两个模型这一增量的区间均跨 0，NDCG@5 亦如此。建议 M2、M3 共用 56 列做下一版比较。候选组因子可用于支持完整候选列表且关注全局 AP 的单独实验。[排序增量与区间](../results/tables/factor_pool/ranking_delta_bootstrap_validation.csv)

字符三元片段覆盖在 35 个新因子中单独排序的 AP 最高，为 0.5778，验证集 E 基准比例为 0.4388。该列也在 56 列 LightGBM 中有最高分裂增益，在同版逻辑回归中有最大正标准化系数。正文独有的 IDF 覆盖刻画标题外的匹配补充，单因子 AP 为 0.4515，与最相关的原特征的训练相关性约 0.232。另有两个可能冗余的候选，标题 IDF 覆盖与原查询词覆盖的相关性为 0.973，品牌同时命中与原品牌提及的相关性为 0.970。需要缩减列数时，用保留其他列的逐列移除实验复核这两列。[单因子诊断](../results/tables/factor_pool/factor_diagnostics_validation.csv) · [模型重要度](../results/tables/factor_pool/model_importance_validation.csv)

## 七、复现与交接

从项目根目录运行。沿用 [原特征生成流程](features.md) 产出的开发与正式 28 列特征表，以及对应训练 BM25 统计。

```powershell
python -m pip install -r requirements-features.txt
python -B -m src.factor_pool --mode development
python -B -m src.factor_pool --mode formal
python -B -m src.factor_assessment --jobs 4 --trees 140 --bootstrap-resamples 1000
```

因子表按 `example_id` 与原特征和标签表一一对应。因子生成只读取所需文本、原有分数和分组信息。模型验证时另外使用 A 的标签。业务条件允许使用候选组因子时，才将其纳入模型输入。

| 交付位置 | 内容 |
| --- | --- |
| `data/processed/factor_pool/` | 正式 `factors_train.parquet` 和 `factors_validation.parquet`。开发表在同目录的 `development/` 下。 |
| `results/models/factor_pool_columns.json` | 原 28 列、四组新列、可为空的正文列及候选列表依赖。开发版本在 `results/models/development/`。 |
| `results/tables/factor_pool/factor_diagnostics_validation.csv` | 候选因子的有效率、出现率、单因子 AP 及与原特征的线性相关。 |
| `results/tables/factor_pool/block_assessment_validation.csv` | 两种模型各因子组版本的总体验证指标。 |
| `results/tables/factor_pool/block_assessment_validation_groups.csv` | 各查询类型的验证指标及查询规模。 |
| `results/tables/factor_pool/ranking_delta_bootstrap_validation.csv` | 三个主要版本比较的 P@5 和 NDCG@5 成对变化区间。 |
| `results/tables/factor_pool/model_importance_validation.csv` | 两种模型的诊断性重要度。 |

### 因子表验收

| 数据 | 配对数 | 新增因子 | 正文缺失配对数 |
| --- | ---: | ---: | ---: |
| 开发训练 | 10,267 | 35 | 951 |
| 开发验证 | 2,097 | 35 | 123 |
| 正式训练 | 336,414 | 35 | 28,322 |
| 正式验证 | 83,239 | 35 | 6,716 |

四份因子表的样本编号与对应输入逐条核对一致。正文缺失的行与前述七个正文因子的空值一一对应。额外在开发样本的 600 个查询组上独立核验了候选组计算。部分约束因子覆盖较窄，例如正式训练与验证中，包装数量冲突分别命中 561 和 80 条，设备版本冲突分别命中 391 和 107 条。这些列的评估需同时结合使用频率和分组表现。

## 后续实验

第二轮以 56 列为基线，细分 BM25 前五的候选不足和排序缺口，验证商品角色、目录词关联和同查询候选共识三个板块。[第二轮 EDA 与评测](factor_pool_round2.md)
