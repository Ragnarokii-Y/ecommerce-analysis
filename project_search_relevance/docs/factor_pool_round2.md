# B 组第二轮因子扩展与验证

本轮识别查询与商品是否完全匹配。ESCI 的 E 为正类，S、C、I 为负类。基线采用第一轮推荐的 56 列，包括原 28 列、标题对齐 8 列、约束证据 11 列、跨字段证据 9 列。新增商品角色、训练目录词项关联、候选标题邻域三组，共 22 列。其中 16 列可单条配对计算，加入基线后共 72 列。再启用 6 列候选标题邻域因子时共 78 列。[第一轮因子验证](factor_pool.md)

训练集为固定的 336,414 条配对，验证集为固定的 83,239 条配对。开发样本仅用于跑通生成流程。第二轮沿用第一轮验证集，因此指标用于探索性选择。正式测试集继续保留给 C 在方案冻结后做确认性评价。本轮候选因子和诊断只使用训练与验证数据。[固定数据与切分](../data/README.md)

## 训练集诊断与扩展依据

正式训练集的 83,550 个 BM25 首五位置中，有 44,691 个 E，占 53.49%。在同一候选池内，如果每个查询都把现有的 E 尽量排进前五，首五最多有 71,154 个 E，占 85.16%。共有 38,859 个非 E 位置，其中 26,463 个位置可由候选中的 E 替换，占 68.10%。其余 12,396 个位置占 31.90%，源于候选中的 E 数量不足。否定组中，可替换部分占该组首五非 E 的 78.52%。上限反映当前候选池的可排序空间。[训练集候选上限](../results/tables/factor_pool_round2/training_candidate_headroom.csv)

BM25 首五的非 E 中，S 有 24,573 条，C 有 4,061 条，I 有 10,225 条，分别占 63.24%、10.45% 和 26.31%。S 的数量最多，说明完全匹配和可替代的区分关系到首五质量。现有配件规则触发的 494 条设备查询对配件标题的首五配对，有 309 条为非 E，其中 170 条为 C。单位值冲突和明确包含被排除对象的首五配对，非 E 分别占 482/600 和 554/674。这些切片支持用更一般的主商品与兼容对象角色入模，并保留明确约束证据。

BM25 与标题语义排序共同进入各自首五的配对中，非 E 占 42.92%，仅进 BM25 首五的配对中占 52.04%。仅进标题语义首五的配对中，E 占 47.73%，接近仅进 BM25 首五的 47.96%。两类分数共同靠前可提供一致性证据。训练目录关联和候选邻域的增量仍以验证对照为依据。[训练集诊断切片](../results/tables/factor_pool_round2/training_top5_diagnostic_slices.csv)

应用第二轮因子后，在未识别出查询角色从句的查询中，若查询词仅在标题的兼容对象部分匹配，BM25 首五的非 E 比例为 63.34%。查询词匹配标题主商品部分的切片中为 49.90%。对有未直接命中的词、且查询词均在目录词表内的配对，有目录关联支持的切片中，首五非 E 占 47.79%，无此支持的切片中占 54.22%。按两个邻域参照相似度是否达到诊断阈值 0.20 分组，两项都达到、仅一项达到、两项都未达到时，首五非 E 分别占 42.60%、48.11%、56.26%。这些切片为因子设计提供训练集依据。业务增量由固定模型在验证集上检验。[第二轮因子训练切片](../results/tables/factor_pool_round2/training_new_signal_slices.csv)

## 一、商品角色，9 列

第一轮的约束因子主要比较字面规格、少数设备系列、否定和配件类型。新增角色因子在标题里近似区分主商品与兼容对象，适用于滤芯、耗材、线材等多个品类。例如查询 `Dyson V7` 时，标题 `filter compatible with Dyson V7` 的完整查询词仅出现在兼容对象一侧。查询 `filter for Dyson V7` 时，同一标题的商品角色和兼容对象则分别提供匹配证据。

在查询和标题中取第一个有效的关系线索，两侧须都有内容词。显式线索包括 `compatible with`、`replacement for`、`designed for`、`works with` 和 `fits`。普通 `for` 还要求前四个词内有配件或用途名词，排除常见时长和人群表达，允许 `2006 Honda` 等年代加车型对象。线索前两个词中出现否定标记时跳过该线索。没有有效切分的一侧将全文作为主商品部分。两侧均未切分时，该组全记为 0。

以 `Q主`、`Q参`、`T主`、`T参` 表示查询和标题两侧去重后的内容词集合。加权覆盖率为查询侧命中的词权重之和除以该查询侧的总词权重。使用训练标题的 BM25 IDF，词表外词使用该侧已知词的最大 IDF，该侧全部未见时统一取 1。分母为空时记为 0。

| 因子 | 计算方法 |
| --- | --- |
| `title_has_role_clause` | 标题成功切分出主商品和参考对象时取 1。 |
| `query_has_role_clause` | 查询成功切分出主商品和参考对象时取 1。 |
| `query_main_in_title_main_idf` | `Q主` 被 `T主` 覆盖的加权比例。 |
| `query_main_in_title_reference_idf` | `Q主` 被 `T参` 覆盖的加权比例。 |
| `query_main_in_title_reference_only_idf` | `Q主` 中仅在 `T参` 出现、未在 `T主` 出现的词权重占比。 |
| `query_reference_in_title_reference_idf` | `Q参` 被 `T参` 覆盖的加权比例。 |
| `query_reference_in_title_main_only_idf` | `Q参` 中仅在 `T主` 出现、未在 `T参` 出现的词权重占比。 |
| `title_main_query_content_precision` | 两侧主商品共有的不同内容词数除以标题主商品的不同内容词总数。 |
| `both_query_roles_fully_aligned` | 查询与标题均有角色切分，且 `Q主` 完整包含于 `T主`、`Q参` 完整包含于 `T参` 时取 1。 |

切分是词序规则，表达多个兼容对象、用途或否定范围时存在误差。作用是给模型提供主商品和对象可能对调的线索。[实现](../src/factor_roles.py)

## 二、训练目录词项关联，7 列

标题和查询字面不相交时，原版 Model2Vec 提供通用语义相似度。此组增加来自本项目训练商品标题的领域词项关联，衡量双方未直接命中的词是否曾在目录中共同出现。关联有助于识别领域短语和相关表达，也可能反映同一商品类别中的互补或关联概念。

取规范化后去重的训练标题。词表最多 4,000 词，词项至少出现在 30 个不同标题，至多出现在 20% 的标题。若词项 \(i,j\) 出现在 \(c_{ij}\) 个标题，分别出现在 \(d_i,d_j\) 个标题，训练标题总数为 \(N\)，则计算正的归一化 PMI，再乘样本收缩项。

\[
s_{ij} = \frac{\log\{c_{ij}N/(d_i d_j)\}}{-\log(c_{ij}/N)}
           \times\frac{c_{ij}}{c_{ij}+20}.
\]

词项对至少共同出现 12 次，排除自配对、在所有标题都共同出现及非正 PMI 的词项对，得分限制在 0 至 1。按得分每词保留 24 个邻居，同分按内部词表序号排序。截断使查询到标题和标题到查询可能不同。关联阈值为 0.12。正式训练目录实际使用 285,948 个不同标题，保留 4,000 词和 94,152 条有方向的邻居关系，验证阶段复用该目录。

设 \(U=Q\setminus T\) 为标题没有直接命中的查询词，\(V=T\setminus Q\) 为标题额外词。最佳关联是某词到对侧集合中所有可查邻居的最大分。无可查邻居时该词得分为 0。

| 因子 | 计算方法 |
| --- | --- |
| `catalog_query_vocab_coverage` | 训练目录词表覆盖的不同查询词数除以查询不同词总数。 |
| `catalog_unmatched_query_supported_rate` | \(U\) 中到 \(V\) 的最佳关联至少为 0.12 的词占比。 |
| `catalog_unmatched_query_best_mean` | \(U\) 各词到 \(V\) 的最佳关联均值。 |
| `catalog_unmatched_query_best_max` | \(U\) 各词到 \(V\) 的最佳关联最大值。 |
| `catalog_unmatched_title_best_mean` | \(V\) 各词到 \(U\) 的最佳关联均值。 |
| `catalog_query_soft_coverage` | 查询直接命中的不同词数，加 \(U\) 的最佳关联分之和，再除以查询不同词总数。 |
| `catalog_mutual_unmatched_query_rate` | \(U\) 中存在一个 \(V\) 词，两方向关联都至少为 0.12 的比例。 |

词表外词计入相应集合分母，关联取 0。分母为 0 时取 0。[实现](../src/factor_catalog.py)

## 三、候选标题邻域，6 列

第一轮候选组因子度量单个商品的查询内排名和与最高分的差距。本轮把同一查询的候选标题两两比较，衡量当前标题是否接近同组的相似标题或高分参照项。标题向量使用训练标题上已拟合的 TF-IDF，候选之间的相似度为标题向量的归一化点积。每次计算排除当前商品自身。

| 因子 | 计算方法 |
| --- | --- |
| `peer_title_nearest_similarity` | 与任一其他候选标题的最大余弦相似度。 |
| `peer_title_top3_mean_similarity` | 与最相近三个其他候选的相似度均值，不足三个时取实际数量。 |
| `peer_title_close_fraction` | 与当前标题相似度至少为 0.65 的其他候选数，除以其他候选总数。 |
| `peer_bm25_anchor_mean_similarity` | 与其他 BM25 正分候选中最高三个的标题相似度均值，保留截点并列。 |
| `peer_semantic_anchor_mean_similarity` | 与其他标题语义正分候选中最高三个的标题相似度均值，保留截点并列。 |
| `peer_nearest_weighted_query_coverage` | 取标题相似度前三名及其截点并列候选的查询词面覆盖率，以与当前标题的正余弦为权重求均值。 |

单候选查询的本组全取 0，参照项或正权重不存在时对应列取 0。该组用于已有候选列表的重排，需要可在评分时取得完整候选组，并按同一候选边界计算。候选来源和截断深度改变时需要重新验证。[实现](../src/factor_pool_round2.py)

## 四、评估设计

- **训练集诊断。** 对每个查询，计算 BM25 首五中实际 E 数和候选可达到的 E 上限。上限为候选中的 E 数与实际首五位置数的较小值。首五位置数减去这个上限是候选不足造成的空位，上限减去实际 E 数是现有候选内可通过排序挽回的空位。按否定、其余长句、其余单词、其他查询分组统计，并检查 BM25 与标题语义首五的一致性以及角色、约束、字段证据切片。
- **单因子诊断。** 方向由训练集单因子 AP 选出，再按固定方向计算验证集 AP。同时记录有效率、非零比例、不同取值数以及和 56 列基线的最大绝对 Pearson 相关。它描述信号覆盖和独立排序能力，保留决策需要看多特征增量。
- **固定模型对照。** 逻辑回归固定使用训练中位数填补、标准化和 `C=1`，LightGBM 固定 140 棵树和种子 42。两个模型各跑 56 列基线、单独加三组中的每组、全部配对因子 72 列、全部因子 78 列。全局用 E 类 AP，查询内用 P@5 和二值 NDCG@5。P@5 汇总实际首五位置，NDCG@5 按查询平均，无 E 候选的查询取 0。排序并列按 `example_id` 升序处理。
- **稳定性对照。** 主要版本及单加因子组的 P@5 和 NDCG@5 增量，用固定种子对验证查询做 1,000 次成对重抽样来计算 95% 区间。区间衡量当前验证查询组成下的不确定性，属于复用验证集上的探索性比较，未做多重比较校正。[评估实现](../src/factor_round2_assessment.py)

## 五、正式验证结果

| 输入 | 列数 | 逻辑回归 E 类 AP | 逻辑回归 P@5 | 逻辑回归 NDCG@5 | LightGBM E 类 AP | LightGBM P@5 | LightGBM NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 第一轮配对基线 | 56 | 0.6324 | 0.5954 | 0.6776 | 0.6531 | 0.5998 | 0.6838 |
| 单加商品角色 | 65 | 0.6345 | 0.5944 | 0.6770 | 0.6544 | 0.5988 | 0.6828 |
| 单加目录关联 | 63 | 0.6315 | 0.5933 | 0.6763 | 0.6544 | 0.6000 | 0.6845 |
| 单加候选标题邻域 | 62 | 0.6403 | 0.5977 | 0.6777 | 0.6659 | 0.6039 | 0.6851 |
| 加两组配对因子 | 72 | 0.6336 | 0.5933 | 0.6773 | 0.6560 | 0.5994 | 0.6839 |
| 加全部三组因子 | 78 | 0.6417 | 0.5969 | 0.6770 | 0.6675 | 0.6054 | 0.6863 |

单加候选标题邻域时，两模型的总体 AP 和 P@5 增幅均为各组最高。62 列 LightGBM 相比 56 列的 P@5 增加 0.412 个百分点，按查询成对重抽样的 95% 区间为 0.014 到 0.852 个百分点。78 列 LightGBM 相比 56 列，E 类 AP 从 0.6531 升至 0.6675，P@5 增加 0.560 个百分点，95% 区间为 0.134 到 1.010 个百分点。相较 72 列，78 列的 P@5 增加 0.598 个百分点，95% 区间为 0.201 到 1.034 个百分点。其余排序指标增量区间跨零。[总体指标](../results/tables/factor_pool_round2/block_assessment_validation.csv) · [分组指标](../results/tables/factor_pool_round2/block_assessment_validation_groups.csv) · [排序增量区间](../results/tables/factor_pool_round2/ranking_delta_bootstrap_validation.csv)

目录软覆盖的单因子验证 AP 为 0.5566，在本次 22 列中最高。它与现有查询词覆盖率在训练集的绝对相关为 0.9685，单加目录关联后的总体收益较小。主实验可继续给 M2 和 M3 使用相同的 56 列配对输入。能取得完整候选列表时，62 列可作为精简版 LightGBM 重排对照，78 列是本轮验证 P@5 最高的 LightGBM 版本。正式比较待方案冻结后用官方测试集确认。[单因子诊断](../results/tables/factor_pool_round2/factor_diagnostics_validation.csv) · [模型重要度](../results/tables/factor_pool_round2/model_importance_validation.csv)

## 六、复现和文件交付

从项目根目录运行。先完成对应开发版及正式版的 A 配对表、原始 28 列和第一轮因子表。第二轮读取匹配阶段的第一轮列清单、原 28 列特征、训练 BM25 统计和已拟合的 TF-IDF。第二轮因子表用 `example_id` 与原 28 列、第一轮配对因子和标签逐条连接。

```powershell
python -m pip install -r requirements-features.txt
python -B -m src.factor_pool_round2 --mode development
python -B -m src.factor_round2_assessment --stage eda
python -B -m src.factor_pool_round2 --mode formal
python -B -m src.factor_round2_assessment --stage eda-factors
python -B -m src.factor_round2_assessment --stage ablation --jobs 4 --trees 140 --bootstrap-resamples 1000
```

| 路径 | 用途 |
| --- | --- |
| `data/processed/factor_pool_round2/factors_train.parquet`、`factors_validation.parquet` | 正式训练和验证的 22 列候选因子及样本编号。 |
| `data/processed/factor_pool_round2/development/` | 开发版训练、验证因子表。 |
| `results/models/factor_pool_round2_columns.json` | 56 列基线、三组新增列名、候选组计算依赖。 |
| `results/models/factor_catalog_round2.npz` | 冻结训练目录、邻居表、关联分和拟合参数。开发资产在模型目录的 `development/` 下。 |
| `results/tables/factor_pool_round2/training_candidate_headroom.csv` | 候选上限及 BM25 首五可挽回空位。 |
| `results/tables/factor_pool_round2/training_top5_diagnostic_slices.csv` | BM25 首五中的词面、语义及其他诊断切片。 |
| `results/tables/factor_pool_round2/training_new_signal_slices.csv` | 应用第二轮因子后的角色、目录和候选邻域训练集切片。 |
| `results/tables/factor_pool_round2/factor_diagnostics_validation.csv` | 验证集单因子诊断。 |
| `results/tables/factor_pool_round2/block_assessment_validation.csv`、`block_assessment_validation_groups.csv` | 两模型的总体和分组指标。 |
| `results/tables/factor_pool_round2/ranking_delta_bootstrap_validation.csv` | 排序增量的成对查询区间。 |
| `results/tables/factor_pool_round2/model_importance_validation.csv` | 逻辑回归标准化系数和 LightGBM 分裂增益。 |

四张新因子表已按 A 的样本编号逐条核对。开发训练、开发验证、正式训练和正式验证分别为 10,267、2,097、336,414 和 83,239 条，均有 22 个新增因子。各表编号唯一、顺序一致，所有因子值有限且在 0 到 1 之间。
