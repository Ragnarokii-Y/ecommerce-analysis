# 搜索相关性数据说明

本项目使用 Amazon Science 发布的 **Shopping Queries Dataset（ESCI）**。每条配对由一个真实搜索词、一个候选商品和人工相关性标签组成。数据于 2022 年公开，官方论文说明了采样与标注流程，具体采集日期未在论文的数据说明中列出。上游仓库采用 Apache-2.0 许可证。 [官方论文](https://arxiv.org/html/2206.06588) · [上游许可证](https://github.com/amazon-science/esci-data/blob/7916cdf6ab75a462e77f20ab40428a10923998d5/LICENSE)

## 获取和校验原始文件

项目固定使用 Amazon Science 仓库提交 `7916cdf6ab75a462e77f20ab40428a10923998d5` 的两张 Parquet 表。以下命令从项目根目录 `project_search_relevance/` 运行，文件保存于 `data/raw/esci/`。GitHub 在 `media.githubusercontent.com` 提供 Git LFS 文件内容。 [固定版本的官方数据目录](https://github.com/amazon-science/esci-data/tree/7916cdf6ab75a462e77f20ab40428a10923998d5/shopping_queries_dataset)

```bash
mkdir -p data/raw/esci
esci_source='https://media.githubusercontent.com/media/amazon-science/esci-data/7916cdf6ab75a462e77f20ab40428a10923998d5/shopping_queries_dataset'
for esci_name in shopping_queries_dataset_examples.parquet shopping_queries_dataset_products.parquet; do
  curl --fail --location --retry 3 --continue-at - \
    --output "data/raw/esci/$esci_name" "$esci_source/$esci_name" || break
done
```

下载完成后核对两份文件的 SHA-256。两项都显示 `OK` 后即可使用。

```bash
(cd data/raw/esci && shasum -a 256 -c <<'SHA256'
4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a  shopping_queries_dataset_examples.parquet
25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265  shopping_queries_dataset_products.parquet
SHA256
)
```

| 文件 | 官方文件大小（字节） | 用途 |
|---|---:|---|
| `shopping_queries_dataset_examples.parquet` | 51,286,808 | 搜索词、候选商品、标签、版本标记和官方切分 |
| `shopping_queries_dataset_products.parquet` | 1,108,857,465 | 商品标题、描述、卖点、品牌和颜色 |

`shopping_queries_dataset_sources.csv` 是可选的查询来源表，核心实验使用上述两张表。 [Amazon Science 文件及字段说明](https://github.com/amazon-science/esci-data/tree/7916cdf6ab75a462e77f20ab40428a10923998d5#usage)

## 原始字段和项目口径

| 表 | 字段 | 含义 |
|---|---|---|
| 配对表 | `example_id`、`query_id`、`query` | 配对编号、查询编号和搜索词原文 |
| 配对表及商品表 | `product_id`、`product_locale` | 商品与站点，合起来作为商品连接键 |
| 配对表 | `esci_label` | E 完全匹配、S 可替代、C 互补、I 不相关 |
| 配对表 | `small_version`、`large_version` | 官方数据版本标记，本项目按 `small_version == 1` 选样本 |
| 配对表 | `split` | 官方 `train`、`test` |
| 商品表 | `product_title`、`product_description`、`product_bullet_point` | 商品标题、描述和卖点 |
| 商品表 | `product_brand`、`product_color` | 品牌和颜色 |

本项目筛选 `small_version == 1` 且 `product_locale == "us"`。模型目标为完全匹配，项目标签 `y_true` 的映射为 **E=1，S/C/I=0**，并保留原始 `esci_label`。项目验证集在数据构建阶段从官方训练集按 `query_id` 分组划出，官方测试集用于冻结后的正式评估。

## 本地原始文件核查（2026-11-28）

两张原始表于 2026-11-28 经公开镜像获取，文件大小及完整文件的 SHA-256 均与上游固定提交的 Git LFS 指针相符。已用 PyArrow 读取两张表的元数据和记录批次。 [镜像文件目录](https://huggingface.co/datasets/khanmu2003/amazon-shopping-queries-dataset/tree/main)

- 配对表有 **2,621,288 行**。`split` 为 `train` 或 `test`，`esci_label` 为 E、S、C、I。`example_id`、`query_id`、版本标记为 `int64`。业务文本、商品编号、站点、切分与标签为 `string`。表里另有存储索引 `__index_level_0__`，配对编号使用 `example_id`。
- 商品表有 **1,814,924 行**。七个原始字段均为 `string`，包括商品编号、站点、标题、描述、卖点、品牌和颜色。

| 数据范围 | 官方切分 | 配对数 | 唯一 `query_id` 数 |
|---|---|---:|---:|
| 原始配对表 | `train` | 1,983,272 | 99,684 |
| 原始配对表 | `test` | 638,016 | 30,969 |
| 美国英语小版本，清洗前 | 合计 | 601,354 | 29,844 |
| 美国英语小版本，清洗前 | `train` | 419,653 | 20,888 |
| 美国英语小版本，清洗前 | `test` | 181,701 | 8,956 |

以上是直接读取原始配对表的核查结果。正式数据规模在拼表、清洗和项目切分后生成。

## 构建清洗后的配对表

从项目根目录运行。以下依赖版本已在 Python 3.14.7 环境验证。

```bash
python -m pip install pandas==3.0.5 pyarrow==26.0.1 PyYAML==6.0.3
python -m src.build_data --config config.yaml
```

脚本读取 `config.yaml`，路径相对于配置文件目录。产出 `data/processed/pairs_clean.parquet` 和 `results/tables/data_quality.csv`。配对表按原始 `example_id` 排序，保留 `official_split`，用作下一步分组切分的输入。质量表中的 `denominator` 给出各比例的计算范围，`rate` 为 0 到 1 的比例。

- 以 `product_id + product_locale` 左连接，校验多对一和连接行数。商品记录完全重复时去重，同键内容冲突时排除该商品键并记录，匹配不到可用商品的配对剔除。
- 以 `query_id + product_id + product_locale` 识别重复配对。标签冲突时剔除该配对的全部记录。同标签重复时优先保留官方测试记录，再取最小 `example_id`。在去重前后核对跨官方切分的 query 和配对。
- 原始 `query` 和商品文本列用于追溯。`query_clean`、`title_clean`、`body_clean` 解码 HTML 实体、去标签并统一空白，保留大小写、数字与型号。清洗后 query 或标题为空的行剔除。`body_clean` 依次连接清洗后的卖点和描述，用一个空格隔开。
- 描述、卖点、品牌和颜色的原始空值填空字符串，清洗后无有效文本时分别标记 `description_missing`、`bullet_missing`、`brand_missing`、`color_missing`。`body_missing` 表示卖点和描述均无有效文本。`y_true` 为整数，E 为 1，S/C/I 为 0。

### 清洗结果（2026-11-28）

清洗后保留 **601,354 条配对**，覆盖 **29,844 个 query** 和 **482,105 个商品键**。所有配对均连接成功，筛选后没有因重复、冲突或空 query／标题而删除的配对。清洗前后官方 train/test 的 `query_id` 交集均为 0。

| 原始标签 | 配对数 | 占比 |
|---|---:|---:|
| E | 261,527 | 43.49% |
| S | 211,191 | 35.12% |
| C | 27,189 | 4.52% |
| I | 101,447 | 16.87% |

可选字段缺失率按配对计。描述缺失 49.94%，卖点缺失 11.66%，品牌缺失 4.93%，颜色缺失 30.76%。卖点与描述均无有效文本的配对占 8.37%。

## 固定切分与开发样本

从项目根目录运行以下命令，读取已生成的 `pairs_clean.parquet` 并重建切分清单和开发样本。

```bash
python -m src.build_data --config config.yaml --stage split
```

以 `query_id` 为分组单位。官方测试集保留为正式 `test`。将官方训练集的唯一 `query_id` 升序排列，用种子 `42` 无放回抽取约 20%（四舍五入到 4,178 个）作为 `validation`，其余归入 `train`。三组 `query_id` 两两无交集。

| 正式切分 | 唯一查询数 | 配对数 |
|---|---:|---:|
| `train` | 16,710 | 336,414 |
| `validation` | 4,178 | 83,239 |
| `test` | 8,956 | 181,701 |

`data/processed/split_manifest.csv` 每条配对一行，记录 `example_id`、`query_id`、`product_id`、`official_split` 和 `split`。完整数据交接时以此清单为准，通过 `example_id` 与清洗表连接。

### 给组员的开发样本

从各自的正式集合按同样的固定种子抽取开发查询，保留每个入选查询的全部清洗后配对。两份样本均来自官方训练集，均覆盖 E 和非 E。

| 文件（位于 `data/processed/`） | 查询数 | 配对数 | E 配对数 |
|---|---:|---:|---:|
| `sample_train.parquet` | 500 | 10,267 | 4,360 |
| `sample_validation.parquet` | 100 | 2,097 | 977 |

```python
import pandas as pd

train = pd.read_parquet("data/processed/sample_train.parquet")
validation = pd.read_parquet("data/processed/sample_validation.parquet")
```

| 字段 | 使用方式 |
|---|---|
| `example_id`、`query_id` | 用 `example_id` 连接特征、标签及预测表，用 `query_id` 做查询级分组 |
| `product_id`、`product_locale` | 商品编号和站点，可用于商品信息关联与去重 |
| `official_split`、`split` | 分别表示官方归属和项目归属，训练和验证以 `split` 为准 |
| `esci_label`、`y_true` | 原始 E/S/C/I 标签和二分类标签，E=1，S/C/I=0，用于训练目标与评价 |
| `query`、`product_title`、`product_description`、`product_bullet_point` | 查询和商品原始文本，用于案例或自定义特征 |
| `product_brand`、`product_color` | 商品品牌和颜色 |
| `query_clean`、`title_clean`、`body_clean` | 清洗后的查询、标题和正文，可直接作为文本特征输入 |
| `description_missing`、`bullet_missing`、`brand_missing`、`color_missing`、`body_missing` | 布尔缺失标记，`True` 表示该字段无有效文本 |

TF-IDF、BM25 的语料统计以及需要拟合的预处理在训练集计算。验证集用于变换、比较模型和选择参数。正式测试集用于规则冻结后的评估。

## 正式数据交接

从项目根目录运行以下命令。导出使用已有的 `pairs_clean.parquet` 和 `split_manifest.csv`，按 `example_id` 一对一核对身份和切分。

```bash
python -m src.build_data --config config.yaml --stage publish
```

| 项目切分 | 正式文件（位于 `data/processed/`） | 查询数 | 配对数 | E 配对数 |
|---|---|---:|---:|---:|
| `train` | `pairs_train.parquet` | 16,710 | 336,414 | 145,296 |
| `validation` | `pairs_validation.parquet` | 4,178 | 83,239 | 36,523 |
| `test` | `pairs_test.parquet` | 8,956 | 181,701 | 79,708 |
| 合计 | 三组并集 | 29,844 | 601,354 | 261,527 |

正式表与开发样本字段和 Parquet 类型一致，按 `example_id` 排序。B/C 可将读取路径换成 `pairs_train.parquet` 和 `pairs_validation.parquet` 进行完整训练与验证。正式测试配对全部来自官方测试集，留作冻结后的评价；`split_manifest.csv` 可供 C 核对三组归属。两份开发样本已与正式表按入选的 `query_id` 核对，配对和字段数据一致。

`results/tables/data_summary.csv` 提供正式三组及合计的数据统计。`product_keys` 为各组不同 `product_id + product_locale` 组合数，`all` 取三组并集。`label_E`、`label_S`、`label_C`、`label_I` 为原始标签计数。`label_1` 为 E，`label_0` 为 S/C/I 合计，`positive_rate` 为 E 所占比例。D 可同时使用 `data_quality.csv` 获取拼表和清洗质量统计。质量表的 `clean_official_train` 和 `clean_official_test` 对应清洗后的官方切分，正式切分规模以数据汇总为准。

## Home Depot 数据

Home Depot Product Search Relevance 提供真实查询和商品配对，以及至少三位标注员给出的平均相关性评分。单人标注使用 1、2、3 三档，其中 3 为完全匹配。组内 train、validation 和留出 test 都从有评分的竞赛 `train.csv` 产生。 [Kaggle 数据说明](https://www.kaggle.com/competitions/home-depot-product-search-relevance/data) · [本地标注说明](../../home-depot-product-search-relevance/relevance_instructions.docx)

### 原始包和构建命令

把竞赛原始压缩包放入与 `project_search_relevance/` 同级的 `home-depot-product-search-relevance/`。构建直接读取 ZIP，三张表的已核对输入如下。

| 原始文件 | 读取编码 | 原始行数 | 用途 |
|---|---|---:|---|
| `train.csv.zip` | Latin-1 | 74,067 | 查询、候选商品、标题、平均相关性评分 |
| `product_descriptions.csv.zip` | UTF-8 | 124,428 | 商品描述 |
| `attributes.csv.zip` | UTF-8 | 2,044,803 | 商品卖点、品牌、颜色 |

依赖与 ESCI 数据准备相同。从项目根目录执行以下命令。Home Depot 的路径、切分和标签参数见 `config.yaml` 的 `home_depot` 段。

```bash
python -m src.build_home_depot --config config.yaml
```

### 清洗规则与字段映射

- 保留原 `id` 为 `example_id`，`product_uid` 转为字符串 `product_id`。用商品编号对一行一商品的描述及属性左连接。保留原查询和标题，另生成 `query_clean` 和 `title_clean`。
- `query_group` 为清洗后搜索词经 Unicode NFKC、大小写折叠和空白归一化所得，用它分组与去重。`query_id` 按 `query_group` 排序后稳定编号。同一分组词与商品重复时，同分留最小 `example_id`，评分冲突时剔除整个重复组。实际剔除 5 组、10 条配对。
- 描述、卖点、品牌、颜色由商品表和属性表取得。卖点按 `BulletNN` 的编号排序后合并，品牌取 `MFG Brand Name`，颜色按 `Color/Finish`、`Color`、`Color Family`、`Color/Finish Family` 的顺序取首个有效属性。同商品同属性键清洗后的值等同则合并，有冲突的属性键置为不可用，颜色可继续按优先级回退。`body_clean` 按卖点、描述顺序拼接。保留可选字段缺失标记。
- 保留连续评分 `relevance`。本次交付默认 `relevance >= 3.0` 时 `y_true=1`，其余为 0。默认值依据标注说明的最高档，训练集有 13,268 条 3.00 分配对，占训练集 25.61%。B/C 交接时可复核这个定义；如组内确认采用另一界线，统一修改 `positive_relevance` 后重建，查询归属与开发样本编号由切分参数决定。
- 两套数据的共同字段名和 Parquet 类型一致。Home Depot 的 `esci_label` 为兼容列，值为空；监督训练使用 `y_true`。新增 `query_group` 和 `relevance` 供分组核查和评分解释。所有配对的 `official_split` 为竞赛 `train`，局部训练、验证和留出测试使用项目 `split`。

实际保留 74,057 条配对、11,793 个规范化查询、54,666 个商品。描述拼接全覆盖，拼接前后配对数一致。按配对计，卖点缺失 23.66%，品牌缺失 23.67%，颜色缺失 58.10%。颜色和品牌特征依赖缺失标记。

### 切分与交接文件

种子 `42`。从排序后的唯一 `query_id` 抽取约 15% 作为留出测试，再从剩余查询抽取原始查询总数的约 15% 作为验证，其余约 70% 用于训练。三组查询互斥。开发样本固定在相应的正式组内按查询抽取，保留入选查询的所有清洗后配对。

| 文件（位于 `data/processed/home_depot/`） | 查询数 | 配对数 | 正类数 |
|---|---:|---:|---:|
| `pairs_train.parquet` | 8,255 | 51,808 | 13,268 |
| `pairs_validation.parquet` | 1,769 | 11,271 | 2,913 |
| `pairs_test.parquet` | 1,769 | 10,978 | 2,941 |
| `sample_train.parquet` | 500 | 3,123 | 775 |
| `sample_validation.parquet` | 100 | 610 | 147 |

B/C 可以先使用两份开发表及字段映射，正式测试表留到流程冻结后评估。`split_manifest.csv` 逐条记录 `example_id` 与官方、项目切分。D 可使用 `results/tables/home_depot/data_summary.csv` 和 `data_quality.csv` 核对规模、标签、训练评分分布和缺失情况。
