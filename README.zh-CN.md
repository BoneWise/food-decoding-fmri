# Whole-brain fMRI decoding of subjective food value

[English](README.md) | 简体中文

以下论文的代码、精简结果表与稿件：

> **Whole-Brain fMRI Decoding of Subjective Food Value: Cross-Participant Generalization and Spatial Attribution.** 预印本，2027 年 1 月修订。

- **[最新预印本（2027 年 1 月）](paper/preprint_2027-01.pdf)**，未经同行评审。
- 本说明与 `results/december_2026/` 对应 [2026 年 12 月版](paper/preprint_2026-12.pdf)。
- **原始预印本：**[2026 年 10 月](paper/main.pdf)。其中的 CNN 结果与归因结论已被 12 月的结果取代。
- 2026 年 11 月 15 日的作者稿早于这些结果，已从当前版本中移除。

本仓库不分发影像数据。分析使用两个公开数据集：[OpenNeuro ds007267](https://openneuro.org/datasets/ds007267)（Sugawara et al., 2026, *Scientific Data*）用于训练与测试，[OpenNeuro ds007693](https://openneuro.org/datasets/ds007693)（Hutelin et al., 2026, *Nature Metabolism*）作为独立测试集。

## 摘要

以往用脑活动预测食物价值的研究，大多在同一被试内训练和测试，或只分析预先划定的估值脑区。本研究关心的是：哪些全脑模式携带在个体之间共享的主观食物价值信息。我们使用一个密集采样的食物估值 fMRI 数据集（解码分析 30 人），从解剖对齐的全脑活动中解码未参与训练的被试对食物“想吃程度”的高、低评分。输入为单个试次，或少数同评分试次的平均。线性支持向量机（SVM）与三维卷积神经网络（CNN）的平衡准确率最高分别为 63.8% 和 59.9%。两种模型不经重训，也能在一个独立的食物出价（支付意愿）数据集（N = 52）上高于机会水平地解码价值。在不预设感兴趣区的情况下，逐被试 SVM 前向模式与 CNN Layer-CAM 归因图汇聚于后内侧、扣带与左侧额下回皮层。带符号的前向模式中，高价值对应内侧估值区、后内侧区与海马旁区活动升高；低价值对应双侧额下回与右侧额中回活动升高。因此，跨被试的食物价值解码所用的信息来自内侧估值–记忆网络与外侧前额叶网络这两个相互对立的系统，而不只是局部估值脑区。

## 表 1. 跨被试解码

| k | 低/高 | 输入数 | CNN BA (%) | SVM BA (%) |
|---|---:|---:|---:|---:|
| ***训练数据集*** | | | | |
| 1 | 3,426/3,612 | 7,038 | 54.94 ± 7.28 | 57.87 ± 5.96 |
| 3 | 1,133/1,193 | 2,326 | 59.87 ± 11.26 | 63.80 ± 10.33 |
| 6 | 559/588 | 1,147 | 59.58 ± 15.36 | 63.33 ± 15.76 |
| ***独立数据集*** | | | | |
| 1 | 1,440/1,437 | 2,877 | 55.27 ± 8.84 | 53.33 ± 7.56 |
| 6 | 1,440/1,437 | 2,877 | 54.58 ± 7.88 | 54.94 ± 7.34 |

BA 为被试平均平衡准确率 ± 样本标准差。训练数据集（ds007267）：模型在相同 k 下训练与测试（种子 42 的分组；30 名留出被试；十折留被试交叉验证）。独立数据集（ds007693）：在 k 下训练的模型不经重训直接用于单试次（52 人；高、低价值为每人按 run 去均值出价的上、下四分位）。k 为平均进一个输入的同评分试次数。各解码器的细节见 [results/december_2026/README.md](results/december_2026/README.md)。

## 主要发现

1. **解码可跨个体、跨数据集泛化。**在训练数据集中，两种解码器在每个平均水平上都能高于机会水平地区分留出被试的高、低价值，且每个水平上 SVM 都优于 CNN。不经重训用于独立数据集的单试次时，四个受检解码器均高于机会水平（53.33%–55.27%；Holm p ≤ .003）。
2. **平均主要作用于测试端。**对线性 SVM 交叉训练端与测试端的平均水平后发现，同评分试次平均提高跨被试准确率，主要是因为留出测试输入变得更可靠；用平均后的输入训练对准确率影响很小，不同平均水平训练出的权重也相近。该 SVM 分析与 10 月预印本相同，结果表在 `results/reference/granularity/`。
3. **两种方法汇聚于后内侧、扣带与左侧额下回皮层。**在 112 个 Harvard-Oxford 脑区中，逐被试 SVM 前向模式与 CNN Layer-CAM 的前 20 名有 8 个重合（随机期望 3.6 个；单侧超几何 P = .009）：双侧后扣带、双侧楔前叶、双侧旁扣带、左侧前扣带与左侧额下回岛盖部。带符号的前向模式把高价值与内侧估值区、后内侧区和海马旁区相联系，把低价值与双侧额下回和右侧额中回相联系。Layer-CAM 衡量的是对各类别的正向证据，而非活动的符号；它从这两个系统及纹状体核团中提取了各类别的证据。

稿中写明的局限：只解码了评分两端（1 对 4）；CNN 只用了一种结构和一个随机种子，其训练方案是在本数据集 k = 6 输入上确定的；统计推断基于保存的折外预测，而非完整重训的置换检验；Layer-CAM 只针对分类正确的输入计算。

## 复现

### 2026 年 10 月预印本：参考结果包

`results/reference/` 保存 10 月预印本（`paper/main.pdf`）背后的预测与汇总表。其中的 CNN、Layer-CAM 与图 4C-D 表来自早期 CNN 和早期 SVM 前向模式，不是 12 月的结果；其中的 SVM、平均粒度、GLM 与 searchlight 结果仍是 12 月稿所报告的结果。以下命令无需影像数据即可重建这些表格、统计与图：

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[train,spatial,dev]'
make tables validate stats   # tables, hash/arithmetic checks, k comparisons
make fonts figures           # Figure 2 and the October Figure 4C-D (needs TeX Live + fonttools)
make test
```

输出写入被忽略的 `outputs/` 目录，不会覆盖参考结果包。哪些内容重新计算、哪些按保存值分发，见 [docs/results.md](docs/results.md)。

### 2026 年 12 月稿

`results/december_2026/` 保存 12 月稿背后的汇总表：表 1 统计（`table1/`）、零样本迁移（`zero_shot/`）、最终 CNN 的 Layer-CAM（`layercam/`）、与 SVM 前向模式的比较（`agreement/`）以及全部已完成的预先设定 k = 6 CNN 配置（`cnn_configurations/`；G 阶段计划种子 42–46，完成 42–44）。[其 README](results/december_2026/README.md) 列出每个文件与稿件的对应关系；[readme_values.csv](results/december_2026/readme_values.csv) 列出本说明中每个结果数值与计数的来源文件与列。

新分析的入口：

| 步骤 | 入口 | 结果表 |
|---|---|---|
| 训练最终 CNN（配置 `05`），k = 1、3、6 | `python -m foodpref.cnn_v2 --config configs/cnn_v2/k06_05_ABDEF_wide.json`（及 `k03_`、`k01_` 文件） | – |
| 预先设定的 k = 6 CNN 配置 | `scripts/run_cnn_v2_k06_overnight.sh`、`python -m foodpref.cnn_v2_report` | `cnn_configurations/` |
| 表 1（训练数据集） | `analyses/cnn05/table1_trained05.py` | `table1/` |
| 零样本迁移至 ds007693 | `analyses/external_zero_shot/`（SVM）；`analyses/cnn05/zero_shot_v2.py`、`zero_shot_trained05.py`、`zero_shot_summary.py`（CNN） | `zero_shot/` |
| Layer-CAM、脑区表、逐被试检验、TFCE（补充） | `analyses/cnn05/layercam_v2.py`、`region_tables.py`、`s4_participant_tests_v2.py`、`run_tfce.py` | `layercam/` |
| 逐被试 SVM 前向模式与图 4C-D 表 | `analyses/haufe_participant/b01_participant_haufe.py`、`b02_group.py`；`analyses/cnn05/c01_regions_testset.py`；Layer-CAM 合并表由 `analyses/haufe_participant/b04_test_pooled.py`、`analyses/cnn05/c03_test_pooled_regions.py`、`c04_final_summary.py`、`agreement_summary.py` 生成；最后运行 `analyses/haufe_participant/prep_fig4cd_participant_05.py`（顺序与前提见文档第 5 节） | `agreement/` |

运行顺序、环境变量以及少数未保存为脚本的步骤见 [docs/december-2026-update.md](docs/december-2026-update.md)；[docs/december-2026-provenance.csv](docs/december-2026-provenance.csv) 记录每个新增文件的来源。这些分析需要两个数据集的 β 图与训练好的权重，二者均不分发，因此仅凭本仓库无法重新计算 12 月的结果表。12 月图件的绘图与皮层表面渲染脚本未包含在内。

### 从 fMRIPrep 输出开始的完整流程

从 ds007267 的 fMRIPrep 输出开始：

1. 单试次与按 session 的 β：`preprocessing/`（MATLAB、SPM25），见 [docs/data.md](docs/data.md)。
2. 同评分平均、匹配 SVM 与原始 CNN：`src/foodpref/`，折划分固定在 `configs/decoding/`。12 月稿的最终 CNN 为 `src/foodpref/cnn_v2.py`（见上）。
3. 平均粒度（SVM，k = 1–6，五种分组）：`analyses/granularity/`。
4. GLM、searchlight 与被试内解码：`analyses/glm/`、`analyses/searchlight/`、`analyses/decoding/`。
5. 10 月预印本的归因分析（早期 CNN 的 Layer-CAM、输入替换、早期 SVM 前向模式）：`analyses/layercam/`、`analyses/input_replacement/`、`analyses/haufe/`、`analyses/haufe_comparison/`。12 月的 Layer-CAM 沿用 `analyses.layercam.regional_means`。
6. 其余稿件统计与数据图：`analyses/paper_stats/`、`analyses/figures/`。
7. 12 月新增：`analyses/cnn05/`、`analyses/external_zero_shot/`、`analyses/haufe_participant/`（见上）。

有序命令、环境变量与外部软件（SPM25、FSL、Harvard-Oxford 图谱）见 [docs/analysis-entrypoints.md](docs/analysis-entrypoints.md)。训练权重、特征矩阵与 β 图均不分发。

## 目录

| 目录 | 内容 |
|---|---|
| `paper/` | 预印本 PDF（[2027 年 1 月](paper/preprint_2027-01.pdf)、[2026 年 12 月](paper/preprint_2026-12.pdf)、[2026 年 10 月](paper/main.pdf)） |
| `src/foodpref/` | 数据处理、CNN（`cnn_v2.py` 训练最终 CNN）、训练、匹配 SVM、同评分平均 |
| `preprocessing/` | 单试次（LSA）与按 session 的 β 估计 |
| `analyses/` | 事后分析、稿件统计与数据图；12 月新增 `cnn05/`、`external_zero_shot/`、`haufe_participant/` |
| `configs/` | 固定的被试折划分、分析设置、预先设定的 CNN 配置（`cnn_v2/`） |
| `results/december_2026/` | 12 月稿背后的汇总表 |
| `results/reference/` | 10 月预印本背后的预测、汇总表与来源哈希 |
| `scripts/`、`tests/` | 表格复现、校验、CNN 批处理脚本与测试 |
| `docs/` | 数据准备、分析入口、结果定义、12 月更新说明与来源记录 |

## 引用与许可

请引用本稿件及以下数据集：

- Sugawara, M., et al. (2026). A densely sampled fMRI dataset for investigating food valuation. *Scientific Data*, 13, 957. doi:[10.1038/s41597-026-07323-y](https://doi.org/10.1038/s41597-026-07323-y)（OpenNeuro ds007267）。
- Hutelin, Z., et al. (2026). Metabolic and neural responses to ultraprocessed foods: a randomized, controlled, crossover study. *Nature Metabolism*, 8, 2152–2164. doi:[10.1038/s42255-026-01619-4](https://doi.org/10.1038/s42255-026-01619-4)（OpenNeuro ds007693）。

代码以及 `results/reference/` 与 `results/december_2026/` 中的结果表以 [MIT 许可证](LICENSE) 发布。`paper/` 中的稿件不在此许可范围内，版权归作者所有。源数据集（OpenNeuro ds007267 与 ds007693）以 CC0 发布；FSL、SPM、Harvard-Oxford 图谱及其他第三方资源沿用各自的许可。
