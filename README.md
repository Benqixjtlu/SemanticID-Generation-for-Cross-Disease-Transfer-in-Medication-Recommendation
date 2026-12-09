# Hierarchical RQ-VAE-Based Clinical Semantic ID Generation for Cross-Disease Transfer in LLM-Driven Discharge Medication Recommendation

基于层级 RQ-VAE 的临床语义 ID 生成与跨疾病迁移研究——面向大语言模型驱动的出院用药推荐

本仓库包含 CDrugRed 的真实数据处理与两条混合病组基线。另有独立的合成病例程序，用于演示药物编号、约束生成和迁移评估。

第一次了解课题，可以从公开病例读到四组迁移实验。[毕业课题项目蓝图](docs/MASTER_THESIS_RESEARCH_BLUEPRINT.md)

## 复现 CDrugRed 真实数据处理

在项目根目录运行。本机已准备好 Python 3.14.10 和所需依赖。

~~~powershell
& '.\.venv\Scripts\python.exe' -X utf8 -B -m thesis_starter.prepare_cdrugred --seed 42
~~~

其他环境可使用 Python 3.12 或以上版本，先执行 `python -m pip install -r requirements-cdrugred.txt`，再用该环境的 Python 运行同一模块。将获准使用的 `CDrugRed_train.jsonl`、`CDrugRed_test-A.jsonl` 和 `候选药物列表.json` 放在 `data/cdrugred/raw/`。程序使用本地文件，每次成功运行都会打印自己的结果目录 `data/cdrugred/processed/<运行编号>/`。有标签病例按患者切分，A 榜另存。原始文件、划分名单、逐例输入和预测均位于 Git 忽略目录。实际分组、药物覆盖和测试结果见蓝图第二节。[项目蓝图](docs/MASTER_THESIS_RESEARCH_BLUEPRINT.md) · [固定版本依赖](requirements-cdrugred.txt)

## 中期答辩

1. 用一份公开病例理解课题，跟着药名走完输入、预测、评分和迁移实验。[中文项目导读](docs/INTERIM_PROJECT_WALKTHROUGH_ZH.md)
2. 打开单页英文海报，上半页展示 730 次留出住院的真实基线，中部沿药物编码树读到药单，下方是四组迁移实验设计。PDF 用于展示或打印，PowerPoint 可编辑并含英文讲稿。[展示 PDF](docs/poster/PSP408_Interim_Poster.pdf) · [可编辑 PowerPoint](docs/poster/PSP408_Interim_Poster.pptx)
3. 对着海报按时长排练，再抽题模拟评委追问。[逐区讲解、英文讲稿与问答](docs/INTERIM_POSTER_DEFENCE_ZH.md)

## 目录

| 位置 | 内容 |
| --- | --- |
| [prompts](prompts/) | [原始研究提示词](prompts/goal-objective.md)记录立题要求。在新会话中使用[项目接续提示词](prompts/continue-project-zh.md)，并附上本次想推进的任务。 |
| [docs](docs/) | [项目蓝图](docs/MASTER_THESIS_RESEARCH_BLUEPRINT.md)、[中期项目导读](docs/INTERIM_PROJECT_WALKTHROUGH_ZH.md)和[海报成品](docs/poster/) |
| [references/chip2025](references/chip2025/) | CHIP2025 出院用药推荐任务速读 |
| [references/psp408](references/psp408/) | PSP408 Poster 模板与评分细则 |
| [thesis_starter](thesis_starter/) | Python 教学代码、测试和[代码学习指南](thesis_starter/README.md) |

## 运行教学示例

在仓库根目录使用 Python 3.11 或以上版本运行。示例使用标准库，运行时在内存中构造虚构病例。

~~~powershell
python -X utf8 -B -m thesis_starter
python -X utf8 -B -m unittest discover -s thesis_starter/tests -v
~~~
