# Hierarchical RQ-VAE-Based Clinical Semantic ID Generation for Cross-Disease Transfer in LLM-Driven Discharge Medication Recommendation

基于层级 RQ-VAE 的临床语义 ID 生成与跨疾病迁移研究——面向大语言模型驱动的出院用药推荐

本仓库记录硕士论文的研究设计，并用合成病例演示患者划分、药物编号、约束生成和迁移评估。

第一次了解课题，可以从公开病例读到四组迁移实验。[毕业课题项目蓝图](docs/MASTER_THESIS_RESEARCH_BLUEPRINT.md)

## 中期答辩

1. 用一份公开病例理解课题，跟着药名走完输入、预测、评分和迁移实验。[中文项目导读](docs/INTERIM_PROJECT_WALKTHROUGH_ZH.md)
2. 打开单页英文海报。PDF 用于展示或打印，PowerPoint 可编辑，备注区含英文讲稿。[展示 PDF](docs/poster/PSP408_Interim_Poster.pdf) · [可编辑 PowerPoint](docs/poster/PSP408_Interim_Poster.pptx)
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
