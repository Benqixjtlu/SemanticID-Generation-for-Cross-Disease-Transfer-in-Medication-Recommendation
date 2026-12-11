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

## 复现 M0 与 M1 药名基线

从仓库根目录打开 PowerShell。研究入口沿用 `data/cdrugred/processed/20261208T074433Z-e89326f2/` 的患者名单与逐次就诊文件。默认配置保留 2,551 次训练、321 次验证和 730 次测试住院。[研究配置](configs/research/default.toml)

### 两个本地环境

原有 Python 环境负责传统基线回归测试。需要创建 ML 环境时，用 64 位 Python 3.12 和下列依赖安装到单独的目录。本机已安装 `.venv/ml312`，可直接从设置 `$mlPython` 的一行继续运行。

~~~powershell
& '.\.venv\Scripts\python.exe' -X utf8 -B -m unittest discover -s thesis_starter/tests -v

# 在新机器上用 uv 建立环境。已有 Python 3.12 时也可用该解释器执行 -m venv .venv/ml312
uv python install 3.12
uv venv --python 3.12 --seed .venv/ml312
$mlPython = (Resolve-Path '.venv/ml312/Scripts/python.exe').Path
& $mlPython -m pip install 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cu128
& $mlPython -m pip install -r requirements-ml.txt
& $mlPython -m pip check
& $mlPython -X utf8 -B -m unittest discover -s thesis_starter/tests -p 'test_research*.py' -v
~~~

### 核对固定数据与模型

`audit` 校验三个原始文件和九个准备产物的哈希、患者名单、各组分母及药表。它对齐已保存的两套预测与 730 次住院的金标准，逐次计算集合分数。高频药的平均 Jaccard / F1 为 0.1207 / 0.2003，字符 TF–IDF 加逻辑回归为 0.2393 / 0.3487。核对结果在 `data/cdrugred/work/reports/audit-20261208T074433Z-e89326f2/audit.json`。

~~~powershell
$mlPython = (Resolve-Path '.venv/ml312/Scripts/python.exe').Path
$cfg = 'configs/research/default.toml'
function Invoke-StudyStep {
    & $mlPython -X utf8 -B -m thesis_starter.research @args
    if ($LASTEXITCODE -ne 0) { throw "研究步骤失败 $args" }
}
Invoke-StudyStep audit --config $cfg
Invoke-StudyStep doctor --config $cfg
# 首次准备快照需要联网。已具备锁文件和完整快照时可直接执行 models-check。
Invoke-StudyStep prepare-model --config $cfg
Invoke-StudyStep models-check --config $cfg
~~~

`prepare-model` 从官方仓库取得 `Qwen/Qwen2.5-1.5B-Instruct` 的 commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，校验文件后写入 `data/cdrugred/work/models/models.lock.json`。训练和推理从本地路径离线加载。`doctor.json` 记录 CUDA 矩阵反向和软件版本，`models-check.json` 记录官方分词器对全部 651 个药名的往返检查、合成病例的模型反向和生成结束符。两份报告均在 `data/cdrugred/work/reports/`。

### 合成验证与真实小批

上面的 ML 单元测试检查病例提示、padding 和 EOS 的损失掩码。以下合成运行用 CPU 上的微型 Qwen 学习两种虚构病例与药名的对应关系，检查模型自行结束药单、adapter 在新进程恢复，以及预测逐次对齐。全新运行使用一个空闲目录名。

~~~powershell
$syntheticRun = 'data/cdrugred/work/runs/synthetic-names-' + [guid]::NewGuid().ToString('N')
& $mlPython -X utf8 -B -m thesis_starter.research.synthetic_smoke --output-dir $syntheticRun
~~~

本机通过的合成运行在 `data/cdrugred/work/runs/synthetic-names-17-v4/`。其中 `metrics.json` 记录两条验证预测均正确且重载结果一致，`predictions.jsonl` 保存逐次输出。

真实小批使用固定文件顺序的前 24 次训练住院、前 8 次验证住院和 1 个 epoch。预测进程重新加载已选 adapter，逐次比对保存前的验证预测。汇总带有 `run_kind=smoke`，在 `data/cdrugred/work/runs/mixed-names-smoke-17/validation/metrics.json` 查看。

~~~powershell
Invoke-StudyStep train-mixed --config $cfg --representation names --seed 17 --run-id mixed-names-smoke-17 --smoke
Invoke-StudyStep predict --config $cfg --run-id mixed-names-smoke-17 --split validation
Invoke-StudyStep score --config $cfg --run-id mixed-names-smoke-17 --split validation
~~~

### 正式训练、盲预测与独立复算

正式运行用全部内部训练病例进行 LoRA 微调，每轮在验证集实际生成药单，以验证集平均 Jaccard 与平均 F1 的算术均值选择 checkpoint，平分时选较早的轮次。解码器按目录顺序生成药名，在合法边界允许 EOS；空药单、达到生成上限的住院均保留在分母中。

~~~powershell
Invoke-StudyStep train-mixed --config $cfg --representation names --seed 17 --run-id mixed-names-17
Invoke-StudyStep predict --config $cfg --run-id mixed-names-17 --split test
Invoke-StudyStep score --config $cfg --run-id mixed-names-17 --split test
~~~

正式分数读取 `data/cdrugred/work/runs/mixed-names-17/test/metrics.json`，应覆盖 382 位患者的 730 次住院。再次执行末行即可独立复算，`score` 校验 `predictions.jsonl` 的 SHA-256，在指定命名空间内按 `visit_id` 与金标准连接并核对 `patient_id`。缺失、多余或重复的预测会报错。复算只读取已落盘的运行记录、逐次预测、药表与金标准。

每个运行目录的 `manifest.json` 绑定模型、代码、数据和配置。训练设置、实际步数和耗时在 `training.json`，长度分布和长病例显存探针在 `pilot.json`，各轮 checkpoint 在 `checkpoints/`，获选轮次在 `best.json`，完整依赖在 `env/requirements.lock.txt`。推理时间、生成长度和显存见对应分区的 `prediction_manifest.json`。

中断后可用相同参数及 run ID 重跑。训练从最近完整发布的 epoch 恢复，该轮之后未完成的工作会重算；预测从分区下的 `.incomplete/` 复用指纹一致的批次，全部就诊通过核对后才公布完整预测清单。每个 run ID 同时只允许一个写入者。更改训练设置、输入或模型时需使用新 run ID，已完成的结果可继续按原 ID 复核。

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
