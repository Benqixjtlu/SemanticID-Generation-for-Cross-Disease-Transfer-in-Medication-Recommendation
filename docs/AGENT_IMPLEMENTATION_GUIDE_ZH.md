# CDrugRed 研究系统实现规格与验收指南

**交接基准：2026-12-10。读者：负责实现、测试和复现实验的代码 agent。** 工作目录为本文件上一级的仓库根目录。本文给出独立实施所需的任务定义、数据与模型契约、各阶段命令、实验设计和完成条件。仓库中已经存在的入口用“现有”标明；“待实现”的路径和命令是所需接口。参考链接用于核对原始依据。[研究蓝图](MASTER_THESIS_RESEARCH_BLUEPRINT.md)

## 1. 交付边界与第一轮工作

系统输入一次住院的**出院诊断与现病史**，输出由官方 651 个候选标准药名组成的集合。标签是该次**实际记录的出院药单**。一次住院独立评分，同一患者的所有住院属于同一个数据划分。实验分两层：

| 问题 | 必做比较 | 可以据此解释什么 |
| --- | --- | --- |
| RQ1：共享前缀把哪些药归在一起？生成编号能否改善药单预测？ | ① 学得前缀与独立 ATC 类别的一致率，对照完整路径置换；② 在混合诊断队列上展示高频、字符分类器、直接写药名的 Qwen，再与同骨干写 Semantic ID 的 Qwen 比较 | 分类一致率衡量目录结构，留出患者上的药单分数衡量预测效果，分别报告 |
| RQ2：少标注的目标病组能从其他病组学到多少？ | 一个预先锁定的主诊断组、一个可行的目标训练人数、两种药物编号 × 两种训练方式、同一目标测试集 | 比较加入源训练前后的变化，再比较两种编号的变化量和迁移后的最终分数 |

**实现次序。** 先读取已冻结的真实数据，让直接写药名的 Qwen 完成一次小规模训练、落盘、重新加载、逐次预测和评分。这个纵向切片跑通后，复用它的病历输入、训练器、预测文件与评分器，接入 RQ-VAE 编号和四组对照。只读现有划分即可启动，不必先解决药品成分补充、ATC 映射或目标病名归并。

| 当前状态 | 可核实的证据 | 实现时如何处理 |
| --- | --- | --- |
| 已完成真实数据准备和两条混合基线 | 固定准备运行 `20261208T074433Z-e89326f2`；仓库现有 26 项单元测试在原环境通过 | 复用原产物，保留现有 CLI 和结果可复算 |
| 单个药名的 BGE 前向已演示 | 项目曾用“甲钴胺”展示 512 维向量；可选本机留存 `.venv/poster-work/methods/probe.json` | 全目录仍需按正式模型版本编码；海报临时目录不可作为运行依赖 |
| 固定码本、四种虚构药和计数预测器已演示 | `python -m thesis_starter` 和教学测试 | 可复用解码、评分等规则；正式 RQ-VAE 必须由可优化参数训练 |
| 三项真实模型工作待完成 | Qwen 直接药名基线、真实目录 RQ-VAE/编号 Qwen、真实目标病组 A–D | 海报中 Qwen 的 0.2500 / 0.3556 来自三对虚构药单；正式结果表仅从本次留出预测生成 |

## 2. 代码入口、复用契约与目录

| 现有位置 | 直接复用和适配要点 |
| --- | --- |
| [cdrugred_records.py](../thesis_starter/cdrugred_records.py) | `load_catalogue` 保留药名和目录顺序。`load_visits` 处理中文键、答案遮蔽、首项诊断、重复标签及无标签 A 榜。不要在模型侧再造一套字段提取或模糊药名清洗。 |
| [prepare_cdrugred.py](../thesis_starter/prepare_cdrugred.py) | `prepare`、`split_patients`、`SOURCE_HASHES` 是原始准备入口；现有运行会创建独立目录并在成功后发布。模型实验用明示的运行 ID，禁止默认取“最新目录”。 |
| [cdrugred_baselines.py](../thesis_starter/cdrugred_baselines.py) | `benchmark(splits, catalogue)` 已实现训练集药频和字符 2–4 gram TF–IDF + 逐药逻辑回归。复现时保留并列规则、从未见过或总出现的标签处理和验证参数网格。 |
| [data.py](../thesis_starter/data.py) | `Visit` 可作内存表示。给正式 JSONL 写薄适配器：`labels=None → discharge_medications=None`，数组 → `frozenset`。保留原 `primary_diagnosis`；它可能为空，即使 `diagnoses` 数组非空。教学 `read_visits` 和 `make_split` 有自己的格式和重划逻辑，真实队列直接沿用冻结名单。 |
| [ids.py](../thesis_starter/ids.py) 与 [decoding.py](../thesis_starter/decoding.py) | 可直接用 `permute_ids(paths, seed=...)` 对完整元组置换。正式多维训练另写；用 `CatalogDecoder(paths, ranking=catalogue)` 的 `serialize/allowed/advance/decode` 作定长编号合法性的参考实现。显式传官方药序，默认值是字典序。 |
| [evaluation.py](../thesis_starter/evaluation.py) | 复用 `score_visit`、`evaluate`、`transfer_effects`、`paired_bootstrap`。在调用前额外检查预测 ID 的**全集相等**，避免多出的预测被忽略。已有 `paired_bootstrap` 接受单个种子的四臂预测。 |

**建议代码布局（待实现）。** 在现有包内新增 `thesis_starter/research/`，单独公开 `python -m thesis_starter.research`。核心计算函数接收对象或路径，CLI 只负责解析、装配、落盘；无需另建服务、数据库或 Web API。

~~~text
configs/research/default.toml           # 可提交的协议、默认值、相对路径
configs/research/diagnosis_aliases.csv  # 版本化的主诊断名称映射，无患者 ID
thesis_starter/research/
  __init__.py  __main__.py              # 子命令及参数契约见 §10
  config.py    artifacts.py             # 配置校验、摘要、暂存、恢复与发布
  records.py   cohorts.py               # 正式行适配、固定切分、排他患者名单
  models.py    catalogue.py             # 本地快照、BGE、药序、双向表与 ATC 检查
  rqvae.py                             # 量化、训练、重载、确定性导出
  codecs.py                            # 名称/编号两种序列化与合法下一步
  sft.py       inference.py             # 共享训练器、断点与按就诊预测
  experiments.py  reports.py            # 四臂依赖、评分、统计、导出
thesis_starter/tests/                   # 沿用 unittest，添加契约/小集成测试
data/cdrugred/                          # 已由 Git 忽略
  raw/  processed/<prepare_id>/         # 既有输入、只读基准
  work/models/{bge,qwen}/<commit>/      # 权重、配置、tokenizer
  work/catalogues/<catalogue_id>/       # 文本、向量、码本、学得/置换映射
  work/plans/<plan_id>/                 # 冻结方案、患者名单、目标预算
  work/runs/<run_id>/                   # 一个训练阶段/一种表示/一臂/一种子
  work/reports/<report_id>/             # 聚合表、图源、运行引用、内部错例
~~~

源码和可复用的小型合成 fixture 可提交。模型、真实 ID 名单、逐例预测、缓存、断点和原文均写入上述已忽略目录；汇报用聚合数据。新 ML 环境建议放在已忽略的 `.venv/ml312/`，与现有 `.venv/Scripts/python.exe` 并列隔离。各命令即使从其他工作目录调用，也应按明确的项目根或配置解析路径。

图中的箭头表示数据依赖。打通直接药名基线时，目录建码分支可以独立开发。

~~~mermaid
flowchart LR
    raw["三个已获准原始文件"] --> prep["固定患者划分与输入"]
    prep --> mixed["混合诊断训练 / 验证"]
    mixed --> names["Qwen 写标准药名"]
    raw --> cat["候选目录 651 种药"]
    cat --> bge["冻结 BGE"]
    bge --> rq["训练 RQ-VAE"]
    rq --> maps["学得表 / 完整路径置换表"]
    maps --> audit["目录质量与 ATC 检验"]
    maps --> codes["Qwen 写编号"]
    mixed --> codes
    names --> pool["混合测试药单对照"]
    codes --> pool
    prep --> groups["锁定源患者、目标训练和目标测试"]
    groups --> arms["A–D 独立训练"]
    maps --> arms
    arms --> effects["目标测试药单、增益、配对区间"]
~~~

## 3. 环境准备与 GPU 验收

**本机现状。** Windows / PowerShell；既有解释器为 CPython 3.14.10，已有依赖文件固定 NumPy 2.5.5、SciPy 1.18.1、scikit-learn 1.9.1。本机查询到 NVIDIA RTX PRO 3000 Blackwell Generation Laptop GPU，12,227 MiB，驱动 597.30。当前 `py` 启动器未在 PATH 中；现有 `.venv` 使用便携布局。旧基线的正常入口如下。[现有依赖](../requirements-cdrugred.txt)

~~~powershell
& '.\.venv\Scripts\python.exe' -X utf8 -B -m unittest discover -s thesis_starter/tests -v
# 只有需要从三个原文件复算时才运行下一行，它会产生新的独立目录。
& '.\.venv\Scripts\python.exe' -X utf8 -B -m thesis_starter.prepare_cdrugred --seed 42
~~~

**独立的 ML 环境。** 下面给的是首选复现组合，包已发布，本项目尚未用该组合跑过完整 CUDA 训练。使用 64 位 Python 3.12、PyTorch 2.9.1 的官方 Windows cu128 wheel、Transformers 4.57.6 与 PEFT 0.18.1。经 §3、§8 的 smoke 验收后生成锁文件。不要用新环境的包版本覆盖上述基线环境。机器已有 Python 3.12 时可用其绝对路径执行 `-m venv .venv/ml312`，然后从 `$mlPython` 一行继续；否则用 uv 安装解释器。[PyTorch 官方 wheel 矩阵](https://pytorch.org/get-started/previous-versions/) · [uv 安装](https://docs.astral.sh/uv/getting-started/installation/) · [uv 管理 Python](https://docs.astral.sh/uv/guides/install-python/)

~~~powershell
# 没有 uv 时执行，安装后在新 PowerShell 中回到仓库根目录。
winget install --id astral-sh.uv -e
uv python install 3.12
uv venv --python 3.12 --seed .venv/ml312
$mlPython = (Resolve-Path '.venv/ml312/Scripts/python.exe').Path
& $mlPython -m pip install 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cu128
& $mlPython -m pip install 'transformers==4.57.6' 'peft==0.18.1' 'accelerate==1.12.0' 'huggingface-hub==0.36.0' 'safetensors>=0.5.3,<1' 'numpy==1.26.4'
& $mlPython -m pip check
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
& $mlPython -c "import torch, transformers, peft, accelerate; print(torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, accelerate.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(),torch.cuda.get_device_capability(),torch.cuda.is_bf16_supported()); a=torch.randn(128,128,device='cuda',requires_grad=True); (a@a.T).mean().backward(); torch.cuda.synchronize(); print('CUDA backward OK')"
~~~

标准库用 `tomllib/json/csv/pathlib`；BGE 用 Transformers + PyTorch，训练先用 PyTorch + PEFT，无需额外安装 sentence-transformers、TRL、FlashAttention、torchvision 或云端记录服务。绘制可交付的分析图时再安装 `matplotlib>=3.8,<4` 并纳入锁定。scikit-learn / SciPy 的旧基线在原环境单独验收。ML 端如为某个算法显式新增依赖，写进专用 requirements 并记录版本。首轮用单卡、micro-batch 1、SDPA、梯度累积；BF16 以设备探针为准，FP16 用 GradScaler，CPU 用 FP32。[Transformers 版本](https://pypi.org/project/transformers/4.57.6/) · [PEFT 版本](https://pypi.org/project/peft/0.18.1/) · [Accelerate 版本](https://pypi.org/project/accelerate/1.12.0/)

**落盘环境。** 在 `work/runs/<id>/env/` 写 `python -VV`、`pip freeze --all`、显卡/驱动、torch wheel 来源、CUDA runtime、计算能力、所用 dtype 和 SDPA 后端。另写可重建的依赖文件，将 torch 的 cu128 安装源与普通 PyPI 包分开。干净环境用它安装后再执行 `pip check` 和真实 CUDA 前向/反向。若提示不支持 GPU 架构，先检查解释器和 wheel（含 CUDA 的构建及 Blackwell 支持）；CPU 可完成准备、BGE、小型量化及单测，CPU smoke 成功不能标记正式 GPU SFT 通过。

## 4. 将两个模型下载到本地，再离线运行

| 用途 | 官方仓库 | 加载及冻结策略 |
| --- | --- | --- |
| 药物目录编码 | `BAAI/bge-small-zh-v1.5` | `AutoTokenizer + AutoModel`，eval 固定参数，取末层 CLS 并 L2 归一化，输出 512 维 |
| 病历到药单 | `Qwen/Qwen2.5-1.5B-Instruct` | `AutoTokenizer + AutoModelForCausalLM`，加载同一指令模型 revision，训练 LoRA，编号版另学新 token。药名基线、混合编号和四臂共用骨干 |

下面是可在根目录执行的**权重引导脚本**。先锁定 commit，再下载公开模型；初次联网只传模型仓库信息。重复执行使用已记录的 revision，已有文件由 Hub 校验/续传。只选 PyTorch safetensors 权重、配置和 tokenizer，避免重复下载 ONNX 等副本。模型准备时离线变量应关闭；已备齐时可直接进入本地检查。[BGE 模型卡](https://huggingface.co/BAAI/bge-small-zh-v1.5) · [Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Hub 快照下载](https://huggingface.co/docs/huggingface_hub/en/guides/download)

~~~powershell
$mlPython = (Resolve-Path '.venv/ml312/Scripts/python.exe').Path
$env:PYTHONUTF8 = '1'
@'
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path("data/cdrugred/work/models")
root.mkdir(parents=True, exist_ok=True)
lock = root / "models.lock.json"
repos = {"bge": "BAAI/bge-small-zh-v1.5", "qwen": "Qwen/Qwen2.5-1.5B-Instruct"}
if lock.exists():
    entries = json.loads(lock.read_text(encoding="utf-8"))
else:
    api = HfApi()
    entries = {key: {"repo": repo, "revision": api.model_info(repo).sha}
               for key, repo in repos.items()}
    temp = lock.with_suffix(".tmp")
    temp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    temp.replace(lock)
for key, repo in repos.items():
    entry = entries[key]
    assert entry["repo"] == repo and len(entry["revision"]) == 40
    folder = root / key / entry["revision"]
    snapshot_download(repo_id=repo, revision=entry["revision"], local_dir=folder,
                      allow_patterns=["*.json", "model*.safetensors", "vocab.txt",
                                      "merges.txt", "tokenizer.model", "*.jinja", "LICENSE*"],
                      ignore_patterns=["onnx/*", "openvino/*"])
    assert (folder / "config.json").is_file() and list(folder.glob("model*.safetensors"))
    print(key, entry["revision"], folder.resolve())
'@ | & $mlPython -
if ($LASTEXITCODE -ne 0) { throw 'Model download or validation failed' }
$env:HF_HUB_OFFLINE = '1'
~~~

正式实现将同样功能收进模型准备/检查入口，对每个必要文件（含全部分片、分片索引与 tokenizer）写相对路径、大小、SHA-256。缺文件可重新用同一 commit 下载；已有锁定版本不得自动切换。两种模型均从绝对本地目录、`local_files_only=True`、`trust_remote_code=False`、权重 `use_safetensors=True` 加载。验收须关闭网络再分别完成 BGE 批编码和 Qwen 一次短生成，记录 tokenizer 版本/特殊 ID 列表。Qwen 再做一次反向和 adapter 重载。用本地模型目录运行；本机海报 ONNX 单药例不能替代这两份完整快照。

## 5. 数据接口、分母与运行记录

原始三文件是 `CDrugRed_train.jsonl`、`CDrugRed_test-A.jsonl`、`候选药物列表.json`。已有使用确认与固定来源见蓝图。输入编码兼容 UTF-8 BOM，输出 JSONL UTF-8，一行一个对象。既有 CSV 用 UTF-8 BOM 读取。内部 ID 始终按字符串处理；键必须处于同一个源文件命名空间。A 榜的患者序号、就诊标识可能与训练文件同值，不可跨原文件据此合并。

**真实准备目录的九项契约。**

| 文件 | 读取内容与断言 |
| --- | --- |
| `train.jsonl`、`validation.jsonl`、`test.jsonl` | 每行含 `patient_id: str, visit_id: str, primary_diagnosis: str, diagnoses: list[str], text: str, labels: list[str]`。原适配器要求官方训练标签非空。保留一人多住院，目录中字面名称严格匹配，保留剂型/复方差异。每个文件的就诊 ID 唯一。 |
| `phase_a_unlabelled.jsonl` | 相同键，`labels=null`。570 次住院可用于独立批预测；排除于训练、选参和带标签分母。仅导出赛题格式时转换为 `{"ID":"…","prediction":[…]}`。 |
| `patient_split.csv` | 列为 `patient_id,split`。每个患者唯一，三份 JSONL 的每行必须匹配其 split，三组两两无交。 |
| `medication_counts.csv`、`primary_diagnosis_counts.csv` | 分组汇总。药物频次/长尾分箱只用对应训练侧的计数。主诊断跨行的患者数不能相加当总人数。 |
| `test_predictions.jsonl` | 已实现两基线按 `visit_id,frequency,tfidf_logistic` 存储。写适配器转公共预测格式，先检查 ID 覆盖，再用同一评分器复算。 |
| `summary.json` | 含原始文件哈希、准备种子、软件版本、输入审计、划分与基线。复核该次产物对应的原始哈希及运行目录。 |

**本次固定快照的回归锚点。** 651 种候选药，3,602 次标注住院 / 1,910 人。训练、验证、测试分别为 **2,551/1,337、321/191、730/382**（住院/患者）；药物种数 535、268、371。测试中训练标签未见药 35 种、61 个带药事件。首项诊断缺失保留为空；现病史缺失仍保留出院诊断。原文遮蔽、去重及当前病历输入均以准备程序为准。不要用测试药单反向查词进行脱敏或补提示。已知的分数可复算，模型开发与选型仅使用训练/验证信息。

| 方法 | 冻结设置 | 测试平均 Jaccard | 测试平均 F1 |
| --- | --- | ---: | ---: |
| 训练高频药 | 验证选择前 10 种 | 0.12068844135163741 | 0.20025454177589647 |
| 字符 TF–IDF + 逐药逻辑回归 | 验证阈值 0.15，含 41 个空预测 | 0.23933269120835388 | 0.348719617248028 |
| Qwen 直接写药名 | 微调后在相同 730 次住院上评估 | 待实测 | 待实测 |

**新增产物协议 v1。** 格式可用 dataclass 描述，边界处校验，再传给纯函数。以下是数据结构示意，不含真实病例。

~~~json
{"schema_version":1,"run_id":"demo","source_namespace":"labelled","split":"test","patient_id":"P-demo","visit_id":"V-demo","arm":"mixed_names","model_seed":17,"predicted_names":["甲钴胺"],"status":"ok","finish_reason":"eos","generated_tokens":5}
~~~

- `predictions.jsonl` 逐住院保存；`predicted_names` 字符串数组严格属于锁定目录。合法空预测写 `[]`、`status=ok`。推理程序接收去掉标签的视图，即使源 JSONL 内含金标准也不交给模型。失败/截断记录保存原因、尝试号及已完成药名，与真实“预测无药”分别计数。
- `manifest.json` 至少有 schema 版本、stage、状态、run/parent ID、UTC 时间、代码版本及工作区改动摘要、完整配置与配置哈希、依赖版本、输入/模型/tokenizer/目录/名单哈希、随机种子角色、设备精度、每阶段数量与耗时。不同模型、映射或数据版本不能共用 checkpoint。
- `metrics.json` 保留完整精度、患者与就诊分母、预测覆盖率、空预测、截断/无效数、Jaccard、F1、两项均值及适用的分组结果。每张表同时记结果类型 `measured`、`synthetic` 或 `planned` 及来源；`planned` 指标用 null。报告程序从可追溯 artifact 聚合，展示时再舍入至四位小数。
- 对需要恢复的任务写独立的 `work/runs/<run_id>/.incomplete` 或等价 staging。输入指纹一致才恢复，断点同时保存 optimizer/scheduler、RNG、epoch/样本游标和梯度累积边界。完整产物先在同一磁盘暂存，再原子发布清单；单写者或独立 run ID 防止并发覆盖。中断和失败保留诊断且不产生“完成”标识。已有同名完成运行只读核验或新建运行。

**建议的接口边界。** `records.load_split(prepare_dir, split)` 负责读正式行和校验；`cohorts.build_plan(...)` 返回不可变患者/住院键与方案；`sft.fit(train_view, validation_view, codec, config)` 从签名上就没有 test 参数；`inference.predict(inputs_without_labels, bundle)` 只返回预测；`reports.score(predictions, gold)` 独自做键对齐并调用现有集合评分。适配 `Visit.secondary_diagnoses` 时，若原主诊断为空，保留下游真正可见的次诊断，切勿将第一个保留下来的次诊断晋升为主诊断。指纹应涵盖文件内容；只比较路径名、样本数或修改时间无法排除误用同名文件。

## 6. 第一条完整模型链：Qwen 直接写标准药名

1. **选定共同输入。** 提示中仅给任务说明、准备好的 `text`，例如“根据本次出院诊断与现病史，预测该次实际记录的出院药单，只输出目录中的标准药名”。ID、`labels`、列表长度、其他患者资料均排除。候选目录由本地解码器提供。药名版和编号版复用同一病历、候选集合和输入长度预算；只替换必要的输出格式说明。推理时未知真实药物数。
2. **确定药序与序列表示。** 目录原顺序为固定 rank。训练目标先去重、按 rank 递增。外部结果始终是 JSON 药名数组；第一版的内部文字协议可用“一个药名一行”。例如两个药的答案由 `IDs(药名一) + 换行 + IDs(药名二) + EOS` 组成。预先用原 Qwen 分词器编码各标准名和分隔符（不自动加特殊 token），冻结表并验证 651 个名称可唯一反查，名称中不含协议分隔符/特殊 token。若存在歧义，用明确的转义或终结符并重做往返测试。不要用字符串片段拼接后重新分词假定边界不变。
3. **构建样本。** 以 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` 得到实际的 prompt IDs；训练与推理共用这段逻辑。直接拼接已定义的答案 token 和唯一 EOS，确认模型/模板的助手结束标识。训练标签与输入等长，prompt 部分和 padding 一律 `-100`，答案及 EOS 参与交叉熵；用模型自带因果位移，避免手动再移一位。训练右 padding，批量生成左 padding 且传 attention mask。用预切分的 ID 构造样本，避免重复添加 BOS/EOS。[对话模板说明](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating)
4. **处理长文本。** 先统计训练侧 Qwen token 数及药单输出长度（字符数不能替代 token 数）。建议首轮总上下文 2,048 tokens；给答案预留空间，诊断优先，现病史用确定的首尾保留。药名版与编号版使用相同的病历截断结果，答案预留按训练侧两种表示较长者统一确定；药名基线先运行时保存截断策略，后来的对照据此检查可比性。保留训练完整答案和 EOS；若极长答案超预算，记录数量并调整上下文或单独分桶，不能静默删药。测试时不借助金标准决定输出上限。
5. **训练及选择。** 加载 Qwen2.5-1.5B-Instruct，固定基础权重；对注意力 `q_proj,k_proj,v_proj,o_proj` 加 LoRA。建议起点 `r=8, alpha=16, dropout=0.05, AdamW lr=2e-4, weight_decay=0.01, warmup_ratio=0.03, max_grad_norm=1.0`；micro-batch 1，累积 8，最多 3 epochs。每 epoch 或预设训练步在验证集实际解码，按 CHIP 两项均值选 checkpoint，并列选更早者。记录实际 optimizer steps、样本曝光数、峰值显存、吞吐。训练时可用 gradient checkpointing 并关闭 `use_cache`，推理时恢复缓存；先实测标准 LoRA。4-bit QLoRA 属于显存不足时才引入的独立配置，先核实本机后端，成对模型须使用同一配置。
6. **约束生成。** 用模型 logits 在合法 token 集合上做确定性 greedy（首版 `do_sample=False`，同分按固定 ID）。药名 token trie 允许共享前缀，一个药名可能恰好是另一药名的前缀：到终端节点时应同时考虑“结束此药”和“继续延长”。完成药后只允许 rank 更大的药；分隔符后必须有下一个合法药。根部可立即 EOS 表示空集合。序列长度上限和药数上限在验证前指定，训练/测试期间不靠答案长度放行。批处理和 beam 扩展若后加，逐样本从各自生成后缀重建状态；不要把左 padding 或 prompt token 送入答案状态机，避免 beam 之间共享可变状态。
7. **测试和恢复。** 用获选 checkpoint 完成同一批 730 次住院；只在规则冻结后打开测试标签评分。单条技术失败可用同一设置重试。若达到统一生成上限，采用事先声明的规则保留已闭合的合法药名，标记截断且仍计入分母，报告截断率；系统异常/缺失 ID 必须补跑或显示研究运行不完整。禁止通过丢弃失败行、手工用答案修正药名来提高分数。直接药名版可独立成为一项真实实验交付。

## 7. 构建药物向量、训练 RQ-VAE、冻结两张编号表

### 7.1 目录与向量

生成 `catalogue.jsonl`，每行包含 `rank, drug_name, ingredient_text, ingredient_source, encoder_text`。逐条与原候选目录校验。首版直接用标准药名；若有获准且来源明确的成分，按固定模板加入，缺失成分保留为空、记录覆盖数，保留原药名。未验证的名称近似和生成式补全不能写作真实成分。ATC 只留作外部检验。编码目录期间接口不需要患者表。

BGE 用本地快照并冻结，`eval()` + `inference_mode()`，batch 建议 32，按模型上下文截断并统计截断数，各药均按文档/条目编码。取 `last_hidden_state[:, 0, :]` 后沿最后一维 L2 normalize，将 FP32 `embedding.npy` 与原目录 rank 一起保存。断言形状 `[651,512]`、全有限、每行范数接近 1（例如 atol=1e-5）；同名重跑和整批/分批误差在约定公差内。若比较 base 或其他嵌入模型，另建 catalogue ID，不改主试验的输入。

### 7.2 正式量化器

推荐首版超参数如下，均为**工程起点**。编码器 MLP `512 → 256 → 64`，解码器 `64 → 256 → 512`，隐藏层 GELU，三个独立残差码本，每层 16 个 64 维向量。可在 CPU 或 GPU 上训练。初始种子固定，用目录潜表示的样本（逐层取残差）初始化码本；batch 64、Adam 1e-3、最多 200 epochs、commitment 权重 0.25。小目录可全部作无监督训练，报告的是该目录的重建与分组质量；若为码本结构选参，可预先划目录开发集，最终重训后冻结。ATC 与目标患者成绩均不参与选码本。

~~~text
z = encoder(x)
r = z
for level in levels:
    k = argmin_j ||r - E[level,j]||²      # 同分选较小索引
    e = E[level,k]
    L_code += mean_sq(stopgrad(r) - e)    # 更新被选中的代表
    L_commit += mean_sq(r - stopgrad(e)) # 约束编码器表示
    r = r - stopgrad(e)                  # 防止后层损失反向修改前层代表
q = sum(selected_embeddings)
q_st = z + stopgrad(q - z)
x_hat = decoder(q_st)
L = mse(x_hat, x) + mean_over_levels(L_code) + beta * mean_over_levels(L_commit)
~~~

实现时明确每层 loss 的 reduce 维度，勿重复除以层数。只用上述梯度更新码本，首版不再叠加 EMA 更新。验证一次反向后 encoder、decoder、有被选中的码本项均可更新；推理时模型无梯度，重载后得到同一条路径。保存 `rqvae.safetensors`、结构/预处理、可续训状态、每 epoch 重建误差、各层使用数/直方图和最大簇占比。失活或坍缩先查归一化、梯度、码本初始化与输入；必要时另起缩小码本或减少层数的运行，记录变更。教学一维代表值不能作为训练结果。

### 7.3 稳定的路径、置换和 ATC 质量表

- 扫完整目录，输出每个药的三级索引 `raw_code`。对完全相同的三级索引按固定规则（建议与教学实现一致，按标准名排序）分配 suffix 0、1、…；单药组也补 0。药单输出排序仍用目录 rank。保存 `learned.jsonl` 每行 `rank,drug_name,raw_code,suffix,full_code` 与反查映射。记录碰撞药数、碰撞簇数、后缀前重复数 `N−unique(raw_code)`。完整码的 651 个值须互不相同且能逐药往返。
- 用 `permute_ids` 在固定独立种子下把**整条含后缀的路径**重分给药名。保存 `shuffled.jsonl` 和种子；两张表 rank/药名集合及完整码多重集合完全相同。允许随机后仍有少数不动点，原样记录。一个实验计划内共用这一对映射；不能给 C、D 分别再打乱，或在每批/每病人内打乱。
- 对主分析预先指定前缀深度（建议第 1 层）及 ATC 层级（建议第 3 级）；其余深度/层级作描述性敏感性分析。单独导入经核实的 `drug_name,atc_code,source,version,mapping_status`。首版主表只用能可靠归到唯一该层级的药；未映射与多义记录另计，报告映射药数/651。固定这一相同药集，对每个前缀内的**不同药名无序对**计数，同类药对数 / 全部可比药对数；分母为 0 时记 NA。学得和置换各报分子、分母和比例。无可核实映射时照常开展预测，ATC 表标为缺数据；不要制造映射。[WHO ATC 分类](https://www.who.int/tools/atc-ddd-toolkit/atc-classification)

## 8. 给同一款 Qwen 接入 Semantic ID

**两个输出适配器，一套训练和推理管线。** 给 `NameCodec` 和 `SemanticCodec` 定义相同的小接口，例如 `encode_set(names) -> list[int]`（含 EOS）、`allowed_next(prefix) -> list[int]`、`decode_set(ids) -> list[str]`。训练器只关心目标 token 和掩码；推理器只关心合法 token、停止条件和从完整答案取回的药名。两者共享官方目录 rank、原输入模板、固定患者名单、评分与报告。名称 token 长度可变，所以只在编号版直接复用定长的 `CatalogDecoder`。可选的“每药一个独立 token”对照实现为第三个 codec，共享其他组件。

**扩词表与训练参数是本阶段最重要的实现细节。**

1. 对每层数字和后缀使用互不相同的符号，例如 `<rq1_02>`、`<rq2_09>`、`<rq3_01>`、`<rqs_00>`。分别按层号和索引排序，固定注册顺序；后缀覆盖冻结目录中的合法取值。一个符号对应一个 tokenizer ID，避免模型把“2,9,1,0”拆成数字与标点。EOS 可复用已核实的 Qwen 助手结束 token。学得版和置换版使用**同一份扩展 tokenizer 与初始化权重**，只有“药名 ↔ 路径”表不同。
2. 记录扩词前原 embedding 行数、tokenizer 长度，以及扩词后每个新 token 的实际 ID。调用 `add_special_tokens` 时保留原 chat 特殊符号，分别测试 `encode(token, add_special_tokens=False)` 恰有一个 ID、能反查、与 PAD/EOS 等不冲突。Qwen 的原 embedding 行数可能大于原 tokenizer 长度；只在必要时向上 resize，覆盖新增 ID 且保留所有原行。即使新 ID 落在原先预留的行中，也显式初始化并登记这些行。不要在反查时用 `skip_special_tokens=True` 消掉这些编号。
3. **新输入行和对应输出 logits 都要能学习。** Qwen 此版本配置声明输入/输出词权重绑定。先扩词，再加 LoRA；PEFT 候选实现为 `LoraConfig(trainable_token_indices={"embed_tokens": new_ids}, ensure_weight_tying=True, ...)`。以所锁版本 API 及真实反向检查为准。普通 LoRA 只挂注意力投影时，新 token 行可能一直被冻结。用确定 seed 初始新行，保存初始快照/摘要；配对臂使用同一份初始值。若 PEFT 路径不能在本版本正确更新绑定的输出端，改为显式共享的新增行参数并保存、重载其权重；不得悄悄随机初始化输出头或将整个大词表加入可训练参数。[Qwen 配置](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json) · [PEFT 0.18.1 LoRA 配置源码](https://github.com/huggingface/peft/blob/v0.18.1/src/peft/tuners/lora/config.py)
4. **一次小训练必须可观察。** 用两种虚构药建立有共享前缀的样本，运行多个 optimizer step。记录参与样本的新行、LoRA 梯度、更新前后的行差及输出端在固定 hidden vector 上的对应 logit 变化；抽查固定老行保持原值。保存 tokenizer、adapter（含可训练新行或独立新行文件）、映射、原模型 revision、初始化种子和精度。在新进程按“原模型 → 同样扩词/resize → 恢复新行与 adapter”重载。固定输入下比较重载前后 logits（FP32 可从 atol=1e-5 起，低精度另记容差）、合法下一个 token 及 greedy 药名单。适配阶段恢复**可训练的**源 adapter 和学过的新行，确认有梯度。
5. **合法生成。** 模型读完一条完整编号就还原一个药名，下一条须有更高 rank。每步用当前层把逻辑整数索引转换成真实 tokenizer ID，再屏蔽其他 logits；在词根边界允许 EOS。对每一个训练目标逐 token 检查它都是其前缀的合法后继。学得/置换目标形状均为 `4 × 药物数 + 1`（三层、一个 suffix、列表末一个 EOS），不额外生成药名分隔符。长度耗尽、中途非法、EOS 后多余 token、预测重复、候选外项均有独立测试。药名版与编号版应允许相同的最大药数；按各表示的最大合法长度设 token 预算，避免名称较长被系统性截断。记录两边实际截断率。

**混合队列比较。** 起点是独立加载的同一基础 Qwen，分别训练 `mixed_names` 和 `mixed_learned`；编码器只为建表，Qwen 的输入仍是原病历。两次使用相同训练病例和相同训练预算、验证原则、输入截断、药名候选限制、药单排序、搜索配置。记录输出参数差异（含新增行数）、实际 token 量、一次训练和单次住院推理资源。若使用不同输出长度，两方法分别给足生成预算。每药单 token 与 `mixed_shuffled` 可作为扩展消融。混合模型及其 adapter **不作为** RQ2 源训练或目标训练的起始 checkpoint，其中已经看过全体合格训练患者及其药单。

## 9. 固定目标队列与四组对照

### 9.1 在看模型测试分数前生成计划

- 读取官方训练文件对应的三份内部名单。建立版本化诊断映射，保存 `original_primary, normalized_key, group, rule_version` 与歧义清单。先在训练侧核查同义写法；保留原字段，统一全半角和空白的规则可测试。首项缺失不能以后续诊断补主诊断；“糖尿病肾病”等名称只有在规则有依据时才归入指定类型。避免把所有含“糖尿病”的字符串自动视为 2 型。
- 候选检查顺序沿用蓝图：2 型糖尿病、高血压、脂肪肝。在先前训练数据按原文精确匹配时，分别为 181、11、0 位患者；这些计数只是起点。报告归并后各划分中每组的**独立患者数和合格住院数**。依训练可用数与独立评估规模选病组，测分前锁定；可以看诊断/患者计数做可行性检查。若候选不足，按预先声明的顺序改用下一候选，或在看测试成绩前调整预算并记录原因。若没有适合独立评估的目标组，完成 RQ1，明确 RQ2 缺少可行队列，不能按住院次数假装增加训练患者。
- 主预算建议先试 32 位独立目标训练患者。取患者再取其全部目标主诊断住院。设 `target_ever` 为在相应划分内任一次住院主诊断命中目标组的患者集合；扫描其全体可用住院后再筛有标签样本。**train** 中从 `target_ever` 的有合格标签患者选 support；其中未选中的患者及其任何住院均不能加入源训练。源训练由其余患者的合格源主诊断、有标签住院组成；默认源为其余已识别的非目标主诊断，缺失主诊断单列。**validation** 中对源验证按相同排除规则构造。**test** 中只取目标主诊断的有标签住院，锁定 `target_test`。同一个人的非目标住院既不能污染源训练，也不作为目标评估样本。
- 默认选择模型配置/训练步数使用源验证或事先规定的配置，目标适配按固定步数完成。若确需使用目标验证标签选参，预先把独立验证患者计入目标预算，显式报告“训练人数 + 验证人数”；测试患者永远独立。敏感性分析可再从源训练排除带目标次诊断的患者；“既往史明确目标病”只有在存在来源可靠的字段或审计规则时才纳入。固定 support 和测试列表以隔离源筛选的影响。
- 抽样以排序好的患者 ID 列表为起点，按独立 support seed 置乱。可行时将 16、32 等预算设为同一排列的嵌套前缀。小预算的四臂用相同患者，同一病组各预算用相同目标测试患者。首版只需一个目标组一个预算。将名单、诊断规则哈希、计数、排除原因、排序、各角色 seed 写入 `plans/<plan_id>/`；不要在每次启动训练时重新抽样。

### 9.2 四臂运行图

| 海报 | 代码中使用的 arm key | 阶段 1 | 阶段 2 | 评分集 |
| --- | --- | --- | --- | --- |
| A | `rq_target` | 克隆初始 Qwen、扩词和学得映射 | 只在固定 support 微调 | 固定 target_test |
| B | `rq_transfer` | 同一初始状态，在 source_train 学学得编号，保存源 checkpoint | 加载该 checkpoint，再在同一 support 适配 | 同上 |
| C | `perm_target` | 克隆与 A 相同的初始权重，换置换映射 | 只在同一 support 微调 | 同上 |
| D | `perm_transfer` | 与 B 相同的源病例、权重起点和预算，在置换映射下训练 | 加载**置换版**源 checkpoint，再在同一 support 适配 | 同上 |

B、D 进入适配时保留模型、adapter、新 token 行，默认重新建立 optimizer/scheduler，以便目标阶段的学习率、步数与 A、C 一致；源学习率、步数也在 B、D 间一致。初始化、support 抽样、映射置换、训练 shuffle、bootstrap 分别有 seed，避免一个开关同时改变队列和药物分组。建议正式运行至少三个配对训练 seed（例如 17、29、43），每个 seed 覆盖 A–D。若研究仅比较模型初始化，support 与映射在这三个 seed 间固定；若研究抽样波动，另设 support seed 并标明。重复预算时 B/D 的源 checkpoint 可缓存，但仅限**源患者、映射、种子、基础权重、tokenizer、训练配置**指纹完全相等。

对每组生成独立预测文件，再用同一组 target_test 就诊 ID 对齐。设 A、B、C、D 分别代表四组的平均 Jaccard。报告四个原始分，再报告 `B−A`、`D−C`、`(B−A)−(D−C)` 和 `B−D`。第一对差说明其他病组各帮了多少，双差说明原分组是否额外获益，最终差说明源后目标的两个模型谁更接近记录。正的双差可能来自两组均降分而学得组降得更少，必须同时读四个原始分。

## 10. 配置、命令入口和预期文件

以下 CLI 是**应实现的接口**。唯一已经存在的数据准备入口见 §3。子命令共同接受 `--config`；建议定义在子解析器上，使下面示例可照抄。配置用 TOML，按配置中显式的 `project_root` 相对配置文件所在目录解析。CLI 覆盖项随每次运行写入 resolved config；未知键或无效枚举直接报错。示例值除已锁定的准备运行和数据规模外，均为启动阶段建议，最终由验证与可行性检查决定。

~~~toml
schema_version = 1
project_root = "../.."
prepare_dir = "data/cdrugred/processed/20261208T074433Z-e89326f2"
catalogue_file = "data/cdrugred/raw/候选药物列表.json"
work_root = "data/cdrugred/work"
model_lock = "data/cdrugred/work/models/models.lock.json"
aliases_file = "configs/research/diagnosis_aliases.csv"

[seeds]
split = 42
rq = 101
permutation = 211
support = 307
training = [17, 29, 43]
bootstrap = 401

[rq]
input_dim = 512
latent_dim = 64
books = [16, 16, 16]
beta = 0.25
batch_size = 64
max_epochs = 200

[sft]
context_tokens = 2048
micro_batch = 1
gradient_accumulation = 8
learning_rate = 0.0002
max_epochs_mixed = 3
lora_r = 8
lora_alpha = 16
lora_dropout = 0.05
decode = "greedy"

[transfer]
candidate_groups = ["type2_diabetes", "hypertension", "fatty_liver"]
target_budget = 32
source_filter = "exclude_ever_target_primary"
bootstrap_replicates = 2000
~~~

把训练/验证 pilot 的长度统计、目标步数（例如按固定 support 的 3 个遍历折算并记录实际 update 数）、源训练步数、每种表示的答案上限、目标组与预算选择另写入不可变 `plan.json`。正式启动命令要显式引用计划、目录 ID 和有关输入；不能因某目录碰巧存在而加载了另一种映射。

| 待实现子命令 | 必读 | 发布结果与验收 |
| --- | --- | --- |
| `doctor` / `models-check` | 当前环境 / 本地模型锁 | 环境与设备、离线加载、实际算子、参数量、新行能力报告；`doctor` 不读取真实病历 |
| `audit` | prepare_dir、候选目录、原始哈希记录 | 只读验九文件、字段与交集，从既有预测复算前两基线，输出输入指纹及分母。重新拟合两条传统基线使用 §3 的原环境 |
| `train-mixed --representation names|learned` | train、validation、本地 Qwen；learned 额外传 `--catalogue-id` | 独立训练，生成 `checkpoints/`、`best.json`、tokenizer、配置与日志；无权访问测试答案 |
| `embed --catalogue-id ID` / `fit-rq --catalogue-id ID` | 标准药表/可用成分来源、本地 BGE / 冻结向量 | `catalogue.jsonl, embedding.npy` / RQ 权重、配置、重建曲线 |
| `freeze-ids --catalogue-id ID` / `audit-ids --catalogue-id ID` | 经过训练的量化器 / 两张编号表、可选 `--atc-file` | 651 项双向表、置换和哈希 / 往返、碰撞、前缀分布与可用 ATC 统计 |
| `plan-transfer --plan-id P --catalogue-id ID` | 固定划分、诊断归组、预算与 seeds | 发布 source_train/source_val/target_support/target_test 名单、冻结的超参、计数及独立性断言；不可覆盖既有计划 |
| `train-arm --plan-id P --arm KEY --seed N --run-id R` | 冻结计划、对应映射和基础模型 | A/C 一段；B/D 先源后目标。输出阶段 checkpoint 及父子指纹、最终 adapter |
| `predict --run-id R --split test` / `score --run-id R --split test` | 前者仅读相应输入视图，后者独立取同一批金标准 | 混合模型绑定整批内部测试，迁移模型绑定计划的目标子集；输出 `predictions.jsonl` 和 `metrics.json` |
| `report --plan-id P` | 已登记的混合运行和该计划各臂各 seed 的预测、指标 | 生成 §11 中的表、图数据、配对区间和缺失工作清单；缺某臂不能输出完整双差 |

**最短复现实例（待实现后执行）。** 从根目录开始。上游仅需执行一次，完整训练使用 freeze 后的正式配置；示例中用同一模型 seed 演示混合对照，之后跑三组配对迁移。报告登记由 manifest 的 prepare/catalogue/plan/representation/seed 键完成；同键有多个成功重跑时显式选择 run ID，禁止默取最后一次。

~~~powershell
$mlPython = (Resolve-Path '.venv/ml312/Scripts/python.exe').Path
$configPath = 'configs/research/default.toml'
$catalogueId = 'cdrugred-rq-v1'
$planId = 'cdrugred-transfer-v1'
$env:HF_HUB_OFFLINE = '1'
function Invoke-StudyStep {
    & $mlPython -X utf8 -m thesis_starter.research @args
    if ($LASTEXITCODE -ne 0) { throw "Research step failed: $args" }
}
Invoke-StudyStep doctor --config $configPath
Invoke-StudyStep models-check --config $configPath
Invoke-StudyStep audit --config $configPath
Invoke-StudyStep train-mixed --config $configPath --representation names --seed 17 --run-id mixed-names-17
Invoke-StudyStep predict --config $configPath --run-id mixed-names-17 --split test
Invoke-StudyStep score --config $configPath --run-id mixed-names-17 --split test
Invoke-StudyStep embed --config $configPath --catalogue-id $catalogueId
Invoke-StudyStep fit-rq --config $configPath --catalogue-id $catalogueId
Invoke-StudyStep freeze-ids --config $configPath --catalogue-id $catalogueId
Invoke-StudyStep audit-ids --config $configPath --catalogue-id $catalogueId
Invoke-StudyStep train-mixed --config $configPath --representation learned --catalogue-id $catalogueId --seed 17 --run-id mixed-learned-17
Invoke-StudyStep predict --config $configPath --run-id mixed-learned-17 --split test
Invoke-StudyStep score --config $configPath --run-id mixed-learned-17 --split test
Invoke-StudyStep plan-transfer --config $configPath --catalogue-id $catalogueId --plan-id $planId
foreach ($modelSeed in 17,29,43) {
    foreach ($armKey in 'rq_target','rq_transfer','perm_target','perm_transfer') {
        $runName = "$planId-$armKey-$modelSeed"
        Invoke-StudyStep train-arm --config $configPath --plan-id $planId --arm $armKey --seed $modelSeed --run-id $runName
        Invoke-StudyStep predict --config $configPath --run-id $runName --split test
        Invoke-StudyStep score --config $configPath --run-id $runName --split test
    }
}
Invoke-StudyStep report --config $configPath --plan-id $planId
~~~

若分阶段开发，可先只实现 `doctor → audit → train-mixed(names) → predict → score`，用合成数据和微型本地 tokenizer/模型打通，然后用真实训练集的一小批示例验证拟合、显存、速度和重载。pilot 只用训练/验证侧，另存 `run_kind=smoke`；正式测试运行才进入实际结果表。

## 11. 评分、误差分析和论文可用产物

### 11.1 指标定义及多种子的统计单位

对每次已标注住院，令真实药集为 G、预测药集为 P。Jaccard = |G∩P| / |G∪P|，F1 = 2|G∩P| / (|G|+|P|)。均先逐住院计算再平均，不将所有患者的药物摊平求 micro-F1。合法空预测与非空金标准的两项得分均为 0；通用评分函数约定双空为 1，并单独报告双空数。隐藏标签为 null 的样本不参与评分。CHIP 风格综合分为两个逐住院均值的算术平均。混合表并列展示 Jaccard/F1，真实迁移的预定主指标为目标测试住院的平均 Jaccard。

**合并前的断言。** 对每个预测文件检查唯一的 `(source_namespace, visit_id)`，用此键连接金标准并交叉核验 patient_id、split、plan。缺少、重复、多余或跨目标组的 ID 均报出数量并阻止正式统计，不能依赖两个列表恰好同序。恢复任务时识别已完成的就诊，重新排序后再汇总。计算使用全精度浮点数，避免先四舍五入、再做差。

- **单种子。** 使用既有 `paired_bootstrap(..., replicates=2000, seed=...)` 给额外迁移增益与 B−D 求配对患者 bootstrap 的 95% 百分位区间。每次有放回抽取与原样本数相同的患者，带上每人的全部目标住院和四种预测；抽到同一患者两次，其住院也按两倍权重计入。若扩展给 A–D 及两行增益求区间，复用同一批抽样索引。独立患者太少时披露分母与区间不稳定性。
- **多种子。** 先逐 seed 计算四臂分数、两行增益、双差与最终差，再给 seed 间均值和样本标准差，记录配对方式。若要给“跨固定 seed 均值”加患者不确定性，使用同一批患者抽样索引贯穿所有 seed，在每次抽样内算各 seed 的效应并取平均，再取分位数。报告这是**给定这些运行、来自测试患者的波动**；seed 间波动单独报告。不能把同一患者在多个运行中的预测当作更多独立患者，也不能把各区间端点取均值当总区间。
- **管控测试反馈。** 可以先生成所有待评模型的盲预测再解封标签。若按 §10 分阶段评分，应先冻结混合药名/编号比较的共同协议和 RQ2 的病组选择规则；不能看了前一模型的测试错例再回头调整这个比较。根据已见测试做的改动另记为探索性运行。

### 11.2 研究产物清单

| 文件（建议名） | 每行的单位和主要列 | 必须能回答的问题 |
| --- | --- | --- |
| `mixed_baselines.csv` | 每模型/seed：representation、训练和测试患者/就诊数、Jaccard、F1、两项均值、零预测、run_id、result_type | 在同一批 730 次住院上，Qwen 直接写药名与 Qwen 写编号各预测得怎样？ |
| `catalogue_quality.csv` | 每映射/深度/ATC 层级：覆盖、可比药对分子分母、同类比例、独特路径/碰撞药数、使用簇数 | 编号真正共享了什么？目录覆盖是否足以解释这一结果？ |
| `transfer_arms.csv`、`transfer_effects.csv` | 每 plan/arm/seed 的人次和指标；每 plan/seed 的 A、B、C、D、两行变化、双差、B−D、配对区间；跨 seed 汇总另行 | 学得编号是否比打乱编号从源组多得到提升？最终绝对表现如何？ |
| `long_tail.csv`、`error_summary.csv` | 每方法/频次箱的金标准事件数、命中、漏报、多报和 recall；每错因的计数和分母 | 改善集中在哪些药？是否照抄了病史中的药，或选了与漏报药共享前缀的另一药？ |
| `resources.csv`、`report_manifest.json` | 每阶段 wall time、GPU 名称、峰值 allocated/reserved 显存、训练 tokens/s、推理 stays/s、平均生成 token、父运行/数据/环境摘要 | 成本是否支持完成全部四臂？每个数字能否找到原始预测、固定名单和 checkpoint？ |

**误差分析约定。** 混合实验依内部训练药单中的出现次数分箱；可先用 0、1–5、6–20、>20 次，测分前写入配置。组内 recall 用“该频次箱的命中药物事件 / 该箱的真实药物事件”，分母为零记 NA。RQ2 的“目标侧罕见”按同一 support 计算，源侧频次另列，保证四臂某个药属于同一个箱。统计“可能照抄既往用药”的多报事件时，在现病史中匹配药名，并同时要求该药被预测且不在本次金标准中；匹配规则和分母须记录，歧义、否定、简称和历史语境以本地抽样复核。对同前缀错药，在同一次住院查多报药（FP）是否与某个漏报药（FN）共享指定前缀；以 FP 事件为单位至多记一次，共享首段或多段另列。跨方法比较用固定的学得前缀定义，若也按各自映射计算，要标注口径。可发布聚合表，逐例复核留在本地。

**真实结果晋级。** 正式表的数据入口只接受校验通过的 `run_kind=formal, result_type=measured`、正确分母与完整预测清单。可发布研究进度表列出 planned/NA；演示计算走单独入口。尤其禁止用海报数字推回伪预测、把 A 榜空答案当阴性或把官方排行榜分数混入内部比较。未来回填海报时，用真实留出结果替换 Qwen 行，同时更新示例图例、数据来源与讲稿。

## 12. 开发里程碑、测试与失败恢复

### 12.1 分段验收顺序

| 里程碑 | 最小可运行交付 | 通过条件 |
| --- | --- | --- |
| M0 保护现状 | 运行旧测试，建立独立 ML 环境，`audit` 校验现有 split 和两份预测 | 既有 26 项通过；两环境互不覆盖；旧分数按原预测重算误差 < 1e-10；历史基准不改写 |
| M1 由病历直接出药名 | 合成闭环、真实小批、正式 `mixed_names` 逐步推进 | 离线模型可加载；小批能过拟合明显规律；重载后预测一致；验证选参有记录，正式预测完整覆盖 382 人 / 730 次 |
| M2 由目录得到可逆编号 | BGE 批编码、RQ 训练、冻结、置换、质量审计 | 651×512、651 条唯一完整码、全目录往返；无患者输入；可从 checkpoint 重建同一映射；ATC 若缺资料，在清单中披露缺口 |
| M3 受约束的编号 Qwen | 两张表的编码/反查，微型模型的训练与重载，混合学得编号模型 | 新 token 可训练且可恢复，推理全程合法；输出最终都可交同一评分器；混合比较采用同一批输入与金标准 |
| M4 四臂迁移 | 首先一个配对 seed 的四臂，随后其余配对 seed | 目标支持、测试、源排除和初始状态可核对；B/D 阶段交接可追溯；每组有效预测与目标测试 ID 完全一致 |
| M5 可复现报告 | 从指定 manifests 独立重建 §11 的表，并生成绘图 CSV/统计图 | 不加载模型即可从保存的预测复算所有论文数字；报告分母、区间、seed 波动、失败与计算代价；结论范围为同院回顾性药单 |

### 12.2 必须覆盖的回归场景

1. **数据与隔离。** 合成一位患者的三次住院，跨病种且至少一次为目标主诊断，断言其所有住院均离开源训练。另一位仅次诊断命中，默认可进入源，严格方案排除。另测首项缺失、重复/未知药名、同一源文件重复就诊 ID、跨文件重号、非空历史用药线索保留、显式答案标题遮蔽、未知标签与真正空集合不同。
2. **名单与预算。** 同配置/同 seed 得到同一名单；16 人 support 为同一顺序前 32 人的子集；一人多住院只消耗一个名额。超出可用患者数时显式失败或回到新计划做可行性决定。测试标签被置乱时，训练样本、训练顺序、建码、冻结映射与盲预测均不应发生变化。
3. **量化和目录。** 可手算的残差和取最近码、距离并列、固定 suffix、碰撞、多层用相同数字、随机置换后整条路径集合不变。全 651 项往返，保留剂型差异；未映射和 ATC 多义药、无可比药对、覆盖变化各有断言。置换能改变哪些药共享前缀；若发现退化单簇或随机不动点，报告真实统计。
4. **序列与掩码。** 小目录穷举所有子集，断言 `decode_set(encode_set(S))=S`。包括空集、药名互为前缀、共同开头而结尾不同、多个 token 构成的中文药名、重复/乱序、非法路径、半条编号结束、EOS 后有垃圾、混合长短输入批预测。训练目标的所有 token 逐步合法；padding/prompt 无 loss，答案结尾 EOS 有 loss。测试推理接口不接收药单长度/标签。
5. **模型与持久化。** 可用本地随机初始化的微型 Qwen 配置及小 tokenizer 做 CI，无需下载主模型或读取病历。单测新 token 梯度/权重变化、旧行冻结、adapter 大小和清单、重载后输出、名称与编号两个 codec。另在真实骨干和显卡上做小批 smoke；记录第一次 CUDA 错误、峰值显存和耗时。源阶段续训与目标阶段启动是不同操作，应有各自的 optimizer 恢复/重置测试。
6. **评分与统计。** 对 `G={A,C}, P={B,C,D}` 验证 Jaccard=1/4、F1=2/5。四臂只有一个预测文件调换行序时结果不变，有某一就诊缺失/额外/重复时拒绝报告。bootstrap 以人抽样，重复次数作用到其全部就诊，四臂使用同一索引；相同四预测应有零效应与零宽配对区间。覆盖“两个增益都为负但双差为正”和“增益差为正而 B−D 为负”。
7. **可重试与验收。** 构造训练写盘中断、推理中断、错误父 checkpoint、错误目录哈希和并发提交相同 run ID。已完成结果不可被部分文件取代，从兼容断点重跑不能重复计入就诊。代码测试仅使用合成输入；真实数据 smoke 通过显式本地路径运行，日志仅输出计数、时间、配置摘要和必要的非敏感错误位置。

### 12.3 故障时按现象定位

| 现象 | 优先检查 | 恢复后重验 |
| --- | --- | --- |
| GPU 可见，但第一次矩阵运算报 kernel/架构错误 | 正在运行的 `sys.executable`、torch CUDA wheel、驱动、设备能力及实际算子；排除 CPU wheel 或旧环境 | §3 的 matmul backward 和真实 Qwen 的一批反向均通过 |
| 显存溢出 | 实测 token 分布，micro-batch 1、累积、checkpointing、关闭训练 KV cache；先在相同方案下调整截断或精度，记录受影响的人次数 | 同一长样本验证能训练和生成；涉及比较的各臂统一改配置，另立 run/plan |
| 药单全空、总是等长或只能输出一种药 | 查 prompt 损失、EOS、PAD、左 padding、mask 后是否仍有合法药、训练与预测的 token 是否相同、上限是否过小；用微型样本看一步 logits | 可手算样本过拟合、EOS 与停药边界正确，再看验证而非测试 |
| 学得/置换结果完全相同或增益异常大 | 比对两种 drug→full_code 哈希、C/D 的标签与反查是否同表、源数据是否含目标人、模型是否误载同一个 adapter、support 预算和测试人次 | 固定病例打印脱敏的逻辑 ID 路径，查训练样本、权重摘要、四臂预测与名单断言 |
| 重载 adapter 后无效果 | 查本地 base revision、扩展 tokenizer、resize 的行数、实际 trainable names、绑定输出头、新行是否进入 optimizer 和 checkpoint | 在新进程比较固定输入的 logits、首步预测和完整药单 |
| 指标好看但分母缩小或不可复算 | 查预测键、缺失/空/截断行、过滤条件、训练侧频次、示例与实测标识、重复住院 | 从保存的正式预测重建完整分母及全精度指标，修复前不发布正式汇总 |

**最终交接包。** 后续实现完成时，提交源码、可复用配置、依赖与锁定说明、合成测试、简短运行命令及聚合报告索引；在本地保存快照清单、真实划分引用、两张目录表、checkpoint、逐例预测和统计输入。逐项注明“已实现”“已在合成数据通过”“已在真实留出数据实测”与明确的未完成项。模型尺寸、运行预算、病组可行性均由实验记录解释；是否得到正向提升不属于验收条件。
