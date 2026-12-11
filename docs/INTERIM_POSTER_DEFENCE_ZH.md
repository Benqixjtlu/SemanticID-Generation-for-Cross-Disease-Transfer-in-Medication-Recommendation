# PSP408 中期海报答辩手册

现场开头可以问评委一个很具体的问题：**如果病史提到一种药，它就一定出现在本次出院药单里吗？** 接下来用真实病例说明预测目标，用真实留出患者的结果说明已做的工作，再画着药物路径解释论文希望多回答什么。[英文海报 PDF](poster/PSP408_Interim_Poster.pdf) · [PowerPoint 与英文备注](poster/PSP408_Interim_Poster.pptx) · [完整蓝图](MASTER_THESIS_RESEARCH_BLUEPRINT.md)

## 第一遍练习，顺着海报读图

| 指向哪里 | 眼睛跟着什么走 | 讲完后，评委应该知道什么 |
| --- | --- | --- |
| 标题下的 Abstract | 从“病史提到的药，出院时一定会带吗？”讲到药物怎样编号、怎样检验共享编号的作用 | 缬沙坦的例子解释了为什么要从整份病历判断本次药单。接着讲项目设计：让相近药物共享编号开头，比较其他病组的病例能否帮到样本较少的目标病组，再打乱编号做对照。 |
| 左上的患者划分 | 从有标签的 1,910 人、3,602 次住院沿色带读到三个去向 | 同一个人的全部就诊一起移动。以人为单位，70% 用来学，10% 用来选设置，20% 用来评分。A 榜没有公开药单，单独留存。 |
| 右上的三条基线 | 颜色对应 Jaccard 和 F1；实心柱是留出测试成绩，斜纹柱是手算示例 | 高频药和文本分类器已在同一批 382 位患者、730 次住院上评分。Qwen 的斜纹柱用三对虚构药单演示评分。正式实验将通过 LoRA 教 Qwen 直接写药名，再用这 730 次住院评估。 |
| 中部左侧的 BGE | 从药名“甲钴胺”读到分词，再看 512 维向量的开头 | BGE 是冻结的文本嵌入模型。词表里的整数帮助模型找到每个字的初始表示。模型结合整条描述，最后用 512 个小数表示一种药。 |
| 中部右侧的 RQ-VAE | 顺着 116、36、6 读剩余量，再看第三层代表如何从 10 调到 7 | 上半例解释怎样选码，下半例解释怎样学习。把挑中的代表加起来还原输入，和原向量比较，误差提供训练信号。这里的一维数值是教学示例。 |
| 方法区底部 | 按后缀查回唯一药名，再从患者病历走向预测药单 | 固定全目录的“药名 ↔ 编号”表。训练 Qwen 时才用到患者病历和历史药单。测试时，它沿合法路径生成并查回药名。 |
| 左下实验区 | 先用手指从 A 移到 B，再从 C 移到 D | 假设目标是 2 型糖尿病，32 位训练患者每人至少有一次住院以它为主诊断。四个模型都用这同一批人的目标住院。B 和 D 先学其他患者的病例。第二行把完整编号重新分给药名。四个模型最后都预测另一批目标患者的同一批住院。 |
| 右下结论区 | 先说两项实验各能回答什么，再指向三项后续分析 | 先学其他病组后，如果目标病组的药单预测更准，说明这些病例对它有帮助。如果保留原编号比打乱编号带来的提升更大，说明哪些药共享编号开头可能影响迁移。接下来在人数足够的诊断组中改变标注人数，每个病组始终用同一批留出住院评分。再按药物在训练中出现的频次比较找回率，查模型是否照抄既往用药，或误选了同前缀的药。最后用独立的 ATC 药物分类验证编号，分别统计原编号与打乱编号中，共享前缀的可匹配药对有多大比例属于同一类，同时报告 651 种药中有多少能匹配到 ATC。 |

### 用两个数字解释结果

内部测试每次住院独立计分。若记录为 `{A,C}`，假设模型给出 `{B,C,D}`，交集有 C 一个，合起来有四种，所以 Jaccard 是 1/4。F1 是两倍命中数除以两张药单长度之和，即 2/5。海报上的条形分别表示这两项指标在 730 次住院上的平均值，每次住院权重相同。下表另保留两项均值，供被问到赛题综合分时查阅。

| 固定后进入测试的设置 | 平均 Jaccard | 平均 F1 | 综合分 |
| --- | ---: | ---: | ---: |
| 从内部训练药单数频次，每次报相同的前 10 种 | 0.1207 | 0.2003 | 0.1605 |
| 用病历的 2–4 字符片段做 TF–IDF，逐药逻辑回归，统一阈值 0.15 | 0.2393 | 0.3487 | 0.2940 |
| Qwen2.5-1.5B-Instruct 用 LoRA 微调，直接写中文标准药名 | 待实测 | 待实测 | 待实测 |

海报第三行用一组手算例子演示这两个指标。三对虚构药单分别命中 0/2、1/4、1/2（命中药数 / 两张清单合计的不同药数），各自的 Jaccard 为 0、1/4、1/2，F1 为 0、2/5、2/3。平均后为 **0.2500 和 0.3556**。这组数字只说明如何评分；Qwen 在真实患者上的表现要由留出测试确定。

获得正式结果后，在 PowerPoint 的“图表设计 → 编辑数据”中将 B4、C4 替换为 730 次留出住院的平均 Jaccard、平均 F1，将 A4 改为“Qwen direct names”。把第三行两个数据点恢复为各系列的实心填充，同步更新图例、注释与讲稿，再导出 PDF。

综合分绝对差约 **+0.1336**，由未四舍五入的两个分数相减得到。0.2940 是集合指标，不能读成“29.4% 的病人开药正确”。测试中有 35 种药、61 个标签事件从未在内部训练标签中出现。文本模型有 41 次给出空药单，全部计入评分。现在可以说，**在这一次患者划分下，病历文字提供了超过药物总体频次的预测信息**。两种基线都没有用语义编号。完整分母与复核入口见蓝图第二节。[真实数据与基线](MASTER_THESIS_RESEARCH_BLUEPRINT.md)

## 五分钟英文讲稿

全文 435 个英文词。按每分钟 100 词约需 4 分 21 秒，可留半分钟指图和停顿。PowerPoint 的单页备注收录同一份讲稿。

**0:00–0:40　从公开病例问起，指向左上**

> In one published CDrugRed case, the history mentions valsartan, yet none of the six drugs recorded at discharge is valsartan. Copying every drug mention would add an error. My task is to recover the recorded medication set for each stay. My research question is whether learning a shared code for related drugs can help a model learn across diagnosis groups.

**0:40–1:25　沿着色带说明为什么分患者**

> I started with the labelled competition file. It contains 3,602 stays from 1,910 patients. One patient can return several times, so I kept all stays for each person together. I used 70 percent of patients for training, 10 percent for validation and 20 percent for testing. The model reads the discharge diagnoses and the history of present illness. I keep the recorded drug list separately as the answer.

**1:25–2:12　先读两条实测结果，再解释第三条 Qwen 基线**

> On 730 test stays, the ten most common drugs gave a mean Jaccard of 0.1207. The text classifier reached 0.2393. These are the solid bars. The hatched Qwen bars illustrate how we score a drug list, using three synthetic examples. The actual Qwen baseline will learn to write standard drug names directly. Comparing that model with the same Qwen trained to write codes will tell us whether changing the output helps on held-out stays.

**2:12–3:15　从左往右走一遍方法图**

> On the left, BGE reads a drug name and represents it with 512 numbers. Its weights stay fixed. On the right, we train a smaller model to reconstruct those numbers. It picks a rough match, then picks another entry for what remains. In the example, two drugs need six and eight at the last step. Moving their shared entry from ten to seven reduces the error for both. After training, the selected entry numbers form a drug code. A suffix resolves ties. Qwen then learns to predict these codes from a patient record and returns the corresponding drug names.

**3:15–4:12　用同一批 32 人横读 A、B、C、D**

> Suppose we select 32 training patients who each had a stay with type 2 diabetes as the primary diagnosis. A learns from their diabetes stays. B first learns from other patients with other diagnoses, then from those same 32. For C and D, I shuffle whole codes among medicines and repeat both runs. All four predict the same stays from a separate set of diabetes patients. How much does B gain over A? Does that gain exceed what we see after shuffling?

**4:12–4:45　收束到两个研究问题，再指向长期验证**

> Does training on other diagnoses help when target labels are scarce, and does that gain depend on which medicines share a prefix? I’ll compare training budgets on the same test patients, check which drugs were missed or confused, and see whether shared prefixes match drug classes more often than shuffled codes do.

### 只剩 30 秒时

> I predict the drugs recorded at discharge. On 730 held-out stays, reading the notes raised mean Jaccard from 0.1207 to 0.2393. Next I will fine-tune Qwen to write drug names directly, then compare it with Qwen writing drug codes. I will test whether the learned codes help more than shuffled codes when training first on other diagnoses.

## 评委可能怎样追问

| 评委的问题 | 英文答句开头 | 继续追问时用什么解释 |
| --- | --- | --- |
| Why are there 3,190 patients in the paper but 1,910 here? | The published total covers all competition splits. Our internal study uses the labelled file. | 官方合计 5,894 次住院。论文内部能取到药单的是训练文件 3,602 次。本地 A 榜的 570 次没有标签，B 榜文件未提供。 |
| What exactly does the model know at prediction time? | We define a retrospective discharge-time task. | 输入为出院诊断和现病史，管理用 ID 排除。保留有上下文的既往用药，显式答案标题遮蔽规则在这两个字段命中 0 次，不能排除间接提示。 |
| Why split patients and then score stays? | A patient can return, and each stay has its own recorded prescription. | 同一人复诊文字可能相似。按人隔离避免训练见到测试者的其他住院。每次住院有独立答案，两套基线对同一批样本评分。 |
| How did you choose ten drugs and the threshold? | I chose both settings using validation composite scores. | 内部训练集学习词表、频数和回归权重，验证集比较候选设置，测试集仅用于固定设置后的评价。 |
| Why does text do better, and where does it fail? | The text model can vary its predictions with the record. | 高频法对所有人输出相同。35 种测试药在内部训练标签中一次都没有出现，文本模型还有 41 次输出为空。总体差不能告诉我们哪个诊断或词造成提升。 |
| What does “semantic” mean here? | It is a hypothesis about shared drug descriptions. | 药物标准名加可用且允许使用的成分经 BGE 得到向量。逐级编码其剩余差异。用独立 ATC 分类检查共享前缀的药对，同时报告能可靠映射的目录比例。 |
| How does BGE turn a name into 512 numbers? | The tokenizer looks up the text pieces, and a frozen Transformer combines their information. | 取最后一层开头的 `[CLS]` 表示并做长度归一化。512 是所选中文 small 版本的输出维度。分词编号、512 个小数、后续学出的药物 Semantic ID 各自用途不同。 |
| What trains the RQ-VAE if you give it no patient labels? | The original drug vector is the reconstruction target. | 编码器压缩输入，在各层残差上选代表，解码器从这些代表的和重建原输入。重建误差与量化训练项共同提供信号。海报用 116 和 118 的手算例解释为什么代表值会移动。 |
| Why use a suffix and a constrained decoder? | Each finished sequence must resolve to exactly one catalogue entry. | 两种药可能选中相同量化码，后缀使其可逆。词典树只允许合法下一步，换药或停止都发生在完整药物边界。合法药名仍有可能预测错。 |
| Why shuffle whole paths? | The shuffle keeps the tree and changes which drugs share prefixes. | 只把所有树节点改名，会保留药与药的分组关系。完整路径重分后，树形、可用路径数、长度仍一致。用同骨干直接生成药名和每药单一编号可再检验其他替代解释。 |
| Why thirty-two, and which disease is the target? | The target budget will follow the cohort audit. | 32 来自早期少样本举例和合成程序。严格原样匹配训练主诊断，“2型糖尿病”有 181 人，“高血压”有 11 人；同义名称尚待归并。目标训练、验证、独立测试各需核对人数。 |
| What if one person has both diagnoses? | Eligibility follows the primary diagnosis for each stay, with patient-level exclusion from the source. | 只要其某次住院以目标疾病为主诊断，该患者的全部住院退出源组。目标评估只收其符合定义的目标就诊；另做更严格的共病排除。 |
| How will you know that transfer helped? | I will compare the two within-row changes and both final scores. | 学得路径的源训练增益减去置换路径的增益，主指标为平均 Jaccard。即使增益差为正，也可能两行都降分。按目标患者配对重抽样，每人所有合格住院和四种预测一起抽。 |
| What can you conclude clinically? | The endpoint is agreement with historical drug names at one centre. | 临床适宜性、剂量、安全性和疗效都需要其他证据。主诊断队列迁移仍在同一家医院。若合格目标样本太少，先完成混合队列的编码和预测对照。 |

## 最后一次排练

课程将海报内容、设计、口述和问答分别计 **40%、20%、20%、20%**。单页陈述上限 **5 分钟**，随后问答 **10–15 分钟**。请同学先不看讲稿，指认数据在哪里按患者划分、右上三条基线中哪两条有实测分数，以及左下四格将检验什么。然后脱稿讲一遍，在 4 分 45 秒左右收尾。最后请对方任选表中两问，其中一问从分母、研究边界或失败情形继续追问。[课程评分细则](<../references/psp408/PSP408 Interim Poster Presentation Marking Guidelines 26-27.pdf>) · [课程模板](../references/psp408/InterimPoster_Template.ppt)

本项占课程总评 10%。课程文件写明，第二学年第一学期第 14 周周一上午 9 点前通过 Learning Mall 提交，口述与问答安排在本学期考试周、校内进行。具体公历日期和场次以学校通知为准。[课程安排](<../references/psp408/PSP408 Interim Poster Presentation Marking Guidelines 26-27.pdf>)
