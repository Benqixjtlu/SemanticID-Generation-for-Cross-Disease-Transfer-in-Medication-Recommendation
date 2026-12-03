# PSP408 中期海报答辩手册

**离开海报也能说清的一句话**　我想知道，在一种主诊断只有少数患者提供训练标签时，把相关药物编成有共同开头的短编号，能否让模型更好地利用其他主诊断患者的病历，预测历史出院处方上的药名集合。

对应的英文可以这样开口。*Can a model use what it learns from other diagnosis groups to predict discharge medications for a group with just thirty-two labelled patients? My experiment tests whether the way we encode drug names makes a difference.*

第一次准备可以先读[课题入门导读](INTERIM_PROJECT_WALKTHROUGH_ZH.md)，再打开[单页海报 PDF](poster/PSP408_Interim_Poster.pdf)，沿下面的顺序指图。彩排时记住五件事。**预测什么 → 为什么共享 → 怎么公平比较 → 现在有哪些证据 → 下一步怎样决定。** 修改文字可打开[可编辑 PowerPoint](poster/PSP408_Interim_Poster.pptx)。

## 一　对着海报怎样讲

| 看哪里 | 你要让评委听懂什么 | 适合当场做的一个动作 |
| --- | --- | --- |
| 标题和摘要 | 长标题里有三个角色。药物是被编码的对象，中文病历是模型读取的输入，出院药名集合是预测结果。 | 先看评委，用开头的问题代替朗读全标题。说到 “thirty-two” 时稍停。 |
| 左上 Introduction | 一个人可能住院几次，一次住院可能开多种出院药。已发表的 CDrugRed 汇总给出 3,190 位患者、5,894 次住院、651 种目录药物。实际可用的目标队列人数要获准取数后按人清点。 | 指一次数据出处。用“先看编号本身有没有意义，再看它是否改变跨组迁移”区分两个研究问题。 |
| 左下 Methodology | 上半块 *Build the medication catalogue* 给目录内每种药编路径，下半块 *Predict the set* 才轮到患者的病历。 | 在树上顺着数字 2 走到 Drug A，再从同一个 2 走到 Drug C。然后指向树下方的文字，讲一份新病历怎样借用这本编号字典。 |
| 方法中的共享前缀和对照 | 两种药如果开头相同，训练时它们都为预测这个开头提供例子。后面的编号再区分具体药名。要知道这个分组有用，就保留整棵树，把药名重新分给原有路径。 | 想象指着两条同一开头的路，对评委说 “Same paths, different drugs at the leaves.” 叶子就是路径尽头。 |
| 右上 Results and Discussion | 19 项测试及四格 Jaccard 表来自合成教学原型。两种编号各有“只用目标患者”和“先用源患者再用相同目标患者”两条训练路线。 | 对同种编号先横向比两种训练的分差，再对两种编号比增益。最后单独比较两个迁移模型的最终分数。 |
| 右下 Conclusion and Future Work | 中期可以交付评估设计与可运行教学原型。下一步是确认授权、清点合格患者、清查处方泄漏、建立文本分类基线，才能决定跨队列比较是否可做。 | 把手放下，看着评委说出这个决策条件和备用研究问题，再结束。 |
| 页脚 Selected References | [1] CDrugRed 提供人数、就诊数和目录规模，[2] 赛事总结提供端点与计分依据，[3] 展示以离散路径生成推荐结果的先例，[4] 将残差量化用于医学概念表示。 | 正常陈述时一带而过，评委问“这个数字是谁测的”或“方法来自哪里”时再指回相应来源。 |

### 从方法图走一遍虚构病例

先用真实材料解释为什么需要预测。海报左上提到一份 CDrugRed 公开病例。病史提到既往使用缬沙坦，作者列出的六种出院药里却没有它。若把病历里出现的每个药都抄下来，就会多报一种。这里能从论文核实的是两个字段写了什么；医生为何这样开药，表中没有交代。下方的树和评分框再用字母演示具体算法步骤。[CDrugRed 数据论文 v1，表 4](https://arxiv.org/pdf/2510.21084v1#page=17)

图里的 A、B 代表两种虚构药。教学码本给 A 的路径是 `2·7·4·0`，给 B 的路径是 `2·7·4·1`。前三段逐步近似目录向量，最后一段让具体药物可唯一反查。教学程序里有位虚构患者 P12，这次住院 V121 的历史药单为 `{A,C}`，写成训练答案就是 A 的路径、C 的路径、停止。预测时模型只能看到允许的病历线索。评分框假设它依次输出 B、C、D 再停止。三条路径都能在目录中查到，揭开历史药单却只有 C 命中。这里的预测为讲解打分而设。

**两个很容易被追问的细节。** “语义”指药品目录信息可能产生有用的分组，组内药物能否共享信号仍需验证。可以将共享前缀的药对交给独立的药物分类体系 ATC 检验，报告能高置信度映射的比例。“合法”只保证模型挑到了目录内的具体药名；病人是否应该服用还需要剂量、适应证、禁忌及医生判断等额外证据。

### 照着右上角的真实合成运行读数

海报表中四个数来自**同一次合成数据运行**，用固定的一维残差码本和读文本提示的计数模型。种子为 42，适配用 32 名虚构目标患者，测试用另外 48 名，共有 49 次合格测试就诊。四种虚构药有 16 个可能集合（含空集），在两套编码下都能完整走一遍“集合 → 路径 → 原集合”。19 项单元测试覆盖了这个往返过程，以及患者隔离、非法路径和计分等规则。这些检查能帮助定位程序错误，Jaccard 表则记录模型在这一批虚构病例上的表现。[教学原型与复现命令](../thesis_starter/README.md)

| 合成运行中的编号 | 仅用 32 名目标患者 | 先用源患者，再用同样的 32 人 | 加入源训练的变化 |
| --- | ---: | ---: | ---: |
| 固定残差码 | 0.901 | 0.741 | −0.160 |
| 同树置换码 | 0.799 | 0.619 | −0.180 |

先从左到右读两行。两组加了源训练，分数**都下降**。固定残差组少降一点，所以“两个变化之差”是 `−0.160 − (−0.180) ≈ +0.020`。再竖着读右列，两个迁移模型**最终水平之差**是 `0.741 − 0.619 ≈ +0.122`。第一项回答“源训练的影响会随编号改变多少”，第二项回答“两个都经过迁移的模型最后谁高”。用 2,000 次患者级配对重抽得到的增益差 95% 区间约为 [−0.102, +0.137]，这个单种子示例与两种方向都相容。计数模型把源与目标计数直接相加，源患者更多时源模式可能压过目标线索；这是一种待检验的解释。CDrugRed 上的效应方向和幅度仍未知。

面对海报上的单例评分框，从历史药单 `{A,C}` 出发，对照假设预测 `{B,C,D}`。模型漏了 A，多报了 B 和 D。只有 C 重合，共涉及 A、B、C、D 四种药，Jaccard 是 1/4。F1 是两倍的重合数除以两组的大小之和，即 2/5。再看四格表，原型对 49 次就诊分别计分后取平均。49 次就诊来自 48 位患者，因此计算区间时同一人的多次住院要一起重抽。CHIP 的综合分是平均 Jaccard 和平均 F1 的均值，本研究预先聚焦 Jaccard 的迁移增益差。[研究蓝图 §11](MASTER_THESIS_RESEARCH_BLUEPRINT.md#11-experimental-design-and-evaluation)

## 二　五分钟内可以直接练的英文讲稿

下列时间是排练目标。正文约 405 个英文词，每分钟约 90 词需四分半钟，另留半分钟指图和停顿。PowerPoint 备注区也收录了这份讲稿。先通读，再用每段的小标题复述。被提醒只剩半分钟时，直接讲最后一段中的进展、下一步和结论。

**0:00–0:45　把研究问题交给听众**

> Imagine that we have records for many patients with one primary diagnosis, but only a few labelled patients with another. Can the first group help us predict the drugs recorded at discharge for the second? My project asks whether the way we encode a medication can change how much the model learns across these groups.

**0:45–1:20　说明数据和预测终点**

> CDrugRed reports 5,894 stays from 3,190 patients, with 651 medications. In one published record, the history mentions valsartan, but the six discharge drugs do not include it. Simply copying every mention would make a mistake. We predict the recorded set for each stay. Clinical suitability is a separate question.

**1:20–2:15　用两个输入解释方法**

> Follow the two inputs here. First, we take a medication name and its ingredients where available. A method called residual quantization turns its text representation into a short sequence. Each step represents information left over from the previous step. Two drugs can share the start of their codes and still have different endings. Second, a Chinese language model reads the screened hospital record and generates codes. At each step, it can only continue along a valid catalogue path. A completed path gives us one specific drug name.

**2:15–3:12　让评委看到实验为什么公平**

> To test whether the grouping matters, we keep the same paths and randomly reassign drug names to them. For each mapping we train two models. One learns from thirty-two labelled target patients. The other first trains on other diagnosis groups, then adapts using exactly the same thirty-two patients. All four models are tested on the same separate target patients. We group all visits from a patient together and screen the text for copied discharge prescriptions.

**3:12–4:00　解释怎样判断有效**

> Jaccard measures the overlap between two drug sets. The four scores here come from fictional records and a simple count model. Both rows get worse after source training. The fixed-code row drops a little less, so the difference between the drops is positive, about point zero two. Its patient-level interval crosses zero. This example taught me to read all four scores before interpreting the difference. Clinical performance remains an open question.

**4:00–4:40　报告进展、一个反思和下一步**

> The prototype passes nineteen tests, including checks that every possible set of the four fictional drugs can be encoded and decoded. My next milestone is to confirm data access, count eligible patients, and establish a simple text classification baseline. If the target group is too small for a separate test, I will study low-label prediction in the pooled cohort. The cross-diagnosis question would then remain open. Thank you.

**30 秒备用稿**　*Can shared drug codes help us predict recorded discharge medications across diagnosis groups? I will compare learned and shuffled codes using the same thirty-two labelled target patients. The prototype runs on fictional records. The next step is to verify data access and count eligible patients.*

## 三　应对 10–15 分钟评委提问

每题先答第一句英文。若老师继续追问，再用中文要点组织下一句。遇到实际尚未核实的事情，直接说目前证据能支持哪一步，然后说准备用什么检查来回答。

| 评委可能怎么问 | 可直接使用的英文开头 | 追问时展开的事实与理由 |
| --- | --- | --- |
| What is new here? | *The contribution is a controlled test of medication output codes for transfer between diagnosis cohorts in Chinese discharge records.* | 生成式推荐和残差量化已有先例。自己的贡献是定义这个可证伪问题，保持树和骨干可比，观察哪些标签或条件受益。 |
| What exactly is “cross-disease”? | *The source and target are groups defined by primary diagnosis within one hospital.* | 某人只要有符合目标主诊断的就诊就移出源训练。次诊断和既往史仍会造成重叠，另做严格排除分析。异院推广需要外部数据。 |
| Why use thirty-two patients? | *Thirty-two is a prespecified low-label budget, and cohort feasibility still needs to be checked.* | 这是假设检验的预设条件，单位是有标签患者。用于目标调参的标注也计入。若人数允许，用 8、16、64 人作补充曲线，0 人只比较源模型。 |
| Why use an LLM at all? | *The language model lets us test sequential, shared outputs while reading the same clinical text in each arm.* | 字符 TF–IDF 多标签分类器可更便宜地完成同一任务；单药单 token 的同骨干模型也能衡量多步生成的代价。生成复杂性只有在相同划分上实测才能权衡。 |
| What does a prefix mean clinically? | *A prefix is a learned grouping of catalogue entries, and its clinical meaning needs independent evidence.* | 以前缀内的高置信 ATC 同类药对比例与随机对照比较，报告映射覆盖率。主编码器不读 ATC 类别，也不靠该结果挑码本。 |
| Why shuffle entire paths? | *Shuffling which drug owns each path changes the groups while preserving the global tree and code lengths.* | 只给节点改名会保留原分组。四臂仍控制骨干、标签预算、解码预算和患者；固定药序下局部合法分支可能受药名分配影响，补做排序敏感性分析。 |
| How do you prevent leakage? | *I will keep a patient on one side of the split and remove text that directly gives away the discharge list.* | 外层目标测试先锁定。用字段边界、时间和文本语境遮蔽处方抄录，移除标识，另做复制基线，比“只用诊断”和“经过筛查的全文”。保留确实可用的既往用药信息。 |
| Does the bootstrap account for repeated visits? | *Yes. We will resample the patient and bring all eligible stays for that patient along together.* | 四组每轮用同一批患者。计划 2,000 次重抽、汇报 95% 区间，另列至少三个配对种子的波动。区间跨 0 时，当前结果允许两种方向；也看区间宽度和绝对效应。 |
| What if the hierarchy looks sensible but scores do not improve? | *That would support a descriptive grouping while leaving the predictive benefit unconfirmed.* | 分层看源域少见药、同前缀错药、预测药数。即使两种药相近，互换一个目录名仍会同时产生一个漏报和一个多报。 |
| What evidence have you personally checked? | *The synthetic prototype passes nineteen tests. All sixteen possible sets of the four fictional drugs round-trip under both mappings.* | 如果现场问具体例子，可讲 A、B 的末位消歧或多次就诊跟随同一患者。合成计数模型能验证流程，真实目录、训练好的 RQ-VAE、LLM 在 CDrugRed 上的结论仍待正式实验。可在答辩前亲自运行演示再用第一人称讲操作经历。 |
| What if you cannot get the data, or the target group is too small? | *These are two different decision points. Access comes first, then feasibility within the approved data.* | 无授权时用合成材料验证流程，与导师商定获准数据来源后重新界定任务。若已有获准数据、只是主诊断队列不足，可做混合队列低标注实验；其结论限于编码和样本效率。 |
| What milestones come after approval? | *First I will audit the labels and cohort sizes and establish a classifier baseline. Only then will I freeze the codes and run the transfer comparison.* | 蓝图将获准后第 1–2 周留给审计和基线，第 3–4 周留给目录编码和最小生成模型，第 5–7 周给核心四臂，第 8–10 周做错误分析和论文整理。这是取数之后的工作量估计，先用真实人数和算力试跑检查可行性。 |
| Would a high score make the system safe to prescribe with? | *A high score would show closer agreement with recorded prescriptions in this evaluation.* | 药名重合无法评估适宜性、剂量、用药相互作用或患者结局。单中心回顾性样本也限定了外推范围。 |

## 四　按 PSP408 评分要求排练

单页海报最多讲 **5 分钟**，随后由评委提问 **10–15 分钟**。文件指定在第二学年第一学期第 14 周周一 **09:00** 前经 **Learning Mall** 提交，口头展示及问答安排在该学期考试周、校内进行。该项占课程总评 **10%**。规则给的是教学周，具体公历日期与场次以学校安排为准。[课程评分原件，第 1 页](<../references/psp408/PSP408 Interim Poster Presentation Marking Guidelines 26-27.pdf>)

| 分项 | 高分描述关注的能力 | 排练时怎样检验 |
| --- | --- | --- |
| 海报内容 40% | 研究问题有意义和挑战，方法选择有理由，中期里程碑有证据，主要风险和后续计划现实。 | 请同学在听完后说出“为什么打乱路径”和“拿到数据后的第一项决定”。对每个完成时动词问自己，证据在哪里？ |
| 海报设计 20% | 图文平衡，版面易读，核心信息能从远处辨认，空间使用有效。 | 把一页完整投到屏幕，从房间后部看。请第一次看到的人指出“研究问题、方法图、进展”各在哪里。 |
| 口头报告 20% | 结构、流畅度、时间控制，对已学内容和进展有批判性反思，高分描述强调脱稿。 | 计时一次；第二次收起讲稿。让同学在中途指向任意一块，再从那一块接着讲。保留关于增益差的反思。 |
| 回答问题 20% | 回答及时、准确，能处理追问并展示独立判断。 | 随机抽四题。先用 15 秒答题，再用一个 20 秒的实例或检查方法支撑。遇到未知人数，明确说出如何获知。 |

分项及评分措辞依据[课程评分原件，第 2–3 页](<../references/psp408/PSP408 Interim Poster Presentation Marking Guidelines 26-27.pdf>)。模板要求摘要为一段，关键词可省略，参考文献和致谢可选。提交前请确认姓名、学号、学院和导师英文写法，重导出 PDF，打开导出件核对单页、可读性及边缘完整。[原始海报模板](../references/psp408/InterimPoster_Template.ppt)
