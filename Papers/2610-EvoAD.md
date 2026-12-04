---
title: "EvoAD: Self-Evolving Autonomous Driving via Latent World-Model Guided Post-hoc Reflection"
authors: ["Junjie Yang", "Qiming Zhang", "Yuyan Li", "Shuqi Shen", "Yusong Huang", "Yanggang Sheng", "Wenpeng Xu", "Ziyi Shi", "Tianshun Li", "Yijie Chen", "Yujia Wang", "Jun Ma", "Xinhu Zheng", "Hongliang Lu", "Hai Yang"]
institute: ["The Hong Kong University of Science and Technology", "HKUST (Guangzhou)", "The Chinese University of Hong Kong, Shenzhen", "Victoria University of Wellington", "Southern University of Science and Technology"]
date_publish: 2026-09
venue: arXiv Preprint
tags: [world-model, spatial-memory]
url: https://arxiv.org/abs/2610.23886
cite_key: yang2026evoad
arxiv_id: "2610.23886"
doi: "10.48550/arXiv.2610.23886"
code:
rating: 3
content_scope: full-text
verification_status: source-checked
date_added: 2026-12-04
---
## Summary

端到端驾驶模型部署后是冻结的：同一场景重复同一决策，失败只能靠重新采数据与重训。EvoAD 提出**部署后自演化**：把驾驶经验存进 BEV 特征记忆池，按几何与语义相似度检索；用冻结的潜世界模型在紧凑的规划导向空间里评估候选轨迹的未来后果；再把**执行后的真实反馈**（实验中用 PDMS）转成可复用的改进信号——从第二轮起，检索到的经验用来对上一轮选中的轨迹做残差修正，修正结果重新进入候选池评估。不改基座权重，只在测试时迭代。NAVSIM v1 上把 WoTE 从 88.3 提升到 93.4 PDMS，v2 从 84.2 提升到 91.5 EPDMS。

## Problem & Motivation

- 现有 E2E 模型部署即冻结，行为不再随经验改进；人类驾驶员则通过记忆、回放与反思持续变好。
- 已有 test-time 自适应、检索增强与候选重排方法，但检索到的多是外部文本知识、高层经验或示范先验，**很少基于"刚才这条轨迹的实际后果"给出反馈**。
- 世界模型被大量用作"行动前的想象器"（World4Drive、Drive-WM），在动作执行前评估候选未来；论文问的是另一个问题：世界模型的想象能力能否支持**行动后的反思与自演化**？
- 三个设计选择对应三个缺口：BEV 特征记忆保留几何与空间关系，比文本记忆更贴合驾驶决策；潜世界模型避免像素级未来重建；反思以执行反馈为条件，针对上一轮的弱点修正，而不是盲目搜更高分。

## Method

**0. 总体框架**

+ 输入 $\mathcal O_t=\{\mathcal I_t,s_t^{\text{raw}},\mathcal G_t,c_t\}$；基座规划器 $\pi$ 输出 $K$ 条候选 $\mathcal Y_t^{(1)}=\{\mathbf y_{t,k}^{(1)}\}$。
+ 反思过程 $\mathbf y_t^\star=\mathcal F(\mathcal O_t,\mathcal Y_t^{(1)},\mathcal M)$，其中 $\mathcal M$ 是情景记忆；每轮链式执行安全过滤 SF、未来感知评估 FAE、执行反馈与记忆写入；第 2 轮起加入规划感知修正器 PAR。

**1. 未来潜引导的事后反思（§3.2）**

+ **安全过滤**：按分数先剪掉明显不可行的候选，得到 $\tilde{\mathcal Y}_t^{(n)}$。
+ **未来潜**：对每个候选，用冻结的潜世界模型预测以该候选为条件的未来场景表示：

$$
\hat{\mathbf z}_{t,k}^{(n)}=\textsc{LatentWM}\big(\mathcal O_t,\mathbf y_{t,k}^{(n)}\big)
$$

+ 不解码这个潜表示、也不把它当规划器，只作为"未来趋势先验"与 ego 状态、候选轨迹拼接：

$$
\mathbf h_{t,k}^{(n)}=\mathrm{Concat}\big(s_t,\ \mathbf y_{t,k}^{(n)},\ \hat{\mathbf z}_{t,k}^{(n)}\big)
$$

**2. 未来感知轨迹评估器（§3.3）**

+ **候选内编码**：自注意力把 $\mathbf h$ 压成候选特征 $\mathbf c_{t,k}$。
+ **当前场景融合**：与骨干场景特征 $\mathbf F_t$ 做 cross-attention，并用门控残差保留原始候选表示：

$$
\mathbf c_{t,k}^{\text{ctx}}=\mathrm{CrossAttn}(\mathbf c_{t,k},\mathbf F_t)+\alpha\,\mathbf c_{t,k}
$$

+ **集合级交互**：所有候选一起过 self-attention，让"相对好坏"在同场景内比较，而不是独立打分：

$$
[\hat{\mathbf c}_{t,1},\dots,\hat{\mathbf c}_{t,K}]=\mathrm{SelfAttn}\big([\mathbf c_{t,1}^{\text{ctx}},\dots,\mathbf c_{t,K}^{\text{ctx}}]\big)
$$

+ 三个头分别输出排序分、轨迹总分与子项分；损失为 listwise 排序 + 总分回归 + 子项回归。

**3. 检索引导的规划感知修正器（§3.4）**

+ **记忆条目**：$m=(e_t,\mathbf y_{t,k},r_{t,k},\mathbf u_{t,k},\hat{\mathbf z}_{t,k})$，即场景嵌入、选中轨迹、实测反馈总分与子项、该轨迹的未来潜。每个场景只保留一条，**只有新轨迹严格更优时才覆盖**，所以记忆不随轮数增长。
+ **检索**：按场景嵌入余弦相似度取 TopK。
+ **修正**：输入上一轮选中的轨迹、它的未来潜、ego 状态与反馈向量 $\mathbf q_t=[r_t,\mathbf u_t]$；四类 token 经轻量 self-attention 融合，再用 FiLM 把反馈注入轨迹表示：

$$
[\boldsymbol\gamma,\boldsymbol\beta]=\psi_{\text{FiLM}}(\mathbf q_t),\qquad \mathbf t'_t=(1+\boldsymbol\gamma)\odot\mathbf t_H^{\text{traj}}+\boldsymbol\beta
$$

+ 解码器输出残差 $\Delta\mathbf y_t$ 与置信门 $g_t$，做门控残差更新：$\bar{\mathbf y}_t=\mathbf y_t^w+g_t\Delta\mathbf y_t$——只做小幅修正，不重新规划。
+ **训练**：从轨迹词表构造弱/强轨迹对（优先改善最差子项、小步提升），用 L1 + 航向损失回归强轨迹；训练时随机丢弃反馈，以支持推理期的 classifier-free guidance，降低对检索反馈的过度依赖。

**4. 迭代自演化推理（§3.5）**

+ 每轮：SF → 提取未来潜 → FAE 选一条 → 执行并得到反馈 $(r_t^{(n)},\mathbf u_t^{(n)})$ → 写记忆。
+ 第 $n>1$ 轮：检索近邻 + 上一轮反馈条件化 PAR，生成修正候选插回候选池，与原候选一起重新评估。
+ 记忆只在严格提升时覆盖；$N$ 轮后输出 $\mathbf y_t^{(N)}$。

**5. 实现细节**

| 项目 | 设置 |
|:--|:--|
| 基座规划器 | WoTE，每场景 256 条候选 |
| 训练/评测 | NAVSIM navtrain 85k 训练，navtest 12k 评测 |
| 记忆 | 每场景最多一条，按场景嵌入余弦检索 TopK |
| 修正器 | 轻量 self-attention + FiLM + 残差门，多 CFG 强度输出多个候选 |
| 反馈 | 实验中用 NAVSIM PDMS（执行后获得，不参与当轮选择） |
| 评估 | NAVSIM v1 PDMS、v2 EPDMS、NavHard 反应式 |

## Pipeline

![EvoAD 整体框架](https://arxiv.org/html/2610.23886v1/evo-drive-r1-new.png)

*基座规划器给出候选后，安全过滤器先剪枝；潜世界模型为每条候选预测未来潜，与 ego 状态、轨迹拼成未来感知表示，由 FAE 做集合内比较并选出本轮轨迹。轨迹执行后得到反馈，连同场景嵌入写入 BEV 记忆。下一轮从记忆检索相似场景，修正器以"上一轮轨迹 + 反馈"为条件做残差修正，修正候选回到候选池重新评估。*

1. **候选生成**：基座规划器输出 256 条轨迹。
2. **过滤与想象**：SF 剪枝；潜世界模型给每条候选预测未来潜。
3. **评估选轨**：FAE 在候选集内比较并选一条。
4. **执行与反馈**：执行后得到 PDMS 反馈，写入记忆（只在提升时覆盖）。
5. **检索修正**：下一轮检索相似场景，PAR 按反馈做残差修正。
6. **迭代**：修正候选插回池中重评，重复 $N$ 轮输出。

## Key Results

**1) NAVSIM navtest（Table 1）**

| Method | PDMS(v1)↑ | EPDMS(v2)↑ |
|:--|--:|--:|
| WoTE（基座） | 88.3 | 84.2 |
| DrivoR | 93.1 | 88.4 |
| SparseDriveV2 | 92.0 | 90.1 |
| **EvoAD R1** | 90.6 | 87.0 |
| **EvoAD R2** | 92.6 | 89.6 |
| **EvoAD R5** | **93.4** | **91.5** |

+ 只加 SF + FAE（R1）就把 v1 从 88.3 提到 90.6，说明"未来潜 + 集合内比较"本身有效；R2 加入 PAR 后到 92.6，R5 到 93.4。
+ 但相对强基线的优势有限：v1 只比 DrivoR 高 0.3，v2 比 SparseDriveV2 高 1.4；"state-of-the-art" 的对照集没有覆盖同期更强的协议。

**2) 模块消融（Table 2，v1 PDMS）**

| 配置 | R1 | R2 | R5 |
|:--|--:|--:|--:|
| WoTE | 88.33 | 88.33 | 88.33 |
| GTRS + Memory | 90.27 | 90.35 | 90.44 |
| WoTE + SF + Memory | 89.05 | 89.94 | 90.87 |
| + FAE | 90.58 | 91.58 | 92.76 |
| + FAE + PAR（完整） | 90.58 | 92.61 | **93.36** |

+ FAE 贡献最大（R5 90.87→92.76，+1.89）；PAR 再 +0.6。**只加记忆（SF+Memory）只有 90.87**，说明记忆本身不足以自演化，必须配未来评估与修正。
+ GTRS + Memory 的 90.44 说明"换一个打分器 + 记忆"也能涨，但不如 FAE 路线。

**3) 跨基座规划器（Table 3）**

| Planner | 原始 | R2 | 增益 |
|:--|--:|--:|--:|
| TransFuser | 84.24 | 89.79 | +5.55 |
| DiffusionDrive | 88.19 | 91.33 | +3.14 |
| WoTE | 88.33 | 91.24 | +2.91 |
| iPad | 91.91 | 94.02 | +2.11 |

+ 弱规划器增益更大，强规划器仍有正收益，说明修正器学到的"反馈 → 局部修正"模式可跨轨迹分布复用。

**4) 跨域记忆**

+ 用 navval 记忆：R2 从 92.09 提到 92.44（18k 条）；用 navtrain 记忆到 92.56（34k 条）。说明不是只靠同 split 记忆。

**5) 反应式闭环（NavHard）**

+ EPDMS 从 R1 的 31.31 升到 R11 的 **41.37**，多轮迭代持续有效；但这个绝对值远低于同期其他协议的 50–60 分区间，跨论文不可比。

**6) 定性**

+ 信号灯多车路口：PDMS 58.3 → 98.4；窄街右侧停车：0.0 → 100.0；跨域检索案例：85.8 → 96.3、0.0 → 93.3。都是挑选过的个例，说明机制可行，不代表平均增益。

## Strengths & Weaknesses

**Strengths**

- **问题角度新**：把世界模型从"行动前想象器"改成"行动后反思器"，并明确区分"选择用的分数"与"执行后的反馈"，这个角色转换比再刷一个候选打分器更有想法。
- **记忆设计省**：每场景一条、只在严格提升时覆盖，记忆不随轮数增长；跨域实验说明它学的是可迁移的"反馈-修正"先验，而不是场景 ID。
- **修正器是残差式而非重规划**：FiLM 注入反馈、门控控制幅度，保证修正是局部、稳定的；弱/强轨迹对的构造也刻意限制为小步改进。
- **消融拆得清楚**：记忆、FAE、PAR 三者分开，且给出"只加记忆只有 90.87"这个负结果，直接支撑"记忆不够、需要未来评估与修正"的论点。
- **多轮曲线单调**：R1→R2→R5、以及 NavHard R1→R11 都是持续提升，不是单点调参。
- **跨基座验证**：TransFuser / DiffusionDrive / WoTE / iPad 上都有增益，弱模型增益更大，符合"修正器补短板"的预期。

**Weaknesses**

- **反馈信号在实验中是 PDMS**：论文说反馈"执行后获得、不参与当轮选择"，但 PDMS 本身是评测指标，且需要真实未来/伪仿真；把它作为反思信号，等于在测试时使用了评测器信息。真实部署只能用接管、jerk、压线等弱信号，方法在那种条件下的效果没有验证。
- **记忆主要来自 navtest 自身**：主实验的记忆是被评测 split 的场景记录（每场景一条、覆盖式更新），属于传导式（transductive）设定；跨域实验只到 92.56，仍低于同 split 的 93.4。
- **"self-evolving" 用词过强**：没有权重更新，本质是测试时的检索 + 候选修正 + 指标反馈；更准确的说法是 test-time refinement。
- **绝对增益有限**：v1 93.4 只比 DrivoR 93.1 高 0.3；v2 91.5 低于同期 TerraTransfer++ 的 92.1（不同论文口径，但"state-of-the-art"的表述需要限定）。
- **计算开销未报告**：256 候选 × 多轮 × 多 CFG 强度 × 潜世界模型前向，延迟与显存没有任何数字；对实时规划这是关键缺失。
- **记忆检索只看场景嵌入余弦**：没有结果相关性或因果匹配，TopK 近邻可能包含"看起来像但失败原因不同"的经验；检索错误会直接进入修正器。
- **弱/强轨迹对来自轨迹词表**：强轨迹是"在词表里更好的轨迹"，不保证物理可行或与当前场景兼容；修正器学到的可能是数据集偏置。
- **NavHard 41.37 与主流差距大**：虽然从 31.31 提升明显，但绝对值说明反应式闭环仍是短板，论文只在 Limitations 里提了扩展到 CARLA。
- **单 benchmark 生态**：全部在 NAVSIM 与 NavHard，没有真实数据或 CARLA；"部署后自演化"的核心主张缺少真实部署证据。
- **多个定性案例从 0 到 100**：说明机制能找到解，但也提示这些场景原本在候选集中就有可行解，只是原打分器没选中。

## Notes

+ **论文定位**：不是新规划器，而是给已训练模型加一个**测试时反思回路**：BEV 记忆存经验、潜世界模型评估未来、反馈驱动残差修正。它把"记忆"从外部知识变成"自己刚执行过的轨迹及其后果"。
+ **可迁移点**：
  + **未来潜作为候选表示的一部分**：$\mathbf h=[s,\mathbf y,\hat{\mathbf z}]$，比只用轨迹几何多了一维"这条轨迹会导致什么"；这个接口可以套到任何候选式规划器。
  + **每场景一条、覆盖式记忆**：用"只在严格提升时覆盖"控制记忆规模，避免无限增长；这是一个简单但有效的记忆管理策略。
  + **FiLM 注入反馈 + 门控残差**：把"为什么这条轨迹差"作为条件注入修正器，而不是让网络自己猜；门控保证修正不越界。
  + **训练时随机丢反馈（CFG）**：让修正器在检索反馈不可靠时仍能工作，这对跨域部署很实用。
+ **待跟进**：
  - 把反馈从 PDMS 换成可部署信号（接管、jerk、压线、TTC 违规），重做主结果，检验方法是否仍成立。
  - 报告多轮推理的延迟与显存，给出"轮数–收益–成本"曲线。
  - 检索加入结果/因果相关性，而不只是场景嵌入余弦；做"错误记忆"对照。
  - 在 NavHard 之外做真实反应式闭环（CARLA / HUGSIM），验证自演化在交互场景中的有效性。
