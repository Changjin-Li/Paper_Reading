---
title: "TerraTransfer++: Demonstration-Free End-to-End Planner"
authors: ["Zikang Xiong", "Weixin Li", "Zhouchonghao Wu", "Akshay Rangesh", "Saarth Bonde", "Grantland Hall", "Chen Tang", "Yihan Hu", "Wei Zhan"]
institute: ["Applied Intuition", "University of California, Los Angeles", "University of California, Berkeley"]
date_publish: 2026-10
venue: arXiv Preprint
tags: [imitation-learning, RL]
url: https://arxiv.org/abs/2610.30319
cite_key: xiong2026terratransferpp
arxiv_id: "2610.30319"
doi: "10.48550/arXiv.2610.30319"
code:
rating: 5
content_scope: full-text
verification_status: source-checked
date_added: 2026-12-03
---
## Summary

端到端驾驶的两条标准路线各有硬伤：模仿学习依赖车队日志，而日志对安全关键长尾的覆盖极薄（NHTSA 碰撞率约每 1.6 万小时一次）；图像闭环 RL 受渲染与视觉主干前向的成本限制，只能微调而非从零预训练。TerraTransfer++ 的解法是**把"学开车"和"学看路"解耦**：先在向量化仿真器 TerraZero 里用多智能体自博弈（PPO）训出一个不看图像的策略，再把它的 rollout 蒸馏成会出轨迹的 flow-matching teacher，最后用冻结的 DINOv3 + 轻量 adapter，把 teacher 的场景特征从图像里回归出来。全程**不用任何人类轨迹做监督**，只需要成对的（图像, 场景状态）帧。产物有两个：闭环学生 HUGSim 聚合 HD-Score 0.548（超过所有已发表模仿类方法），规划学生在 NAVSIM navhard 达 **59.4 EPDMS**、navtest 达 **95.5 PDMS**。

## Problem & Motivation

- 模仿学习的行为监督来自日志，长尾事件在自然驾驶里极其稀有，扩交互覆盖只能靠更多采集与标注。
- 图像闭环 RL 每步都要渲染 + 大视觉主干前向，多智能体联合训练会把成本再乘一遍，因此现有工作大多只微调已预训练的模仿策略。
- 多智能体自博弈在向量化仿真器里可达每秒数百万步，能自然产生碰撞、近失、恢复、让行、博弈、超车等日志里罕见的交互；但它读的是向量状态，不是传感器，不能直接部署。
- 朴素桥接方案是两段式感知栈：从图像恢复 HD 地图风格的向量输入再喂给自博弈策略。这条路的感知误差不会被驾驶目标监督，且 teacher 对输入噪声敏感。
- 论文的主张：既然自博弈已经解决了"行为分布"，就不要再让它去解决"视觉"；把视觉对齐当成一个**表征蒸馏**问题，而不是感知重建问题。

## Method

**0. 三阶段总览**

+ Phase 1（学开车）：TerraZero 中多智能体自博弈，单套参数控制所有 agent，PPO 训练，输入是 ego 运动学 + 目标信号 + 道路折线/交通控制 + 邻居实体。
+ Phase 2（学规划）：把自博弈 rollout 的实现未来蒸馏给一个会出轨迹的 trajectory teacher，它仍读向量状态。
+ Phase 3（学看路）：冻结 teacher 的决策头与 ego 编码器，只把 road / partner 编码器换成图像版（共享冻结 DINOv3 + 各自 adapter），用动作 KL、结构损失与轨迹 L2 对齐。

**1. Phase 1：自博弈策略**

- 动作空间是 **12 个离散 jerk 动作**；每个 agent 的观测分三组：ego、road（DeepSets 编码）、partner（DeepSets 编码），拼接后过共享 MLP 与 actor 头：

$$
\pi_\theta(\cdot\mid o_t)=\mathrm{softmax}\Big(W_a\cdot\mathrm{MLP}_{\text{shared}}\big([\hat f^e_t,\hat f^r_t,\hat f^p_t]\big)\Big)
$$

- 奖励是驾驶质量项的加权和（到目标、碰撞、舒适、车道对齐、居中、速度、交规等），每个 episode 随机采样权重并**把权重写进观测**，使一个策略覆盖连续的驾驶偏好谱：

$$
R^{(n)}_t=\sum_{k=1}^{K}w^{(n)}_k r^{(k)}_t
$$

- 训练用 clipped PPO + V-trace 修正的 GAE；初始场景按车道中心线拒绝采样生成，目标点在前方 20–100 m 随机采样，不使用日志初始状态、目标或回放交通。

**2. Phase 2：轨迹蒸馏**

- 目标是自博弈策略的**实现未来**（不是人类轨迹）：记录之后 80 个 ego 位姿（10 Hz、8 s），在当前 ego 系下表示为前向偏移、横向偏移、航向变化，并按数据集统计标准化；超出 rollout 时域或换路线的位置被 mask。
- trajectory teacher 是 11.2M 参数的 transformer：road / partner / traffic control 各自编码，经 masked self-attention 与可学习 query 得到 $8+8+4$ 个 latent token（每个 64 维），再加 ego token 共 21 个 token，3 层 self-attention 融合。
- 动作头用交叉熵对齐自博弈动作；轨迹头用 flow matching 在 80 个 waypoint 上回归直线速度：

$$
\mathcal{L}_{\text{FM}}=\mathbb{E}_{t,x_0}\Big[\sum_i m_i\big\|v_\phi(x_t,t,F,e)_i-(x_{1,i}-x_{0,i})\big\|_2^2\Big]\Big/\sum_i m_i
$$

- 推理用 10 步 Euler；出轨迹后把第一个 waypoint（0.1 s）替换为动作头最可能动作积分一步的结果，保证"计划的第一步就是策略要执行的动作"。

**3. Phase 3：视觉对齐**

- 学生保留 teacher 冻结的共享 MLP + actor 头 + ego 编码器，**只替换 road / partner 编码器**；两者共享同一个冻结 DINOv3 backbone，仅 adapter 不同。
- 动作损失是前向 KL，匹配完整动作分布而不是采样动作：

$$
\mathcal{L}_{\text{act}}=\mathrm{KL}\big(\pi^T(\cdot\mid o_t)\,\|\,\pi^S(\cdot\mid I_t,o^e_t)\big)
$$

- 结构损失针对 teacher 特征的**低秩主成分**：对每个 batch 做中心化 SVD，取前 $k_*$ 个右奇异向量（road $k_r=9$、partner $k_p=13$，对应 80% 累积能量），把师生特征投影到该子空间并单位化，再比较场景两两余弦相似度矩阵：

$$
\mathcal{L}^{(*)}_{\text{struct}}=\frac{1}{B^2}\big\|S_*-\hat S_*\big\|_F^2,\qquad \mathcal{L}_{\text{struct}}=\mathcal{L}^{(r)}_{\text{struct}}+\mathcal{L}^{(p)}_{\text{struct}}
$$

- 总损失 $\mathcal{L}_{\text{align}}=\mathcal{L}_{\text{act}}+\lambda\mathcal{L}_{\text{struct}}$，$\lambda=0.5$。
- 规划学生把 teacher 换成 trajectory teacher，额外加一项轨迹 L2：teacher 每帧采 16 条、用恒速/IDM 预测他车并选最优，学生用**单条采样**去拟合这条被选中的轨迹，从而在推理时不需要选择器。

**4. 实现细节**

| 项目 | 设置 |
|:--|:--|
| 自博弈 | TerraZero 向量化仿真器，96 h / 16×A100，累计 24 亿公里仿真里程 |
| 对齐数据 | nuPlan 约 183 万成对帧（≈51 h，10 Hz）+ 30 万 HUGSim 域适应帧（四划分各约 7.5 万，仅覆盖 10% 路线） |
| 对齐成本 | 8×A100，10 h；无需在线渲染（渲染闭环约慢 6000 倍） |
| 视觉主干 | DINOv3 冻结 + 轻量 adapter（road / partner 各一） |
| 动作空间 | 12 个离散 jerk 动作（学生每步只出一个，欧拉积分成自行车模型控制量） |
| 评测 | HUGSim 436 场景（nuScenes / PandaSet / KITTI-360 / Waymo）+ NAVSIM v1 navtest / v2 navhard |

## Pipeline

![TerraTransfer++ 的视觉对齐阶段](https://arxiv.org/html/2610.30319v1/figures/method_phase3_see.png)

*Phase 3 的对齐结构：冻结的 DINOv3 主干加两个轻量 adapter，分别输出 road 与 partner 特征；学生复用 teacher 冻结的 ego 编码器、融合层与动作头，通过动作 KL 对齐决策分布、通过低秩结构损失对齐场景间的相似关系；规划学生在此之上再加一项轨迹 L2，拟合 teacher 从 16 条采样中选出的计划。*

1. **自博弈预训练**：TerraZero 中单策略控制所有 agent，PPO 优化驾驶质量奖励，权重随机化使策略覆盖不同偏好。
2. **轨迹蒸馏**：记录自博弈 rollout 的 8 s 未来位姿，训练 flow-matching 轨迹 teacher，同时用交叉熵保留离散动作头。
3. **成对数据**：对每帧图像，用同一场景的向量状态计算 teacher 的动作分布与场景特征，形成对齐目标；不使用任何人类轨迹。
4. **视觉对齐**：冻结主干与决策头，只训 adapter，用动作 KL + 低秩结构损失（规划学生再加轨迹 L2）。
5. **闭环部署**：学生每步输出一个 jerk 动作，直接积分成控制量；规划学生输出 4 s 轨迹。

## Key Results

**1) teacher 自身的规划能力**

| 基准 | TerraTransfer++ teacher | 此前最好 |
|:--|--:|--:|
| nuPlan val14 | **94.19** | 92.28（模仿类） |
| InterPlan（长尾交互） | **70.87** | 63.66 |
| WOSAC 2023 human-likeness | 0.632 | 0.722（日志 oracle） |

+ 这是"自博弈能学出强规划器"的直接证据：teacher 从未见过人类轨迹，却在 nuPlan 与长尾交互集上超过模仿类方法。

**2) HUGSim 闭环（Table 1、Table 7）**

| 方法 | 聚合 CL HD-Score | 说明 |
|:--|--:|:--|
| LTF | 0.266 | 模仿类 |
| UniAD | 0.244 | 模仿类 |
| VAD | 0.187 | 模仿类 |
| ECO（最强 baseline） | 0.428 | 比学生低 0.120 |
| Teacher（特权参考） | 0.562 | 读向量状态，非可直接部署 |
| **Student** | **0.548** | 保留 teacher 约 97.5% 性能 |

+ 四个数据划分、每个划分的 Easy/Medium/Hard/All 上学生都领先所有 baseline；最接近的是 KITTI-360（0.321 vs ECO 0.310）。
+ 在 345 场景协议上，学生 native HD-Score 0.518，高于 GigaPixel（0.385）与 DriveZero（0.466）。

**3) NAVSIM 规划（Table 2）**

| 方法 | 人类演示 | navtest PDMS↑ | navhard EPDMS↑ |
|:--|:--:|--:|--:|
| DriveZero-Scale | ✗ | 95.3 | 57.1 |
| Trajectory teacher（特权、best-of-16） | ✗ | 95.9 | 62.1 |
| **Trajectory student** | ✗ | **95.5** | **59.4** |

+ navhard 上比 DriveZero-Scale 高 2.3，navtest 高 0.2；离特权 teacher 分别差 2.7 / 0.4。
+ 学生推理时只采一条轨迹、不做选择，等于把 teacher 的 best-of-16 选择能力**摊销**进了权重。

**4) 关键消融**

| 消融 | 结果 |
|:--|:--|
| 训练范式（同数据同算力） | 模仿 0.206 / 感知级联 0.361 / 自博弈对齐 **0.574** |
| 只动作损失 | 0.434 |
| 只结构损失 | 0.373 |
| 两者合用 | **0.574** |
| 结构秩（低/主/高/全） | 0.517 / **0.548** / 0.533 / 0.456 |
| 特权探针（向量输入、重新训练编码器） | 0.645（teacher 0.647） |

+ 范式消融是全文最有说服力的一行：同样的数据和算力，只换监督来源，闭环分数从 0.206 变成 0.574。
+ 结构秩在 80% 能量截断处最好，取全坐标掉到 0.456——说明 teacher 特征的弱方差尾部是噪声，硬拟合反而有害。
+ 特权探针 0.645 与 teacher 0.647 只差 0.002，证明**对齐目标本身几乎无损**；学生与探针的 0.071 差距来自感知与域差，加上 30 万域适应帧后缩到 0.009。

## Strengths & Weaknesses

**Strengths**

- **范式层面的贡献**：用"自博弈学行为 + 表征蒸馏学视觉"替代"日志模仿"，并用同数据同算力的范式消融（0.206 / 0.361 / 0.574）把收益从数据量和算力里剥离出来，这比任何单点涨分都硬。
- **不需要人类轨迹，也不需要在线渲染**：对齐只消费固定成对帧，避免了 GigaPixel 的渲染闭环与 DriveZero 的 teacher rollout 采集，工程上更可控。
- **结构损失的设计有依据**：先测 teacher 特征谱（road 9 维、partner 13 维解释 80% 能量），再按谱截断；消融显示低秩两侧都变差，说明截断不是拍脑袋。
- **特权探针是很好的方法论**：用"同架构、同损失、但输入向量状态"的探针，把"对齐目标的损失"与"感知的损失"分开量，得到 0.002 与 0.071 两个可解释的数字。
- **两个学生共享一个 teacher**：闭环控制与轨迹规划是同一来源的两个接口，避免了为两个 benchmark 分别设计训练流程。
- **结果覆盖四个数据集划分与两套 NAVSIM 协议**，并且明确标注哪些行是特权参考、哪些是可直接部署的，比较口径清楚。

**Weaknesses**

- **Extreme 档全面偏弱**：学生 0.162、teacher 也只有 0.158；作者解释部分 HUGSim Extreme 场景本身不合理（其他车无论如何都会撞上来），一个"直行不反应"的策略反而得 0.227。这个解释有说服力，但也意味着**该方法在真正困难场景下的优势没有被证明**。
- **安全边际不如对手**：navtest TTC 92.2（DriveZero-Scale 97.3）、navhard Stage-2 DAC 90.2（95.6）。总分领先更多来自 progress 与其它项，而不是安全项；论文没有细分讨论这个取舍。
- **"demonstration-free" 的表述略强**：对齐仍需要成对的（图像, 场景状态）帧，也就是需要感知标注或自动标注；它摆脱的是"人类行为监督"，不是"感知监督"。论文在正文承认，但标题容易让人误解。
- **域适应帧来自评测场景**：30 万 HUGSim 帧取自四个评测划分的重建（覆盖 10% 路线）。虽然只用在对齐、且不是行为监督，但"评测场景参与训练"这一点需要更严格的泄漏分析。
- **native 评分的口径有利**：闭环学生不输出轨迹，native 分数用"首步 + 舒适刹停"的替身计划，天然满足舒适约束；与 GigaPixel / DriveZero 用自己输出的计划相比，这一项不完全对等（论文有注明）。
- **teacher 的特权程度不同**：nuScenes/Waymo 用自带 HD 地图，KITTI-360/PandaSet 的地图是自行从点云重建的，跨数据集的 teacher 参考水平并不一致，聚合比较需谨慎。
- **轨迹 teacher 的选择用了真值 agent 状态**：62.1 EPDMS 的 teacher 行是特权 best-of-16；学生虽摊销了选择，但其训练目标本身来自特权选择，部署上限仍受此影响。
- **没有真实车或 sim2real 验证**：全部结果在 HUGSim 与 NAVSIM 上；自博弈学到的行为是否能迁移到真实传感器分布，未验证。
- **复现依赖 TerraZero**：96 h × 16 A100 的自博弈与仿真器本身是主要门槛，外部团队难以复现 teacher。

## Notes

+ **论文定位**：不是新的端到端架构，而是**训练范式的替换**——用自博弈产生行为分布、用表征蒸馏把行为搬到图像。它把"数据从哪来"这个根本问题从"采更多日志"改成"在向量仿真里自己造"，这是与模仿路线最本质的分歧。
+ **可迁移点**：
  + **三段式解耦（学行为 → 学规划 → 学感知）**可以套到任何"仿真里便宜、真实里昂贵"的任务：先在便宜域学会决策，再把表征对齐到贵域。
  + **结构损失按 teacher 特征谱截断**：先测奇异值谱、取 80% 能量，再在子空间内对齐两两相似度。这个做法比逐元素回归稳，也比只对齐动作分布保留更多场景几何。
  + **特权探针**：用同架构但输入特权状态的编码器，量化"对齐目标本身损失多少"，是评估蒸馏方法很值得借用的实验设计。
  + **前向 KL 匹配完整动作分布**：在动作歧义场景里把 teacher 的不确定性也传给学生，而不是只学一个采样动作。
+ **待跟进**：
  - Extreme 档的失败到底来自场景不合理还是策略过保守？需要按"是否存在可行解"对场景分类后重评。
  - 把 TTC / DAC 这些安全项单独拿出来做 Pareto 分析，判断当前分数领先是否以安全边际为代价。
  - 用视频世界模型生成对齐用的图像侧、用场景生成器生成向量侧，检验"两侧都可程序化生成"时范式是否仍成立。
  - 在真实车载数据上做一次仅感知的对齐（不采行为标签），检验 sim2real 的可迁移性。
