---
title: "MemAnchorWorld: A Sparse World Model with Horizon-Conditioned Memory Retrieval for Autonomous Driving"
authors: ["Xinyang Jia", "Yuqi Zhang", "Jiakai Wang", "Yahu Yang", "Guandong Pan", "Chao Tong", "Xianglong Liu"]
institute: ["Beihang University", "Zhongguancun Laboratory"]
date_publish: 2026-11
venue: arXiv Preprint
tags: [world-model, occlusion-aware]
url: https://arxiv.org/abs/2611.32745
cite_key: jia2026memanchorworld
arxiv_id: "2611.32745"
doi: "10.48550/arXiv.2611.32745"
code: https://memanchorworld.github.io/
rating: 3
content_scope: full-text
verification_status: source-checked
date_added: 2026-12-03
---
## Summary

稀疏占用世界模型用少量演化 query 表示场景，但**历史信息只靠递推状态隐式携带**：编码时丢掉的局部几何与语义在 rollout 中无法恢复，误差沿时间步累积。MemAnchorWorld 把历史观测单独存成一个 memory bank，在**每个预测时刻**按"有效年龄 + 语义可靠性 + 几何/语义相关性"检索历史 query 与其局部点，作为 memory anchor 修正当前预测；再用一个按任务与预测时域联合门控的残差点适配器，分别校正语义、占用置信度与空间位置。Occ3D-nuScenes 上 1–3 s 平均 mIoU 13.55%、IoU 22.84%，比 SparseWorld 高 0.35 / 0.81；规划 L2 从 0.27 降到 0.20 m，碰撞率从 0.29% 降到 0.10%。

## Problem & Motivation

- 稀疏世界模型在 4D 占用预测上比稠密体素高效，但历史证据是"压缩进状态"的：一旦某处细节在编码阶段没被保留，后续递推无法找回。
- 论文给出误差传播的精确分解：令增广状态 $\mathbf{x}_k=[\mathrm{vec}(Z_k),\mathbf{x}^{\mathrm{ego}}_k]$、更新 $\widehat{\mathbf{x}}_{k+1}=\mathcal{F}_k(\widehat{\mathbf{x}}_k)$，则

$$
\mathbf{e}_K=\boldsymbol{\Phi}_{K,0}\mathbf{e}_0+\sum_{j=0}^{K-1}\boldsymbol{\Phi}_{K,j+1}\boldsymbol{\epsilon}_j
$$

- 初始误差与中间误差都通过后续转移矩阵放大，这正是"越往后越偏"的来源，也为"绕过递推、直接取历史证据"提供了动机。
- 关键观察：历史上被遮挡或看不清的点，在更早的观测里可能是可见的；显式检索这些证据可以补上递推状态丢失的信息。

## Method

**0. 总体框架**

+ 感知 backbone 把环视图像编码成稀疏场景状态 $Z_0$；forecasting backbone 按 ego 状态递推更新 query，得到各时域的点级预测 $B_h$。
+ 在此基础上加两条支路：从历史 memory bank 检索锚点，以及按任务/时域门控的残差适配。Backbone 全程冻结，只训练检索与适配模块。

**1. 记忆库与对齐（§3.3）**

+ 每个记忆条目存 query 特征、关联点、平均语义分布、语义可靠性、观测时间与来源 ego 位姿：

$$
m=(\mathbf{q}_m,\mathbf{P}_m,\boldsymbol{\pi}_m,\rho_m,\tau_m,\mathbf{T}_m)
$$

+ 语义可靠性由峰值置信、前两类间隔与低熵三项合成：

$$
\rho_m=\tfrac{1}{3}\left[\pi_m^{(1)}+(\pi_m^{(1)}-\pi_m^{(2)})+1-\frac{H(\boldsymbol{\pi}_m)}{\log C}\right]
$$

+ 历史点先用 $[\widetilde{\mathbf{p}}_{mj}^\top,1]^\top=\mathbf{T}_t^{-1}\mathbf{T}_m[\mathbf{p}_{mj}^\top,1]^\top$ 变换到当前 ego 系，再按有效年龄 $a_m^h=t-\tau_m+h$ 做运动补偿：用 query 特征与年龄编码预测平移速度，同一 query 内的点共享该平移以保持局部结构。

**2. 分层双路检索（§3.3）**

+ 先在 query 层做粗检索，候选限制在半径 $r_q=6$ m 内，打分为特征相似、空间距离、年龄惩罚与语义可靠性的组合；语义路径再加一项语义一致性：

$$
A_{im}^{g}=\frac{\phi_q(\mathbf{q}_i,\mathbf{t}_h)^{\top}\phi_k(\mathbf{q}_m)}{\sqrt{D}}-\frac{\lVert\boldsymbol{\mu}_i-\boldsymbol{\mu}_m^{h}\rVert^{2}}{r_q^{2}}-\frac{a_m^{h}}{a_{\max}}+\log(\rho_m+\varepsilon)
$$

$$
A_{im}^{s}=A_{im}^{g}+\overline{w}_i\log(\boldsymbol{\pi}_i^{\top}\overline{\boldsymbol{\pi}}_m+\varepsilon)
$$

+ 两路结果合并去重后，把候选 query 展开成关联点，在点层再做一次检索（半径 $r_p$、每头 top-8），聚合出历史特征 $\mathbf{c}_{ir}$、检索语义 $\boldsymbol{\pi}^M_{ir}$ 与支撑统计。
+ 预测时域嵌入 $\mathbf{t}_h$ 同时进入 query 与点的匹配，使不同预测时刻可以检索到不同的历史证据——这是"horizon-conditioned"的含义。

**3. 点级残差适配（§3.4）**

+ 把当前 query、点位置编码、检索特征、两者差、时域嵌入、当前与检索语义及统计量拼成适配特征，过 MLP 得到三个残差（语义 / 占用置信 / 位置），每个残差有自己的门：

$$
g_{ir,u}^{h}=v_{ir}\,\sigma\!\left(\mathbf{w}_{u}^{\top}\mathbf{f}_{ir}^{h}+b_{u}+\beta_{h,u}\right)
$$

+ $\beta_{h,u}$ 是 $3\times3$ 的"预测时域 × 任务"可学习偏置，$v_{ir}$ 表示该点是否有有效历史支撑——没有支撑时门直接关闭，避免无证据的修正。

**4. 监督（§3.4）**

+ 语义用类别加权交叉熵，占用用平衡 BCE；另有锚正则把占用 logits 拉向 stop-gradient 的 backbone 置信度，以及阈值间隔损失使修正后的 logits 与解码阈值对齐。
+ "voxel-center-aligned sparse differentiable joint supervision" 让点级监督与体素级评测对齐：落在非空体素内或靠近体素中心的点为正样本，其余为负样本。

**5. 实现细节**

| 项目 | 设置 |
|:--|:--|
| Backbone | SparseWorld-R50（ResNet-50 + FPN），六路环视 256×704，冻结 |
| 观测 | 当前帧 + 前 4 帧（2 s） |
| 预测 | 6 个未来状态（0.5 s 间隔），评测 1/2/3 s |
| 记忆槽 | 3 个，中心在 $t-2.5$、$t-3.5$、$t-4.5$ s，每槽 ≤256 query，总量 ≤768 |
| 检索 | 两级半径均 6 m，每条路径/每个头最多 8 个候选 |
| 年龄上限 | $a_{\max}=8$ s |
| 体素网格 | $200\times200\times16$，0.4 m，17 类 + 空闲 |
| 训练 | 只训练检索与适配模块，backbone 冻结 |

## Pipeline

![MemAnchorWorld 整体框架](https://arxiv.org/html/2611.32745v1/fig/memanchorworld_framework.png)

*多帧图像先编码成 query 与关联点；双路检索选出候选 query，点级检索在其中选出具体的历史点作为 memory anchor 并聚合证据；点级残差适配器在任务与时域双门控下分别修正语义 logits、占用置信度与点位；最后由解码头输出语义占用与 ego 轨迹。历史记忆与递推状态分离存放，是它能绕过误差累积的关键。*

1. **编码**：六路环视图像 → SparseWorld 编码器 → 当前场景 query 与点。
2. **建库/对齐**：历史 query 与点单独入 memory bank；按 ego 位姿变换到当前坐标系，并按有效年龄做运动补偿。
3. **粗检索**：几何与语义双路在 query 层打分，取候选。
4. **细检索**：展开到点层，按特征、距离、年龄、语义一致性选 memory anchor 并聚合。
5. **门控修正**：残差适配器输出语义、占用、位置三组残差，分别由任务/时域门控加权。
6. **解码**：点级输出转成语义占用栅格，同时输出 ego 轨迹。

## Key Results

**1) 4D 占用预测（Table 1，Occ3D-nuScenes，均为相机输入）**

| Method | mIoU 1s | 2s | 3s | Avg | IoU Avg |
|:--|--:|--:|--:|--:|--:|
| OccWorld-D | 11.55 | 8.10 | 6.22 | 8.62 | 16.53 |
| PreWorld | 12.27 | 9.24 | 7.15 | 9.55 | 21.62 |
| DFIT-OccWorld | 13.38 | 10.16 | 7.96 | 10.50 | 17.02 |
| SparseWorld | 14.93 | 13.15 | 11.51 | 13.20 | 22.03 |
| **MemAnchorWorld** | **15.39** | **13.40** | **11.87** | **13.55** | **22.84** |

+ 每个时域都涨，且增益随时域没有明显衰减（+0.46 / +0.25 / +0.36）——这与"抑制误差累积"的主张方向一致。
+ 但绝对增益小：平均 mIoU +0.35、IoU +0.81，属于同 backbone 内的增量改进。

**2) 规划（Table 2）**

| Method | L2 Avg (m)↓ | 碰撞率 Avg (%)↓ |
|:--|--:|--:|
| UniAD | 1.03 | 0.31 |
| PreWorld | 0.53 | 0.53 |
| SparseWorld | 0.27 | 0.29 |
| **MemAnchorWorld** | **0.20** | **0.10** |

+ 规划侧增益远大于占用侧：L2 −0.07 m、碰撞率 −0.19 个百分点，且 1/2/3 s 三个时域都更低。

**3) 机制诊断（Table 3）**

| 时域 | 历史互补率 | 错→对修正率 | 对→对保持率 |
|:--|--:|--:|--:|
| 1 s | 25.25% | 9.57% | 97.47% |
| 2 s | 24.29% | 11.12% | 97.19% |
| 3 s | 23.19% | 12.58% | 96.64% |

+ 约四分之一被 base 预测错的点，能在历史里检索到正确语义；适配器修正其中 9.6–12.6%，且修正率随时域上升。
+ 反过来，当 base 正确而历史错误时，96.6–97.5% 的点仍保持正确——门控确实挡住了错误历史。这组三向统计是全文最有说服力的证据。

**4) 消融（Table 4）**

| 记忆检索 | 任务–时域门控 | Avg mIoU | Avg IoU |
|:--:|:--:|--:|--:|
| × | × | 13.20 | 22.03 |
| × | ✓ | 13.31 | 22.34 |
| ✓ | × | 13.24 | 22.25 |
| ✓ | ✓ | **13.55** | **22.84** |

+ 单独加检索只涨 0.04 mIoU，单独加门控涨 0.11，两者合起来涨 0.35——作者据此主张二者互补（超加性）。

**5) 遮挡场景（Figure 4）**

+ 两个场景分别有 6 / 7 个被遮挡的目标体素，SparseWorld 一个都没预测对，MemAnchorWorld 各预测对 4 个；局部 vehicle IoU 从 0 升到 19.94% / 11.82%。

## Strengths & Weaknesses

**Strengths**

- 问题有明确的数学表述：误差分解式把"为什么递推会累积"写成了可检验的形式，而不是只凭直觉说"历史信息会丢"。
- 记忆与递推状态分离的设计是对的：不把历史压进状态，而是旁路存取，避免了"压缩即丢失"的根本矛盾。
- 三向诊断（互补率 / 错→对 / 对→对）设计得好：既证明历史有用，也证明门控能抵抗错误历史，比只报总分更有解释力。
- horizon-conditioned 检索有实际意义：不同预测时域对应不同的有效年龄与不同的历史证据，这一点在消融与诊断里都能看出来。
- 遮挡实验是"记忆"最该发挥作用的场景，0 → 19.94% 的对比直观。

**Weaknesses**

- **检索本身的贡献很小**：Table 4 里只加检索是 13.24（+0.04），单独加门控适配器是 13.31（+0.11），说明大部分增益来自"多了一个可训练适配模块"，而不是记忆内容。要证明记忆有用，至少需要一个"随机/打乱锚点"的对照，论文没有做。
- **没有报方差**：所有增益在 0.1–0.4 个点量级，单次运行、无 seed、无置信区间，无法排除训练噪声。
- **Backbone 冻结带来的口径问题**：perception 与 forecasting backbone 全冻结，只训适配器；这让训练成本低，但也意味着"我们比 SparseWorld 好"其实是"我们在冻结的 SparseWorld 上加了一个模块"，与端到端训练的比较不完全对等。
- **记忆来源与可用性没有交代清楚**：观测窗口是当前帧 + 前 4 帧（2 s），而记忆槽设在 $t-2.5$ 到 $t-4.5$ s，位于输入窗口之外。这些帧是流式缓存还是离线可取？在标准 benchmark 协议下是否可获得？正文没有说明，直接影响可复现性与"在线可用"的主张。
- **运动补偿过于简化**：按 query 共享一个平移速度，对旋转、变形的物体（转弯车辆、行人）会失配；作者在结论里也承认没有建立物体级对应。
- **"von Restorff 效应"的引用偏装饰**：隔离效应讲的是"与众不同的项更容易被记住"，而机制里没有任何与之对应的设计，属于叙事包装。
- **检索开销未报告**：每帧要对 ≤768 条记忆、多级多头做检索，再对 720+ query 的点做匹配，延迟与显存都没有数字，而这类方法在车端的可行性完全取决于此。
- **规划增益的可信度**：L2 与碰撞率提升很大，但规划头与 baseline 的训练细节（是否同 backbone、是否同监督）没有充分对齐，且碰撞率 0.10% 这种量级对评测噪声很敏感。
- **绝对指标低**：mIoU 13.55% 说明 4D 占用预测本身还很难，方法层面的 0.35 点增益在这个噪声水平下意义有限。

## Notes

+ **论文定位**：不是新的占用表示，而是给**稀疏世界模型的 rollout 加一条旁路记忆**——把"历史证据"从递推状态里拿出来单独存、按预测时域检索、用门控残差写回。它与本 notebook 里"分块 rollout 关键帧再锚定"的想法几乎是同一思路，只是作用在占用预测而不是视频生成上。
+ **可迁移点**：
  + **记忆与状态分离**：只要模型是递推式的，就应该把历史单独存一份，而不是指望状态携带；这条对视频 WM、轨迹 rollout 都成立。
  + **按预测时域条件化检索**：不同 horizon 需要不同"年龄"的历史证据，把 $\mathbf{t}_h$ 注入检索与门控是一个便宜且有效的设计。
  + **三向诊断指标**：互补率、错→对修正率、对→对保持率，可以直接搬到任何"外部证据修正预测"的方法上，用来证明证据被用上且没有引入干扰。
  + **无支撑时关闭门控**（$v_{ir}=0$）：避免"没有证据也硬改"，这是记忆类方法常见错误的直接解法。
+ **待跟进**：
  - 补"打乱锚点/随机记忆"的对照，确认 0.35 点增益里有多少来自记忆内容。
  - 说明记忆槽的帧从哪来（流式缓存还是离线），以及在仅给 5 帧输入的协议下是否合法。
  - 报告检索与适配的延迟、显存，判断车端可用性。
  - 把物体级对应（track ID + 刚体变换）引入运动补偿，替换当前按 query 共享平移的近似。
