---
title: "WAM-Sim0.1: World Anchored Memory Meets Online RL for Consistent and Realistic Driving Simulation"
authors: ["Jiahao Cui", "Jiaye Li", "Wenhao Zhang", "Yaoyi Li", "Shan Luan", "Quanhui Tang", "Jianhua Han", "Lin Cheng", "Hang Xu", "Siyu Zhu"]
institute: ["Fudan University", "Shenzhen Yinwang Intelligent Technology Co., Ltd"]
date_publish: 2026-11
venue: arXiv Preprint
tags: [world-model, occlusion-aware]
url: https://arxiv.org/abs/2611.07939
cite_key: cui2026wamsim
arxiv_id: "2611.07939"
doi: "10.48550/arXiv.2611.07939"
code:
rating: 4
content_scope: full-text
verification_status: source-checked
date_added: 2026-12-03
---
## Summary

自回归驾驶世界模型在长 rollout 上会出现三种系统性退化：**结构漂移**（道路几何与背景脱离真实地理）、**身份漂移**（交通参与者外观/类别/跟踪 ID 突变）、**质量衰减**（误差递归累积）。WAM-Sim 的诊断是：根因不在上下文窗口长度，而在条件信号是"逐帧/逐块瞬时"的，没有持久状态。于是它把记忆做成三层**世界锚定记忆**——位姿对齐的 HD 地图 token（结构）、按地理位置检索的参考图 token（场景，只读）、按 track ID 写入一次的外观 bank（实例）；再用 **Drive DiffusionNFT** 在线流匹配 RL 在自生成 rollout 上恢复画质与物理合理性。nuScenes 上 FID 5.75 / FVD 32.40，mAP 22.30；自采数据分钟级 rollout 上场景相似度 0.910、身份一致性 0.681。

## Problem & Motivation

- 现有驾驶 WM 的条件（HD 地图、3D 框、参考帧）都是瞬时的，只约束当前块；一旦 rollout 超出初始上下文，持久状态只能从**自己生成的噪声历史**里重建，误差因此逐块放大。
- 已有工作各自只解决一层：ConsisDrive 用 instance mask 保身份但无持久外观库；Spatial Retrieval 做地理锚定但不保留场景/实例状态；HorizonDrive 靠流式上下文延长时域但不解决身份。
- 作者的主张是：长时域失败需要**按时间/语义尺度分层**的持久记忆——结构、场景、实例三者的有效期不同，必须用不同机制维护、用不同路由检索。
- 另一个观察：密集的多尺度条件会把生成器推离预训练分布，画质与多智能体物理合理性下降；因此需要在线 RL 后训练来补偿。

## Method

**0. 总体框架**

+ 3D DiT 从 OmniDreams 权重初始化，按块自回归生成多视角视频；每块的条件除了 HD 地图、3D 框、ego 轨迹，还多一个持久记忆状态 $\mathcal{M}_c=(\mathcal{M}^{\text{struct}},\mathcal{M}^{\text{scene}},\mathcal{M}^{\text{inst}})$。
+ 记忆更新是 **append-only**：新出现的实例在首次观测时注册，已有条目永不被自生成内容覆盖——这是它能抵抗误差累积的关键设计。

**1. 三层记忆的构建（§3.2）**

+ **结构记忆**：把逐帧 HD 地图投影到 latent 网格，得到与噪声 latent 空间对齐的 token，直接**相加**注入：$X^{(0)}=Z_t+\mathcal{M}^{\text{struct}}$。它随 ego 位姿变换，但道路拓扑本身不变。
+ **场景记忆**：把 rollout 切成 $N_b$ 段，每段用该段全局位姿在带地理坐标的参考图库里检索最近图像（受半径 $r_{\max}$ 与相机朝向约束，检索不到则沿用上一段），VAE 编码成 $L$ 个 token，**只读**、不可被生成内容覆盖。
+ **实例记忆**：对每个 track，按框面积过滤后分 $K_f$ 个时间组、每组取最大观测，VAE 编码成 $B_i\in\mathbb{R}^{K\times D}$ 存入 track-keyed bank $\mathcal{M}^{\text{inst}}=\{\tau_i\mapsto B_i\}$，并配 validity mask 处理 padding。

**2. 分层注入（§3.2）**

+ 不是把所有记忆 token 暴露给所有视频 token，而是按"有效期域"逐层路由：
+ 场景记忆用段级掩码——第 $n$ 段的 token 只能看第 $n$ 段的参考 token，其余位置 $-\infty$；
+ 实例记忆用实例掩码——只有落在被跟踪框内的前景 token 参与，且只与**同一实例**的视频 token 交互、只从该实例的 bank 条目取外观；背景 token 直接绕过这一支。
+ 顺序是粗到细：先结构（几何）→ 再场景（环境）→ 再实例（外观），三层作用在同一份共享表示上。

**3. Drive DiffusionNFT（§3.3）**

+ 在自生成 rollout 上做在线流匹配 RL，每组 $G=16$ 条候选，奖励由三部分组成：

$$
R^{i}=\lambda_{\text{scene}}\tilde{R}_{\text{scene}}^{i}+\lambda_{\text{obj}}\tilde{R}_{\text{obj}}^{i}+\lambda_{\text{phy}}\tilde{R}_{\text{phy}}^{i}
$$

+ $R_{\text{scene}}$ 是 VBench Imaging Quality；$R_{\text{obj}}$ 用车辆/行人二分类器的**归一化 pre-sigmoid logit**（避免 sigmoid 饱和）；$R_{\text{phy}}$ 用 SoliReward 物理评判。三项都做组内归一化。
+ 采用 DiffusionNFT 的前向过程优化，正/负速度预测按最优性权重 $r=\sigma(R^i)$ 加权：

$$
\mathcal{L}_{\text{NFT}}(\theta)=\mathbb{E}\left[r\left\|\mathbf{v}_{\theta}^{+}-\mathbf{v}\right\|_2^2+(1-r)\left\|\mathbf{v}_{\theta}^{-}-\mathbf{v}\right\|_2^2\right]
$$

+ 只更新 DiT 自注意力的 LoRA（rank 256），记忆 cross-attention 与其他模块冻结——这样 RL 不会破坏记忆通路。

**4. 实现细节**

| 项目 | 设置 |
|:--|:--|
| 生成器 | 3D DiT，OmniDreams 初始化，约 3.1B 参数 |
| 分辨率 | 704×1280（nuScenes 与自采数据） |
| Stage I | 结构 130k 步 → 场景 15k 步 → 实例 5k 步，batch 4，context parallel 8 |
| Stage II | DiffusionNFT，$G=16$，LoRA rank 256，lr $1\times10^{-5}$ |
| 数据 | nuScenes（700/150，20 s）+ 自采 121.8K 片段（约 1000 小时，10 FPS 前视） |
| 评测集 | 350 段长时域片段，含恶劣天气、复杂机动、遮挡—重现 |
| 硬件 | 32×Ascend 910B |

## Pipeline

![WAM-Sim 整体框架](https://arxiv.org/html/2611.07939v2/framework_world_memory.png)

*三层持久记忆按有效期域分别注入：结构层把位姿对齐的 HD 地图 token 加到噪声 latent 上；场景层按时间分段从地理参考库检索图像 token，用段级掩码做 cross-attention；实例层把首次观测到的目标外观写入 track-keyed bank，用实例掩码只在同实例 token 间交互。记忆状态驱动 3D DiT 结合历史 KV cache 自回归生成视频块，随后由 Drive DiffusionNFT 在自生成 rollout 上做在线 RL 后训练。*

1. **编码与检索**：当前块的地图、3D 框、位姿编码；按段位姿检索参考图并 VAE 编码；新 track 首次出现时把外观 crop 写入 bank。
2. **生成**：噪声 latent 先加结构 token，再依次过场景 cross-attention（段掩码）与实例 cross-attention（实例掩码），结合历史 KV cache 生成当前块。
3. **更新记忆**：只追加新实例与新段索引，已有条目锁定。
4. **后训练**：对同一条件采样 $G$ 条 rollout，算场景/目标/物理三项奖励，组内归一化后用 NFT 损失更新 LoRA。
5. **推理**：按块自回归滚动，记忆持续可用；RL 只改变 LoRA 权重，不改变记忆机制。

## Key Results

**1) nuScenes（Table 1）**

| Method | 分辨率 | FVD↓ | FID↓ | mAP↑ | NDS↑ | Road mIoU↑ | Vehicle mIoU↑ |
|:--|:--|--:|--:|--:|--:|--:|--:|
| MagicDrive-V2 | 848×1600 | 94.84 | 20.91 | 17.65 | – | 59.79 | 32.73 |
| Ours w/o mem. | 704×1280 | 42.01 | 7.07 | 19.67 | 29.95 | 68.08 | 31.53 |
| **Ours w/ mem.** | 704×1280 | **32.40** | **5.75** | **22.30** | **31.01** | **70.32** | **32.42** |

+ 开启场景记忆后 FID 7.07→5.75、FVD 42.01→32.40，mAP +2.63、road mIoU +2.24——生成质量与下游感知同时提升，这是"记忆不只是好看"的直接证据。
+ 但表格里各方法分辨率不同（704×1280 vs 848×1600 vs 256×512），FVD/FID 不能横向直接比；真正可比的是 w/o mem 与 w/ mem 两行。

**2) 自采数据长时域（Table 2）**

| Method | FID↓ | FVD↓ | Sub. Coh.↑ | Scene Sim.↑ | Sub. Fid.↑ | Phys. Plaus.↑ |
|:--|--:|--:|--:|--:|--:|--:|
| HorizonDrive | 24.86 | 218.51 | 0.553 | 0.804 | 42.98 | 51.19 |
| OmniDreams (SFT) | 11.58 | 81.64 | 0.646 | 0.863 | 42.16 | 51.45 |
| **Ours** | **10.95** | **74.20** | **0.681** | **0.910** | **44.00** | **55.96** |

+ 场景相似度 0.910 与身份一致性 0.681 是长时域主张的主要支撑；物理合理性从 51.45 提到 55.96 来自 RL 后训练。

**3) 记忆消融（Table 3）**

| Scene | Instance | Sub. Coh.↑ | Scene Sim.↑ | FVD↓ |
|:--:|:--:|--:|--:|--:|
| – | – | 0.646 | 0.863 | 81.64 |
| ✓ | – | 0.659 | **0.911** | 76.68 |
| – | ✓ | 0.680 | 0.874 | 85.55 |
| ✓ | ✓ | **0.681** | 0.910 | **74.20** |

+ 两层分工清晰：场景记忆管背景稳定（0.863→0.911），实例记忆管身份（0.646→0.680）；但**单独加实例记忆会让 FVD 变差到 85.55**，说明缺少结构/场景约束时实例条件会把生成推离分布。
+ 场景记忆 dropout $p=0.3$ 时 Scene Sim. 只从 0.910 掉到 0.904，说明模型不是死记参考图。

**4) 身份保持对比（Table 5）**

| Method | SC@1S | SC@2S | SC@3S | Re-emerge Pass | Avg |
|:--|--:|--:|--:|--:|--:|
| SFT baseline | 0.605 | 0.579 | 0.546 | 0.461 | 0.642 |
| ConsisDrive | 0.634 | 0.604 | 0.597 | 0.510 | 0.680 |
| **Ours** | **0.653** | **0.620** | **0.613** | **0.535** | **0.695** |

+ 与 ConsisDrive 共享同一套 mask backbone，因此 0.680→0.695 的差距可以较干净地归因于"write-once 外观库"本身。

**5) RL 奖励消融（Table 6）**

| 奖励 | Imaging↑ | Obj logit↑ | Physics↑ | Sub. Fid.↑ | Phys. Plaus.↑ |
|:--|--:|--:|--:|--:|--:|
| 无 | 59.55 | −0.012 | 3.770 | 41.74 | 50.91 |
| +scene | 62.68 | 0.064 | 3.727 | 42.25 | 51.13 |
| +scene+obj | 61.59 | 0.273 | 3.789 | 43.97 | 53.54 |
| +scene+obj+phy | 61.48 | 0.271 | **4.052** | **44.00** | **55.96** |

**6) 记忆 × RL 的四格对照（Table 7）**

| 配置 | Sub. Coh. | Scene Sim. | Sub. Fid. | Phys. Plaus. | 策略漂移 |
|:--|--:|--:|--:|--:|--:|
| Base | 0.646 | 0.863 | 42.16 | 51.45 | – |
| RL only | 0.652 | 0.861 | 43.49 | 54.66 | 0.134 |
| Memory only | 0.678 | 0.905 | 41.74 | 50.91 | – |
| **Memory + RL** | **0.681** | **0.910** | **44.00** | **55.96** | **0.087** |

+ 有记忆时 RL 造成的策略漂移更小（DINOv2 距离 0.087 vs 0.134），且在留出指标上收益更大（Sub. Fid. +2.26 vs +1.33，Phys. +5.05 vs +3.21）——作者用它论证"记忆把策略约束在锚定流形内，抑制 reward hacking"。

**7) 效率（Table 8）**

+ 相对轨迹条件 baseline：吞吐 8.00→6.94 FPS（−13.3%）、峰值显存 45.71→47.45 GB（+3.8%）、参数 2B→3.1B，换来分钟级 FVD 286.54→137.92、Scene Sim. 0.697→0.828、Sub. Coh. 0.322→0.547。

## Strengths & Weaknesses

**Strengths**

- 把"长时域退化"拆成结构/身份/质量三种具体失效模式，并让记忆设计一一对应——问题定义与方法是咬合的，不是先有模块再找理由。
- **append-only + 只读**的持久化策略是关键：场景与实例记忆永不被自生成内容覆盖，从根本上切断了"错一次、错一路"的反馈回路。
- 三层记忆按有效期域路由，而不是全量拼接：段掩码与实例掩码让每类 token 只看到与之相关的证据，这一点比"把所有记忆塞进 cross-attention"更精细。
- 记忆 × RL 的四格对照设计得好：不仅报性能，还报策略漂移，用"有记忆时 RL 改动更小但收益更大"来论证二者互补，比单纯叠加更可信。
- 身份保持与 ConsisDrive 共享 mask backbone 后比较，归因相对干净：0.695 vs 0.680 可以归到 write-once bank。
- 效率开销有绝对数字（−13.3% 吞吐、+3.8% 显存），并给出参数规模，没有只报相对加速。

**Weaknesses**

- **主结果依赖自采数据**：1000 小时私有数据 + 350 段评测集，分钟级 rollout 的核心主张无法在公开数据上复现；nuScenes 只有 20 s 片段，只能支撑短时域结论。
- **场景记忆需要地理参考库**：nuScenes 上要靠 Spatial Retrieval 的 nuScenes-Geography 才能开记忆，没有库时 FID 回到 7.07。建库成本、更新频率、跨城市覆盖都没有讨论——这与 PriorEye / Spatial Retrieval 是同一个部署瓶颈。
- **缺少"错误记忆"对照**：dropout 实验测的是"缺参考"的鲁棒性，不是"参考错位/过期"的影响；没有随机替换参考图的对照，无法判断增益来自内容还是来自多了一路条件。
- **实例记忆依赖离线 track ID 与 3D 框**：推理时需要在线跟踪，跟踪跳变会直接污染 bank；论文没有分析 ID switch 对生成的影响。
- **表 1 的横向比较不成立**：704×1280 与 848×1600、256×512 混在一张表里比 FID/FVD，读者容易误读；真正可比的是 w/o mem 与 w/ mem。
- **奖励与评测可能同源**：物理奖励用 SoliReward，评测的 Physical Plausibility 也来自 VLM 评判，若属同一模型族，RL 的增益有循环论证风险；正文没有说明评测 judge 与训练 judge 是否独立。
- **"simulation" 的主张没有被闭环验证**：只做了生成质量与感知代理指标（mAP、mIoU），没有用生成环境训练/评测规划器，也没有闭环成功率；对一个定位为仿真器的工作，这是最关键的缺失。
- **结构记忆依赖 HD 地图**：推理时需要 HD map 输入，与"仅相机"的部署叙事有距离；在线地图构建的质量如何影响生成未讨论。
- **长时域指标偏启发式**：SC@kS、Occ-ID、Re-emergence Pass 都是相似度/匹配类指标，缺人工评测的定量结果（正文只在附录），而"身份是否真的是同一个"最终要靠人判断。
- **协同结论只有单点证据**：策略漂移 0.087 vs 0.134 是一个数字、无方差；"记忆抑制 reward hacking"这一较强的主张需要多 seed 与不同奖励权重下的验证。

## Notes

+ **论文定位**：不是新的生成架构，而是给自回归驾驶 WM 补上**持久状态层**，并用在线 RL 修复由此引入的分布偏移。它把"记忆"从"检索一段上下文"提升为"三层、按有效期维护的世界状态"，这一点与 MemAnchorWorld 的旁路记忆思路同源，但覆盖的尺度更全（几何/环境/身份）。
+ **可迁移点**：
  + **按持久性分层、按有效期路由**：结构（不变）、场景（地理锚定、只读）、实例（写一次）三层的划分可以直接搬到任何长时域生成/预测系统。
  + **append-only / 只读策略**：在自回归系统里，防止错误回灌比提升单步质量更重要；这个工程原则比任何模块都值得记。
  + **用策略漂移度量 RL 与记忆的交互**：DINOv2 距离衡量"RL 把模型推离原分布多远"，是一个便宜且直观的诊断指标。
  + **pre-sigmoid logit 作为奖励**：避免分类器置信度饱和导致奖励无区分度，是小而实用的技巧。
+ **待跟进**：
  - 在没有地理参考库的城市，场景记忆退化为零时性能如何？需要给出"库覆盖率—性能"曲线。
  - 用在线跟踪（而非离线 track ID）驱动实例 bank，测 ID switch 对身份保持的影响。
  - 把生成环境接入规划器做闭环评测，验证"仿真器"这一定位，而不只是 FID/mAP。
  - 检查物理奖励与物理评测是否同源；若是，换独立 judge 重做 RL 消融。
