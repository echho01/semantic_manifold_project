# Paper 2 / 3 改稿笔记：把一个通信决策写清楚

2026-12-18 · 对照工作区当前的 [Paper 2 主稿](../variational_curve/main.tex)（Communications Letters，5 页）和 [Paper 3 主稿](../variational_topology/main.tex)（VTC，6 页）。下文页码指本地 PDF，行号指本轮 TeX。英文为建议稿，未写回主稿。

| 稿件 | 读者带着什么问题往下读 | 最该记住的证据 | 结论止于哪里 |
|---|---|---|---|
| Paper 2 | 任务固定，编码距离不合适。调一个随输入变化的标量够不够？ | 同一速度扰动在圆上几乎可校正，在直积环面上留下可预测的方向代价。 | 高分辨率定理解释额外互信息；有限链路另测接收失真。 |
| Paper 3 | 每个样本仍发六个符号，哪些样本要一起选码，才能保住接收机要查的关系？ | 同样在 64 点上评价，分四组做 Tree 只改善 0.81%，联合做改善 13.76%。 | 需要缓冲，允许干净重构误差上升；要保全局结构还是点对判断，会改变方法的排序。 |

先读下面的范文，再看两篇的改写。若只读三处，选 Liu 第 5 页图 4、MSA 第 2 页图 1、MALIS 第 2 页图 1。每一处都先让读者作一个很自然的判断，再用一个具体例子说明判断何时会错。

## 一、范文怎样安排读者的注意力

### semantic_rd 里的 Letter 和会议稿

**[Wheeler & Natarajan，Meaningful Goals，WCL 2025](semantic_rd/2025_WCL_Meaningful_Goals_Toward_a_Semantic_Functional_Rate_Distortion_Theory.pdf)｜用一个新量串起定义、定理和实验。** 第 1 页背景较宽，真正收紧问题的是 Related Work 最后的区别：别人同时要求两类保真，本文只用任务失真判定可达。第 2 页末先问两类失真有什么关系，第 3 页式 (12) 给差异命名，定理 2 用它给出上界，实验直接把它变成选解码器的准则。于是第 4 页表 I 的三列读起来很自然：随便选、按差异选、知道任务代价后选。

最值得学的是表后的段落。基准情形只比 oracle 差 3%，压缩加重后差到 79.5%，语义失真归零时又和 oracle 持平。作者逐次交代改变了什么、结果怎样、为何会这样。Paper 2 可用同样的段落写圆、环面、真实特征。不要照搬开头的流量背景，也不要把理论给出的界直接说成实践算法的保证。

**[Liu、Zhang、Poor，ISIT 2021](semantic_rd/2021_ISIT_A_Rate_Distortion_Framework_for_Characterizing_Semantic_Information.pdf)｜让第二个例子推翻第一个例子诱发的直觉。** 摘要用“观察到什么、想重构什么、受哪两个约束”定义语义。第 2 页式 (8)–(10) 专门证明看不见的状态怎样变成可计算的条件期望失真，随后明确交回经典多失真框架。第 3 页在只约束语义失真的高斯情形，先估计再压缩最优；第 5 页图 4 在二元分类中说明，先作硬判决再压缩一般会吃亏。两个案例互相提出问题，比并排列两组结果更有力。

对 Paper 2，圆只让一个方向变速，再加一条完全不变的轴，就能让同样的标量校正失效。对 Paper 3，先说明单碰撞为什么能用一条树路径解释，再问多次碰撞为什么不能简单相加。可明确承认 MST、RTD 和临界边来自哪里，把证明篇幅留给数字接收后才出现的问题。

**[Yadav 等，Log-Likelihood Loss](semantic_rd/2026_ISIT_Log_Likelihood_Loss_for_Semantic_Compression.pdf)｜先写清限制，再解释限制的代价。** 本地文件标为 ISIT，实际是含附录的 18 页长稿，不能据此推断会议版页数。第 1 页开头直接写给定条件分布下的负对数似然，再讲图像、摘要和固定生成器。第 4 页把一般 log-loss 允许的整个概率单纯形，缩到给定模型允许的分布族；第 5 页两图分别展示一点相遇和一段重合。Paper 2 应在引言就对照同一失真下的自由重构与受限 Gibbs 族，再说何时两者没有渐近差距。Paper 3 可以把固定码本、标签、接收机和唯一可改的索引向量写在同一段。

**[Zhang 等，Universal RDP，NeurIPS 2021](semantic_rd/o_2021_NeurIPS_Universal_Rate_Distortion_Perception_Representations_for_Lossy_Compression.pdf)｜把研究问题原样变成实验对照。** 第 2 页问每换一个工作点是否都要重训编码器；第 5 页把固定编码器的代价写成差值；第 7–9 页图 3、4 让冻结编码器与端到端方案在相同量化设置下比较。高斯源的精确结论、一般源的近似结果和图像上的经验证据用不同语气。Paper 3 最应学这一点：要说明联合范围的作用，先比较 Tree 与 Tree，再比较 Tree 与 Pair。Paper 2 则要分别写清“固定失真比较信息量”和“标定信息量后比较失真”。

**补读：[Wheeler & Natarajan，Domain Learning](semantic_rd/2024_arXiv_Autoencoder_Based_Domain_Learning_for_Semantic_Communication_with_Conceptual_Spaces.pdf)。** 本地 6 页稿只标明提交 IEEE，按短稿参考。第 3 页列 R1–R3，第 5 页图 4 的 MNIST 支持区域分离和语义相似性，却不能解释坐标轴，于是下一段自然引入有连续变化属性的 CelebA，图 5 再回答可解释性。写实验转场时，先指出上一组证据尚不能回答的问题，再介绍下一组数据。

### 两篇稿件直接用到的几何和拓扑论文

| 范文与本地定位 | 作者怎样写 | 在我们稿中怎样用 |
|---|---|---|
| [MSA，NeurIPS 2026](<ml_geometry/2026_NeurIPS_Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds.pdf>)，图 1、定义 2.1/2.3 | 平面与瑞士卷让外在相似度和内在相似度给出不同判断，然后才定义谱比。 | P2 把尺度不变性当作相似性度量的合理选择。再问：若同一温度服务所有位置，这个被忽略的量是否有比特成本？不要把 MSA 描述成失效的编码器。 |
| [Kato 等，ICML 2020](ml_geometry/2020_ICML_Rate_Distortion_Optimization_Guided_Autoencoder_for_Isometric_Embedding_in_Euclidean_Latent_Space.pdf)，§3、§5 | 从变换编码的正交性过渡到局部 Jacobian；先验证几何性质，再验证密度估计和异常检测。 | P2 先单独检验渐近式，再在图像链路上测设计准则。已有等距目标与本文量化偏离等距的代价要明确区分。 |
| [TopoJSCC，CL，本地预印本](topology/2026_CL_Topology_Preserving_Deep_Joint_Source_Channel_Coding_for_Semantic_Communication.pdf)，图 1、2–4、表 I | 从道路断点切入，图 1 标出两个施加损失的位置；定带宽扫信噪比、定信噪比扫带宽；一张消融表解释两个损失。 | P2 图 1 标清理论和实验各在哪一步测量。P3 将固定接口画清，说明发端缓存和计算；不要借道路图像暗示已做道路任务。 |
| [TopoCode，Letter 本地稿](topology/2024_arXiv_Topocode_Topologically_Informed_Error_Detection_and_Correction_in_Image_Communication_Systems.pdf)，图 1、3、5 | 圆、带噪圆和缺口圆先建立直觉；两个 PSNR 同为 24.7 dB 的图像，噪声落在边缘与笔画旁，拓扑后果不同。 | P3 用同样的合并时间误差、不同的受影响点对数。顺便讲清它发送额外拓扑描述，我们仅改变发端选码。 |
| [MALIS，NeurIPS 2009](topology/2009_NeurIPS_Maximin_affinity_learning_of_image_segmentation.pdf)，图 1–2、§3–5 | 一条错边可毁掉分割，多条冗余边错了却不影响分割。先定义点对决策，再找控制它的路径瓶颈。 | P3 先写点对问题，再引出截断瓶颈与均匀阈值；本文的随机阈值与数字指派应和分割训练分开。 |
| [TopoAE，ICML 2020](topology/o_2020_ICML_Topological_Autoencoders.pdf)，§3.2、图 3 | 用两个方向的临界边解释损失，再用嵌套球说明某些常用指标看不见什么。 | P3 把 Edge 作为有出处的强对照，并解释它控制最坏合并时刻误差，与平均查询错误的区别。 |
| [RTD，ICML 2022](topology/2022_ICML_Representation_Topology_Divergence.pdf)，图 2–3 | 先画两图取并后出现的新路径，再用路径提前出现的时间解释条形码长度。 | P3 在映射锥之前先画一条接收端新增的零权边，让读者看见为什么两边必须保留样本身份。 |
| [RTD-AE，ICLR 2023](topology/2023_ICLR_Learning_Topology-Preserving_Data_Representations.pdf)，图 2、§5.4 | 七点例子说明差异在哪里，末尾单列复杂度与限制。 | P3 用四点例子解释下界可取等；500 点学习实验只说明潜空间与接收端排名可能不同。 |
| [RTD-Lite，AISTATS 2025](topology/2025_AISTATS_RTD-Lite.pdf)，§3.1–3.2、§5.2 | 区分“需要整张条形码”和“只需要总长度”，再给更便宜的计算法。 | P3 明说合并项就是双向 RTD-Lite 的均值。Tree 省的是候选评估中的三角形规约，代价是看不见环项。 |
| [Carrière 等，ICML 2021](topology/2021_ICML_Optimizing_persistent_homology_based_functions.pdf)，§3–5 | 把可微性、收敛所需条件和数值例证分开。 | P3 避免用局部连续导数替代离散保证。一次换码可能改变边序；算法能保证预算可行和所选干净目标不增。 |

这里按语义率失真目录选主样本，另外按两份主稿的直接关联选读相邻目录的论文。会议长稿可借鉴论证次序；篇幅取舍按本项目 5 页和 6 页安排。

## 二、Paper 2｜让读者先猜，调温度能不能代替学习几何

建议题目：**Excess Rate of Gibbs Encoders With Mismatched Semantic Geometry**。若强调学习，改为 **Learning Semantic Coding Geometry From the Excess Rate of Gibbs Encoders**。现题末尾的 *Reliable Digital Communication* 容易让人期待可靠性界，正文实际给出的是高分辨率互信息和有限链路接收失真。

### 摘要建议稿

> A Gibbs encoder can adjust the size of a coding neighborhood by varying its temperature. Can this adjustment compensate for a mismatch with the receiver’s semantic metric? At fixed distortion and high resolution, we show that the excess rate separates into scale and directional penalties. An input-dependent temperature removes the former but leaves the latter unchanged. We use spectral roundness to train embeddings without a codebook or channel model. On CIFAR-100 and ImageNet features, roundness training reduces received distortion by 20.5% on average over a multiscale baseline across 32 noisy six-symbol settings.

现在第 31 行首句连写两个消失条件，分号后的 *it* 可能指总额外码率。二维准确的是方向项的 bit 值 E[f(τ)]，不是 E[τ]、f(E[τ]) 或总额外码率。直积环面三项对照最清楚：f(E[τ]) 为 0.0729，E[f(τ)] 为 0.1042，含尺度项的总量为 0.2446 bit。把这个区分交给命题及表 I。摘要用一句话交代调温能改变什么即可。

### 引言建议稿：保留原稿的敏感方向，给它一个必须做的选择

> Two feature perturbations of equal length can have very different effects on a receiver’s prediction. A Gibbs encoder can reduce the probability of both perturbations by concentrating its distribution around the input. But if only one perturbation changes the prediction, this adjustment also spends resolution on the insensitive direction. How much rate can the encoder recover by adapting its temperature, and when must it change the embedding itself?
>
> The distinction is already visible on a circle. Stretching one arc and compressing another changes the local resolution of a fixed-temperature encoder. A temperature chosen separately at each point can compensate for this change at high resolution. Now add a second, undistorted circular coordinate. The same temperature acts on both coordinates, so correcting the first also changes the second.
>
> We hold the receiver’s distortion measure fixed and compare the information required by a Gibbs encoder with the rate–distortion function at the same fidelity. The resulting excess rate separates the cost of unequal directional stretches from the cost of uneven resolution across inputs. This separation tells us which part of the mismatch must be addressed when learning the embedding.

第二段后接回第 40 行的文献。按三步写：高分辨率压扩与等距学习回答什么；MSA 为比较表示而忽略局部共同缩放；这种缩放在只有一个全局温度时可能消耗额外码率。把原第 42–47 行三个长贡献点压成上面的收束段加一句“如何从谱比构造无锚点训练目标”。引言不再重复摘要的全组百分比。

### 五页怎样腾出空间

| 原稿位置 | 改法与作用 |
|---|---|
| 第 1 页，图 1 与 §II-A | 图中 h 是定义在源流形上的拉回度量，标作 (𝓜,h) 或 F(𝓜) 上的诱导度量。把 [图源](../variational_curve/figures/system_model.tex) 的 δ(U,V) ≤ D 改为理论端 E[δ(U,V)] ≤ D；接收端另标 D_rx。把 t(u) 统一叫 local inverse-temperature factor，因为指数中是 s·t(u)。六位索引、六个 BPSK 符号、验证互信息 4 bit 各有不同含义。 |
| 第 2 页，第 66–101 行 | 定理前先给读法：同一点各主轴比值看方向，不同点的 a/t 看尺度。保留一致渐近、取下确界和等号条件。证明后先解释 t∝a，再给谱比界。无需等到 §II-D 才回答引言。 |
| 第 3 页，第 131–136、153–176 行 | 把次要的 r 个敏感方向优化移到任务环面案例旁，或只留最优半径及推导要点。Round 看极端轴；Direction 用全部四轴；Full 再计入跨样本尺度。实际链路用全局 s 标定，不能暗示部署了 t(u)=a(u)。 |
| 第 4 页，图 2、表 I、II | 先讲圆，再只增加一轴，再解释谱比平均的损失。图 2 图注给读法：*Local calibration nearly closes the gap on the circle. On the torus the residual approaches the predicted directional penalty of 0.1042 bit.* |
| 第 5 页，图 4、表 III | 第 262 行的图 4 比的是 Full 对 Round，不支持该句 Full 对 Grid 的范围。将图引放到 Full 对 Round 的句尾。保留 Link-trained 和任务头可用时的强参照。删掉泛泛的 future work，把最后一句留给有限链路的边界。 |

**定理到有限实验的过渡：**

> Theorem 1 compares rates at a fixed distortion as the distortion tends to zero. We first test this prediction on dense grids. We then reverse the comparison: with a finite codebook, we match the validation mutual information and measure distortion after detection. This second experiment tests the training criterion rather than the asymptotic expansion.

**结果段与结尾建议：**

> At a distortion of 0.003, local calibration reduces the excess rate from 0.2111 to 0.0013 bit on the circle. Adding an undistorted second coordinate leaves a residual of 0.1049 bit, close to the predicted 0.1042 bit. A scalar adjustment changes both axes together and cannot restore their relative lengths.
>
> Full reduces the estimated total defect on all four feature sets. At six symbols per image, however, it improves on Round in all 16 noisy CIFAR-100 settings and in none of the 16 ImageNet settings. Thus a lower local defect alone does not determine the ranking after finite quantization and detection.

第一段的 *local calibration* 指理论算例中输入相关的 t，第二段各模型使用验证集标定的单个 s。后一结果不支持直接断言 ImageNet 反转是锚点稀疏造成的；原因需要另做控制实验。

## 三、Paper 3｜把选码的范围变成会议论文的主问题

建议题目：**Blockwise Codeword Selection for Preserving Connectivity over Digital Channels**。若保留更广的拓扑表述，可用 **Preserving Received Topology by Blockwise Codeword Selection**。当前 *index assignment* 在通信文献中容易被理解为把码字重新映射到二进制标签，实际固定了标签，只改变每个样本选哪个码字。现标题若保留，必须在第一页澄清。

### 摘要建议稿

> A receiver that groups reconstructed features can change its decision about two samples when a third sample moves. We study how a transmitter should select codewords jointly when the codebook, binary labels, and receiver are fixed. We decompose the first cross-barcode discrepancy into merge and loop costs and bound the loss forced by received collisions. The merge cost leads to a spanning-tree search under a clean reconstruction budget. On CIFAR-100 features, we allow at most 10% more clean mean squared error than nearest-anchor encoding and transmit six BPSK symbols per sample. For 64-sample evaluation blocks, the search reduces clean discrepancy by 0.8% when run on four separate groups of 16 and by 13.8% when run jointly. Under 10 dB Rayleigh fading, joint selection reduces received discrepancy by 8.6% and connectivity-query error by 17.6%.

这版贯穿同一个 Tree。0.8% 和 13.8% 均来自干净链路、64 点评价、相对同一 Nearest；8.6% 和 17.6% 同为 Tree 在衰落下的相对降幅。不要把 Pair 的 18.0% 顺接在 Tree 的 8.6% 后而省略主语。把另一条有价值的发现“换任务会换排序”留给结果段。假如选择以查询为全文主线，需同步调整第 198 行的 primary metric，不建议只换摘要里的最好数字。

### 引言建议稿：用现有第 161 行的桥，接回第 45–47 行

> A receiver connects reconstructed feature vectors that lie within a distance threshold and asks whether two samples belong to the same connected component. A single misplaced reconstruction can bridge two otherwise separate groups. In a block of 64 samples, a bridge between groups of 32 changes 1,024 pairwise decisions, whereas a bridge that attaches one isolated sample changes only 63. The two bridges can shift the merge threshold by the same amount.
>
> The transmitter can sometimes prevent such a bridge by selecting a slightly more distant codeword for one sample. Whether that substitution helps depends on the other samples in the receiver’s graph. If four groups of 16 are encoded independently, the encoder never evaluates paths that cross group boundaries. Can it protect connectivity more effectively by selecting codewords over the entire group the receiver will examine?
>
> We keep the codebook, binary labels, and hard detector fixed. The transmitter buffers one block and selects one index per sample subject to a bound on clean reconstruction error. We use the merge term of the discrepancy to guide the search and a lower bound based on received collisions to interpret its outcome.

桥的数字只在所考察的阈值区间内、两组内部已连通且没有替代路径时成立。正文保留 Δt 对 S₁ 的贡献为 Δt/2，受影响的无序点对数为 uv。不要把这个例子与第 134 行证明碰撞下界可取等的四点构造混为一谈。搜索实际优化干净合并项 S，收到的碰撞下界 Bπ 用来解释结果。

### 六页怎样排，哪些证据各自负责什么

| 原稿位置 | 建议 |
|---|---|
| 第 1 页，第 38–56 行 | 用两个桥代替贡献清单里的多组数字。相关工作按“随包发送描述 / 连续表征训练 / 固定码本上选码”写三句。在第一次提到六符号时就说明需要块缓存。 |
| 第 2 页，第 60–109 行 | 先给 j、Q(j)、R 和预算 D≤1.10D₀，再定义 T₁。先写一句零权边如何让两组提前合并，然后讲映射锥和精确序列。读者此时知道为什么要对合并时间积分。 |
| 第 3 页，第 111–161 行 | 写明 S 是对称 RTD-Lite，V 是余下的环项。先讲单次碰撞的路径最大边，再给一般分区下界。n=M=64 时 B_M 为 0；主实验中有解释力的是实际碰撞分区 Bπ。点对界约束截断后的 S₁，不保证未截断 S 或总 T₁ 与查询错误同序。第 53 行把“四点可取等”明确限定给碰撞下界。 |
| 第 4 页，第 165–211 行 | 定义一次共同搜索：从最近锚点开始、每点至多四候选、两遍、先验预算检查。主讲 Tree，Cone 在小块上测完整目标，Edge、Pair、Stress 随各自要回答的问题出现。穷举只说明小规模搜索质量。将第 113 行连续导数压成“换码后边序和归一化均可变，故重算树”。 |
| 第 5 页，第 213–262 行 | 把图 2 改为横轴选码范围、统一 64 点评价的对照，或在现图旁加一行 Tree 数字。表 II 报干净代价和衰落效果。图 3 再问：换成点对查询，排序是否保持？保留 Stress 和 Edge，避免暗示 Tree 处处第一。 |
| 第 6 页，第 264–290 行 | 500 点实验用一句说明“潜空间的收益会缩小”，可留表 III；另一套网络结构与训练损失长式移去研究记录。它用随机量化、不同点数和 10 dB AWGN，不能与硬选码的瑞利结果排在同一胜负表。省下的空间优先给桥图与延迟。 |

**实验转场与主结果建议稿：**

> The receiver need not use the same block boundaries as the encoder. To test the cost of this mismatch, we fix the evaluation block at 64 samples and apply the same tree objective either to four groups of 16 or to all 64 samples jointly. Relative to nearest-anchor encoding, the clean discrepancy falls from 6.982 to 6.925 with separate searches and to 6.021 with joint selection. Clean mean squared error rises from 0.900 to 0.979 and 0.989, respectively.
>
> Under 10 dB Rayleigh fading, Edge gives the lowest mean discrepancy among the tested 64-sample searches. Tree and Pair yield similar query errors (10.67% and 10.62%), yet Tree reduces the discrepancy by 8.6% compared with 3.1% for Pair. Thus a receiver evaluating both criteria can retain most of the query benefit without specializing the search to queries alone.

**建议结尾：** *At a fixed symbol count, choosing codewords over the receiver’s evaluation block protects relations that independent searches can miss. The gain comes at the cost of buffering the block and allowing a modest increase in clean reconstruction error.* 若接收端分组预先未知，匹配方案就缺少实施前提；不宜承诺对任意后续组块都有效。

## 四、改稿前先核对的数字与措辞

**P2｜第 31、46、237、262、267 行。** 依据[原始分组均值](../experiments/MSA与编码曲面/三种亏量训练1213/summary.csv)、[标定汇总](../variational_curve/research/results/msa_rate.csv)和[圆与环面](../variational_curve/research/results/local_scale.csv)。选 val4，剔除 clean，每个设置先平均三种子，求 100 × (1 − 方法失真均值 / Grid 失真均值)，再对 2 数据集 × 2 骨干 × 2 信道 × 4 SNR 等权平均。各组复用训练模型和测试样本，不称为 32 次独立试验。

| 论文名 / 实验名 | 相对 Grid 平均降幅 | 32 个设置的范围 |
|---|---:|---:|
| Round / msa | 20.54% | 4.54%–36.39% |
| Direction / direction | 19.49% | 4.33%–35.47% |
| Full / full | 21.45% | 5.92%–33.75% |

原摘要与贡献中的 *direction training* 应明确改作 *roundness training*，否则会误指表 III 的 Dir.。若主打由定理直接导出的 Full，摘要改报 21.45% 并交代它相对 Round 的数据集差异。不要把最优模型写成普遍结论：Link-trained 在表 III 各行更低，但训练时使用了额外信息。

**P3｜第 234–260 行。** 复算自 [transfer.csv](../variational_topology/research/rtd_channel_1215/transfer.csv)、[matched64.csv](../variational_topology/research/rtd_channel_1215/matched64.csv)、[objectives.csv](../variational_topology/research/rtd_channel_1215/objectives.csv)。两种选码范围都用同一批 64 点评价块、同一码本、相同候选规则与 10% 名义预算，但四个子块分别受限与全块统一受限的可行集不同，归一化也跟着选码范围改变。

| 干净链路，评价固定为 64 点 | 每 16 点选一次再合并 | 64 点一起选 |
|---|---:|---:|
| Tree 相对 Nearest 的 T₁ 降幅 | 0.81% | 13.76% |
| Stress 相对 Nearest 的 T₁ 降幅 | 2.19% | 13.94% |

这说明匹配接收分组的收益也出现在几何对照中。不能据此声称 Tree 独有优势，或把增益单独归因于跨块边。若要区分这些机制，可固定 64 点的归一化和四个子预算，只改变搜索是否看跨组关系；这是建议的新实验。

**新增配对复算。** 按 [现有脚本](../experiments/compare_topology.py)的分块方式，每个块先平均同一组图像的两个骨干，再对 32 个块同步有放回抽样 5000 次（NumPy default_rng，种子 1088），取 2.5% 和 97.5% 分位。每次以该次抽样的 Nearest 均值作分母。Tree 两种选码范围的相对降幅之差为 12.95 个百分点，区间 [11.00, 14.93]。这不是两个独立区间相减。另用 [edge_pair.csv](../variational_topology/research/rtd_channel_1215/edge_pair.csv) 和 [query_test.csv](../variational_topology/research/rtd_channel_1215/query_test.csv) 直接配对，64 点、瑞利 10 dB 下 Pair 减 Tree 的查询错误率差是 −0.048 个百分点，区间 [−0.329, 0.280]，不支持宣称明确胜出，也不构成等效性检验。对比之下，16 点、128 块、种子 1040 的同一差值为 −0.311 个百分点，区间 [−0.414, −0.210]。区间只描述当前模型与噪声协议下的图像块抽样波动。
