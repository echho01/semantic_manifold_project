# 工作二与工作三 · 2026 年 12 月 16 日交付

| 论文 | 稿件 | 源码包 | 研究索引 |
|---|---|---|---|
| The Rate Cost of Metric Mismatch in Semantic Coding | [IEEE Communications Letters，4 页](output/pdf/02-Metric-Mismatch.pdf) | [可独立编译](output/pdf/02-Metric-Mismatch-source.zip) | [工作二](variational_curve/research/README.md) |
| Preserving Received Topology over Finite Alphabets by Blockwise Index Selection | [IEEE VTC2027-Fall，5 页](output/pdf/03-Received-Topology.pdf) | [可独立编译](output/pdf/03-Received-Topology-source.zip) | [工作三](variational_topology/research/README.md) |

两稿使用已有署名、单位和项目资助信息。工作二按署名常规评审准备，摘要 95 词。[期刊投稿要求](https://www.comsoc.org/publications/journals/ieee-comml/policies-guidelines)允许选择常规或双匿名评审。若改选双匿名，需要另做匿名化。[会议征稿说明](https://events.vtsociety.org/vtc2027-fall/call-for-papers/)的常规篇幅为 5 页。未代为投稿，作者信息和资助号沿用来稿。源码包仅含本篇实际使用的文献、图、IEEEtran 样式和 LaTeX 文件。

## 从上版到现在

比较基准为 11 月 30 日 Git 提交 `66f9117`，另区分本次开始时尚未提交的 12 月 16 日草稿。工作一和原有历史实验保持原状。

| 工作 | 11 月 30 日版本 | 12 月 16 日初稿 | 本次定稿 |
|---|---|---|---|
| 二 | 数字编码等距亏量、模拟曲面和 2×2 码字质量对照并列 | 聚焦数字端，引入 MSA、方向与空间尺度两项，已有三种子训练和信道结果 | 统一到给定编码几何下的额外信息量。用输入相关逆温度严格刻画可消除的部分。重做圆与环面，补同维投影、任务头和强链路基线。 |
| 三 | Omniglot、道路、图像网格具名连通、功率分配和 JSCC | 改用特征点云、RTD 和有限码本，但把经验差异等同于范数界中的分项，最近锚点也没有给出最优值 | 改用合并项与环项的恒等式，给出碰撞分区和码本大小下界。由合并项得到可执行的硬指派。增加穷举、码本扫描、跨块与同块、几何对照和独立连通询问。 |

两篇均可独立阅读。工作二以固定语义失真为前提，证明高分辨率结论，再测试有限码本。工作三在硬判决后的样本集合上计量关系变化，用固定符号数下的重构误差和缓冲延迟交换结构保真。两稿共用部分特征、划分和六符号信道。工作二的软指派互信息和工作三的硬分块指派不能直接换算。若投稿系统询问相关稿件，按两篇的实际投稿状态披露共用协议与各自贡献。

## 证据与取舍

- 工作二的全局逆温度在圆周和直积环面损失 0.2111 和 0.2445 bit，局部规则分别留下 0.0013 和 0.1049 bit，失真均为 0.003。两维角度分别用 360、720 点复核。原来的任务环面采用不同几何，其 0.869 bit 不是新直积环面的预测。
- 真实特征表使用实际信息量标定。Grid 训练中的均匀先验 KL 包含边缘偏差。Link 使用 AWGN 5 dB 的期望代价。复核了两套存档共有的 Geometry、MSA、Full 在逐种子、逐条件上的一致性。Full 在四个组合的局部总亏量均较低，有限链路相对 MSA 在 CIFAR-100 的 16 项改善，在 ImageNet 的 16 项落后。Link 在主表表现最好。能在发端运行任务头时，直接投影语义坐标也是强基线。
- 工作三的指派先约束每块干净重构的平均平方误差至最近锚点的 1.10 倍，再比较接收端。16 点 CIFAR-100 的 Cone 优势在拼成 64 点后明显下降。直接做 64 点 Tree 后，无噪声 RTD 改善 13.6% 至 13.9%，失真增加约 9.9%。瑞利 10 dB 下 RTD 改善 8.5% 至 8.6%，点对误判率分别由 12.34%、13.57% 降至 9.96%、11.38%。Stress 在一些设置的 RTD 更低。正文同时列出两者。
- 新跑的实验使用本机合成点云和两种 CIFAR-100 冻结特征，读取前核验原始分片和历史划分的 SHA-256。ImageNet 与神经编码器使用已有服务器记录，本次未复训。所有信道都是数值模拟。配对区间固定训练头、码本和随机协议，按测试块重抽样。
- 旧版 review_papers 脚本和输出、模拟意见已从项目外层清理。旧道路任务的审稿意见随选题更换退出本稿，并不表示对道路模型完成复训。MSA 目录迁至 [experiments/MSA与编码曲面](experiments/MSA与编码曲面/方法评估与推导.md)，移动前后 56 个文件逐项核对哈希。旧训练脚本中 runs 下的服务器路径仍用于原始记录重放。

## 复现

在项目根目录执行。已有 CSV 足以重画 PDF 和重编两稿，绘图依赖 NumPy、Matplotlib，编译与检查使用 TeX Live 和 Poppler。项目主稿仍在各自的 main.tex，更新后重新运行以下命令生成独立交付包。

~~~powershell
python experiments/check_delivery.py
python variational_curve/research/make_figures.py
python variational_topology/research/make_figures.py
python variational_curve/build.py
python variational_topology/build.py
python experiments/package_papers.py
~~~

新实验使用 Python 3.12、NumPy 2.4.3、SciPy 1.18.1、scikit-learn 1.7.2、PyArrow 26.0.1 及 threadpoolctl。这些 Python 补充依赖在本机保留于 Git 忽略的 .cache/validation，未写入全局 Python 环境。C++17 规约器在本机已有编译文件。没有二进制时，第一条命令用 g++ 从 cone.cpp 编译。合成实验读取 rtd_channel_1215/packets 中的 ring、sphere、moons、bridge 四份 NPZ。CIFAR-100 读取 manifold_rd/research/data/semasia 中训练和测试两个划分，两种骨干共四个 Parquet 分片。缓存和权重不放入投稿包。

~~~powershell
if (Test-Path -LiteralPath .cache/validation) {
    $env:PYTHONPATH = (Resolve-Path -LiteralPath .cache/validation).Path
}
python experiments/build_reducer.py
python variational_curve/research/experiments/local_scale.py
python variational_topology/research/rtd_channel_1215/assignment.py
python experiments/cifar_controls.py
python experiments/transfer_blocks.py
python experiments/matched_blocks.py
python experiments/query_test.py
python experiments/test_delivery.py
~~~

工作二图 1 对应 local_scale.csv，图 2 与表 I、II 对应 MSA 目录中的三种亏量训练1213 和工作三存档的 real/*_cost.csv 中的 sem_ctrl。投影对照见 projection.csv。工作三图 1 对应 assignment.csv，图 2 对应 transfer.csv，表 I 和 II 分别对应 assignment_cifar.csv 和 matched64.csv，独立询问对应 query_test.csv。表 III 读取 real/scale500.csv 和 real/wide_results.csv。

工作二的[方向和尺度实验](experiments/MSA与编码曲面/三种亏量训练1213/实验报告.md)及工作三的[存档训练协议](variational_topology/research/rtd_channel_1215/方法与复现.md)包含服务器复跑条件。稿件采用经 [RTD 原论文](https://proceedings.mlr.press/v162/barannikov22a.html)和 [RTD-AE 原论文](https://openreview.net/forum?id=lIu-ixf-Tzf)核对的定义及作者信息。
