# 三篇论文的本机实验结果 · 2026-11-29

| 论文 | 核验范围 | 可复查材料 |
|---|---|---|
| 流形率失真 | 8 个 pilot、648 个正式配置、110 条任务秩曲线、4 组局部度量与知识失配实验 | [求解证书](tables/paper1_certificates.csv) · [同预算配对比较](tables/paper1_paired.csv) · [任务秩敏感性](tables/paper1_rank_sensitivity.csv) |
| 变分编码曲面 | 60 组配置，每组含 Fixed、Density、Geometry、Joint，已完成等失真与物理链路评估 | [链路配对表](tables/paper2_link_paired.csv) · [等失真结果](tables/paper2_equal_distortion.csv) · [超额码率与亏损](tables/paper2_defect.csv) |
| 变分拓扑 | Omniglot、DeepGlobe 各 93 个检查点、114 项评估。每项含 2,048 个测试样本和 12 个信道条件 | [逐种子结果](tables/paper3_jscc.csv) · [配对区间](tables/paper3_paired.csv) · [道路三种子比较](tables/paper3_road_cross_seed.json) |

## 流形率失真

648 个正式配置中 394 个达到各自预设的 BA 停止容差。另做的大样本任务秩实验在严格的 0.00001 bit 对偶间隙筛选下没有得到稳定斜率。将门槛放宽到 0.0001 和 0.001 bit 后，分别有 11 和 67 组样本规模对照可估计斜率。下图展示 0.001 bit 的敏感性结果。

![任务秩斜率敏感性](tables/paper1_rank.png)

## 变分编码曲面

编码维数为 16、码本为 64 时，每图发送 6 个 BPSK 符号。在 AWGN 0 dB 下，Joint 相对 Fixed 的三种子平均失真下降量，CIFAR-100 ResNet-18 和 MobileNetV3-Small 分别为 1.453 和 1.034，ImageNet 子集分别为 0.784 和 0.614。表中的空码率表示所计算的工作点未达到目标失真。

![六次信道使用下的失真](tables/paper2_link.png)

## 变分拓扑与 VTC2027-Fall Track 2

DeepGlobe 在带宽比 0.05、AWGN 0 dB 的三种子平均关系风险从 MSE 的 0.02313 降至 Query 的 0.02029，降低 12.27%。固定这三个训练种子、按 317 张原始道路 tile 配对重采样，绝对差的 95% 区间为 [−0.00350, −0.00224]。随机裁块的道路测试集中 72.8% 为空白，[逐种子配对表](tables/paper3_paired.csv) 同时提供含道路子集的对照。

两套数据各 60 个带宽、SNR 和信道组合中，Query 的三种子均值均低于 MSE。各组合共用测试样本。冻结编解码器后，逐样本影响分配相对均匀功率在 DeepGlobe 的 36 个条件中有 20 个均值较低，在 Omniglot 中为 0 个。稿件主结果宜使用配对的 Query 与 MSE 比较，未编码 BPSK 和潜空间功率实验分别报告。

![两数据集带宽扫描](tables/paper3_bandwidth.png)
