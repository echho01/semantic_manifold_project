# 变分拓扑与接收空间拓扑

接收端按距离阈值对样本分组时，编码器应优先保护哪些连接？主稿分析码字碰撞引起的拓扑损失，在固定码本和重构误差预算下联合选择整块样本的索引，检验分块范围和优化目标如何影响接收端的连通判断。

IEEE VTC2027-Fall 6 页稿件 [主稿源码](main.tex) · [PDF](build/main.pdf) · [书目](ref.bib)。在本目录运行 `python build.py` 更新 PDF。

[推导与实验索引](research/README.md) · [投稿稿件和复现命令](../SUBMISSION.md)

当前稿 *A Variational Framework for Topological Distortion in Semantic Communication*。定理 3 以最小费用匹配确定干净失真预算下可占用的最大码字数。推论 1 区分两个最优值取等与局部搜索达到最优。式 (4) 的有噪声期望最优值单独定义；实测算法在发端优化干净目标。

图 2 和表 I 的[逐块结果](research/rtd_channel_1215/variational.csv)覆盖 4 个信源、每个信源 32 个块、8 档预算。在仓库根目录依次运行以下命令（NumPy、SciPy、Matplotlib、C++17、TeX Live）。第二步也打印 16 点块在 16、64 码字下的预算下界统计，并与原有 10% 预算的穷举档案交叉核对。

```sh
python experiments/build_reducer.py
python variational_topology/research/rtd_channel_1215/variational.py
python variational_topology/research/make_figures.py
pdflatex -output-directory=variational_topology/figures variational_topology/figures/system_model.tex
python variational_topology/build.py
```
