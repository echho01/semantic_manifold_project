# 变分编码曲面

有限的编码分辨率应当分配给哪些语义方向和区域？主稿固定接收任务的语义度量，从 Gibbs 编码的高分辨率额外码率推导几何变分目标，用圆和环面验证方向与尺度代价，再评估图像特征在高斯噪声和瑞利衰落下的接收失真。

IEEE Communications Letters 单文件稿件（10pt 双栏，含参考文献不超过 5 页）：[主稿源码](main.tex) · [PDF](build/main.pdf) · [书目](ref.bib)。在本目录运行 `python build.py` 更新 PDF。

[研究过程总索引](research/README.md) 收录 Markdown 数学推导、实验代码、数据与运行命令，以及论文各项数值的来源。

当前稿 *A Variational Framework for Semantic Coding Geometry*。第 III 节式 (14) 对固定语义度量下的极限泛函做一阶变分。图 3 是 Full 对 Grid；图 4 是 Full 对 Direction，单独比较加入尺度项的作用。图 1 用 `pdflatex -output-directory=figures figures/system_model.tex` 重建；图 2–4 用 `python research/make_figures.py` 生成。曲线按设置先对三个种子求均值，再算相对变化。
