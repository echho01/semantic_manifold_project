# 三篇论文的服务器实验设置

本次实验使用两张 A800 80 GB、本地共享数据目录 `~/Datasets` 和模拟信道。每篇结果及置信区间的解释见 [RESULTS.md](RESULTS.md)，运行环境见 [environment.txt](environment.txt)，完成数见 [progress.json](progress.json)。

| 工作 | 数据与划分 | 实验设置 |
|---|---|---|
| 流形率失真 | SEMASIA CIFAR-100 的 ResNet-18 与 MobileNetV3-Small 特征，官方训练集内拟合和校准，独立测试。任务秩扩展使用 ImageNet-1K validation 内的分层留出 | 3 种子 × 3 个码本 × 6 个 β × 6 个判据或接收机设置 × 2 个骨干。正式矩阵、样本量和链路参数见 [matrix.json](../../../manifold_rd/research/experiments/matrix.json)。求解证书按配置单独记录 |
| 变分编码曲面 | 两个骨干共享图像 ID。ImageNet 每类取 10/5/5/20 张用于拟合、校准、验证、测试，分类任务为固定的 20 组 | CIFAR 上扫描输出维数 8/16/32、码本 16/64/256，ImageNet 用 16/64。每个设置跑 1115/1116/1117 三个种子，每次比较 Fixed、Density、Geometry、Joint。BPSK 按码本索引实际占用 4/6/8 次信道使用 |
| 变分拓扑 | Omniglot 按字母表隔离。DeepGlobe 取 2,048 张有标签原图，先按原图划分为 1,395/336/317 张，再每图采 8 个原生 64×64 块 | 三种子，带宽比 0.025/0.05/0.1/0.2/0.4，混合信道训练。AWGN 和块 Rayleigh 各测 −5/0/5/10/15/20 dB。每个种子和带宽先训练共同 MSE 基线 100 轮，四组再各微调 20 轮。额外功率对照使用 0.05/0.1/0.2。模拟 JSCC 的带宽单位为复符号/像素 |

从仓库根目录运行以下命令。各训练步骤可单独绑定 GPU。原始数据分片及其校验值由下载器固定；本机逐样本输出和检查点位于 `runs/server/`。

```bash
export EXPERIMENT_PYTHON="$HOME/miniforge3/envs/t241/bin/python"
export PYTHONPATH="$PWD/.cache/pydeps"
"$EXPERIMENT_PYTHON" -m pip install --no-deps --target "$PYTHONPATH" gudhi==3.11.0
for action in data matrix rank geometry surface omniglot roads controls report; do
    experiments/server_run.sh "$action" || exit 1
done
"$EXPERIMENT_PYTHON" experiments/rank_sensitivity.py --out runs/server
"$EXPERIMENT_PYTHON" experiments/paired_rd.py runs/server
"$EXPERIMENT_PYTHON" experiments/final_figures.py --out runs/server
```
