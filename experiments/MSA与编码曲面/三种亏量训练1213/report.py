from pathlib import Path
import csv
root=Path(__file__).resolve().parent
def read(f):
    with (root/f).open() as h:return list(csv.DictReader(h))
rows=read('summary.csv');geo=read('geometry.csv');checks=read('checks.csv')
assert len(rows)==720 and len(geo)==20
arms=['geometry','msa','direction','full','hybrid']
names=['Geometry','MSA','方向亏量','完整亏量','联合']
modes={'val4':'验证集 4 bit','common':'原尺度','calibrated':'验证集最小失真','hard':'最近码字'}
def name(g):return ('CIFAR-100' if g.startswith('cifar') else 'ImageNet')+(' ResNet-18' if 'resnet' in g else ' MobileNetV3-S')
lines=[r"""# 方向亏量、完整等距亏量和联合目标的信道实验

主比较统一每样本 6 个 BPSK 符号，验证集标定到 4 bit 互信息。各数字为 3 个训练种子的平均值。信道模拟对发送索引和接收错误求期望，接收失真越小越好。

**主结果**　在验证集校准 4 bit 后，测试集各组合三种子平均互信息为 3.986–4.012 bit。完整亏量在 CIFAR-100 的 16 个有噪声条件中全部优于 MSA，在 ImageNet 的 16 个条件中全部落后。10 dB AWGN 下，ResNet-18、MobileNetV3-S 的相对降幅在 CIFAR-100 为 7.21%、5.21%，在 ImageNet 为 −4.15%、−1.92%。直接共用原始尺度时，完整亏量在 32 个条件中均落后于 MSA。结果不支持宣称普遍占优。

完整亏量让四组的测试尺度项都减小，同时方向项都增加。CIFAR-100 原 MSA 的尺度项较大，可能给尺度校正留下更多空间。仅凭两个数据集无法验证因果关系。即使完整亏量更低，有限码本的接收失真也可能更高。方向亏量和固定权重联合目标在 4 bit 标定下均未超过 MSA。由于 24 档斜率使率失真项的数值变化很大，权重 1 只代表一个实现。

![相对 MSA 的失真降幅](relative.png)

## 三种目标

令语义提升为 $z=(2\sqrt{q(x)},\sqrt{0.1}x)$，冻结任务头。编码曲面为 $F(x)$。在相同的四维局部切片内，取 $g=J_z^\top J_z$ 和 $h=J_F^\top J_F$，解 $gv_i=\lambda_i hv_i$。令 $a=\sum_i\lambda_i/4$，$E_B$ 表示对当前 256 个训练样本取均值。以自然对数训练。

1. **方向亏量** $L_d=2E_B\ln a-\tfrac12 E_B\sum_i\ln\lambda_i$。使用全部方向，允许各点独立缩放。
2. **完整亏量** $L_f=2\ln(E_B a)-\tfrac12 E_B\sum_i\ln\lambda_i$。增加的 $2(\ln E_B a-E_B\ln a)$ 惩罚点间平均逆伸缩的变化。训练中先在每批内求均值再取对数，属于总体泛函的有偏小批量近似。
3. **联合目标** $L_{hybrid}=E_B[D_{KL}(W_i\Vert U_{64})+s\sum_j W_{ij}C^g_{ij}]+L_f$。$W$ 是编码曲面上平方距离乘以 $-s$ 后取 softmax，$U_{64}$ 为均匀分布。$C^g$ 为语义提升的平方距离。沿用 Geometry 的训练代理目标，KL 项是互信息上界。24 个尺度从 0.3 到 300 等比循环，正则权重固定为 1，未寻优。这里的联合指联合损失，码字先验固定均匀，与早期同时学习码字质量的 Joint 不同。

主对照使用原 Geometry 及独立 MSA 训练的权重。MSA 最小化 $E_B[1-\sqrt{\lambda_{min}/\lambda_{max}}]$。三种新训练从同一原始 PCA 投影和末层归零的残差网络开始，隐藏宽度 128，GELU，输出 16 维。Adam 学习率 0.002，每次 3000 步，取末步。种子 1115、1116、1117。64 个锚点固定为拟合集前 64 个特征。每点从拟合集寻找 32 个邻居，拟合样本排除自己。局部 PCA 取四个主方向，参考度量用 0.001 中心差分，编码器用解析导数。这是局部切片诊断，不能视为已知真实流形或实测速率损失。

CIFAR-100 使用 20 粗类和官方 10000 张测试图。ImageNet-1K 将类别编号整除 50 得到 20 组，在验证集内按类分层留出 20000 张测试图。沿用项目数据划分和温度校准程序。自然二进制索引，单位能量 BPSK，噪声方差 $1/(2\,\mathrm{SNR})$。瑞利块衰落中 6 个比特共享幅度，幅度平方服从均值 1 的指数分布，按功率增益数值积分。AWGN 和瑞利均测 0、5、10、15 dB。

## 结果汇总

按四个数据与骨干组合、两个信道、四个 SNR 等权统计。降幅分母为对应条件的 MSA 平均失真。每组各有 3 个配对种子，32 个条件使用重复的图像和权重，不能看成独立重复。

|编码设置|训练方法|优于 MSA / 32|平均降幅|优于 Geometry / 32|优于 MSA 的种子比较 / 96|
|---|---|---:|---:|---:|---:|"""]
for mode,label in modes.items():
    for a,n in zip(arms[2:],names[2:]):
        r=[x for x in rows if x['method']==a and x['setting']==mode and x['channel']!='clean']
        lines.append(f"|{label}|{n}|{sum(float(x['msa_delta'])<0 for x in r)}|{sum(float(x['msa_reduction_pct']) for x in r)/32:+.2f}%|{sum(float(x['geometry_delta'])<0 for x in r)}|{sum(int(x['msa_seeds_won']) for x in r)}|")
lines.append("""
原尺度取 11.024。验证集最小失真从原 24 档中选择无噪声失真最低的尺度。最近码字取硬判决。4 bit 为验证集目标，测试集互信息自由变化。均固定 6 次信道使用。

## 10 dB 的接收失真

|设置|数据与骨干|信道|Geometry|MSA|方向亏量|完整亏量|联合|完整相比 MSA 降幅|
|---|---|---|---:|---:|---:|---:|---:|---:|""")
for mode,label in modes.items():
    for c in checks:
        for ch in ['awgn','rayleigh']:
            t={r['method']:r for r in rows if r['group']==c['tag'] and r['setting']==mode and r['channel']==ch and r['db']=='10'}
            lines.append(f"|{label}|{name(c['tag'])}|{ch}|"+"|".join(f"{float(t[a]['D']):.4f}" for a in arms)+f"|{float(t['full']['msa_reduction_pct']):+.2f}%|")
lines.append("""
## 测试集几何分解

各项均以整组测试集计算后跨种子平均。MSA 无量纲，其余三项按 bit 计。

|数据与骨干|训练方法|MSA 距离|方向项|尺度项|总亏量|
|---|---|---:|---:|---:|---:|""")
for r in geo:lines.append(f"|{name(r['group'])}|{names[arms.index(r['method'])]}|"+"|".join(f"{float(r[k]):.4f}" for k in ['msa','direction','spatial','defect'])+'|')
lines.append("""
## 复现与核对

在 A800 服务器 /home/Users/gf/Projects/semantic_manifold_project 根目录执行。需要原 runs/server/paper2、runs/msa_link_1213 和 runs/msa_train_1213。已完成的结果自动跳过。新目录可放同一套脚本重跑。

~~~bash
export PYTHONPATH=.cache/pydeps:experiments OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=~/miniforge3/envs/t241/bin/python
R=runs/defect_train_1213
CUDA_VISIBLE_DEVICES=0 "$PY" "$R/train.py" cifar100
CUDA_VISIBLE_DEVICES=1 "$PY" "$R/train.py" imagenet-1k
for f in verify summary plot report; do "$PY" "$R/$f.py" || break; done
~~~

summary.csv 中 D 为接收失真，I 为发送前互信息。msa_delta 为当前方法减 MSA 的失真，负值有利。msa_low 和 msa_high 是先逐图平均三个种子再对图像差值计算的正态近似 95% 区间，仅反映图像抽样波动，未覆盖新种子的变化或多重检验。geometry.csv 为几何拆分，checks.csv 为原模型重放和验证集标定核对。verify.py 在独立双精度样例核对谱和梯度。各组 *_results.csv 保存每个种子的原始均值。权重、训练轨迹和逐样本数组保存在服务器。""")
(root/'实验报告.md').write_text('\n'.join(lines),encoding='utf8')

