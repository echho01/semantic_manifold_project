# 2026-12-19 工作1（manifold_rd）篇幅压缩归档

按“几何结构、共享知识、任务需求如何共同决定最低码率”这条主线，把 16 页稿压到 11 页（IEEE IoT-J / TCOM 上限）。

| 目录/文件 | 内容 |
|---|---|
| `manifold_rd_16p/` | 压缩前的 16 页原稿（main.tex、main.pdf、ref.bib） |
| `manifold_rd_12p_precut/main.tex` | 12 页中间稿：已做逐段压缩并删去系统框图、reach 上界、信道/模拟映射、有限包长、toy_posterior 图、gap 图与表、有限码本表等，尚未做整节删除 |
| `removed_blocks_12p_to_11p.tex` | 12 页 → 11 页整块删除的内容（不编译，原样保存）：Thm 5 等信息量分离定理及证明、混合曲率局部常数 eq:localprice、Table I 两行、第 V 节 Channel Limits（Prop. link、中断、$2\kappa/r$、CRB）、原第 VI 节 Finite-Alphabet Certificates（含 eq:sens 敏感性区间） |
| `framework_checks_before_knowledge_task.json` | 加 `knowledge_task` 实验之前的 framework_checks.json |

11 页当前稿：`manifold_rd/main.tex`。删除说明见 `manifold_rd/research/EXPERIMENTS.md` 的 2026-12-19 节；新增联合知识–任务实验见同节。
