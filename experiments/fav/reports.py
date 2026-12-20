"""Produce narrative tables from the frozen estimands without selecting models."""
from .analysis import *
DOCUMENTS=ROOT/'reports/fav'
def table(cols,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [cols,['---']*len(cols),*rows])
def pct(v):
    return f'{100*v:.3f}'
def interval(r,k='accuracy',unit=100):
    return f'{unit*r[k]:.3f} [{unit*r[k+"_low"]:.3f}, {unit*r[k+"_high"]:.3f}]'
def effects(name,keys=None):
    data=load('factorial_results' if name=='factorial' else name+'_statistics').set_index('contrast')
    if keys:
        data=data.loc[keys]
    return table(['对比','差 pp [95% CI]','dz','正向 /30','Holm p','优势通过'],
        [[n,f"{pct(r['mean'])} [{pct(r.low)}, {pct(r.high)}]",f'{r.dz:.2f}',r.positive,f'{r.holm:.3g}',
         '是' if r.supported else '否'] for n,r in data.iterrows()])
def write(name,content):
    (DOCUMENTS/(name+'.md')).write_text(content.strip()+'\n')
def main():
    main=load('main_results').set_index('arm')
    cost=load('cost_summary').set_index('arm')
    t=table(['臂','测试 % [95% CI]','稳定 %','近平 %','ρ','有效秩','训练减测试 pp','参数','秒/模型'],
        [[n,interval(r),pct(r.stable_acc),pct(r.near),f'{r.spearman:.3f}',f'{r.effective_rank:.2f}',pct(r.gap),
         int(cost.loc[n,'params']),f"{cost.loc[n,'seconds']:.3f}"] for n,r in main.iterrows()])
    ni=table(['对比','均差 pp','同时单侧下界 pp','非劣'],
        [[r.contrast,pct(r.mean),pct(r.simultaneous_lower),'是' if r.noninferior else '否']
         for r in load('noninferiority_statistics').itertuples()])
    masses=load('invariants').groupby(['arm','scale'])[F].mean()
    weights=table(['方法','尺度',*F],[[a,k,*[f'{v*100:.2f}' for v in row]] for (a,k),row in masses.iterrows()])
    scales=table(['方法','尺度','n','准确率 %','ρ','最大下降 pp'],
          [[r.arm,r.scale,r.n,pct(r.accuracy),f'{r.spearman:.3f}' if np.isfinite(r.spearman) else '—',pct(r.max_drop)]
           for r in load('scale_summary').itertuples()])
    write('E1_core_learning_report',f"""# E1 · 监督尺度与面板聚合

G−A 通过，说明 SIHG 在原始序列骨干上有学习价值。G−E 的区间包含零，不能把整体收益归因于尺度归一化。与机制标签控制 C、D 相比，无自然尺度优越性证据。下表正向表示行首方法优于对照，未通过不等于等效。G−A/E 属主族，其他四项属组件族。

{effects('primary',['G-A','G-E'])}

{effects('components',['G-F','G-B','G-C','G-D'])}

## 非劣效

{ni}

单侧 Bonferroni 同时下界须严格高于 −0.5 pp。G−F 负向且显著，点估计损失未达 0.5 pp，也未排除超过容忍界限的损失。五项联合条件失败。

## 干预减原始尺度

{effects('scale')}

{scales}

worst 先在种子内取各尺度准确率最小值再平均。最大下降取各种子相对 S0 的最大损失。G/I 限于 1701–1705，无新增推断。S2 降低 B/E 准确率，S3 反向提高。I2 也造成退化。60 个 G/I 重训末态哈希均与 S0 相同，损失轨迹和嵌入最大差均为 0。不能把前五个重训扩大为 30 个。所有种子均检查数学实现。

## 机制损失份额 %

{weights}

表中为 160 个平衡批次的归一化系数质量均值，不等同于实际更新向量投影。原生质量可重分配，监督排序未变。SIHG 无须机制赋权，仍使用组别平衡采样。不能宣称梯度冲突缓解。

[图 2](../../figures/fav/figure_02.pdf) · [图 3](../../figures/fav/figure_03.pdf) · [逐项记录](../../results/fav/scale_intervention.csv) · [非劣效](../../results/fav/noninferiority_statistics.csv)
""")
    m=load('mechanism_summary')
    g=table(['臂','训练 %','验证 %','测试 % [95% CI]','差距 pp','ρ','最差种子 %'],
        [[r.arm,pct(r.train),pct(r.val),interval(r),pct(r.gap),f'{r.spearman:.3f}',pct(r.min_seed)]
         for _,r in m.query("mechanism=='gaussian_mixture'").iterrows()])
    write('E2_encoder_report',f"""# E2 · 显式历史统计结构

I−G、I−J 全部通过。真实统计分支在相同监督下优于原始骨干及参数完全匹配的固定随机投影。等权下 H−A 也成立。K−G 为负，直接用统计量替换原始骨干不能保持总体结果。单个投影对照只能控制本设计中的分支、初始化和参数，不能排除所有其他归纳偏置。

{effects('primary',['I-G','I-J'])}

{effects('components',['H-A','K-G'])}

## 分机制

{effects('mechanism',[f+'/'+k for f in F for k in ['I-G','I-J','I-H']])}

统计分支对五机制的 I−G、I−J 均达标。SIHG 本身在 GMM 的 I−H 反向，其他四类正向。

## Gaussian Mixture

{g}

有限教师在 GMM 测试面板的准确率为 94.167%。原始骨干 A 在训练与测试间损失 14.689 pp，G 的测试仍接近随机。融合后 I 改善至 52.979%，但低于等权 H 与纯统计 K。更小的泛化差距也可能源于训练准确率更低。有限标签有信息，编码与共享监督下利用信息仍困难。MATC 的单机制 Oracle-G1 为 79.36%，改变了标签和任务环境，仅作可学习性参考。当前实验不能唯一分离单机制容量与共享干扰。

[图 5](../../figures/fav/figure_05.pdf) · [全部机制与区间](../../results/fav/mechanism_summary.csv) · [逐种子数据](../../results/fav/mechanism_results.csv)
""")
    write('E3_final_ablation_report',f"""# E3 · 完整算法与双因素消融

## 中心条件的全部 15 臂

{t}

[预注册与臂定义](frozen_protocol.md) · [所有辅助指标的区间](../../results/fav/main_results.csv)。30 个种子各两个初始化，准确率对每面板 168 项取平均，ρ 为同工况内 28 对距离的 Spearman。单次耗时使用并发训练进程的实际秒数，不含图捕获预热。参数为单模型。每臂中心共 60 次训练。

## 七项主要检验

{effects('primary')}

## 双因素条件差与交互

{effects('factorial')}

G−A、I−H 固定骨干，H−A、I−G 固定监督。交互 I−G−H+A 为正且校正显著，存在小幅超加性证据。0.493 pp 与 21/30 正向均未达到实际优势要求。不能宣称强协同。主效应与交互沿用各自原检验族，未重复训练或重新校正。

## 外部适配方法

{effects('external')}

L1 U-MultiSample 需 120 个间隔方向，L2 Geometry-adapted Rank-N-Contrast 需同锚七候选完整排序及有序分母，L3 Relative MMD 需共享锚点的历史块方差，L4 Bootstrap-based geometry learning 需 256 次块投票。沿用 [FSV 定义](../fsv/protocol.md) 和 [教师实现](../../experiments/fsv/teacher.py)。无额外轨迹。L2 采用 eager 运算，墙钟差包含实现因素。四者共享原序列骨干、32 维嵌入、面板与更新数。I 另有 2480 个参数及历史统计量。J 单独控制该差异。仅比较这里的适配版本。

[图 4](../../figures/fav/figure_04.pdf) · [七项配对数据](../../results/fav/primary_pairs.csv) · [正交消融](../../results/fav/factorial_results.csv)
""")
    b=load('budget_summary')
    def grouped(q,keys):
        return table(['条件','A %','G %','H %','I %'],[[key,*[pct(q[(q.key==key)&(q.arm==arm)].accuracy.item()) for arm in 'AGHI']] for key in keys])
    err=table(['条件','测试教师错误率 % [95% CI]'],[[r.key,interval(r,'teacher_error')] for _,r in b.query("arm=='I'").iterrows()])
    margin=load('margin_summary')
    rows=[]
    for mask,key in [('full',k) for k in BINS]+[('stable','all'),('unstable','all')]:
        a=margin[(margin['mask']==mask)&(margin.margin==key)].set_index('arm')
        rows.append([mask+'/'+key,int(a.n.A),pct(a.teacher_error.A),*[pct(a.accuracy[arm]) for arm in 'AGHI']])
    strata=table(['子集','三元组数','教师错误 %','A %','G %','H %','I %'],rows)
    write('E4_validity_boundary_report',f"""# E4 · 有效条件与失效边界

## M/R 预算

A 前缀后的数字依次表示 M 与 R，center 为 32/32。四角共享同 M 下的未来前缀。不同 M 使用各自的模拟流。中心未参与四角主效应和交互的计算。

{grouped(b,GRID)}

{err}

{effects('budget')}

I−A 在五项均通过。最大教师错误出现在 8/8，最大平均增益出现在 8/128。高 R 的边际增益相对更大，M 的边际高减低为负，双差为正。解释对象是 I−A 的变化，不能当成绝对性能的采样定律。不同 M 下 R 的影响不同，不能用教师错误率单独解释收益。

## 真实间隔与参考稳定性

按每面板根 Energy 距离间隔绝对值稳定排序四等分，各 42 项。参考两流方向相同且绝对间隔超过两流间隔差绝对值的两倍才稳定。全参考是主分析，四分位与稳定性是重叠划分。每个数据种子先在子集内平均，计数不重复初始化。主表稳定率另按面板等权。

{strata}

{effects('margin')}

近平仍有收益，但 I−A 随间隔变大而更明显。中、大间隔没有教师错序仍有提升，不能将增益解释为专门纠正标签。两种不稳定参考比较均未通过。

## 五项留一迁移

{grouped(load('transfer_summary'),F+['macro','worst'])}

{effects('transfer')}

I 相对 A 的五折、宏均和种子内最差均达标。GMM 留出 I 仅 51.372%，相对 H 仍低约 0.268 pp。留出 GMM 时 G−A 为负，表明监督模块单独迁移有反例。结果限于这些机制与源尺度，不能推广至任意未知生成律。最差项按各臂各种子先合并两次初始化，再取五折最小值。

[预算图](../../figures/fav/figure_06.pdf) · [间隔图](../../figures/fav/figure_07.pdf) · [迁移图](../../figures/fav/figure_08.pdf) · [按机制与预算](../../results/fav/mechanism_results.csv) · [稳定掩码交叉](../../results/fav/margin_summary.csv) · [留出明细](../../results/fav/leave_one_mechanism_out.csv)
""")
    d=load('downstream_results').query("split=='test'")
    real=table(['数据','任务','方法','ES [95% CI]','CRPS','MAE','MSE','覆盖 %','宽度'],
        [[r.dataset,r.task,r.method,f'{r.es:.4f} [{r.low:.4f}, {r.high:.4f}]',f'{r.crps:.4f}',f'{r.mae:.4f}',f'{r.mse:.4f}',pct(r.coverage),f'{r.width:.3f}'] for r in d.itertuples()])
    comp=table(['数据','任务','对照','对照−I [95% CI]','Holm p'],
        [[r.dataset,r.task,r.control,f'{r.mean:.4f} [{r.low:.4f}, {r.high:.4f}]',f'{r.holm:.3g}'] for r in load('downstream_statistics').itertuples()])
    write('E5_downstream_report',f"""# E5 · 时间外预测与历史检索

三个数据集均保留 FSV 四通道、8 步输入和输出。最初 30% 估计原始通道标准化，之后五折每折 192 个训练起点，拟合只能使用本折之前已完整观测的窗口。按 8 窗连续块重抽训练集，岭回归与历史残差生成条件代理。统计特征在原始量纲上计算，只用 960 个训练历史估计均值和标准差。60–70% 区间校准，70–80% 验证，最后 20% 测试，预测目标不重叠。冻结编码器后固定岭回归头并从校准期重抽残差，或取训练库中最近 32 个历史的已观测未来。Supervised 沿用 FSV 监督预测编码器，direct 单列原始头。Teacher 的 head 是时间外教师预测，retrieval 为用其预测作索引的检索。

{real}

90% 名义区间下，教师直接预测的测试覆盖率在 Electricity、Weather、Traffic 依次为 74.10%、87.17%、73.04%，存在欠覆盖。有限代理偏差会影响训练和评价解释。

## 30 项时间配对差

{comp}

正值有利于 I。每个时间起点先平均五次初始化，30 个时段等权，循环区块长 3。10000 次自举，双侧中心化检验，单族 Holm。Energy Score 与 CRPS 用样本内去对角形式，近邻不是独立样本，不能保证无偏。评分在各数据集标准化单位内比较。

Electricity 两项对 A 的区间均跨零。Weather 冻结头明显退化，检索的正向差未通过校正。Traffic 对 A 两项均为负，且相对常规监督两项均显著退化。全族没有校正显著的正向结果。单条时间序列的区块推断依赖弱相关，不能把初始化数当独立重复，不能宣称通用概率预测优势。

[图 9](../../figures/fav/figure_09.pdf) · [时间段数据](../../results/fav/downstream_blocks.csv) · [校正检验](../../results/fav/downstream_statistics.csv) · [划分与回执](../../results/fav/real_sources.json)
""")

if __name__=='__main__':
    main()
