"""Display frozen tables. Rendering never supplies choices to training or inference."""
from .base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlelocation':'left',
 'text.color':'#17334a','axes.labelcolor':'#17334a','axes.spines.right':False,'axes.spines.top':False})
COL=['#086f6a','#246797','#b2592c','#704e96']
def load(k):
    try:return pd.read_csv(O/(k+'.csv'))
    except pd.errors.EmptyDataError:return pd.DataFrame()
def fmt(x,d=3):
    if pd.isna(x):return 'NA'
    if type(x) in (float,np.float64):return f'{x:.{d}f}'
    return str(x)
def md(frame):
    return '\n'.join('| '+' | '.join(fmt(v).replace('|','/').replace('\n',' ') for v in r)+' |'
        for r in [frame.columns,['---']*len(frame.columns),*frame.itertuples(index=False,name=None)])
def report(k,s):
    textfile(RPT/(k+'.md'),s)
def figure(i,title,caption,nrow=1,ncol=1,width=12,height=5):
    fig,axs=plt.subplots(nrow,ncol,figsize=(width,height),squeeze=False,layout='constrained')
    fig.suptitle(f'{i:02}    {title}',weight='bold',size=16,ha='left',x=.015)
    fig.supxlabel(caption,size=9,color='#48627a')
    return fig,axs.ravel()
def publish(fig,name):
    for ext in ('pdf','png'):
        atomic(FIG/(name+'.'+ext),lambda p:fig.savefig(p,format=ext,bbox_inches='tight',dpi=185))
    plt.close(fig)
def draw(q,core,stats,pred):
    x=np.arange(9)
    fig,axs=figure(1,'Independent references   /   State support and agreement',
        'Nine datasets, 8-step histories and futures. Labels use observed futures in disjoint blocks. Blank = K < 4.',1,2)
    a,b=axs
    a.barh(x,q.coverage*100,color=[COL[0] if v>=4 else '#98acb8' for v in q.K])
    for j,r in enumerate(q.itertuples()):a.text(102,j,f'K = {r.K}',va='center',size=9)
    a.axvline(60,ls='--',color=COL[2]);a.set_xlim(0,123)
    a.set_title('Window coverage (%)')
    for col,k,c,t in zip(['agreement','rho'],['Order','Spearman'],COL,[.8,.7]):
        b.scatter(q[col],x,label=k,color=c)
        b.axvline(t,ls='--',color=c,alpha=.55)
    b.legend(frameon=False,loc='lower left');b.set_xlim(min(0,q.rho.min()-.05),1.05)
    b.set_title('RefA versus RefB')
    for ax in axs:ax.set_yticks(x,NAMES);ax.invert_yaxis()
    publish(fig,'01_reference')
    fig,axs=figure(2,'Sampling budget   /   Disagreement with the opposite reference',
        'Both directions, 200 subsamples per supported cell. No inference across subsamples. Empty panels indicate insufficient support.',1,2)
    budget=load('budget')
    for ax,key in zip(axs,['available','common32']):
        ax.set_title('Per-budget support' if key=='available' else 'Common support at R = 32')
        for n in NAMES:
            sub=budget[(budget.dataset==n)&(budget.subset==key)&(budget.status=='OK')]
            if len(sub):ax.plot(np.log2(sub.R),100*sub.disagreement,'o-',label=n)
        if ax.lines:ax.legend(frameon=False,fontsize=8,ncol=2)
        else:ax.text(.5,.5,'No eligible four-state set',transform=ax.transAxes,ha='center')
        ax.set_xticks([2,3,4,5],[4,8,16,32]);ax.set_xlabel('Distinct futures per state');ax.set_ylabel('Order disagreement (%)')
        ax.grid(alpha=.2)
    publish(fig,'02_budget')
    fig,axs=figure(3,'Scale interventions   /   Frozen network, same labels',
        'Maximum across datasets. All 160 batches for coefficients, first batch for network gradients. Values below 1e−18 shown at floor.',1,2)
    scales=load('scale_audit')
    for ax,col in zip(axs,['weights_abs','gradient_abs']):
        data=scales.groupby(['arm','scale'])[col].max().unstack()[['uniform','cycle','wide','random']]
        for j,k in enumerate(data):
            ax.scatter(np.maximum(1e-18,data[k]),np.arange(len(data))+.15*(j-1.5),label=k,color=COL[j],s=24)
        ax.set_xscale('log');ax.set_yticks(range(len(data)),data.index)
        ax.legend(frameon=False,ncol=4,fontsize=8,loc='upper center')
        ax.set_ylim(-.5,7.7);ax.set_title('Absolute coefficient change' if col=='weights_abs' else 'Absolute gradient change')
        ax.grid(axis='x',alpha=.25)
    publish(fig,'03_scale')
    fig,axs=figure(4,'Paired geometry contrasts   /   Five starts averaged',
        'RGA difference (pp). Bars are pointwise 95% moving-block intervals, hollow points are exploratory. Missing rows have insufficient support.',1,4,15,5.5)
    for ax,k in zip(axs,C['primary']):
        d=core[core.contrast==k].set_index('dataset').loc[NAMES]
        ax.axvline(0,lw=1,color='#8797a5')
        for j,(_,row) in enumerate(d.iterrows()):
            if pd.isna(row.estimate):continue
            color=COL[0] if row.estimate>=0 else COL[2]
            ax.plot([row.low_pp,row.high_pp],[j,j],color=color,lw=1.6)
            ax.scatter(row.estimate_pp,j,edgecolor=color,facecolor=color if row.confirm else 'white',s=35)
        ax.set_yticks(x,NAMES if ax==axs[0] else [])
        ax.set_ylim(8.6,-.55);ax.set_title(k);ax.grid(axis='x',alpha=.2)
    publish(fig,'04_contrasts')
    fig,axs=figure(5,'State geometry   /   Identical state order within each row',
        'Observed signed squared Energy on the left, Euclidean distances of Query centroids on the right. Color scales are local and labeled.',9,3,11,24)
    for i,n in enumerate(NAMES):
        f=read(root()/'G'/n/'main'/'km8.npz')
        ids=np.unique(f['states'][f['mask'][0].any(0)])
        for j,key in enumerate(['mean','A','I']):
            ax=axs[i*3+j]
            ax.set_title(n+'   '+['Energy U','A distance','I distance'][j],fontsize=10)
            if key not in f:
                ax.text(.5,.5,'Insufficient states',ha='center',transform=ax.transAxes);ax.axis('off');continue
            a=f[key] if j==0 else f[key].mean(0)
            im=ax.imshow(a,cmap='viridis' if j==0 else 'Blues',interpolation='nearest')
            ax.set_xticks(range(len(ids)),ids);ax.set_yticks(range(len(ids)),ids)
            fig.colorbar(im,ax=ax,shrink=.74)
    publish(fig,'05_geometry')
    fig,axs=figure(6,'Forecasting   /   Local retrieval and long-window task coverage',
        'Left: empirical 32-neighbor ES, lower is better. Right: completed fits out of 21 per horizon. No prediction imputation.',1,2)
    loc=load('local_aggregate')
    for j,k in enumerate(['Raw','A','H','I',STRONG]):
        r=loc[loc.arm==k].set_index('dataset').reindex(NAMES)
        axs[0].scatter(r.es,x+.14*(j-2),s=16,label=k)
    axs[0].set_ylim(9.5,-.6);axs[0].legend(frameon=False,loc='lower left',ncol=5,fontsize=8)
    axs[0].set_title('G   /   Query Energy Score')
    mat=np.array([[pred[(pred.dataset==n)&(pred.horizon==h)].finished.sum() for h in horizons(n)] for n in NAMES])
    axs[1].imshow(mat,vmin=0,vmax=21,cmap='Blues',aspect='auto')
    for i,j in np.ndindex(mat.shape):
        axs[1].text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>12 else COL[1])
    axs[1].set_xticks(range(4),['96 / 12','192 / 24','336 / 36','720 / 48'])
    axs[1].set_title('P   /   Horizon (non-PEMS / PEMS)')
    for ax in axs:ax.set_yticks(x,NAMES)
    publish(fig,'06_prediction')
    effects=load('forecast_exploratory')
    # Only show contrasts after the full seed triplet is paired.
    for no,title,contrast,out in [(7,'Standard forecasting','DF minus DistDF','07_forecast'),
                                  (8,'Frozen feature transfer','SSGE_S5 minus I','08_transfer')]:
        ready=effects[effects.contrast==contrast]
        if not len(ready):continue
        fig,axs=figure(no,f'{title}   /   {contrast}',
            'Three paired seeds per task. Positive values favor the second method. Bars show exploratory 95% moving-block intervals.',
            1,2,height=max(4,2+.32*len(ready)/2))
        for ax,metric in zip(axs,['MSE','MAE']):
            df=ready[ready.metric==metric]
            y=np.arange(len(df))
            ax.axvline(0,color='#879baa',lw=1,ls='--')
            ax.hlines(y,df.low,df.high,color=COL[1],lw=2)
            ax.scatter(df.gain,y,color=COL[0],s=38,zorder=3)
            ax.set_yticks(y,[f'{v.dataset} / {v.horizon}' for v in df.itertuples()])
            ax.set_ylim(len(y)-.45,-.55)
            ax.set_title(f'{metric} difference   /   {len(y)} of 36 tasks')
            ax.grid(axis='x',alpha=.16)
        publish(fig,out)

def render(core,jobs):
    q=load('reference_quality').query("tag=='main' and design=='km8'").set_index('dataset').loc[NAMES]
    stats=load('geometry_by_seed')
    pred=load('forecast_by_horizon')
    c=core.copy()
    count=jobs.groupby(['stage','status']).size().unstack(fill_value=0)
    done=int((jobs.status=='COMPLETE').sum())
    draw(q,core,stats,pred)
    src=load('sources')
    report('data_audit',f"""# 数据来源与隔离

以 FAV 分支 dbff127 为起点。未发现适用的 AGENTS.md。git status、前序提交和硬件快照见 baseline.json。旧实验及未跟踪的历史研究文件保持原状。对四套 ETT 与两套 PEMS 的工作树、Git 数据路径及原有实验配置检索未发现既有验证登记。旧三库已在 FSV 和 FAV 评价，不能算新增外部数据。旧教师 U、间隔、方差和方向在本次重新生成时与归档逐值相同。

{md(src[['dataset','category','cohort','raw_shape','frequency','rows','duplicates','gaps','missing','sentinel','main_overlap','primary_fields']])}

main_overlap 是同折相邻完整训练窗有共享采样点的比例。Weather 保留首次出现的时间点，规则化后留空，未填补。缺失数含新增空行及 −9999。PEMS 只有样本索引，按官方加载器使用 data[:,:,0]，间隔按基准标注五分钟，未生成日历。全部主通道保留。Weather 主通道为原文件零基 1/2/5/12。四个高维传感器库另取四等分中点，见 sources.csv。

## 可追溯性

数据集清单对照 [DistDF 表 6](https://arxiv.org/pdf/2510.24574#page=18)。[官方代码](https://github.com/Master-PLC/DistDF/tree/{C['official']})锁定提交 {C['official']}。四套 ETT 直接读取该提交。其余数据未随该仓库提供。ECL、Traffic、Weather 复用 FSV 文件与 SHA-256 回执，PEMS 使用[公开基准镜像](https://huggingface.co/datasets/dunzane/time-series-dataset/tree/{C['mirror']}/LSF/PEMS)固定版本。镜像格式与官方输入一致，缺少作者发布的逐文件校验值，无法声称与作者本地文件逐字节相同。代码授权与数据授权分开，未确认原数据再分发许可，原文件只保留本地。

{md(src[['dataset','version','sha256']])}

所有来源 URL、列序、异常区间与常量列见 results/rev9/sources.csv。split_manifest.csv 索引为左闭右开，past 指逐折可用完整历史与未来，角色 0/1/2 分别表示 Query、RefA、RefB，−1 不参与评估。P 训练组的精确支持由 pgroup 和相同训练边界确定，训练时保存 train.npz。测试索引在训练前冻结，不参与尺度和状态映射拟合。""")
    piv=stats.query("tag=='main' and design=='km8'").groupby(['dataset','arm']).RGA.mean().unstack().reindex(NAMES)
    fields=['K','coverage','min_blocks','cycles','agreement','rho','nbr1','negative','stable','reason']
    q['bootstrap_valid']=q.index.map(c.query("contrast=='I-A'").set_index('dataset').valid)
    bgt=load('budget')
    margins=load('margin')
    scoretab=c[['dataset','contrast','estimate_pp','low_pp','high_pp','valid','confirm','p','holm','supported']]
    sec=load('comparisons')
    local=load('local_aggregate')
    report('geometry',f"""# G 轨道 | 时间外观测几何

目标为条件于历史状态的未来分布几何。每库独立训练。每状态 Query、RefA、RefB 均需 8 窗。少于 4 个状态时不估计 RGA。观测分离不等于统计独立。稳定参考 {int(q.stable.sum())}/9，可计算 {(q.K>=4).sum()}/9，可确认 {int(c.confirm.sum()/4)}/9。K 表示每库合格状态数，覆盖为所有角色总窗口中属于合格状态的比例。

{md(q[fields+['bootstrap_valid']].reset_index())}

## 五次配对初始化均值

RGA 以 0–1 表示，Raw 和 Stats 是确定性距离，无额外初始化。矩阵使用相同状态顺序，观测未来为有符号平方 Energy，预测为历史嵌入均值欧氏距离。负 U 保留。

{md(piv.reset_index())}

## 四项主比较

效应和区间使用百分点。每项逐库移动块区间条件于已训练模型。confirm 表示满足确认性前提。无效项原始 p 记 NA，在 36 项校正族中按 1 处理。supported 要求至少 +1 pp 且调整 p<.05。

{md(scoretab)}

## 按库及类别描述性聚合

{md(load('cohorts'))}

只有可计算的库进入均值。类别内先平均各库，再对有值的类别等权。若缺类不能声称覆盖五类。旧库与新库分别报告。

## G1 有限未来子样本

每侧 200 次无放回子抽样，另一侧完整估计作参照并交换方向。q0 到 q3 按对侧参考绝对间隔由小到大分层，分歧越低越好。共同状态交集按最大预算 32 固定，若不支持则直接留空。样本数变化也会改变逐档的状态组成。不能把此结果解释为真实 M/R 方差分离。

{md(bgt[bgt.subset=='available'][['dataset','R','K','coverage','status','disagreement','mae','q0','q3']])}

## G3 组件与 G4 敏感性

{md(sec.query("tag=='main' and design=='km8' and contrast in @C['secondary']".replace("contrast in @C['secondary']","contrast not in ['I-A','I-H','I-G','I-SSGE_S5']")).pivot(index='dataset',columns='contrast',values='estimate').reset_index())}

{md(load('reference_quality')[['dataset','tag','design','K','coverage','agreement','rho','reason']])}

{md(sec[(sec.contrast=='I-A')|(sec.contrast=='I-H')][['dataset','tag','design','contrast','estimate','low','high']])}

## 逐历史检索

固定库的 32 个近邻未来互不重叠。ES 和边际 CRPS 越低越好。差值按 I 减对照计算。不用于代替几何主检验。

{md(local[local.arm=='I'])}

逐窗口邻居与得分在协议目录 G/库/main/local.csv。分位组交叉评价和计数见 margin.csv。模型逐种子分数含两个单侧参考、Spearman、Recall、遗憾，见 geometry_by_seed.csv。参考状态比例、漂移和相邻块交界同状态率见 reference_quality.csv。""")
    scale=load('scale_audit')
    replay=load('scale_replay')
    report('scale',f"""# G2 | 训练监督单位变换

首个初始化同一参数和批次在双精度下求导，160 批检查系数。距离与间隔按 a 缩放，间隔方差按 a² 缩放。下表是跨库最大差，非不变量的变化不意味着性能下降。S5 与 SIHG 均使用面板二阶尺度，尺度不变性不专属于层次化。

{md(scale.groupby(['arm','scale'])[['loss_diff','gradient_abs','gradient_relative','weights_abs','mass_abs']].max().reset_index().map(lambda x:f'{x:.4g}' if isinstance(x,float) else x))}

随机对数尺度重训按初始化 126001 与原配置配对。缺失 RGA 表示独立参考不足，仍检查末态与表示距离。前后差异只作确定性与路径核验。

{md(replay)}

{md(load('teacher_cost')[['dataset','tag','seconds','B','C','R','zero_scale','zero_median','invalid']])}""")
    exp=load('forecast_exploratory')
    paired=exp.groupby(['metric','contrast']).agg(tasks=('gain','size'),positive=('gain',lambda a:int((a>0).sum())),negative=('gain',lambda a:int((a<0).sum()))).reset_index()
    forecast_table=pred.merge(load('forecast_seeds').groupby(['dataset','horizon','arm']).train_seconds.sum().reset_index(),on=['dataset','horizon','arm'],how='left')
    report('forecast',f"""# P 轨道 | 独立长窗口适配

{md(count.reset_index())}

每库四个时域共 36 项，每项 7 种方法各 3 个种子。P1 使用 DF 和 DistDF，P2 是额外的冻结特征迁移，含 A、H、I、SSGE_S5、随机固定编码器。完成三个配对初始化前不在时域均值表填入效果。全四个时域完成前不在按库均值表填入效果。各起点 MSE、MAE 保存在 P/库/时域/方法/种子/origins.npz。区块长度为预测长度，配对差先平均初始化再移动块自举。相邻窗口不能当作独立检验样本。

{md(forecast_table[forecast_table.finished>0])}

上表只列完成的训练单元，缺项见 job_status.csv。全部时域表见 forecast_by_horizon.csv，配对探索区间见 forecast_exploratory.csv。

## 完成配对的探索结果

按第一种方法误差减第二种方法误差报告。正值有利于第二种方法。任务计数只说明方向，不能当作独立样本。跨时域均值只在四个时域都有结果后显示在 forecast_by_dataset.csv。P1 的比较未使用 FDG 表示。

{md(paired)}

{md(exp)}

## 复现范围

固定官方仓库和两个训练脚本中的逐时域设置。官方 Fredformer 脚本默认只启用 ETTh1，使用脚本内另外三套已给出的参数块。论文表注统一列长时域，PEMS 按 TimeBridge 脚本取 12、24、36、48。其他数据集取 96、192、336、720。ETT 用 Fredformer，其余使用 TimeBridge。多变量全通道，标准化单位。直接加载官方骨干和 cal_wasserstein，保留 joint forecast、upper_bound 及逐任务 alpha、var_weight。记录脚本超参数于 configs/protocol_P.yaml。

官方加载器测试 batch=1 配 drop_last=True，等价保留全部起点。这里向量化测试、显式 drop_last=False。训练和验证采用相同批量、按配对种子和轮次共享打乱序列，保留验证早停。PEMS 用第 0 特征，不加入日历。Weather 对日期、哨兵和缺口应用预注册审计，窗口集合因此可能不同。PyTorch、CUDA、种子和加载顺序与原作者环境不同，不声称逐值复制论文数字。

P2 每组在 P 训练区间内以相同折比例训练 8→8 编码器，包含首尾补齐的四通道，输出裁去重复项。固定历史表示取预测前最后 8 步。DF 与残差头同时训练，不更新冻结编码器。预训练和 G 不共用权重。""")
    conclusions(core,jobs,q,done)

def conclusions(c,jobs,q,done):
    g=load('geometry_cost')
    teachers=load('teacher_cost')
    p=load('forecast_seeds')
    test=load('budget')
    both=test.query("subset=='available' and R in [4,8]").pivot(index='dataset',columns='R',values='disagreement').dropna()
    sub=load('cohorts').query("group=='all9'").set_index('contrast')
    summary=jobs.groupby(['stage','status']).size().unstack(fill_value=0)
    progress='COMPLETE' if done==len(jobs) else 'INCOMPLETE'
    ready=load('forecast_by_horizon')
    pf=load('forecast_by_dataset')
    yes=int(c.supported.sum())
    values=load('scale_audit')
    pre=[verify(f) for f in (root()/'pretrain').glob('*/*/complete.json')]
    pretime=sum(f['seconds'] for f in pre)
    actual={'主训练、敏感性与重训':len(g),'教师总耗时 s':teachers.seconds.sum(),'G 神经网络训练 s':g.train_seconds.sum(),
          'G 末轮编码 s':g.infer_seconds.sum(),'G 训练峰值显存 MiB':g.gpu_mb.max(),'P 已完成单元训练 s':p.train_seconds.sum(),
          'P 已完成单元评估 s':p.inference_seconds.sum(),'P 已完成预训练组':len(pre),'P 预训练已完成组总耗时 s':pretime}
    costs=md(pd.DataFrame(actual.items(),columns=['项目','值']))
    report('claim_evidence',f"""# REV9 主张与证据

当前状态 {progress}。几何判据固定，预测未完成时不下完整预测结论。与原 FAV 并列，不回写旧结论。

| 主张 | 判定 | 依据与边界 |
|---|---|---|
| 统计理论的有限采样现象 | PARTIALLY_SUPPORTED | R 从 4 到 8，同状态集的 {int((both[8]<both[4]).sum())}/{len(both)} 库分歧下降。仅观察相对另一参考的稳定性。无库具有四个共同支持 R=32 的状态，不识别历史与未来误差的独立分量。见 budget.csv |
| 几何监督尺度不变 | SUPPORTED | I 最大梯度绝对差 {values[values.arm=='I'].gradient_abs.max():.3g}，九库重训与原模型一致。F、SSGE_S5 同样通过。数学命题不需 p 值。见 scale_audit.csv |
| SIHG 的额外层次化收益 | NOT_SUPPORTED | I−SSGE_S5 可估计库均差 {sub.loc['I-SSGE_S5','pp']:+.3f} pp，无校正后正向通过。PEMS03 负向。不显著不能证明等价 |
| 统计结构归纳偏置 | INCONCLUSIVE | I−G 可用均差 {sub.loc['I-G','pp']:+.3f} pp，Weather 正向，ECL 负向。H−A 与 I−J 为探索性，见 comparisons.csv |
| 完整模型相对 A 的外部优势 | NOT_SUPPORTED | 6/9 库可估计，I−A 可用均差 {sub.loc['I-A','pp']:+.3f} pp，ECL −8.333 pp，PEMS08 +11.667 pp。逐库区间和 36 项校正见 contrasts.csv，未达到预注册的改善标准 |
| 相对原始历史距离 | DESCRIPTIVE | 主参考下 Raw 与 I 平均 RGA 为 92.70% 和 85.44%，I 仅在 PEMS03 较高。状态定义可能偏向历史距离。见 independent_audit.md |
| 逐历史预测用途 | INCONCLUSIVE | 检索 ES、CRPS 方向不统一，见 local_aggregate.csv。不替代状态几何检验 |
| 全通道标准预测与迁移 | {'INCOMPLETE' if progress!='COMPLETE' else 'INCONCLUSIVE'} | 已完成 {len(p)}/756 个预测拟合。预测比较为探索性。精确覆盖与区间见 forecast_by_horizon.csv、forecast_exploratory.csv |

{md(both.reset_index())}

## 主要对比逐项区间与校正

{md(c[['dataset','contrast','estimate_pp','low_pp','high_pp','holm','supported']])}

NA 是不可估计，校正使用 p=1。无库通过独立优势门槛的表述指本轮有限设计，不是零效应证明。
""")
    report('limitations',"""# 局限

每个历史只有一次未来。状态划分近似一个较粗的条件分布。聚类依据历史，天然可能偏向原始历史距离。PCA、双倍块及替代通道是敏感性结果，不替换主设计。相邻块不重叠不保证独立，状态转移和季节性可引起漂移。Bootstrap 区间条件于训练出来的网络和状态映射，不覆盖全部训练不确定性。

ETTh1、ETTh2、Traffic 的合格状态数各为 2。不能在测试后减少最低支持或合并状态。其余六库有四到八个合格状态，四状态仅十二个三元组，排序指标离散且可能饱和。四通道不代表系统全体，训练窗重叠和重复子采样不能扩增科学样本量。六库可用均值与四类可用均值不代表九库五类均完整验证。无跨域零样本测试。数据镜像的许可证与作者本地版本仍有不确定性。

P 的长窗口全通道残差头属于适配实验。未完成项目无推断，不能把部分时域、单种子或 G 检索当成正式预测结论。原生纠错、风险概率及冲突缓解仍无新增证据。""")
    report('FINAL_DECISION',f"""# REV9 科学决策 | {progress}

时间戳 {time.strftime('%F %T %z')}。协议 {lock()['hash']}。当前完成 {done}/{len(jobs)} 个训练单元。G 全部运行，P 按实际回执计数。

{md(summary.reset_index())}

九套真实数据中，六套通过状态支持、参考稳定性和重抽条件。主族可估计 24 项，12 项参考不足。按 36 项统一校正共 {yes} 项达到预注册优势标准。完整模型对等权的可用数据集均差 {sub.loc['I-A','pp']:+.3f} pp，方向不统一。标准化历史距离在六套可估计数据的五套上高于完整模型，详见 independent_audit.md。保留面板尺度不变性及有限采样证据。缺少层次化独立优势及统计结构普遍提升的真实数据证据。不能把本轮写成通用预测优势。FAV 的 C 类定位不变。

独立核查与执行差异见 independent_audit.md。

## 资源核算

{costs}

计时为不同作业进程秒数相加，不等于墙钟。13 套训练池合计 {int(teachers.draws.sum())} 条代理未来轨迹，包含四套敏感性。P 的训练和推理成本仅统计完成任务，进程中任务未计。P 训练预算上限见 estimate.json。

## 预测对比覆盖与方向

{md(load('forecast_exploratory').groupby(['metric','contrast']).agg(paired=('gain','size'),positive=('gain',lambda a:int((a>0).sum())),negative=('gain',lambda a:int((a<0).sum()))).reset_index())}

差值为第一种方法减第二种方法，正值有利于后者。各区间见 forecast.md。仅作探索性描述。

## 长窗口完整性

{md(pf)}

各任务级进度见 job_status.csv。缺口见 pending.csv。主轨证据见 geometry.md、scale.md 和 claim_evidence.md，独立补充轨见 forecast.md。""")
    csv(O/'pending.csv',jobs[jobs.status!='COMPLETE'])
    report('REPRODUCE',f"""# REV9 复现与续跑

工作树 {ROOT}，原 FAV 提交 {C['fav']}。执行规范为根目录 FDG-Net_REV9_Codex.md。协议哈希 {lock()['hash']}，快照位于 results/rev9/{lock()['hash']}/protocol。大文件、临时模型及依赖留在本机。本次未提交 Git。新机器先复制规范和 REV9 代码、测试与配置。使用独立新工作树重建，保留旧目录。官方源码锁定 {C['official']}，POT 0.9.7.post1 与 torch-dct 0.1.6 安装在本地 raw/deps。FSV_RAW 指向旧 FSV 原始目录，必须包含三个真实数据 CSV 与原始教师回执。四套 ETT 在官方仓库，PEMS 缺失时 audit 按固定版本下载。原数据哈希、形状与来源见 sources.csv。

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export PATH=/home/xyl001/zjy_work/FDG-Net/.venv/bin:$PATH
mkdir -p results/rev9/raw results/rev9/logs reports/rev9
git clone https://github.com/Master-PLC/DistDF.git results/rev9/raw/official
git -C results/rev9/raw/official checkout --detach {C['official']}
python -m pip install --target results/rev9/raw/deps --no-deps POT==0.9.7.post1 torch-dct==0.1.6
python -m experiments.rev9.run audit --config configs/rev9.yaml
python -m pytest -q tests/rev9 > results/rev9/logs/tests.log
python -m experiments.rev9.run smoke --datasets ETTh1 PEMS08 --validation-only
python -m experiments.rev9.run freeze --config configs/rev9.yaml
python -m experiments.rev9.run geometry --all --resume
python -m experiments.rev9.run scale --all --resume
python -m experiments.rev9.run forecast --all --resume
python -m experiments.rev9.run summarize --all
python -m experiments.rev9.run check --strict
~~~

已冻结现场只运行需要恢复的阶段，不能重做 audit/freeze。检查 tmux ls 和 P1_gpu、pretrain_gpu、P2_gpu 日志，已有运行实例不要重复启动。本机 Traffic 需要激活重计算，见 independent_audit.md 和 results/rev9/runtime_v1.json。先确认 rev9_external 与 rev9_runtime 均已退出，再从工作树根目录用以下命令恢复。运行中的队列每约 30 分钟刷新一次汇总。重现执行策略时使用对应的 scripts/rev9 版本及归档中的 runtime_v1 文件。

~~~bash
tmux new-session -d -s rev9_runtime 'bash scripts/rev9/launch.sh resume'
~~~

每个 P 任务保存最后完整轮的优化器、学习率、早停、模型和轮次，完整任务按回执跳过。P 结束自动汇总与严格检查。训练进行中可以单独运行 summarize 和 check，缺作业时严格检查必须返回非零码。每次刷新会把图表和 CSV 复制到协议目录 summary。render.py 只负责排版，协议内冻结的 infer.py 生成统计量。

G/数据集/main 或 mid 下模型目录按臂和初值存储，out.npz 包含损失、排程、历史索引和表示。km8、pc8、km16 保存状态、角色块、参考矩阵及模型距离；km 的可用参考另存自举次数矩阵和效应数组。scale/数据集下为实际重训。P/数据集/时域/方法/初值下为逐起点误差与回执。pretrain/数据集/组号存训练池和专用模型。按日期清单和原始窗口可复建统计。初次未来扰动测试发生内存排列导致的微小数值差，固定训练输入排列后逐值通过。失败和恢复日志保留在 logs/。""")
