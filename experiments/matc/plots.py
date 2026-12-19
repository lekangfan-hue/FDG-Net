"""Render only computed statistics, with common axes and explicit comparators."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from .common import *

FIG=ROOT/'figures/matc'
BLUE='#216594'
RED='#be4d2c'
GREEN='#057b65'
INK='#1a3345'
GOLD='#a77412'
SHORT=['Gaussian','GMM','Student-t','GARCH','RS-VAR']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9.5,
                     'axes.spines.left':False,'axes.labelcolor':INK,'text.color':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.titleweight':'bold',
                     'axes.titlepad':12,'axes.edgecolor':'#b4c6d2','pdf.fonttype':42})

def table(name):
    return pd.read_csv(OUT/(name+'.csv'))

def savefig(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:
        fig.savefig(FIG/(name+'.'+ext),bbox_inches='tight',dpi=190)
    plt.close(fig)

def cells(ax,data,center,title,fmt):
    norm=TwoSlopeNorm(vmin=data.min()-1e-6,vcenter=center,vmax=data.max()+1e-6)
    col=plt.get_cmap('RdBu')
    ax.imshow(data,norm=norm,cmap=col,aspect='auto')
    for (i,j),v in np.ndenumerate(data):
        ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=9,
                color='white' if abs(norm(v)-.5)>.32 else INK)
    ax.set_yticks(range(6),['S0','S2','S3','S4','S5','S6'])
    ax.set_xticks(range(5),SHORT,fontsize=8)
    ax.set_title(title,loc='left')
    ax.tick_params(length=0,pad=6)

def scale(early=False):
    stage='early' if early else 'followup'
    df=table(stage+'_weight_summary')
    weights=df.pivot(index='arm',columns='mechanism',values='mass')[F]
    score=table(stage+'_mechanisms').query("split=='test'").pivot(index='arm',columns='mechanism',values='accuracy')[F]
    score=score.loc[weights.index]
    assert score.shape==(6,5) and np.isfinite(score.values).all()
    fig,(a,b,c)=plt.subplots(1,3,figsize=(13.8,3.9),layout='constrained')
    cells(a,weights.values*100,20,'Training weight share (%)','.1f')
    cells(b,(score-score.loc['S6']).values*100,0,'Accuracy vs. U-Hard (pp)','+.1f')
    c.axvline(0,color='#9cb2c0',lw=1)
    for j,(name,label,color) in enumerate([('followup_scale','Follow-up',BLUE),('confirmation_primary','Confirmation',RED)]):
        if early and j:
            break
        d=table(name+'_stats').set_index('contrast').loc[PLAN['scale']]
        y=np.arange(len(d))+.17*j
        c.hlines(y,100*d.low,100*d.high,lw=2,color=color)
        c.scatter(100*d['mean'],y,s=35,c=color,label=label)
    c.set_yticks(range(4),[s.replace('-',' − ') for s in PLAN['scale']])
    c.set_ylim(3.8,-.55)
    c.set_title('Paired accuracy differences',loc='left')
    c.set_xlabel('Percentage points, 95% interval')
    c.legend(loc='lower left',frameon=False,fontsize=8)
    savefig(fig,'scale')

def factorial_plot():
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    a.axvline(0,color='#9cb2c0',lw=1)
    for j,(name,label,color) in enumerate([('followup_factorial','All',BLUE),
       ('followup_factorial_masked_stabletest','Stable train + test',GREEN),('confirmation_primary','Confirmation',RED)]):
        d=table(name+'_stats').set_index('contrast')
        for i,key in enumerate(PLAN['factorial']):
            if key not in d.index:
                continue
            x=d.loc[key]
            y=i+.18*j
            a.hlines(y,x.low*100,x.high*100,color=color,lw=2)
            a.scatter(x['mean']*100,y,s=32,color=color,label=label if i==(1 if j==2 else 0) else None)
    a.set_yticks(range(5),['B − A','D − C','Interaction','E − D','D − F'])
    a.set_ylim(5.1,-.5)
    a.set_xlabel('Accuracy difference (pp), 95% interval')
    a.set_title('Crossing labels and weights',loc='left')
    a.legend(loc='lower left',ncol=3,frameon=False,fontsize=8)
    data=table('followup_factorial_pairs')
    x,y=100*data['B-A'],100*data['D-C']
    lim=[min(x.min(),y.min(),0)-.1,max(x.max(),y.max())+.2]
    b.plot(lim,lim,ls='--',color='#96aaba')
    b.scatter(x,y,s=34,color=BLUE,alpha=.78)
    b.set(xlim=lim,ylim=lim,xlabel='Finite labels, B − A (pp)',ylabel='Oracle labels, D − C (pp)')
    b.set_title('Group effect across 30 paired seeds',loc='left')
    b.grid(alpha=.15)
    savefig(fig,'factorial')

def dynamics():
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    data=table('gradient_summary')
    for ax,field,title in zip(axes,['negative_fraction','mean_cos','descent_cos'],
                ['Pairs with negative cosine (%)','Mean pairwise cosine','Alignment with descent direction']):
        for name,label,mark,color in [('A','U-Hard','o',BLUE),('N','Native','s',RED),
                                       ('C','Oracle-Hard','^',GREEN),('D','Oracle-Group','D',GOLD)]:
            part=data[data.arm==name]
            ax.plot(part.step,part[field]*(100 if field=='negative_fraction' else 1),
                    marker=mark,ms=4.5,color=color,label=label,lw=1.6,ls='--' if name in 'CD' else '-')
        ax.set_title(title,loc='left')
        ax.set_xticks(PLAN['diagnostics'])
        ax.set_xlabel('Completed optimizer steps')
        ax.grid(alpha=.17)
    axes[0].legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1.13),frameon=False,fontsize=8)
    savefig(fig,'gradients')

def learning():
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.35),layout='constrained')
    x=table('followup_mechanisms').query("split=='test'").pivot(index='mechanism',columns='arm',values='accuracy').loc[F]
    a.axvline(0,color='#96aaba')
    for j,(single,joint,label,color) in enumerate([('SingleU','A','U-Hard',BLUE),('SingleN','N','Native',RED),
                                                   ('G2','C','Oracle',GREEN)]):
        a.scatter(100*(x[single]-x[joint]),np.arange(5)+.2*j,label=label,s=36,c=color)
    a.set_ylim(5.1,-.45)
    a.set_yticks(np.arange(5)+.2,SHORT)
    a.set_xlabel('Test accuracy difference (pp)')
    a.set_title('Single mechanism minus shared model',loc='left')
    a.legend(loc='lower left',ncol=3,frameon=False,fontsize=8)
    sub=table('followup_scores').query("mechanism=='gaussian_mixture' and split=='test'")
    rng=np.random.default_rng(598)
    g0=table('g0_1501').query("split=='test'").groupby('seed').accuracy.mean()
    for i,(arm,k) in enumerate([('G0',g0)]+[(k,sub[sub.arm==k].groupby('seed').accuracy.mean()) for k in ['G1','G2','C']]):
        b.scatter(np.arange(30)*0+i+rng.uniform(-.13,.13,30),k*100,s=14,alpha=.55,color=BLUE)
        b.hlines(k.mean()*100,i-.28,i+.28,color=RED,lw=2)
    b.set_xticks(range(4),['G0\nPrivileged','G1\nStatistics','G2\nSingle','G3\nShared'])
    b.axhline(50,color='#96aaba',ls='--',lw=1)
    b.set_ylabel('Test accuracy (%)')
    b.set_title('Gaussian mixture, seed means',loc='left')
    b.grid(axis='y',alpha=.17)
    savefig(fig,'learnability')
if __name__=='__main__':
    import sys
    if 'early' in sys.argv:
        scale(True)
    else:
        scale()
        factorial_plot()
        dynamics()
        learning()
