"""Vector lettering, explicit comparison direction and paired uncertainty."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .analysis import *
FIG=ROOT/'figures/fav'
NAVY='#142F49'
BLUE='#286C99'
TEAL='#087965'
RUST='#AD492D'
GREY='#657386'
COL=dict(A=GREY,G=BLUE,H=RUST,I=TEAL)
plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'DejaVu Sans',
    'font.size':10,'axes.titlesize':12,'axes.titleweight':'bold','axes.titlelocation':'left',
    'text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A8B7C2','axes.axisbelow':True})
CT='M = R = 32   /   B = 24, C = 5   /   L = H = 8   /   160 updates'
N='30 data seeds, two starts averaged   •   95% paired bootstrap intervals'

def canvas(i,title,caption,rows=1,cols=2,size=(11.6,5.2)):
    fig,axes=plt.subplots(rows,cols,figsize=size,layout='constrained',squeeze=False)
    fig.suptitle(f'{i:02d}    {title}',x=.015,ha='left',fontsize=16,weight='bold')
    fig.supxlabel(caption,fontsize=9,color=GREY)
    return fig,axes.ravel()

def savefig(fig,i):
    FIG.mkdir(exist_ok=True,parents=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(FIG/f'figure_{i:02d}.{ext}',dpi=220,bbox_inches='tight',facecolor='white')
    svg=FIG/f'figure_{i:02d}.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)

def dots(ax,table,names,title,label='Accuracy difference (pp)',factor=100):
    ax.axvline(0,color=GREY,lw=.8)
    for j,(name,row) in enumerate(zip(names,table.to_dict('records'))):
        mu,lo,hi=[row[k]*factor for k in ('mean','low','high')]
        color=TEAL if mu>=0 else RUST
        ax.plot([lo,hi],[j,j],lw=2,color=color)
        ax.plot(mu,j,'o',ms=6,color=color)
    ax.set_yticks(np.arange(len(names)),names)
    ax.set_ylim(len(names)-.45,-.6)
    ax.set_title(title,pad=12)
    ax.set_xlabel(label)
    ax.grid(axis='x',alpha=.18)

def means(ax,data,cats,items,title,field='accuracy',unit='Accuracy (%)',method='arm',var='key'):
    for j,m in enumerate(items):
        g=data[data[method]==m].set_index(var).loc[cats]
        x=np.arange(len(cats))+(j-(len(items)-1)/2)*.18
        y=g[field]
        ax.errorbar(x,100*y,yerr=100*np.stack([y-g[field+'_low'],g[field+'_high']-y]),
             fmt='o',ms=5,capsize=2,color=COL.get(m,GREY),label=m)
    ax.set_xticks(range(len(cats)),cats)
    ax.set_ylabel(unit)
    ax.set_title(title)
    ax.grid(axis='y',alpha=.2)
    ax.legend(ncol=len(items),frameon=False,fontsize=9,loc='lower left',bbox_to_anchor=(0,1.01))

def diagram():
    fig,axes=canvas(1,'FDG-Net   /   From finite histories to future distribution geometry',
        'Only finite supervision enters training. Oracle geometry is reserved for evaluation.',cols=1,size=(12,5.5))
    ax=axes[0]
    ax.axis('off')
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    def box(x,y,w,h,title,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.009,rounding_size=.019',
            facecolor=color+'0C',edgecolor=color,lw=1.3))
        ax.text(x+.016,y+h-.06,title,weight='bold',color=color,va='top',fontsize=11.3)
        ax.text(x+.016,y+h-.147,text,va='top',linespacing=1.5,fontsize=10.4)
    def arrow(x,y,a,b):
        ax.annotate('',(a,b),(x,y),arrowprops=dict(arrowstyle='-|>',color=GREY,lw=1.4))
    box(.015,.57,.255,.34,'01    Sampling uncertainty','Auxiliary histories and futures\n24 blocks × 5 replicates\nU distances, gaps and variance',BLUE)
    box(.345,.57,.295,.34,'02    SIHG supervision','Divide variance by panel mean Ŝ²\nAverage weights within panel\nNormalize mass across the batch',TEAL)
    box(.015,.095,.255,.34,'03    Observable history','Eight steps, four channels\nRaw sequence and condition\n11 second-order statistics',BLUE)
    box(.345,.095,.295,.34,'04    SSGE representation','Sequence vector 32 + statistics 16\nLinear fusion and unit norm\nEuclidean distance differences',TEAL)
    box(.715,.335,.265,.34,'05    Geometry learning','Equal triplet loss within panels\nWeighted mean across panels\n160 paired AdamW updates',NAVY)
    arrow(.28,.74,.335,.74); arrow(.28,.26,.335,.26)
    arrow(.65,.74,.705,.59); arrow(.65,.26,.705,.42)
    ax.text(.72,.22,'Evaluation',weight='bold',color=RUST)
    ax.text(.72,.16,'Held-out rankings, transfer,\nforecasting and retrieval',va='top')
    savefig(fig,1)

def invariance():
    d=load('invariants').groupby(['seed','arm','scale']).mean(numeric_only=True).reset_index()
    fig,axs=canvas(2,'Changing supervision units while preserving every ranking',CT+'\n'+N+'   •   S2/S3 by mechanism, I2 by panel')
    for ax,field,title in zip(axs,['panel_delta','grad_delta'],['Panel mass across 160 batches','First-batch network gradient']):
        for j,arm in enumerate('BEGI'):
            vals=np.array([ci(d[(d.arm==arm)&(d.scale==k)][field]) for k in SCALES[1:]])
            y,lo,hi=vals.T
            ax.errorbar(np.arange(4)+(j-1.5)*.16,y,yerr=[y-lo,hi-y],fmt='o',capsize=3,label=arm,
                        color=[RUST,GREY,BLUE,TEAL][j])
        ax.set_xticks(range(4),['I0 ×2','S2','S3','I2'])
        ax.set_ylabel('Maximum absolute change from S0')
        ax.set_title(title)
        ax.legend(frameon=False,ncol=4,loc='upper left')
        ax.margins(y=.22); ax.grid(axis='y',alpha=.2)
    savefig(fig,2)

def corefig():
    main=load('main_results').set_index('arm')
    stats=pd.concat([load(k+'_statistics') for k in ['primary','components','external']]).set_index('contrast')
    fig,axs=canvas(3,'SIHG on the original encoder   /   Natural and rescaled supervision',
         CT+'\n'+N+'   •   G and I replays on five prespecified seeds are descriptive')
    names=['G-'+m for m in 'ABCDEF']
    dots(axs[0],stats.loc[names],names,'Natural scale')
    scale=load('scale_statistics').set_index('contrast')
    dots(axs[1],scale,scale.index,'Intervention minus S0')
    rep=load('scale_summary').query("arm in ['G','I']")
    axs[1].set_xlabel('Accuracy difference (pp)\nG, I replay max |change| = %.3f pp'%(100*rep.max_change.max()))
    savefig(fig,3)
    fig,axs=canvas(4,'Supervision × representation   /   Four cells and paired effects',CT+'\n'+N,cols=3,size=(14,5.4))
    ax=axs[0]
    for arms,color,label in [('AG',BLUE,'Raw'),('HI',TEAL,'SSGE')]:
        q=main.loc[list(arms)]
        y=q.accuracy
        ax.errorbar([0,1],100*y,yerr=100*np.stack([y-q.accuracy_low,q.accuracy_high-y]),color=color,
                    fmt='o-',capsize=4,label=label)
        for j,m in enumerate(arms):
            ax.annotate(f'{m}  {100*y.iloc[j]:.2f}',(j,100*y.iloc[j]),xytext=(8 if j==0 else -56,10),textcoords='offset points')
    ax.set_xticks([0,1],['Hard','SIHG']); ax.set_ylabel('Accuracy (%)'); ax.margins(x=.16,y=.2)
    ax.set_title('Factorial means'); ax.legend(frameon=False,loc='upper left')
    q=load('factorial_results')
    dots(axs[1],q,q.contrast,'Conditional effects')
    names=['I-A','I-B','I-J','I-L1','I-L2','I-L3','I-L4']
    dots(axs[2],stats.loc[names],names,'Full model comparisons')
    savefig(fig,4)
    g=load('mechanism_summary').query("mechanism=='gaussian_mixture'").set_index('arm').loc[list('AGHIJK')]
    fig,axs=canvas(5,'Gaussian mixture   /   Generalization under finite supervision',
         CT+'\n'+N+'   •   J is parameter-matched, K uses statistics only')
    for ax,fields,names,title in [(axs[0],['train','val','accuracy'],['Train','Validation','Test'],'Oracle accuracy (%)'),
                                  (axs[1],['gap'],['Train minus test'],'Generalization gap (pp)')]:
        for j,(field,label) in enumerate(zip(fields,names)):
            y=g[field]; x=np.arange(len(g))+(j-(len(fields)-1)/2)*.2
            ax.errorbar(x,100*y,yerr=100*np.stack([y-g[field+'_low'],g[field+'_high']-y]),fmt='o',
                color=[BLUE,RUST,TEAL][j],capsize=3,label=label)
        ax.set_xticks(range(len(g)),g.index)
        ax.legend(ncol=3,frameon=False,loc='upper left',fontsize=9)
        ax.set_title(title); ax.grid(axis='y',alpha=.2); ax.margins(y=.25)
    savefig(fig,5)

def boundary():
    fig,axs=canvas(6,'Sampling budgets   /   History M and future draws R',
        'B = 24, C = 5   /   L = H = 8   /   160 updates   /   '+N,cols=2,size=(12,5.4))
    budget=load('budget_statistics').set_index('contrast')
    names=['8 / 8','8 / 128','32 / 32','128 / 8','128 / 128']
    order=[GRID[i] for i in [1,2,0,3,4]]
    ax=axs[0]
    vals=budget.loc[[k+'/I-A' for k in order]]
    mx=abs(vals['mean']).max()*100
    arr=np.full((3,3),np.nan)
    loc=[(0,0),(0,2),(1,1),(2,0),(2,2)]
    for ij,v in zip(loc,vals['mean']):
        arr[ij]=100*v
    ax.imshow(arr,cmap='BrBG',vmin=-mx*1.5,vmax=mx*1.5)
    for (y,x),v in zip(loc,vals.itertuples()):
        ax.text(x,y,f'{v.mean*100:+.2f}\n[{v.low*100:.2f}, {v.high*100:.2f}]',fontsize=9,
                ha='center',va='center',color='white' if abs(v.mean)*100>.82*mx else NAVY)
    ax.set_xticks([0,1,2],[8,32,128]); ax.set_yticks([0,1,2],[8,32,128])
    ax.set_xlabel('Future trajectories R'); ax.set_ylabel('Auxiliary histories M')
    ax.set_title('I − A (pp)   /   blank cells unsampled')
    ax=axs[1]
    q=load('budget_summary')
    for j,arm in enumerate('AGHI'):
        a=q[q.arm==arm].set_index('key').loc[order]
        y=a.accuracy
        ax.errorbar(np.arange(5)+.18*(j-1.5),100*y,yerr=100*np.stack([y-a.accuracy_low,a.accuracy_high-y]),
            fmt='o',capsize=2,color=COL[arm],label=arm)
    ax.set_xticks(range(5),names); ax.legend(ncol=4,frameon=False,loc='upper left')
    ax.grid(axis='y',alpha=.2); ax.margins(y=.23)
    ax.set_title('Oracle accuracy (%)'); ax.set_xlabel('M / R')
    savefig(fig,6)
    fig,axs=canvas(7,'True margin   /   From near ties to separated alternatives',CT+'\n'+N)
    data=load('margin_summary').query("mask=='full' and margin!='all'")
    means(axs[0],data,BINS,'AGHI','',var='margin')
    s=load('margin_statistics')
    dots(axs[1],s,s.contrast,'Paired gain by stratum and mask')
    savefig(fig,7)
    fig,axs=canvas(8,'Transfer   /   Each target mechanism held out during training',
        CT+'   /   12 panels per batch\n'+N,size=(13,5.6))
    data=load('transfer_summary')
    names=F+['macro','worst']
    labels=['VAR','GMM','t','GARCH','RS','Macro','Worst']
    means(axs[0],data,names,'AGHI','')
    axs[0].set_xticks(range(7),labels)
    s=load('transfer_statistics').set_index('contrast')
    dots(axs[1],s.loc[[k+'/I-A' for k in names]],labels,'Full model minus A')
    savefig(fig,8)

def realfig():
    fig,axs=canvas(9,'Downstream validation   /   Frozen head and retrieval',
        'Fair Energy Score, control minus I   •   Positive favors I   /   4 variables, 8 → 8 steps, 32 trajectories\n'
        'Five starts averaged   •   30 time periods per dataset, circular blocks of three, 95% bootstrap intervals',
        cols=3,size=(13,5.7))
    d=load('downstream_statistics')
    for name,ax in zip(['electricity','weather','traffic'],axs):
        g=d[d.dataset==name]
        dots(ax,g,[t.task+' / '+t.control for t in g.itertuples()],name.title(),'Score difference',1)
        ax.axhline(4.5,color='#D3DCE2')
    savefig(fig,9)

if __name__=='__main__':
    diagram()
    invariance()
    corefig()
    boundary()
    realfig()
