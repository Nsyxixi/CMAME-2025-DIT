from check import *
import os
os.environ['MPLCONFIGDIR']=str(Path('.cache/mpl').resolve())
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
import pandas as pd
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.titleweight':'bold','axes.labelcolor':'#2f3c4b','text.color':'#182c45',
                     'figure.facecolor':'white','axes.edgecolor':'#b9c3d0','axes.grid':True,'axes.axisbelow':True,
                     'grid.color':'#d7e1ed','grid.alpha':.6,'axes.titlepad':10,'savefig.dpi':180})
dest=root/'figures'
dest.mkdir(exist_ok=True)
labels={'A':'A   U-Net','B':'B   DiT','C':'C   Multi-scale DiT'}
palette={'A':'#23589b','B':'#d56119','C':'#08806e'}
markers=dict(A='o',B='s',C='^')
def save(fig,name):
    fig.savefig(dest/(name+'.png'),bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
def key(fig):
    handles=[Line2D([],[],color=palette[k],marker=markers[k],label=labels[k]) for k in labels]
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False)
def panels(n,w=12):
    fig,axes=plt.subplots(1,n,figsize=(w,4.2))
    fig.subplots_adjust(bottom=.26,wspace=.33)
    return fig,axes

def candidates():
    search=pd.read_csv(root/'search.csv')
    rep=pd.read_csv(root/'reference.csv')
    search=pd.concat([search,rep])
    fig,axes=panels(3)
    for family,ax in zip('ABC',axes):
        for (name,seed),g in search[search.model.str[0]==family].groupby(['model','seed']):
            label=name.split('_')[-1] if family!='A' else 'seed '+str(seed)
            ax.plot(g.step,g.nRMSE,'o-',label=label)
        ax.legend(frameon=False)
        ax.set(xticks=p['search'],xlabel='Optimizer updates',title=labels[family],ylim=(.62,.86))
    axes[0].set_ylabel('Validation nRMSE')
    save(fig,'screening')

def convergence():
    train=pd.read_csv(root/'final.csv')
    train['family']=train.model.str[0]
    fig,axes=panels(2,10)
    times=train.groupby(['family','seed']).train_s
    t=np.linspace(times.min().max(),times.max().min(),100)
    aligned=[]
    for k,g in train.groupby('family'):
        x=g.groupby('step').nRMSE
        axes[0].errorbar(x.mean().index,x.mean(),yerr=x.std(),color=palette[k],marker=markers[k],capsize=3)
        arr=[]
        for seed,case in g.groupby('seed'):
            vals=np.interp(t,case.train_s,case.nRMSE)
            aligned.append(pd.DataFrame(dict(model=k,seed=seed,seconds=t,nRMSE=vals)))
            arr.append(vals)
        y,sd=np.mean(arr,0),np.std(arr,0,ddof=1)
        axes[1].plot(t,y,color=palette[k])
        axes[1].fill_between(t,y-sd,y+sd,color=palette[k],alpha=.13)
        q=g.groupby('step').mean(numeric_only=True)
        q=q[q.train_s.between(t[0],t[-1])]
        axes[1].scatter(q.train_s,q.nRMSE,color=palette[k],marker=markers[k],s=22)
    pd.concat(aligned).to_csv(root/'time_aligned.csv',index=False)
    axes[0].set(title='Equal updates',xlabel='Optimizer updates',ylabel='Validation nRMSE')
    axes[1].set(title='Equal training time',xlabel='GPU seconds  /  linear interpolation')
    key(fig)
    save(fig,'convergence')
    fig,axes=panels(2,10)
    for k,g in train.groupby('family'):
        for _,r in g.drop_duplicates('seed').iterrows():
            z=pd.read_csv(root/'final'/f'{r.model}_{r.seed}'/'train.csv')
            loss=z.loss.rolling(200).mean()
            for ax,x in zip(axes,[z.step,z.gpu_s]):
                ax.plot(x,loss,alpha=.6,lw=1,color=palette[k])
    axes[0].set(title='EDM loss by update',xlabel='Optimizer updates',ylabel='Training loss  /  200-update average')
    axes[1].set(title='EDM loss by time',xlabel='GPU seconds')
    key(fig)
    save(fig,'loss')

def plots():
    d=pd.read_csv(root/'metrics_seeds.csv')
    df=d[d.layout.isin(['12','40','122'])].copy()
    df['count']=df.layout.astype(int)
    fig,axes=panels(3)
    for ax,col,title in zip(axes,['RMSE','nRMSE','HF_rel'],['RMSE','nRMSE','High-frequency relative error']):
        for k,g in df.groupby('model'):
            a=g.groupby('count')[col]
            ax.errorbar(a.mean().index,a.mean(),yerr=a.std(),color=palette[k],marker=markers[k],capsize=3)
        ax.set(xscale='log',xlabel='Observed cells',title=title,xticks=p['sensors'])
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.xaxis.set_minor_locator(ticker.NullLocator())
    key(fig)
    save(fig,'sparsity')
    spec=pd.read_csv(root/'spectra.csv')
    fig,axes=panels(3)
    for n,ax in zip(p['sensors'],axes):
        g=spec[spec.layout==str(n)]
        gt=g.groupby('k').truth.mean()
        ax.plot(gt.index,gt,'--',color='#172638',lw=1.8,label='Ground truth')
        for k,q in g.groupby('model'):
            a=q.groupby('k').reconstruction.mean()
            ax.plot(a.index,a,color=palette[k],lw=1.6)
        ax.axvspan(16,45,color='#607088',alpha=.075)
        ax.set(yscale='log',title=f'{n} sensors',xlabel='Radial wave number',xlim=(1,45))
    axes[0].set_ylabel('Shell power  /  train-scaled')
    axes[0].legend(frameon=False,loc='lower left')
    key(fig)
    save(fig,'spectrum')
    fig,axes=panels(3)
    for k,ax in zip('ABC',axes):
        g=spec[(spec.model==k)&(spec.layout=='40')].groupby('k').mean(numeric_only=True)
        ax.plot(g.index,g.truth,'--',color='#172638',label='Ground truth')
        ax.plot(g.index,g.member,color=palette[k],lw=1.8,ls=':',label='Power per draw')
        ax.plot(g.index,g.reconstruction,color=palette[k],lw=1.8,label='Power of mean')
        ax.axvspan(16,45,color='#607088',alpha=.075)
        ax.set(yscale='log',title=labels[k],xlabel='Radial wave number',xlim=(1,45))
        ax.legend(frameon=False,loc='lower left',fontsize=8)
    axes[0].set_ylabel('Shell power  /  40 random sensors')
    save(fig,'spectrum_members')
    costs=pd.read_csv(root/'costs_seeds.csv')
    c=d[d.layout=='macro'].merge(costs,on=['model','seed'])
    fig,axes=panels(3)
    for ax,col,title in zip(axes,['one_ms','train_s','GFLOPs'],['One PC20 draw (ms)','Training (GPU seconds)','Denoiser (GFLOPs)']):
        for k,g in c.groupby('model'):
            ax.errorbar(g[col].mean(),g.nRMSE.mean(),xerr=g[col].std(),yerr=g.nRMSE.std(),
                        fmt=markers[k],ms=8,color=palette[k],capsize=3)
        ax.set(xlabel=title)
        ax.margins(.16,.2)
    axes[0].set_ylabel('Mean nRMSE  /  random layouts')
    key(fig)
    save(fig,'efficiency')

def fields():
    # Fixed in advance, one of the two frames for held-out trajectory 200.
    names=read(root/'locked.json')['models']
    for layout in ['12','40','122','grid40']:
        preds=[]
        for name in names:
            with np.load(root/'test'/f'{name}_42'/f'{layout}.npz') as z:
                assert z['ids'][1]==10025
                truth=z['truth'][1]
                mask=z['mask'][1,0]
                preds.append(z['draws'][1].mean(0))
        fig=plt.figure(figsize=(16,6.2))
        grid=fig.add_gridspec(3,11,width_ratios=[1,1,1,1,1,.06,.28,1,1,1,.06],hspace=.28,wspace=.16)
        for i,channel in enumerate('uvh'):
            vals=[truth[i]]+[x[i] for x in preds]
            errors=np.abs(np.stack(vals[1:])-vals[0])
            lo,hi=np.min(vals),np.max(vals)
            if i<2:
                hi=max(abs(lo),abs(hi))
                lo=-hi
            cmap='RdBu_r' if i<2 else 'viridis'
            y,x=np.where(mask)
            for j in range(5):
                ax=fig.add_subplot(grid[i,j])
                ax.grid(False)
                if j==0:
                    ax.scatter(x,y,c=vals[0][mask],s=12,edgecolors='#556073',linewidths=.25,cmap=cmap,vmin=lo,vmax=hi)
                    ax.set(xlim=(-.5,63.5),ylim=(63.5,-.5),aspect='equal',facecolor='#eaeef3')
                    ax.set_ylabel(channel,rotation=0,labelpad=12,fontsize=14,weight='bold')
                else:
                    im=ax.imshow(vals[j-1],cmap=cmap,vmin=lo,vmax=hi,interpolation='nearest')
                ax.set(xticks=[],yticks=[])
                if i==0:
                    ax.set_title(['Sensors','Truth','A   U-Net','B   DiT','C   MS-DiT'][j],fontsize=11)
            bar=fig.colorbar(im,cax=fig.add_subplot(grid[i,5]),format='%.3f')
            bar.ax.tick_params(labelsize=8)
            for j,k in enumerate('ABC'):
                ax=fig.add_subplot(grid[i,j+7])
                ax.grid(False)
                im=ax.imshow(errors[j],cmap='magma',vmin=0,vmax=errors.max(),interpolation='nearest')
                ax.set(xticks=[],yticks=[])
                if i==0:
                    ax.set_title(f'|{k} − truth|',fontsize=11)
            bar=fig.colorbar(im,cax=fig.add_subplot(grid[i,10]),format='%.3f')
            bar.ax.tick_params(labelsize=8)
        fig.suptitle(f'Trajectory 200   /   frame 25   /   {layout} sensors   /   seed 42   /   mean of 4 draws',fontsize=14,y=1)
        save(fig,'fields_'+layout)
if __name__=='__main__':
    candidates()
    convergence()
    plots()
    fields()
