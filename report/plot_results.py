"""Report plots from the exported test spectra and the original validation scores."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.3,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
                     'axes.labelcolor':'#141923','axes.edgecolor':'#8c929b','axes.titleweight':'bold',
                     'xtick.major.size':3,'ytick.major.size':3,'axes.titlesize':9.1})
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--project',type=Path,required=True)
parser.add_argument('--spectra',type=Path,required=True)
parser.add_argument('--truth',type=Path,required=True)
args = parser.parse_args()
out=Path(__file__).resolve().parent/'figures'
truth=pd.read_csv(args.truth).set_index('planet_id')
paths=sorted(args.spectra.glob('*.npz'))
assert len(paths)==165
x=np.stack([np.load(p)['depth'][1:] for p in paths])
y=truth.loc[[int(p.stem) for p in paths]].values[:,1:]
wl=np.load(paths[0])['wl'][1:]
d=x-y; n=len(d)
meds=np.median(np.abs(d),axis=1)
typ=meds.argsort()[n//2]
worst=np.argmax((d**2).sum(1))
print('typical and worst',[(str(paths[i]),meds[i]*1e6) for i in (typ,worst)])
print('error share',np.sum(d[worst]**2)/np.sum(d**2))
blue,red,graphite='#115a91','#bc1431','#26313e'
fig,(a,b)=plt.subplots(1,2,figsize=(6.75,1.95))
for i,ax,t in ((typ,a,'A   Middle planet by median error'),(worst,b,'B   Largest squared error')):
    ax.grid(axis='y',color='#d9dee3',lw=.55)
    ax.set_axisbelow(True)
    ax.plot(wl,y[i]*100,color=graphite,linewidth=1.1,label='Reference')
    ax.plot(wl,x[i]*100,color=red,linewidth=1.05,label='Recovered')
    ax.set_title(t,loc='left',pad=5)
    ax.set_xlabel('Wavelength (µm)',labelpad=1)
    ax.set_xlim(1.95,3.9)
    ax.set_xticks([2,2.5,3,3.5,3.9])
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
    ax.set_ylabel('Transit depth (%)',labelpad=2)
fig.subplots_adjust(left=.10,right=.982,top=.85,bottom=.25,wspace=.37)
fig.savefig(out/'ariel.pdf')
plt.close(fig)
v=pd.read_csv(args.project/'results/ext2/analysis/ariel_mask_cnn_v2.csv')
v=v.query('metric == "r2"').pivot(index='target',columns='input',values='value')
keys=['log_H2O','log_CO2','log_CO','log_CH4','log_NH3']
labels=['Water','Carbon dioxide','Carbon monoxide','Methane','Ammonia']
left=v.loc[keys,'Extension 1 bins (34)'].values
right=v.loc[keys,'all 52 bins'].values
fig,ax=plt.subplots(figsize=(3.6,1.96))
yy=np.arange(5)[::-1]
ax.hlines(yy,left,right,color='#878f99',lw=1.35,zorder=2)
ax.scatter(right,yy,s=31,color=blue,label='All 52 bins',zorder=4)
ax.scatter(left,yy,s=26,marker='D',color=red,label='Ariel’s 34 bins',zorder=5)
ax.set_yticks(yy,labels)
ax.set(ylim=(-.56,4.5),xlim=(0,1.0),xlabel='Validation $R^2$')
ax.tick_params(axis='y',length=0)
ax.set_xticks(np.arange(0,1.01,.2))
ax.legend(loc="lower center",bbox_to_anchor=(.43,.98),frameon=False,ncol=2,handletextpad=.15,columnspacing=.8,fontsize=8.1)
ax.set_axisbelow(True)
ax.grid(axis='x',lw=.5,color='#cfd6de')
fig.subplots_adjust(left=.335,right=.952,top=.82,bottom=.255)
fig.savefig(out/'mask.pdf')
plt.close(fig)
