"""Regenerate the extraction comparison from the archived team metrics."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
import shutil,subprocess
if shutil.which('kpsewhich'):
    for weight in ('Regular','Bold'):
        name=subprocess.getoutput(f'kpsewhich Lato-{weight}.ttf')
        if Path(name).is_file(): font_manager.fontManager.addfont(name)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Lato','DejaVu Sans'],'pdf.fonttype':42,'font.size':11})
with open('ariel_metrics.csv') as f:
    scores={r['model']:float(r['value']) for r in csv.DictReader(f) if r['metric']=='median_abs_error_ppm' and r['target']=='AIRS-CH0'}
values=[scores[x] for x in ['Baseline','+ jitter','+ PCA','+ CNN']]
fig,ax=plt.subplots(figsize=(4.48,1.95))
fig.subplots_adjust(left=.307,right=.985,bottom=.065,top=.76)
bars=ax.barh(range(4),values,height=.57,color=['#556575','#556575','#155788','#bd1230'])
ax.set_yticks(range(4),['Plain fit','With jitter','PCA','PCA + CNN'])
ax.invert_yaxis()
ax.set_xlim(0,817)
ax.set_xticks([])
ax.tick_params(axis='y',length=0,pad=8)
ax.spines[:].set_visible(False)
ax.bar_label(bars,fmt='%.1f',padding=4,fontsize=10.5,weight='bold')
fig.text(.01,.86,'Median absolute infrared depth error (ppm)',weight='bold',fontsize=11.1)
fig.savefig('infrared.pdf')
