from common import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=output_arg();cfg=verify_config(OUT);FIG=OUT/'figs';FIG.mkdir(exist_ok=False)
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False})
dist=pd.read_csv(OUT/'monthly_distribution.csv');sat=pd.read_csv(OUT/'damage_saturation_monthly.csv');rep=pd.read_csv(OUT/'representative_curves.csv')
fig,axs=plt.subplots(5,6,figsize=(21,12),sharex=True)
for col,seed in enumerate(SEEDS):
    for row,var in enumerate(CHANNELS):
        ax=axs[row,col];d=dist[(dist.seed==seed)&(dist.variable==var)];l=d[d.layer=='latent'];n=d[d.layer=='noisy']
        ax.fill_between(l.age_months,l.p05,l.p95,color='#3477a1',alpha=.2);ax.plot(l.age_months,l['median'],color='#126090',lw=1,label='Latent median / 5–95%')
        ax.plot(n.age_months,n['median'],color='#be6a29',ls=':',lw=.8,label='Noisy median');ax.axvline(32.5,color='black',ls='--',lw=.6)
        if row==0:ax.set_title(f'Seed {seed}'+('\nHistorical / development' if seed==101 else '\nFormal population; diagnostics only'))
        if col==0:ax.set_ylabel(var+'\nSimulation units')
        if row==4:ax.set_xlabel('Age (conventional model months)')
axs[0,0].legend(fontsize=6);fig.suptitle('Source-generator diagnostics: six separate populations; dashed boundary at 32/33 months',fontsize=13);fig.tight_layout(rect=(0,0,1,.97));fig.savefig(FIG/'longitudinal_distributions.png',dpi=170);plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True)
for ax,seed in zip(axs.flat,SEEDS):
    for th in cfg['qa']['damage_thresholds']:
        d=sat[(sat.seed==seed)&(sat.threshold==th)];ax.plot(d.age_months,d.proportion,label=f'Damage ≥ {th:.2f}')
    ax.axvline(32.5,color='black',ls='--',lw=.6);ax.set_title(f'Seed {seed}'+(' (historical)' if seed==101 else ' (formal)'));ax.set_xlabel('Conventional model months');ax.set_ylabel('Fraction of 500 objects');ax.set_ylim(-.02,1.02)
axs[0,0].legend();fig.suptitle('Latent Damage saturation diagnostics — thresholds are not engineering failure criteria');fig.tight_layout();fig.savefig(FIG/'damage_saturation.png',dpi=170);plt.close(fig)
fig,axs=plt.subplots(6,4,figsize=(17,17))
for row,seed in enumerate(SEEDS):
    for col,(var,zoom) in enumerate([('Crebar',False),('Crebar',True),('Damage',False),('Damage',True)]):
        ax=axs[row,col]
        for obj,color in [(0,'#126090'),(4,'#ca692b')]:
            d=rep[(rep.seed==seed)&(rep.original_object_id==obj)&(rep.variable==var)]
            if zoom:d=d[d.age_months.between(25,40)]
            ax.plot(d.age_months,d.latent,color=color,lw=1,label=f'ID {obj} '+('A' if obj==0 else 'B')+' latent')
            ax.plot(d.age_months,d.noisy,color=color,lw=.45,alpha=.45,ls=':',label=f'ID {obj} complete noisy')
        ax.axvline(32.5,color='black',ls='--',lw=.7);ax.set_title(f'Seed {seed}: {var}'+(' / boundary zoom' if zoom else ' / full trajectory'));ax.set_ylabel('Simulation units');ax.set_xlabel('Conventional model months')
axs[0,0].legend(fontsize=6);fig.suptitle('Fixed representatives: smallest A ID 0 and B ID 4 in cell 0; complete noisy includes historically hidden channels',fontsize=12);fig.tight_layout(rect=(0,0,1,.98));fig.savefig(FIG/'fixed_representatives.png',dpi=150);plt.close(fig)
write(OUT/'figure_manifest.json',[dict(figure=str(FIG/name),sha256=sha(FIG/name),data=str(OUT/data),data_sha256=sha(OUT/data),purpose='generator diagnostic, not model performance or final manuscript figure') for name,data in [('longitudinal_distributions.png','monthly_distribution.csv'),('damage_saturation.png','damage_saturation_monthly.csv'),('fixed_representatives.png','representative_curves.csv')]])
print('Three diagnostic figures saved',flush=True)
