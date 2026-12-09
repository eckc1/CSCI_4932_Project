#!/usr/bin/env python3
"""Regenerate results figures from existing outputs; no training or simulation.
Run from project root. Optional delayed CSV: interaction_strength, policy,
mean_reward, mean_final_distance, mean_actions; optional seed, dataset columns.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=argparse.ArgumentParser(description=__doc__)
P.add_argument('--root',default='.')
P.add_argument('--out',default='06_final_figures')
P.add_argument('--delayed',default=None,help='Optional delayed-interaction summary CSV (see docstring)')
a=P.parse_args(); root=Path(a.root); out=root/a.out; out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':150})
colors={'random':'#92999f','greedy':'#cf902d','dqn':'#2878b5','planner':'#26947c'}
log=[]
def csv(path): return pd.read_csv(root/path)
def npz(path): return np.load(root/path,allow_pickle=False)
def save(fig,name):
    fig.tight_layout(); fig.savefig(out/(name+'.pdf'),bbox_inches='tight'); fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight'); plt.close(fig)
    log.append('OK '+name)
def run(name,fn):
    try: fn(); print('OK',name)
    except Exception as e: plt.close('all'); log.append(f'SKIP/ERROR {name}: {e}'); print(log[-1])
def bars(ax,df,x,y,group='policy'):
    cats=list(df[x].drop_duplicates()); groups=list(df[group].drop_duplicates()); groups=sorted(groups,key=lambda g: (['random','greedy','dqn'].index(g) if g in ['random','greedy','dqn'] else 3,str(g)))
    w=.8/max(len(groups),1)
    for j,g in enumerate(groups):
        d=df[df[group]==g]; means=d.groupby(x)[y].mean().reindex(cats); pos=np.arange(len(cats))+(j-(len(groups)-1)/2)*w
        ax.bar(pos,means,width=w*.9,label=str(g),color=colors.get(g,None),alpha=.85)
        for k,c in enumerate(cats):
            v=d.loc[d[x]==c,y].dropna().to_numpy(); ax.scatter(np.full(len(v),pos[k]),v,s=12,color='black',alpha=.55,zorder=3)
    ax.set_xticks(range(len(cats)),[str(c).replace('_','\n') for c in cats]); ax.legend(frameon=False,fontsize=8); ax.set_ylabel(y.replace('_',' '))
def volcano():
    d=csv('01_signature/train_cell_level_DE.csv'); x=d.log2fc; y=-np.log10(d.fdr.clip(lower=1e-300)); valid=np.isfinite(x)&np.isfinite(y); sig=(d.fdr<.05)&(x.abs()>=.25)
    f,ax=plt.subplots(figsize=(7,5)); ax.scatter(x[valid],y[valid],c=np.where(sig[valid],np.where(x[valid]>0,'#b44747','#2878b5'),'#b8b8b8'),s=7,alpha=.6); ax.axhline(-np.log10(.05),ls='--',c='gray'); ax.axvline(.25,ls='--',c='gray'); ax.axvline(-.25,ls='--',c='gray'); ax.set(xlabel='Aged vs young log2 fold change',ylabel='−log10 adjusted p',title='Exploratory cell-level aging DE'); save(f,'01A_aging_volcano')
def batch():
    d=csv('01_signature/batch_aware_DE.csv'); cols=[c for c in d if c.startswith('log2fc_batch_')];
    if len(cols)<2: raise ValueError('Need two batch columns')
    f,axs=plt.subplots(1,len(cols)-1,figsize=(6*(len(cols)-1),5),squeeze=False)
    for ax,c in zip(axs.flat,cols[1:]):
        ax.scatter(d[cols[0]],d[c],s=5,alpha=.3); ax.axhline(0,c='gray',lw=.6); ax.axvline(0,c='gray',lw=.6); ax.set(xlabel=cols[0],ylabel=c,title='Cross-batch aging effects')
    save(f,'01B_batch_consistency')
def signatures():
    d=csv('01_signature/signature_sensitivity.csv'); f,ax=plt.subplots(figsize=(7,4)); ax.barh(d.signature,d.n_genes); ax.set(xlabel='Genes retained',title='Aging signature sensitivity'); save(f,'01C_signature_sensitivity')
def enrichment():
    d=csv('01_signature/pathway_ORA.csv').sort_values('fdr').head(15).iloc[::-1]; f,ax=plt.subplots(figsize=(9,6)); ax.barh(d.pathway,-np.log10(d.fdr.clip(lower=1e-300))); ax.set(xlabel='−log10 FDR',title='Exploratory pathway enrichment'); save(f,'01D_pathway_enrichment')
def pca():
    d=csv('02_aging_state/cell_states.csv'); m=npz('02_aging_state/state_model.npz'); f,ax=plt.subplots(figsize=(7,5))
    for age,c in [('Young','#2878b5'),('Aged','#b44747')]:
        z=d[(d.age==age)&(d.combination_short=='NT')]; ax.scatter(z.PC1,z.PC2,s=5,alpha=.22,c=c,label=age)
        v=m[age.lower()]; ax.scatter(*v[:2],marker='X',s=120,c=c,edgecolor='black')
    ax.set(xlabel='PC1',ylabel='PC2',title='Aging state space'); ax.legend(frameon=False); save(f,'02A_aging_PCA')
def actions():
    m=npz('02_aging_state/state_model.npz'); z=npz('02_aging_state/actions.npz'); names=z['actions'].astype(str); ds=z['deltas']; old=m['aged']; young=m['young']; f,ax=plt.subplots(figsize=(9,7)); ax.scatter(*old[:2],c='firebrick',marker='X',s=100,label='Aged centroid'); ax.scatter(*young[:2],c='royalblue',marker='X',s=100,label='Young centroid')
    for name,v in zip(names,ds):
        end=old[:2]+v[:2]; ax.annotate('',xy=end,xytext=old[:2],arrowprops={'arrowstyle':'->','alpha':.6}); ax.annotate(name,end,fontsize=7)
    ax.update_datalim(old[:2]+ds[:,:2]); ax.autoscale_view(); ax.set(xlabel='PC1',ylabel='PC2',title='Estimated perturbation shifts (2D projection)'); ax.legend(frameon=False); save(f,'02B_perturbation_vectors')
    f,ax=plt.subplots(figsize=(9,max(5,len(names)*.3))); lim=max(abs(ds).max(),1e-9); im=ax.imshow(ds,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim); ax.set_yticks(range(len(names)),names); ax.set_xticks(range(ds.shape[1]),[f'PC{i+1}' for i in range(ds.shape[1])]); f.colorbar(im,ax=ax,label='Estimated PC displacement'); ax.set_title('Perturbation effect heatmap'); save(f,'02C_perturbation_heatmap')
def baseline():
    d=csv('03_rl_results/per_seed_summary.csv'); f,axs=plt.subplots(1,3,figsize=(15,4))
    for ax,y in zip(axs,['mean_reward','mean_final_distance','mean_actions']): bars(ax,d,'mode',y)
    save(f,'03_policy_performance')
def frequencies():
    d=csv('04_policy_analysis/action_frequencies.csv'); d['fraction']=d.selections/d.groupby(['mode','policy']).selections.transform('sum')
    for mode,z in d.groupby('mode'):
        f,ax=plt.subplots(figsize=(12,5)); bars(ax,z,'action','fraction'); ax.tick_params(axis='x',rotation=45); save(f,'04A_action_frequency_'+mode)
def sequences():
    for k in [2,3]:
        d=csv(f'04_policy_analysis/{k}_action_sequence_frequencies.csv')
        for (mode,policy),z in d.groupby(['mode','policy']):
            z=z.nlargest(10,'count').iloc[::-1]; f,ax=plt.subplots(figsize=(9,5)); ax.barh(z.sequence,z['count'],color=colors.get(policy)); ax.set(xlabel='Episodes',title=f'{mode}: {policy}, {k} actions'); save(f,f'04B_sequences_{k}_{mode}_{policy}')
def trajectories():
    d=csv('04_policy_analysis/step_level_actions.csv'); ep=csv('04_policy_analysis/episode_trajectories.csv'); keys=['mode','policy','seed','start_id']; horizon=int(d.step.max())+1
    # Carry terminal distance forward after STOP to avoid survivor-only means.
    steps=d.pivot_table(index=keys,columns='step',values='distance_after',aggfunc='first').reindex(columns=range(horizon)); steps=steps.ffill(axis=1); init=ep.set_index(keys).initial_distance.reindex(steps.index); steps.insert(0,-1,init); long=steps.reset_index().melt(id_vars=keys,var_name='step',value_name='distance'); long['step']=long.step.astype(int)+1
    f,axs=plt.subplots(1,long['mode'].nunique(),figsize=(12,4),squeeze=False)
    for ax,(mode,z) in zip(axs.flat,long.groupby('mode')):
        for policy,v in z.groupby('policy'):
            q=v.groupby('step').distance.mean(); ax.plot(q.index,q.values,marker='o',label=policy,color=colors.get(policy))
        ax.set(xlabel='Decision step',ylabel='Mean scaled distance',title=mode); ax.legend(frameon=False)
    save(f,'04C_cellular_trajectories')
def agreement():
    d=csv('04_policy_analysis/policy_agreement_summary.csv'); f,ax=plt.subplots(figsize=(7,4)); d.set_index('mode')[['first_action_same','full_sequence_same']].plot.bar(ax=ax,rot=0); ax.set(ylabel='Fraction of episodes',ylim=(0,1),title='DQN–greedy agreement'); save(f,'04D_policy_agreement')
def lengths():
    d=csv('04_policy_analysis/reward_by_episode_length.csv'); f,axs=plt.subplots(1,d['mode'].nunique(),figsize=(12,4),squeeze=False)
    for ax,(mode,z) in zip(axs.flat,d.groupby('mode')):
        for p,v in z.groupby('policy'): ax.plot(v.actions,v.mean_reward,marker='o',label=p,color=colors.get(p))
        ax.set(xlabel='Perturbations',ylabel='Mean reward',title=mode); ax.legend(frameon=False)
    save(f,'04E_reward_by_length')
def order():
    d=csv('05_sensitivity_analysis/pair_order_comparison.csv'); f,ax=plt.subplots(figsize=(7,5)); groups=list(d['mode'].unique()); ax.boxplot([d.loc[d['mode']==m,'absolute_final_distance_difference'].dropna() for m in groups],showfliers=False); ax.set_xticks(range(1,len(groups)+1),groups); ax.set(ylabel='|distance(A→B) − distance(B→A)|',title='Perturbation ordering effects'); save(f,'05A_order_effects')
def repetition():
    d=csv('05_sensitivity_analysis/repeat_rule_policy_episodes.csv'); d=d.groupby(['mode','repeat_rule','policy','seed'],as_index=False).agg(reward=('reward','mean'),final_distance=('final_distance','mean'),actions=('actions','mean'))
    for mode,z in d.groupby('mode'):
        f,axs=plt.subplots(1,3,figsize=(15,4));
        for ax,y in zip(axs,['reward','final_distance','actions']): bars(ax,z,'repeat_rule',y)
        save(f,'05B_repetition_'+mode)
def planning():
    d=csv('05_sensitivity_analysis/planning_benchmarks.csv'); r=csv('05_sensitivity_analysis/repeat_rule_policy_episodes.csv'); r=r.groupby(['mode','repeat_rule','policy','start_id'],as_index=False).reward.mean().rename(columns={'policy':'method'}); d=pd.concat([d,r],ignore_index=True)
    for mode,z in d.groupby('mode'):
        q=z.groupby(['repeat_rule','method']).reward.mean().unstack(); f,ax=plt.subplots(figsize=(11,5)); q.plot.bar(ax=ax,rot=0); ax.set(ylabel='Mean deterministic reward',title=mode+' planning and policies'); ax.legend(frameon=False,fontsize=8); save(f,'05C_planning_'+mode)
def delayed():
    if not a.delayed: raise ValueError('Supply --delayed CSV; delayed implementation/results were not supplied')
    d=csv(a.delayed); required={'interaction_strength','policy','mean_reward','mean_final_distance','mean_actions'}
    if not required.issubset(d): raise ValueError('Missing columns: '+str(required-set(d)))
    if 'dataset' not in d: d['dataset']='dataset'
    for name,z in d.groupby('dataset'):
        safe=''.join(c if c.isalnum() else '_' for c in str(name)); f,axs=plt.subplots(1,3,figsize=(14,4))
        for ax,y in zip(axs,['mean_reward','mean_final_distance','mean_actions']):
            for p,v in z.groupby('policy'):
                q=v.groupby('interaction_strength')[y].mean().sort_index(); ax.plot(q.index,q.values,marker='o',label=p,color=colors.get(p))
            ax.set(xlabel='Interaction strength',ylabel=y.replace('_',' ')); ax.legend(frameon=False)
        save(f,'06A_delayed_'+safe)
        q=z.groupby(['interaction_strength','policy']).mean_reward.mean().unstack().sort_index();
        if {'dqn','greedy'}.issubset(q):
            f,ax=plt.subplots(figsize=(7,4)); gain=100*(q.dqn-q.greedy)/q.greedy.where(q.greedy>0); ax.plot(gain.index,gain.values,marker='o'); ax.axhline(0,color='gray',lw=1); ax.set(xlabel='Interaction strength',ylabel='DQN reward improvement (%)',title='Relative gain (positive greedy baseline only)'); save(f,'06B_delayed_gain_'+safe)
def cross_context():
    # Each context is plotted separately; independently fitted PCA spaces and
    # simulator rewards are not assumed to have identical biological meaning.
    import shutil
    for folder in sorted((root/'cross_context').glob('*_training')):
        rel=folder.relative_to(root)
        tag=folder.name.removesuffix('_training')
        def performance():
            d=csv(rel/'policy_summary_bootstrap.csv')
            metrics=['reward','final_distance','actions']
            modes=list(d['mode'].unique())
            f,axs=plt.subplots(len(modes),3,figsize=(13,3.5*len(modes)),squeeze=False)
            for i,mode in enumerate(modes):
                for ax,metric in zip(axs[i],metrics):
                    z=d[(d['mode']==mode)&(d.metric==metric)]
                    for p,v in z.groupby('policy'):
                        v=v.sort_values('strength'); x=v.strength.to_numpy(float); y=v['mean'].to_numpy(float)
                        ax.plot(x,y,marker='o',label=p,color=colors.get(p)); ax.vlines(x,v.ci_low,v.ci_high,color=colors.get(p),alpha=.8)
                    ax.set(title=mode.replace('_',' '),xlabel='Interaction strength',ylabel=metric.replace('_',' ')); ax.legend(frameon=False,fontsize=8)
            f.suptitle(tag+' — simulated policy performance (reported bootstrap intervals)'); save(f,'07A_'+tag+'_performance')
        def paired():
            d=csv(rel/'paired_reward_differences.csv'); d=d[d.contrast=='dqn-greedy']
            if d.empty: raise ValueError('No dqn-greedy contrast')
            f,ax=plt.subplots(figsize=(8,5))
            for mode,v in d.groupby('mode'):
                v=v.sort_values('strength'); x=v.strength.to_numpy(float); ax.plot(x,v.mean_difference,marker='o',label=mode); ax.vlines(x,v.ci_low,v.ci_high)
            ax.axhline(0,color='gray',ls='--'); ax.set(xlabel='Interaction strength',ylabel='Paired reward difference (DQN − greedy)',title=tag+' — reported bootstrap intervals'); ax.legend(frameon=False); save(f,'07B_'+tag+'_paired_reward')
        def gain():
            d=csv(rel/'policy_summary_bootstrap.csv'); d=d[(d.metric=='reward')&(d['mode']=='delayed_interaction')]
            q=d.pivot_table(index='strength',columns='policy',values='mean').sort_index(); q=q[q.greedy>0]
            if q.empty: raise ValueError('No positive greedy baseline')
            g=100*(q.dqn-q.greedy)/q.greedy
            f,ax=plt.subplots(figsize=(7,4)); ax.plot(g.index,g.values,marker='o',color=colors['dqn']); ax.axhline(0,color='gray',ls='--'); ax.set(xlabel='Interaction strength',ylabel='Relative mean reward gain (%)',title=tag+' — delayed interactions');
            for x,y in g.items(): ax.annotate(f'{y:.1f}%',(x,y),xytext=(0,8),textcoords='offset points',ha='center')
            save(f,'07C_'+tag+'_delayed_gain')
        def planner():
            d=csv(rel/'planning_summary.csv'); d['condition']=d['mode'].str.replace('_',' ')+' / '+d.strength.astype(str)
            f,ax=plt.subplots(figsize=(12,5)); d.set_index('condition')[['greedy','dqn','exact_h3','beam_h5']].plot.bar(ax=ax,rot=25); ax.set(ylabel='Mean deterministic reward',title=tag+' — planning benchmarks (different horizons)'); ax.legend(frameon=False); save(f,'07D_'+tag+'_planning')
        def seq():
            d=csv(rel/'sequence_preferences.csv')
            for (mode,strength,policy),v in d.groupby(['mode','strength','policy']):
                v=v.nlargest(10,'size').iloc[::-1]; f,ax=plt.subplots(figsize=(8,5)); ax.barh(v.sequence.astype(str),v['size'],color=colors.get(policy)); ax.set(xlabel='Episodes',title=f'{tag}: {mode}, {strength}, {policy}',ylabel='Action ID sequence'); save(f,f'07E_{tag}_{mode}_{strength}_{policy}')
        for n,fn in [('performance',performance),('paired',paired),('gain',gain),('planner',planner),('sequences',seq)]: run(tag+' '+n,fn)
    # Preserve earlier figures, including ADIPO PCA and experimental-design QC.
    for dirname in ['MSC_Aging_Analysis','MSC_RL_Results','cross_context/ADIPO']:
        source=root/dirname
        if not source.is_dir(): continue
        dest=out/'existing_figures'/dirname; dest.mkdir(parents=True,exist_ok=True)
        for p in source.iterdir():
            if p.suffix.lower() in {'.pdf','.png','.svg'}:
                shutil.copy2(p,dest/p.name); log.append('COPIED '+str(p.relative_to(root)))

for name,fn in [('volcano',volcano),('batch',batch),('signature',signatures),('enrichment',enrichment),('PCA',pca),('actions',actions),('baseline',baseline),('frequencies',frequencies),('sequences',sequences),('trajectories',trajectories),('agreement',agreement),('lengths',lengths),('order',order),('repetition',repetition),('planning',planning)]: run(name,fn)
if a.delayed: run('custom delayed',delayed)
run('cross-context',cross_context)
(out/'figure_manifest.txt').write_text('\n'.join(log)+'\n')
print('Figures and manifest:',out.resolve())
