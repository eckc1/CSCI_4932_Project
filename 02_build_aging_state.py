#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 """Train-only aging-gene PCA and batch-stratified mean perturbation vectors."""
 p=argparse.ArgumentParser()
 p.add_argument('--input',default='GSE176206_msc_screen.h5ad');p.add_argument('--analysis',default='01_signature');p.add_argument('--out',default='02_aging_state')
 p.add_argument('--expression',required=True,choices=['counts','log1p']);p.add_argument('--signature',default='signature_fdr0p05_fc0p25.csv');p.add_argument('--pcs',type=int,default=10)
 args=p.parse_args(); out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
 a=sc.read_h5ad(args.input);a.var_names_make_unique()

 # standardize metadata formatting
 for col in ['age','batch','combination_short']:a.obs[col]=a.obs[col].astype(str).str.strip()
 split=pd.read_csv(Path(args.analysis)/'cell_split.csv').set_index('cell_id').loc[a.obs_names,'split']
 # import aging associated genes
 genes=pd.read_csv(Path(args.analysis)/args.signature).gene.astype(str).tolist(); genes=[g for g in genes if g in a.var_names]

 # make sure enough genes are available to construct principal components
 if len(genes)<args.pcs+1:raise ValueError('Signature has too few genes for requested PCs')
 a=a[:,genes].copy()

 if args.expression=='counts':
  #  Reload full matrix and normalize using all genes
  full=sc.read_h5ad(args.input);full.var_names_make_unique()
  if sparse.issparse(full.X): full.X=full.X.astype('float32')
  else:full.X=np.asarray(full.X,dtype='float32')
  sc.pp.normalize_total(full,target_sum=1e4);sc.pp.log1p(full)
  a=full[:,genes].copy();del full

# construct feature matrix using a dense NumPy array
 X=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
 X=np.asarray(X,dtype='float32')
 if not np.isfinite(X).all(): raise ValueError('nonfinite expression')

 # identify non-trageting control cells 
 nt=(a.obs.combination_short=='NT').to_numpy();train=(split.to_numpy()=='train'); ctrl=train&nt
 # standardixe gene expression to prevent highly variable genes from dominating
 scaler=StandardScaler();Xtrain=scaler.fit_transform(X[ctrl])
 # calculate PCA
 pca=PCA(n_components=args.pcs,random_state=42).fit(Xtrain)
 Z=pca.transform(scaler.transform(X)).astype('float32')
 cols=[f'PC{i+1}' for i in range(args.pcs)]
 dat=a.obs[['age','batch','combination_short']].copy();dat['split']=split.values
 # Append principal components
 for j,c in enumerate(cols):dat[c]=Z[:,j]
 dat.index.name='cell_id';dat.to_csv(out/'cell_states.csv')

 # define young and aged reference states
 young=Z[ctrl&(a.obs.age.to_numpy()=='Young')].mean(axis=0)
 aged=Z[ctrl&(a.obs.age.to_numpy()=='Aged')].mean(axis=0)

 # save out cellular states
 np.savez_compressed(out/'state_model.npz',genes=np.array(genes),mean=scaler.mean_,scale=scaler.scale_,components=pca.components_,young=young,aged=aged,variance=pca.explained_variance_ratio_)
 # Training-only batch-stratified action deltas vs batch-matched aged NT.
 batches=sorted(a.obs.batch.unique());actions=sorted(set(a.obs.combination_short)-{'NT'})
 delta=[];disagreement=[];rows=[]

 # estimate perturbation response vectors using aged tretaed cells relative to aged non-targeting controls from the same batch
 for action in actions:
  effects=[];counts=[]
  for b in batches:
   base=ctrl&(a.obs.batch.to_numpy()==b)&(a.obs.age.to_numpy()=='Aged')
   tr=train&(a.obs.batch.to_numpy()==b)&(a.obs.age.to_numpy()=='Aged')&(a.obs.combination_short.to_numpy()==action)
   if base.sum()<5 or tr.sum()<5:continue
   # calculate perturbation displacement vectors
   d=Z[tr].mean(0)-Z[base].mean(0)
   effects.append(d);counts.append(tr.sum()); rows.append({'action':action,'batch':b,'n_treated':int(tr.sum()),'n_control':int(base.sum()),'vector_norm':float(np.linalg.norm(d))})

  #require valid perturbation effect estimate from every batch
  if len(effects)!=len(batches):raise ValueError(f'Insufficient age+batch controls for action {action}')
  delta.append(np.mean(effects,axis=0)) # equal weight per batch, not cells
  disagreement.append(np.std(effects,axis=0,ddof=1) if len(effects)>1 else np.zeros(args.pcs))
 # export perturbation action space and save estimated action effects for the simulated RL environment later on
 np.savez_compressed(out/'actions.npz',actions=np.array(actions),deltas=np.asarray(delta),batch_sd=np.asarray(disagreement))
 pd.DataFrame(rows).to_csv(out/'action_batch_diagnostics.csv',index=False)
 pd.DataFrame({'action':actions,'distance_mean_delta_to_young':[np.linalg.norm(aged+d-young) for d in delta],'batch_difference_norm':[np.linalg.norm(v) for v in disagreement]}).to_csv(out/'action_summary.csv',index=False)
 
 plt.figure(figsize=(8,6))
 # visualize PCA
 for age,color in [('Young','tab:blue'),('Aged','tab:red')]:
  m=nt&(a.obs.age.to_numpy()==age)
  plt.scatter(Z[m,0],Z[m,1],s=5,alpha=.3,label=f'{age} NT',color=color)
 plt.xlabel('Aging-signature PC1');plt.ylabel('Aging-signature PC2');plt.legend();plt.tight_layout();plt.savefig(out/'aging_state_PCA.pdf');plt.close()
 (out/'limitations.txt').write_text('PCA and scaler fitted on TRAIN UNTREATED controls only. Action displacement estimates are observational mean contrasts, not measured sequences.\nAction effects estimated from training-aged treated cells vs matched training-aged untreated controls within each batch.\nGene signature itself is discovered only on training untreated controls. No biological replicate uncertainty is estimated.\n')
 print('Saved',out,'cells',len(dat),'genes',len(genes),'actions',len(actions))
if __name__=='__main__':main()
