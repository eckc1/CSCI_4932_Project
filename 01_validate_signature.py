#!/usr/bin/env python3

import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, scanpy as sc
from scipy.stats import hypergeom
from scipy import sparse
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save_de(a, grouping='age'):
    # Perform a Wilcoxon rank-sum test for each gene.
    # Young cells serve as the reference population.
    sc.tl.rank_genes_groups(a,groupby=grouping,groups=['Aged'],reference='Young',method='wilcoxon',use_raw=False)
    
    return sc.get.rank_genes_groups_df(a,group='Aged').rename(columns={'names':'gene','logfoldchanges':'log2fc','pvals_adj':'fdr'})

def main():
    """Perform differential gene expression analysis comparing aged cells against young cells."""
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='GSE176206_msc_screen.h5ad')
    p.add_argument('--out',default='01_signature')
    # add preprocessing flag to avoid re-normalizing processed data
    p.add_argument('--expression',choices=['counts','log1p'],required=True,help='Confirm X provenance; do not guess')
    # identify biological replicates
    p.add_argument('--replicate-col',default=None,help='True independently sampled biological replicate ID, if known')
    p.add_argument('--gmt',default=None,help='Optional mouse-compatible GMT gene-set file')
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args(); out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
    # load single cell expression matrix and metadata
    a=sc.read_h5ad(args.input); a.var_names_make_unique()

    # Verify metadata
    for col in ['age','batch','combination_short']:
        if col not in a.obs: raise ValueError(f'Missing {col}')
        a.obs[col]=a.obs[col].astype(str).str.strip()
    obs=a.obs

    # Identify any design imbalances or missing experimental conditions, calculate cell counts
    c=obs.groupby(['batch','age','combination_short'],observed=True).size().rename('n_cells').reset_index()
    c.to_csv(out/'design_counts.csv',index=False)
    candidate=[v for v in obs.columns if any(k in v.lower() for k in ('animal','mouse','donor','replicate','sample','subject'))]
    warnings=[f'Metadata columns: {list(obs.columns)}',f'Potential replicate columns: {candidate}', 'Batch identifiers are not necessarily independent biological replicates.', 'Single-cell Wilcoxon significance may be pseudoreplicated.', 'Aging signatures are exploratory until validated with independent biological replicates.']

    # document when replicate-level analysis is not possible
    if args.replicate_col is None: warnings.append('No biological replicate ID provided: replicate-level DE is NOT performed.')
    if args.replicate_col is not None and args.replicate_col not in obs: raise ValueError('replicate column missing')
    
    # normalize expression matrix if input is raw counts
    if args.expression=='counts':
        if sparse.issparse(a.X): a.X=a.X.astype(np.float32)
        else: a.X=np.asarray(a.X,dtype=np.float32)
            # normalize each cell to 10,000 counts to reduce sequencing depth differences
        sc.pp.normalize_total(a,target_sum=1e4); sc.pp.log1p(a)
    elif (a.X[:100].data.min() if sparse.issparse(a.X) and a.X[:100].nnz else np.asarray(a.X[:100]).min()) < 0:
        raise ValueError('Negative X values: cannot assume log1p expression')

    # Identify non-targeting control cells for baseline transciptional differences 
    # between aged and healthy wihtout perturbation effects

    controls=a.obs['combination_short'].eq('NT')
    nt=a[controls].copy()
    if set(nt.obs.age)!= {'Young','Aged'}: raise ValueError('Need Young/Aged NT')
    # Prevent leakage: age signature and PCA are fit on training controls only.
    rng=np.random.default_rng(args.seed)
    split=pd.Series('train',index=a.obs_names,dtype=object)

    # stratify the control-cell split by batch and age
    for (batch,age),sub in nt.obs.groupby(['batch','age'],observed=True):
        ids=sub.index.to_numpy(); n=max(1,int(np.ceil(len(ids)*.2)))
        if n>=len(ids): raise ValueError('Too few controls for holdout split')
        split.loc[rng.choice(ids,size=n,replace=False)]='test'
    # save cell assignments
    pd.DataFrame({'cell_id':a.obs_names,'split':split.values}).to_csv(out/'cell_split.csv',index=False)
    # retain training non-targeting control cells for aging signature discovery
    train_nt=nt[split.loc[nt.obs_names].eq('train').to_numpy()].copy()

    # Identify transcriptional features
    de=save_de(train_nt); de.to_csv(out/'train_cell_level_DE.csv',index=False)
    by=[]
    for b in sorted(train_nt.obs.batch.unique()):
        sub=train_nt[train_nt.obs.batch.eq(b)].copy()
        # batch-specific differential expression
        z=save_de(sub)[['gene','log2fc','fdr']].rename(columns={'log2fc':f'log2fc_batch_{b}','fdr':f'fdr_batch_{b}'})
        by.append(z)
    joined=de.copy()
    for z in by: joined=joined.merge(z,on='gene',how='left')
    batch_cols=[v for v in joined if v.startswith('log2fc_batch_')]
    # combined DE results into one table
    joined['consistent_direction']=np.logical_and.reduce([np.sign(joined['log2fc'])==np.sign(joined[v]) for v in batch_cols])
    joined.to_csv(out/'batch_aware_DE.csv',index=False)
    # Multiple signature thresholds, no downstream outcome optimization.
    configs=[(.01,.25),(.05,.25),(.05,.5),(.10,.25)]
    rows=[]
    # select genes passing FDR cutoffs
    for fdr,fc in configs:
        genes=joined.loc[(joined.fdr<fdr)&(joined.log2fc.abs()>=fc)&joined.consistent_direction,'gene'].tolist()
        name=f'fdr{fdr:g}_fc{fc:g}'.replace('.','p')
        pd.Series(genes,name='gene').to_csv(out/f'signature_{name}.csv',index=False)
        rows.append({'signature':name,'fdr_cutoff':fdr,'abs_log2fc_cutoff':fc,'n_genes':len(genes)})
    pd.DataFrame(rows).to_csv(out/'signature_sensitivity.csv',index=False)
    # Show 2-batch direction disagreement
    tab=joined.head(100).copy()
    fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(joined[batch_cols[0]],joined[batch_cols[1]],s=4,alpha=.3)
    ax.axhline(0,color='gray',lw=.7); ax.axvline(0,color='gray',lw=.7)
    ax.set(xlabel=batch_cols[0],ylabel=batch_cols[1],title='Age logFC across experimental batches')
    fig.tight_layout(); fig.savefig(out/'batch_age_logFC.pdf'); plt.close(fig)
    if args.replicate_col:
        col=args.replicate_col
        groups=train_nt.obs.groupby([col,'age','batch'],observed=True).size().rename('n_cells').reset_index()
        groups.to_csv(out/'replicate_counts.csv',index=False)
        if train_nt.obs.groupby(col,observed=True).age.nunique().max()>1:
            warnings.append('Same replicate ID has both ages; verify replicate labels and design.')
        # pseudobulk sum of raw counts is necessary for proper replicate-level DE;
        # log-normalized X cannot be summed as counts.
        warnings.append('Replicate IDs were found but a valid pseudobulk count-based DE test is NOT done: use raw counts with sample-level DESeq2/edgeR and design ~ batch + age, provided design has adequate replication.')
    # ORA on top of primary signature
    sig=pd.read_csv(out/'signature_fdr0p05_fc0p25.csv').gene.astype(str).tolist()
    if args.gmt:
        sets={}
        for line in open(args.gmt):
            fields=line.rstrip('\n').split('\t')
            if len(fields)>=3: sets[fields[0]]=set(fields[2:])
        background=set(a.var_names.astype(str)); hits=set(sig)&background; N=len(background); n=len(hits)
        enrichment=[]
        for name,genes in sets.items():
            gene_set=genes&background; K=len(gene_set); k=len(hits&gene_set)
            if K<5 or k<2: continue
            enrichment.append((name,K,k,hypergeom.sf(k-1,N,K,n),';'.join(sorted(hits&gene_set))))
        ora=pd.DataFrame(enrichment,columns=['pathway','set_size','overlap','p_value','overlapping_genes'])
        if len(ora):
            from statsmodels.stats.multitest import multipletests
            ora['fdr']=multipletests(ora.p_value,method='fdr_bh')[1]
            ora.sort_values('fdr').to_csv(out/'pathway_ORA.csv',index=False)
        else: warnings.append('No GMT sets with at least two overlapping genes; check mouse gene symbols.')
    else: warnings.append('Pathway analysis skipped; supply --gmt mouse-compatible.gmt to perform ORA.')
    (out/'limitations.txt').write_text('\n'.join(warnings)+'\n')
    (out/'run_config.json').write_text(json.dumps(vars(args),indent=2))
    print('Done:',out,'primary signature genes:',len(sig));print('\n'.join(warnings))
if __name__=='__main__':main()
