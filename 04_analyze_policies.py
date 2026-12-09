#!/usr/bin/env python3
"""Trajectory analysis and deterministic planning benchmark for 03_train_evaluate_dqn.py.
Run beside the original 03_train_evaluate_dqn.py and existing 02_build_aging_state/.
"""
import argparse, importlib.util, itertools, math
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch


HERE = Path(__file__).resolve().parent


def load_module(path):
    # Dynamically import reinforcement learning script to reuse CellEnv, QNet clases to keep the same environment and NN definitions
    spec = importlib.util.spec_from_file_location('msc_dqn_original', str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def choose(policy, obs, env, dqn, rng):
    # choose policy action selection
    if policy == 'random':
        return int(rng.integers(env.action_space.n))
    if policy == 'greedy':
        d = [np.linalg.norm(env.s + env.move(env.s, j) - env.target) / env.scale + env.cost
             for j in range(len(env.deltas))]
        now = np.linalg.norm(env.s - env.target) / env.scale
        return int(np.argmin(d)) if min(d) < now else len(env.deltas)
    with torch.no_grad():
        return int(torch.argmax(dqn(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))).item())

def rollout(mod, starts, young, deltas, mode, seed, i, policy, dqn, noise, horizon, cost, names):
    env = mod.CellEnv(starts, young, deltas, mode=mode, horizon=horizon, noise=noise,
                      cost=cost, seed=seed)
    # Execute a complete simulate episode and record step level and episode level information

    # Match original evaluation's RNG seed for per-start comparisons.
    env.rng = np.random.default_rng(seed + 100003 * i)
    obs, _ = env.reset(options={'start_index': i})
    action_rng = env.rng
    trace, total = [], 0.0
    first_state = env.s.copy()
    initial_distance = float(np.linalg.norm(first_state - env.target) / env.scale)

    # execute the episode
    while True:
        a = choose(policy, obs, env, dqn, action_rng)
        before = env.s.copy()
        obs, r, terminated, truncated, info = env.step(a)
        trace.append({'step':len(trace), 'action_id':a,
                      'action':names[a] if a < len(names) else 'STOP',
                      'reward_step':r, 'distance_before':float(np.linalg.norm(before-env.target)/env.scale),
                      'distance_after':info['distance']})
        total += r
        if terminated or truncated: break
    # return trajectory and episode-level summary
    return trace, {'seed':seed,'mode':mode,'policy':policy,'start_id':i,
                   'reward':total,'initial_distance':initial_distance,
                   'final_distance':info['distance'],
                   'actions':sum(x['action']!='STOP' for x in trace),
                   'stopped':bool(trace[-1]['action']=='STOP'),
                   'sequence':' > '.join(x['action'] for x in trace),
                   'perturbation_sequence':' > '.join(x['action'] for x in trace if x['action']!='STOP') or '(none)'}

def deterministic_eval(mod, starts, young, deltas, mode, seed, i, policy, q, horizon, cost):
    # evaluate policy in determinisitic environment. DQN is not retrained
    env=mod.CellEnv(starts,young,deltas,mode=mode,noise=0,cost=cost,horizon=horizon,seed=seed)
    obs,_=env.reset(options={'start_index':i}); total=0; acts=[]
    while True:
        a=choose(policy,obs,env,q,env.rng)
        obs,r,done,trunc,info=env.step(a)
        total+=r;acts.append(a)
        if done or trunc:break
    return total,float(info['distance']),acts

def plan_beam(mod, starts, young, deltas, mode, i, horizon, cost, width):
    """Search for high-reward perturbation sequences using determinitsitc beam search. Beam search is used to 
    consider multiple possible action sequences and their future outcomes"""
    env=mod.CellEnv(starts,young,deltas,mode=mode,noise=0,cost=cost,horizon=horizon,seed=0)
    env.reset(options={'start_index':i})
    initial=env.s.copy(); target=env.target.copy(); scale=env.scale
    # An undiscounted telescoping return equals start_distance - final_distance - cost*#actions.
    def dist(s):return float(np.linalg.norm(s-target)/scale)
        # calculate normalized euclidean distance between state s and young reference centroid
    best=(0.0, dist(initial), tuple()) # STOP immediately
    beam=[(initial,tuple())]
    for depth in range(1,horizon+1):
        cand=[]
        for state, seq in beam:
            for a in range(len(deltas)):
                nxt=state+env.move(state,a)
                s=seq+(a,)
                d=dist(nxt)
                rew=dist(initial)-d-cost*len(s)
                if rew>best[0]+1e-12:best=(rew,d,s)
                cand.append((nxt,s, d+cost*len(s)))
        if not cand:break
        if depth<=3 and len(cand)<=width:
            beam=[(s,seq) for s,seq,_ in cand]
        else:
            cand.sort(key=lambda x:x[2]);beam=[(s,seq) for s,seq,_ in cand[:width]]
    return best

def save_bar(series, name, xlabel, output, top=20):
    # generate barplot displaying most frequently selected actions or perturbation sequences
    x=series.head(top).iloc[::-1]
    if x.empty:return
    fig,ax=plt.subplots(figsize=(10,max(4,.38*len(x)+1.4)))
    ax.barh(x.index.astype(str),x.values)
    ax.set_xlabel(xlabel);ax.set_title(name);fig.tight_layout();fig.savefig(output);plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--original-script',default='03_train_evaluate_dqn.py')
    ap.add_argument('--state-dir',default='02_aging_state')
    ap.add_argument('--models-dir',default='03_rl_results')
    ap.add_argument('--out',default='04_policy_analysis')
    ap.add_argument('--seeds',type=int,default=3)
    ap.add_argument('--noise',type=float,default=.1)
    ap.add_argument('--horizon',type=int,default=5)
    ap.add_argument('--cost',type=float,default=.05)
    ap.add_argument('--beam-width',type=int,default=150)
    ap.add_argument('--oracle-starts',type=int,default=50,help='Number of held-out states for planning benchmark; 0 means all')
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    original=Path(args.original_script)
    if not original.exists() and (HERE/original).exists():original=HERE/original
    if not original.exists():raise FileNotFoundError('Original script missing. Put 04 script next to 03_train_evaluate_dqn.py')
    mod=load_module(original)
    base=Path(args.state_dir);models=Path(args.models_dir)
    df=pd.read_csv(base/'cell_states.csv'); model=np.load(base/'state_model.npz');action_data=np.load(base/'actions.npz')
    pc=sorted((c for c in df if c.startswith('PC') and c[2:].isdigit()),key=lambda s:int(s[2:]))
    test=df[(df.age=='Aged')&(df.combination_short=='NT')&(df.split=='test')][pc].to_numpy(dtype=np.float32)
    young=model['young']; deltas=action_data['deltas'].astype(np.float32)
    names=[str(s) for s in action_data['actions']]
    if not len(test):raise ValueError('No held-out Aged NT cells found')
    rows=[]; steps=[]; seq2=[];seq3=[];agreements=[]; oracle_rows=[]
    # reconstruct policy trajectories
    for mode in ['additive','state_dependent']:
        for seed in range(args.seeds):
            p=models/f'dqn_{mode}_seed{seed}.pt'
            if not p.exists():raise FileNotFoundError(f'Missing saved DQN weights: {p}')
            q=mod.QNet(test.shape[1]+1,len(names)+1)
            q.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));q.eval()
            traces={}
            for i in range(len(test)):
                for policy in ['random','greedy','dqn']:
                    tr,row=rollout(mod,test,young,deltas,mode,seed,i,policy,q,args.noise,args.horizon,args.cost,names)
                    rows.append(row)
                    for x in tr:steps.append({'seed':seed,'mode':mode,'policy':policy,'start_id':i,**x})
                    a=[x['action'] for x in tr if x['action']!='STOP']
                    if len(a)==2:seq2.append({**{k:row[k] for k in ['seed','mode','policy','start_id']},'sequence':' > '.join(a)})
                    if len(a)==3:seq3.append({**{k:row[k] for k in ['seed','mode','policy','start_id']},'sequence':' > '.join(a)})
                    traces[policy]=tr
                g=traces['greedy']; d=traces['dqn']
                identical_prefix=0
                for ga,da in zip(g,d):
                    if ga['action_id']!=da['action_id']:break
                    identical_prefix+=1
                agreements.append({'mode':mode,'seed':seed,'start_id':i,
                    'first_action_same':g[0]['action_id']==d[0]['action_id'],
                    'full_sequence_same':[x['action_id'] for x in g]==[x['action_id'] for x in d],
                    'matching_prefix_length':identical_prefix,
                    'greedy_initial_action':g[0]['action'],
                    'dqn_initial_action':d[0]['action']})
            print(mode,seed,'completed',len(test),'held-out starts',flush=True)
            if seed==0:
                n=len(test) if args.oracle_starts==0 else min(args.oracle_starts,len(test))
                for i in range(n):
                    best_reward,best_distance,best_actions=plan_beam(mod,test,young,deltas,mode,i,args.horizon,args.cost,args.beam_width)
                    g_reward,g_distance,g_actions=deterministic_eval(mod,test,young,deltas,mode,seed,i,'greedy',q,args.horizon,args.cost)
                    q_reward,q_distance,q_actions=deterministic_eval(mod,test,young,deltas,mode,seed,i,'dqn',q,args.horizon,args.cost)
                    oracle_rows.append({'mode':mode,'seed':seed,'start_id':i,'planner':'beam_search_not_oracle',
                        'planner_reward':best_reward,'planner_final_distance':best_distance,
                        'planner_sequence':' > '.join(names[a] for a in best_actions) or 'STOP',
                        'greedy_reward_noiseless':g_reward,'greedy_final_distance_noiseless':g_distance,
                        'dqn_reward_noiseless':q_reward,'dqn_final_distance_noiseless':q_distance,
                        'planner_minus_greedy':best_reward-g_reward,
                        'planner_minus_dqn':best_reward-q_reward})
    ep=pd.DataFrame(rows); st=pd.DataFrame(steps);ag=pd.DataFrame(agreements)
    ep.to_csv(out/'episode_trajectories.csv',index=False)
    st.to_csv(out/'step_level_actions.csv',index=False)
    ag.to_csv(out/'policy_agreement.csv',index=False)
    for k,rows_ in [(2,seq2),(3,seq3)]:
        t=pd.DataFrame(rows_,columns=['seed','mode','policy','start_id','sequence'])
        t.to_csv(out/f'exactly_{k}_action_sequences.csv',index=False)
        if not t.empty:t.groupby(['mode','policy','sequence']).size().reset_index(name='count').sort_values('count',ascending=False).to_csv(out/f'{k}_action_sequence_frequencies.csv',index=False)
    freq=st.groupby(['mode','policy','action']).size().reset_index(name='selections')
    freq.to_csv(out/'action_frequencies.csv',index=False)
    summary=ep.groupby(['mode','policy','actions']).agg(n=('reward','size'),mean_reward=('reward','mean'),median_reward=('reward','median'),mean_final_distance=('final_distance','mean')).reset_index()
    summary.to_csv(out/'reward_by_episode_length.csv',index=False)
    ag.groupby('mode')[['first_action_same','full_sequence_same','matching_prefix_length']].mean().to_csv(out/'policy_agreement_summary.csv')
    oracle=pd.DataFrame(oracle_rows);oracle.to_csv(out/'beam_planning_comparison.csv',index=False)
    for mode in ['additive','state_dependent']:
        for policy in ['random','greedy','dqn']:
            sub=freq[(freq['mode']==mode)&(freq.policy==policy)].set_index('action')['selections'].sort_values(ascending=False)
            save_bar(sub,f'{mode} — {policy}: actions selected','Number of selections',out/f'action_frequency_{mode}_{policy}.pdf')
            for k in [2,3]:
                subseq=pd.DataFrame(seq2 if k==2 else seq3)
                if not subseq.empty:
                    sub2=subseq[(subseq['mode']==mode)&(subseq.policy==policy)]['sequence'].value_counts()
                    save_bar(sub2,f'{mode} — {policy}: exactly {k} actions','Episodes',out/f'sequences_{k}_{mode}_{policy}.pdf',top=15)
    for mode in ['additive','state_dependent']:
        fig,ax=plt.subplots(figsize=(8,5))
        sub=summary[summary['mode']==mode]
        for policy in ['random','greedy','dqn']:
            v=sub[sub.policy==policy]
            ax.plot(v.actions,v.mean_reward,marker='o',label=policy)
        ax.set(xlabel='Number of non-STOP perturbations',ylabel='Mean cumulative reward',title=f'{mode}: reward by episode length')
        ax.legend();fig.tight_layout();fig.savefig(out/f'reward_by_length_{mode}.pdf');plt.close(fig)
    if not oracle.empty:
        oracle.groupby('mode')[['planner_reward','greedy_reward_noiseless','dqn_reward_noiseless','planner_minus_greedy','planner_minus_dqn']].mean().to_csv(out/'planning_summary.csv')
    (out/'INTERPRETATION_NOTES.txt').write_text(
        'The planning benchmark is deterministic (noise=0), and is compared to noiseless greedy and DQN.\n'
        'It uses exact enumeration only when the beam width retains all candidates; with default width 150, it is approximate and NOT a provable oracle.\n'
        'If using horizon 3, set --beam-width 5000 for exhaustive sequences; with horizon 5 exhaustive enumeration is costly.\n'
        'DQN weights are reused from 03; no retraining occurs.\n'
        'Episodic noise is matched to the original per-policy evaluation RNG initialization, but action counts can shift consumed RNG calls.\n'
        'Policy agreement compares actions from the same initial state, plus the full independently visited sequences.\n'
        'Reward-by-length is a descriptive association, not causal evidence that longer sequences are better.\n'
        'All transitions are simulated, with no measured sequential perturbation data.\n')
    print('Saved',out.resolve(), 'episodes',len(ep),'step records',len(st),'planning states',len(oracle))

if __name__=='__main__':main()
