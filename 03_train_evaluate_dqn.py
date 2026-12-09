#!/usr/bin/env python3
"""Compare DQN vs greedy/random on paired heldout starts; simulated dynamics only."""
import argparse,json,random
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
import torch
from torch import nn
from collections import deque

def seed_everything(k):
  """"Initialize random seeds."""
random.seed(k);np.random.seed(k);torch.manual_seed(k)



class CellEnv(gym.Env):
    
    #Custom Gymnasium environment representing simulated transcriptional responses to cellular perturbations.

    #State:
       # Cellular PCA coordinates and normalized elapsed time.

    #Actions:
       # Experimentally derived perturbation displacement vectors
        #and an additional STOP action.

    #Reward:
        #Reduction in distance to the young reference state,
       # minus a penalty for applying a perturbation.

    #Episode termination:
       # Selection of STOP or reaching the maximum horizon.


# initialize the environment
 def __init__(self,starts,young,deltas,mode='additive',horizon=5,noise=.1,cost=.05,seed=0):
  super().__init__();self.starts=np.asarray(starts,dtype=np.float32);self.target=np.asarray(young,dtype=np.float32);self.deltas=np.asarray(deltas,dtype=np.float32)
  self.n=self.deltas.shape[1];self.action_space=spaces.Discrete(len(deltas)+1) # last action = stop / do nothing
  self.observation_space=spaces.Box(-np.inf,np.inf,shape=(self.n+1,),dtype=np.float32)
  self.mode=mode;self.horizon=horizon;self.noise=noise;self.cost=cost;self.rng=np.random.default_rng(seed);self.t=0
  self.scale=float(np.linalg.norm(self.starts.mean(0)-self.target)+1e-6)

  # construct agent observation and environment reset
 def _obs(self):return np.r_[self.s/self.scale,self.t/self.horizon].astype(np.float32)

 def reset(self,*,seed=None,options=None):
  # During training: randomly sample anaged starting cell
  # During evaluation: Use a specified held-out starting cell
  super().reset(seed=seed)
  self.t=0
  if options and 'start_index' in options:self.s=self.starts[options['start_index']].copy()
  else:self.s=self.starts[self.rng.integers(len(self.starts))].copy()
  return self._obs(),{}

 
 def move(self,s,a):

       #Calculate the displacement associated with applying perturbation action a to cellular state s.
       # Supports two simulation modes:
          #  1. Additive dynamics.
          #  2. Hypothetical state-dependent dynamics.

  if a==len(self.deltas):return np.zeros(self.n,dtype=np.float32)
  d=self.deltas[a]
  if self.mode=='additive':return d
  # Hypothetical state dependence; NOT inferred from the study.
  # Perturbation efficacy decays with distance from aged baseline and varies with alignment of current state to a factor's direction.
  alignment=np.tanh(np.dot(s-self.starts.mean(0),d)/(np.linalg.norm(d)**2+1e-6))
  return d*(1.0-0.65*alignment)
 
 def step(self,a):
  # apply anaction, update cellular state, calculate reward, and determine end of episode
  assert self.action_space.contains(a)
  before=np.linalg.norm(self.s-self.target)/self.scale
  stop=(a==len(self.deltas))
  if not stop:self.s=self.s+self.move(self.s,a)+self.rng.normal(0,self.noise,size=self.n).astype(np.float32)
  self.t+=1;after=np.linalg.norm(self.s-self.target)/self.scale
  reward=float(before-after-(0 if stop else self.cost))
  terminated=stop;truncated=self.t>=self.horizon
  return self._obs(),reward,terminated,truncated,{'distance':float(after),'steps':self.t}
 
class QNet(nn.Module):
 # Full connected NN approximating the action-value function Q(s,a)
# The network predicts the expected discounted cumulative reward associated witheach action from the current observation
 def __init__(self,n_in,n_act):super().__init__();self.net=nn.Sequential(nn.Linear(n_in,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,n_act))
 def forward(self,x):return self.net(x)

def train(env,steps,seed):
 # Train deep Q-Network through interaction with simulated cellular environment
 seed_everything(seed);device='cpu';q=QNet(env.n+1,env.action_space.n).to(device);target=QNet(env.n+1,env.action_space.n).to(device);target.load_state_dict(q.state_dict())
 optim=torch.optim.Adam(q.parameters(),lr=5e-4);memory=deque(maxlen=50000);obs,_=env.reset();batch=64
 for k in range(steps):
  eps=max(.05,1.0-k/max(1,steps)*.95)
  with torch.no_grad():action=int(torch.argmax(q(torch.tensor(obs).unsqueeze(0))).item()) if random.random()>eps else env.action_space.sample()
  nxt,r,done,trunc,_=env.step(action);memory.append((obs,action,r,nxt,done or trunc));obs=nxt
  if done or trunc:obs,_=env.reset()
  if len(memory)>=batch:
   entries=random.sample(memory,batch);s,a,rew,s2,ends=zip(*entries)
   s=torch.tensor(np.asarray(s),dtype=torch.float32);s2=torch.tensor(np.asarray(s2),dtype=torch.float32)
   act=torch.tensor(a,dtype=torch.long);rr=torch.tensor(rew,dtype=torch.float32);end=torch.tensor(ends,dtype=torch.float32)
   qa=q(s).gather(1,act[:,None]).squeeze(1)
   with torch.no_grad():y=rr+.99*(1-end)*target(s2).max(1).values
   loss=nn.functional.smooth_l1_loss(qa,y);optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(q.parameters(),5);optim.step()
  if k%250==0:target.load_state_dict(q.state_dict())
 return q

def evaluate(policy,env,n_starts,seed):
 # evaluate Random, Greedy, and DQN action-selection policies
 results=[]
 # evaluate every held-out starting cell
 for i in range(n_starts):
  # policy paths can consume different numbers of draws when early stop is chosen.
  env.rng=np.random.default_rng(seed+100003*i)
  obs,_=env.reset(options={'start_index':i});total=0;actions=0
  while True:
   if policy=='random':a=int(env.rng.integers(env.action_space.n))
   elif policy=='greedy':
    # Myopic improvement + action cost, with STOP as an available option.
    distances=[np.linalg.norm(env.s+env.move(env.s,j)-env.target)/env.scale+env.cost for j in range(len(env.deltas))]
    a=int(np.argmin(distances)) if min(distances)<np.linalg.norm(env.s-env.target)/env.scale else len(env.deltas)
   else:
    with torch.no_grad():a=int(torch.argmax(policy(torch.tensor(obs,dtype=torch.float32).unsqueeze(0))).item())
   obs,r,done,trunc,info=env.step(a);total+=r
   if a!=len(env.deltas):actions+=1
   if done or trunc:break
  results.append({'start_id':i,'reward':total,'final_distance':info['distance'],'actions':actions})
 return pd.DataFrame(results)

# main workflow
def main():
 p=argparse.ArgumentParser();p.add_argument('--state-dir',default='02_aging_state');p.add_argument('--out',default='03_rl_results');p.add_argument('--train-steps',type=int,default=12000);p.add_argument('--seeds',type=int,default=3);p.add_argument('--noise',type=float,default=.10);p.add_argument('--horizon',type=int,default=5)
 args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 dat=pd.read_csv(Path(args.state_dir)/'cell_states.csv');m=np.load(Path(args.state_dir)/'state_model.npz');act=np.load(Path(args.state_dir)/'actions.npz')
 pcs=[v for v in dat if v.startswith('PC')];young=m['young'];deltas=act['deltas'].astype(np.float32)
 nt=dat[(dat.age=='Aged')&(dat.combination_short=='NT')];train_states=nt[nt.split=='train'][pcs].to_numpy(dtype=np.float32);test=nt[nt.split=='test'][pcs].to_numpy(dtype=np.float32)
 if len(test)<5:raise ValueError('Too few heldout untreated aged cells')
 all_results=[]

 # evaluate different assumpations about perturbation dynamics
 for mode in ['additive','state_dependent']:
  for seed in range(args.seeds):
   env=CellEnv(train_states,young,deltas,mode=mode,horizon=args.horizon,noise=args.noise,seed=seed)
   q=train(env,args.train_steps,seed)
   torch.save(q.state_dict(),out/f'dqn_{mode}_seed{seed}.pt')
   for policy in ['random','greedy','dqn']:
    testenv=CellEnv(test,young,deltas,mode=mode,horizon=args.horizon,noise=args.noise,seed=seed)
    evaldf=evaluate(q if policy=='dqn' else policy,testenv,len(test),seed)
    evaldf['policy']=policy;evaldf['mode']=mode;evaldf['seed']=seed
    all_results.append(evaldf)
    print(mode,seed,policy,'mean reward',round(evaldf.reward.mean(),4),'mean distance',round(evaldf.final_distance.mean(),4),flush=True)
 res=pd.concat(all_results,ignore_index=True);res.to_csv(out/'episode_results.csv',index=False)
 summary=res.groupby(['mode','policy','seed'],as_index=False).agg(mean_reward=('reward','mean'),mean_final_distance=('final_distance','mean'),mean_actions=('actions','mean'))
 summary.to_csv(out/'per_seed_summary.csv',index=False)
 fig,ax=plt.subplots(figsize=(9,5))
 labels=[];vals=[]
 # calculate average final distance across random seeds for each policy and environment mode
 for mode in ['additive','state_dependent']:
  for policy in ['random','greedy','dqn']:
   vals.append(summary[(summary['mode']==mode)&(summary.policy==policy)].mean_final_distance.mean());labels.append(mode+'\n'+policy)
 ax.bar(labels,vals);ax.set_ylabel('Mean final distance (scaled units)');ax.set_title('Held-out starting cells: lower is better');fig.tight_layout();fig.savefig(out/'comparison.pdf');plt.close(fig)
 (out/'limitations.txt').write_text('All results are simulated, not sequentially measured in GSE176206.\nAdditive transitions are order-independent for any fixed multiset of actions.\nState-dependent dynamics are a hand-designed hypothetical mechanism, not learned from experiment.\nHoldout is at CELL level, not donor/animal level; no external validation.\nDQN vs greedy evaluation includes stop/do-nothing as an action.\nPerturbation actions derived from experimental mean differences, not causal interventions.\n')
 print('Saved',out)
if __name__=='__main__':main()
