"""Local interactive demo. MSC live inference; ADIPO recorded evaluation replay."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
PIPE = ROOT / 'MSC_DQN_Pipeline'
MSC = PIPE / '02_aging_state'
ADIPO = PIPE / 'Adipo_Analysis' / 'ADIPO'
ADIPO_RESULTS = PIPE / 'Adipo_Analysis' / 'ADIPO_training'
COLORS = {'random':'#8993a4','greedy':'#df9934','dqn':'#2878c8'}
POLICIES = ['random','greedy','dqn']
st.set_page_config(page_title='Cellular rejuvenation lab', layout='wide')

@st.cache_data
def read_csv(path):
    return pd.read_csv(path)

@st.cache_data
def load_state(path):
    df = pd.read_csv(path / 'cell_states.csv')
    pcs = sorted([c for c in df if c.startswith('PC') and c[2:].isdigit()], key=lambda c:int(c[2:]))
    with np.load(path / 'state_model.npz', allow_pickle=False) as f:
        young = f['young'].copy()
    with np.load(path / 'actions.npz', allow_pickle=True) as f: # local, trusted project files only
        names = [str(x) for x in f['actions']]
        deltas = f['deltas'].astype(np.float32)
    return df, pcs, young, names, deltas

@st.cache_resource
def msc_module():
    spec = importlib.util.spec_from_file_location('msc_training', PIPE / '03_train_evaluate_dqn.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@st.cache_resource
def network(mode, seed, n, actions):
    mod = msc_module()
    net = mod.QNet(n+1, actions+1)
    path = PIPE / '03_rl_results' / f'dqn_{mode}_seed{seed}.pt'
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    net.eval()
    return net

def rollout(starts, target, deltas, names, mode, seed, idx, policy, noise, horizon, cost):
    mod = msc_module()
    env = mod.CellEnv(starts, target, deltas, mode=mode, horizon=horizon, noise=noise, cost=cost, seed=seed)
    env.rng = np.random.default_rng(seed+100003*idx)
    obs, _ = env.reset(options={'start_index':idx})
    net = network(mode,seed,len(target),len(names)) if policy=='dqn' else None
    rows = [dict(step=0, action='START', reward=0., total=0., distance=float(np.linalg.norm(env.s-env.target)/env.scale), state=env.s.copy(), q=None)]
    total = 0.
    while True:
        q = None
        if policy=='random':
            a = int(env.rng.integers(env.action_space.n))
        elif policy=='greedy':
            d = [np.linalg.norm(env.s+env.move(env.s,j)-env.target)/env.scale+env.cost for j in range(len(deltas))]
            a = int(np.argmin(d)) if min(d)<np.linalg.norm(env.s-env.target)/env.scale else len(deltas)
        else:
            with torch.no_grad():
                q = net(torch.tensor(obs,dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            a = int(np.argmax(q))
        obs,r,done,trunc,info = env.step(a)
        total += r
        rows.append(dict(step=len(rows),action=names[a] if a<len(names) else 'STOP',reward=r,total=total,distance=info['distance'],state=env.s.copy(),q=q))
        if done or trunc: break
    return rows

def controls(key, maxstep):
    statekey = 'step_'+key
    if statekey not in st.session_state: st.session_state[statekey]=0
    a,b,c = st.columns(3)
    if a.button('Reset',key='reset_'+key): st.session_state[statekey]=0
    if b.button('Next decision',key='next_'+key): st.session_state[statekey]=min(maxstep,st.session_state[statekey]+1)
    if c.button('Run episode',key='run_'+key): st.session_state[statekey]=maxstep
    step=min(maxstep,st.session_state[statekey])
    st.progress(step/max(1,maxstep),text=f'Decision {step} / {maxstep}')
    return step

def base_pca(df,pcs,young):
    fig=go.Figure()
    nt=df[df['combination_short'].astype(str).eq('NT')]
    for age,color in [('Young','#2878c8'),('Aged','#c75555')]:
        sub=nt[nt.age.eq(age)]
        if len(sub)>2500: sub=sub.sample(2500,random_state=42)
        fig.add_trace(go.Scattergl(x=sub[pcs[0]],y=sub[pcs[1]],mode='markers',name=age+' untreated',marker=dict(size=4,color=color,opacity=.23)))
    fig.add_trace(go.Scatter(x=[young[0]],y=[young[1]],mode='markers',name='Young reference',marker=dict(symbol='x',size=15,color='#2878c8')))
    fig.update_layout(xaxis_title=pcs[0],yaxis_title=pcs[1],height=500,legend=dict(orientation='h'))
    return fig

def show_msc():
    st.info('Live inference using the original MSC simulator and saved DQN weights. No training.')
    df,pcs,young,names,deltas=load_state(MSC)
    test=df[df.age.eq('Aged') & df.combination_short.eq('NT') & df.split.eq('test')]
    starts=test[pcs].to_numpy(dtype=np.float32)
    mode=st.sidebar.selectbox('Transition model',['additive','state_dependent'])
    seed=st.sidebar.selectbox('Training / evaluation seed',[0,1,2])
    idx=st.sidebar.number_input('Held-out starting cell index',0,len(starts)-1,0)
    noise=st.sidebar.selectbox('Transition noise',[0.1,0.0],format_func=lambda x: str(x))
    policies=st.sidebar.multiselect('Policies',POLICIES,default=POLICIES)
    if not policies: st.warning('Choose at least one policy.'); return
    st.caption('Original evaluation convention: held-out pool defines environment scaling and aged baseline; horizon 5, action cost 0.05. Noise 0.1 is the script default; zero is a deterministic sensitivity demo.')
    runs={p:rollout(starts,young,deltas,names,mode,seed,idx,p,noise,5,.05) for p in policies}
    step=controls(f'msc_{mode}_{seed}_{idx}_{noise}_{"-".join(policies)}',max(len(r)-1 for r in runs.values()))
    fig=base_pca(df,pcs,young)
    distance=go.Figure(); rewards=go.Figure()
    summary=[]
    for p,run in runs.items():
        r=run[:step+1]; last=r[-1]; states=np.stack([x['state'] for x in r]); color=COLORS[p]
        fig.add_trace(go.Scatter(x=states[:,0],y=states[:,1],mode='lines+markers',name=p.upper(),line=dict(color=color,width=3),text=[x['action'] for x in r],hovertemplate='%{text}<br>PC1 %{x:.2f}<br>PC2 %{y:.2f}<extra></extra>'))
        for f,field in [(distance,'distance'),(rewards,'total')]:
            f.add_trace(go.Scatter(x=[x['step'] for x in r],y=[x[field] for x in r],mode='lines+markers',name=p.upper(),line=dict(color=color)))
        summary.append({'Policy':p.upper(),'Distance':last['distance'],'Cumulative reward':last['total'],'Interventions':sum(x['action'] not in ('START','STOP') for x in r),'Sequence':' → '.join(x['action'] for x in r[1:]) or 'Not started','Status':'Finished' if step>=len(run)-1 else 'In progress'})
    st.dataframe(pd.DataFrame(summary),hide_index=True,use_container_width=True)
    st.plotly_chart(fig,use_container_width=True)
    a,b=st.columns(2)
    distance.update_layout(title='Distance to young (all PCs)',xaxis_title='Decision',yaxis_title='Scaled distance')
    rewards.update_layout(title='Cumulative reward',xaxis_title='Decision')
    a.plotly_chart(distance,use_container_width=True); b.plotly_chart(rewards,use_container_width=True)
    if 'dqn' in runs and step>0:
        last=runs['dqn'][min(step,len(runs['dqn'])-1)]
        if last['q'] is not None:
            st.subheader('DQN values before its latest decision')
            qfig=go.Figure(go.Bar(x=names+['STOP'],y=last['q'],marker_color=['#2878c8' if i==np.argmax(last['q']) else '#8993a4' for i in range(len(last['q']))]))
            qfig.update_layout(yaxis_title='Predicted discounted return'); st.plotly_chart(qfig,use_container_width=True)
    st.caption('The 2D PCA plot is a projection only. Rewards and distances use the full state. Policies start from the same held-out cell; random action draws can alter the subsequent noise stream.')

def decode_sequence(value,names,n):
    if n==0: return []
    if pd.isna(value): return ['Unknown']*n
    parts=str(value).split('>')
    result=[]
    for x in parts[:n]:
        try:
            j=int(float(x)); result.append(names[j] if 0<=j<len(names) else f'Action {j}')
        except ValueError: result.append(x.strip())
    return result

def show_adipo():
    st.info('Recorded evaluation replay — actual saved action sequences and final outcomes, not live ADIPO inference. Intermediate PCA states and Q-values were not saved in this table.')
    df=read_csv(ADIPO_RESULTS/'paired_episodes.csv')
    mode=st.sidebar.selectbox('Transition model',list(df['mode'].unique()),index=list(df['mode'].unique()).index('delayed_interaction') if 'delayed_interaction' in set(df['mode']) else 0)
    sub=df[df['mode'].eq(mode)]
    strength=st.sidebar.selectbox('Interaction strength',sorted(sub.strength.unique()),index=len(sub.strength.unique())-1)
    sub=sub[np.isclose(sub.strength,strength)]
    seed=st.sidebar.selectbox('Training seed',sorted(sub.seed.unique()))
    sub=sub[sub.seed.eq(seed)]
    common=sub.groupby('start_id').policy.nunique(); ids=sorted(common[common==3].index)
    if not ids: st.error('No matched three-policy episodes.'); return
    # Offer a representative example without claiming it represents the aggregate.
    pick=st.sidebar.selectbox('Starting cell selection',['Choose ID','Largest DQN gain (selected example)','Closest to median DQN gain'])
    pivot=sub.pivot_table(index='start_id',columns='policy',values='reward').loc[ids]
    gain=pivot.dqn-pivot.greedy
    if pick=='Largest DQN gain (selected example)': idx=gain.idxmax()
    elif pick=='Closest to median DQN gain': idx=(gain-gain.median()).abs().idxmin()
    else: idx=st.sidebar.selectbox('Recorded start ID',ids)
    st.caption(f'Recorded start ID: {idx}. Selection: {pick}. Individual examples are not evidence of average performance.')
    rows=sub[sub.start_id.eq(idx)].set_index('policy').loc[POLICIES]
    # Use IDs unless the NPZ explicitly contains the saved action names.
    names=[]
    try:
        with np.load(ADIPO/'actions.npz',allow_pickle=True) as f:
            if 'actions' in f: names=[str(x) for x in f['actions']]
    except (OSError,KeyError,ValueError): pass
    sequences={p:decode_sequence(rows.loc[p,'sequence'],names,int(rows.loc[p,'actions'])) for p in POLICIES}
    step=controls(f'adipo_{mode}_{strength}_{seed}_{idx}',max(1,max(map(len,sequences.values()))))
    cols=st.columns(3)
    for col,p in zip(cols,POLICIES):
        seq=sequences[p]; row=rows.loc[p]; finished=step>=len(seq) and step>0
        with col:
            st.subheader(p.upper())
            st.write(' → '.join(seq[:step]) or ('STOP (no interventions)' if finished else 'Not started'))
            st.caption(f'{min(step,len(seq))} / {len(seq)} interventions revealed')
            if finished:
                st.metric('Recorded total reward',f'{row.reward:.4f}')
                st.metric('Recorded final distance',f'{row.final_distance:.4f}')
            else: st.caption('Final metrics revealed at end of sequence.')
    st.subheader('Aggregate evaluation — all recorded starts and seeds')
    summary=read_csv(ADIPO_RESULTS/'policy_summary_bootstrap.csv')
    summary=summary[summary['mode'].eq(mode)&np.isclose(summary.strength,strength)]
    for col,metric in zip(st.columns(3),['reward','final_distance','actions']):
        z=summary[summary.metric.eq(metric)].set_index('policy').reindex(POLICIES).dropna(subset=['mean'])
        if z.empty: continue
        fig=go.Figure(go.Bar(x=z.index,y=z['mean'],marker_color=[COLORS[p] for p in z.index],error_y=dict(type='data',symmetric=False,array=(z.ci_high-z['mean']).clip(lower=0),arrayminus=(z['mean']-z.ci_low).clip(lower=0))))
        fig.update_layout(title=metric.replace('_',' ').title(),height=310,margin=dict(l=10,r=10,t=45,b=20)); col.plotly_chart(fig,use_container_width=True)
    paired=read_csv(ADIPO_RESULTS/'paired_reward_differences.csv')
    z=paired[paired['mode'].eq(mode)&np.isclose(paired.strength,strength)&paired.contrast.eq('dqn-greedy')]
    if not z.empty:
        r=z.iloc[0]; st.metric('Paired mean reward difference (DQN − greedy)',f'{r.mean_difference:+.4f}')
        st.caption(f'Reported bootstrap interval: [{r.ci_low:.4f}, {r.ci_high:.4f}]; {int(r.n_pairs)} pairs. Not independent biological validation.')
    if names: st.caption('Action names decoded using the local ADIPO actions.npz mapping.')
    else: st.caption('Actions shown as saved numerical IDs because an action-name mapping was not found.')

st.title('Cellular rejuvenation | RL demonstration')
st.caption('GSE176206 • Transcriptomics-informed simulation • No experimental rejuvenation claim')
page=st.sidebar.radio('Demo',['MSC — live model','ADIPO — recorded replay','Results gallery'])
try:
    if page.startswith('MSC'): show_msc()
    elif page.startswith('ADIPO'): show_adipo()
    else:
        images=sorted((ROOT/'final_figures').glob('*.png'))
        if images:
            f=st.selectbox('Figure',images,format_func=lambda p:p.stem); st.image(str(f),use_container_width=True)
        else: st.warning('No PNG figures found in final_figures/.')
except (FileNotFoundError,KeyError,ValueError,RuntimeError,ImportError,AttributeError,IndexError) as e:
    st.error(f'Unable to load this view: {e}')
    st.caption('Check the local folder structure and dependencies. No training or source files are modified.')
