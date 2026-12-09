#!/usr/bin/env python3
"""Deterministic sensitivity experiments for GSE176206 MSC DQN simulator.

Imports CellEnv / QNet from the existing 03_train_evaluate_dqn.py.
All experiments use noise=0. Measured cross-sectional mean differences are
simulator inputs, not evidence about biological sequential perturbations.
"""
import argparse
import importlib.util
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch


def load_original(path):
    # dynamically import original DQN trainign script
    spec = importlib.util.spec_from_file_location('msc_original_dqn', str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Simulator:
    # Wrap original CellEnv implementation and support additional rules:
        # unlimited:
          #  Perturbations can be applied repeatedly without
          #  an additional repetition-specific penalty.

        #no_repeat:
          #  Each perturbation can be applied at most once
          # during an episode.

        #diminishing:
          #  The displacement associated with a perturbation
          #  decreases geometrically with each repeated use.

    def __init__(self, mod, starts, target, deltas, mode, horizon=5, cost=.05,
                 repeat_rule='unlimited', decay=.5):
        self.env = mod.CellEnv(starts, target, deltas, mode=mode,
                               horizon=horizon, cost=cost, noise=0, seed=0)
        self.starts = np.asarray(starts, dtype=np.float32)
        self.target = self.env.target
        self.deltas = self.env.deltas
        self.mode = mode
        self.horizon = horizon
        self.cost = cost
        self.scale = self.env.scale
        self.repeat_rule = repeat_rule
        self.decay = decay
        self.n = len(deltas)
        self.stop = self.n

    def dist(self, s):
        #calculated euclidian distance between state s and young reference centroid
        return float(np.linalg.norm(s - self.target) / self.scale)

    def valid(self, seq):
        if self.repeat_rule == 'no_repeat':
            return [i for i in range(self.n) if i not in seq]
        return range(self.n)

    def transition(self, s, action, count):
        # Call original CellEnv.move, preserving the original hypothetical
        # state-dependence and aged-baseline reference
        effect = self.env.move(s, action)
        if self.repeat_rule == 'diminishing':
            effect = effect * (self.decay ** count[action])
        return (s + effect).astype(np.float32)

    def evaluate(self, start, actions):
        #apply perturbation sequences to a starting cellular state
        s = np.asarray(start, dtype=np.float32).copy()
        counts = np.zeros(self.n, dtype=np.int32)
        initial = self.dist(s)
        for a in actions:
            a = int(a)
            if a == self.stop:
                break
            if a < 0 or a >= self.n:
                raise ValueError(f'Invalid action {a}')
            if self.repeat_rule == 'no_repeat' and counts[a]:
                raise ValueError('Repeated action in no_repeat mode')
            s = self.transition(s, a, counts)
            counts[a] += 1
        n = int(counts.sum())
        final = self.dist(s)
        return initial - final - self.cost * n, final, s


def run_policy(sim, start, policy, q=None):
    # evaluate greedy or DQN policy
    s = np.asarray(start, dtype=np.float32).copy()
    seq = []
    for t in range(sim.horizon):
        valid = list(sim.valid(seq))
        if policy == 'greedy':
            now = sim.dist(s)
            candidates = [(sim.dist(sim.transition(s, a, np.bincount(seq, minlength=sim.n))) + sim.cost, a)
                          for a in valid]
            best_cost, best_a = min(candidates) if candidates else (float('inf'), sim.stop)
            a = best_a if best_cost < now else sim.stop
        elif policy == 'dqn':
            # The original DQN sees PC coordinates and elapsed time, not
            # applied-action history. For no_repeat, invalid actions are masked
            # externally; this is an evaluation-only intervention.
            obs = np.r_[s / sim.scale, t / sim.horizon].astype(np.float32)
            with torch.no_grad():
                values = q(torch.as_tensor(obs).unsqueeze(0)).squeeze(0).numpy().copy()
            allowed = valid + [sim.stop]
            masked = np.full_like(values, -np.inf)
            masked[allowed] = values[allowed]
            a = int(np.argmax(masked))
        else:
            raise ValueError('Unknown policy')
        if a == sim.stop:
            break
        counts = np.bincount(seq, minlength=sim.n)
        s = sim.transition(s, a, counts)
        seq.append(a)
    r, d, _ = sim.evaluate(start, seq)
    return r, d, tuple(seq)


def search(sim, start, horizon, beam_width=None):
    """For beam_width=None enumerates all ordered sequences up to horizon.
    Scores terminal reward after every prefix, allowing STOP at any depth.
    Beam ranking is by realized return so far.
    """
    start = np.asarray(start, dtype=np.float32)
    start_dist = sim.dist(start)
    best = (0.0, start_dist, ())
    nodes = [(start, (), np.zeros(sim.n, dtype=np.int16))]
    n_expanded = 0
    for depth in range(1, horizon + 1):
        candidates = []
        for state, seq, counts in nodes:
            for a in sim.valid(seq):
                next_state = sim.transition(state, a, counts)
                next_counts = counts.copy()
                next_counts[a] += 1
                next_seq = seq + (a,)
                final_distance = sim.dist(next_state)
                r = start_dist - final_distance - sim.cost * depth
                n_expanded += 1
                if r > best[0] + 1e-10:
                    best = (r, final_distance, next_seq)
                candidates.append((r, next_state, next_seq, next_counts))
        if not candidates:
            break
        if beam_width is not None and len(candidates) > beam_width:
            candidates.sort(key=lambda x: x[0], reverse=True)
            candidates = candidates[:beam_width]
        nodes = [(s, seq, counts) for _, s, seq, counts in candidates]
    return best, n_expanded


def plot_order(df, out):
    # viaulaize perturbation order effects for additive and state-dependent dynamics
    fig, ax = plt.subplots(figsize=(9, 5))
    vals = [df.loc[df['mode'] == mode, 'absolute_final_distance_difference'].to_numpy()
            for mode in ['additive', 'state_dependent']]
    ax.boxplot(vals, tick_labels=['Additive', 'State-dependent'], showfliers=False)
    ax.set_ylabel('|distance(A→B) − distance(B→A)|, scaled units')
    ax.set_title('Ordering effect across perturbation pairs and starts')
    fig.tight_layout()
    fig.savefig(out / 'order_effects.pdf')
    plt.close(fig)


def plot_planning(df, out):
    # visualize planning performance across perturbation repitition rules
    if df.empty:
        return
    agg = df.groupby(['mode', 'repeat_rule', 'method'], as_index=False)['reward'].mean()
    for mode in agg['mode'].unique():
        sub = agg[agg['mode'] == mode]
        pivot = sub.pivot(index='repeat_rule', columns='method', values='reward')
        ax = pivot.plot.bar(figsize=(10, 5), rot=0)
        ax.set_ylabel('Mean return (noise=0)')
        ax.set_title(f'{mode}: planning and repeat-rule sensitivity')
        ax.legend(fontsize=8)
        ax.figure.tight_layout()
        ax.figure.savefig(out / f'planning_{mode}.pdf')
        plt.close(ax.figure)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--original-script', default='03_train_evaluate_dqn.py')
    p.add_argument('--state-dir', default='02_aging_state')
    p.add_argument('--models-dir', default='03_rl_results')
    p.add_argument('--out', default='05_sensitivity_analysis')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--starts', type=int, default=30,
                   help='Held-out starting cells per mode; 0 means all')
    p.add_argument('--exact-horizon', type=int, default=3,
                   help='Exact exhaustive search depth; 2 or 3 recommended')
    p.add_argument('--full-horizon', type=int, default=5)
    p.add_argument('--beam-widths', type=int, nargs='+', default=[50, 150, 500])
    p.add_argument('--decay', type=float, default=.5)
    args = p.parse_args()
    if not 0 < args.decay <= 1:
        p.error('--decay must be in (0,1]')
    if not 1 <= args.exact_horizon <= args.full_horizon:
        p.error('Require 1 <= exact-horizon <= full-horizon')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mod = load_original(Path(args.original_script))
    base = Path(args.state_dir)
    meta = pd.read_csv(base / 'cell_states.csv')
    state = np.load(base / 'state_model.npz')
    actions = np.load(base / 'actions.npz')
    pcs = sorted((c for c in meta.columns if c.startswith('PC') and c[2:].isdigit()),
                 key=lambda x: int(x[2:]))
    train = meta[(meta.age == 'Aged') & (meta.combination_short == 'NT') &
                 (meta.split == 'train')][pcs].to_numpy(dtype=np.float32)
    test = meta[(meta.age == 'Aged') & (meta.combination_short == 'NT') &
                (meta.split == 'test')][pcs].to_numpy(dtype=np.float32)
    if len(train) == 0 or len(test) == 0:
        raise ValueError('No train or held-out aged untreated cells found')
    n_starts = len(test) if args.starts == 0 else min(args.starts, len(test))
    test = test[:n_starts]
    names = [str(x) for x in actions['actions']]
    deltas = actions['deltas'].astype(np.float32)
    target = state['young']
    order_rows = []
    repeat_rows = []
    planning_rows = []
    for mode in ['additive', 'state_dependent']:
        # The original state-dependent model uses self.starts.mean(0).
        # Use TRAIN starts in CellEnv for that baseline, but evaluate held-out
        # starts explicitly to avoid changing learned transition parameters.
        models = {}
        for rule in ['unlimited', 'no_repeat', 'diminishing']:
            sim = Simulator(mod, train, target, deltas, mode, args.full_horizon,
                            repeat_rule=rule, decay=args.decay)
            models[rule] = sim
        base_sim = models['unlimited']
        for i, x in enumerate(test):
            for a in range(len(names)):
                for b in range(a + 1, len(names)):
                    ra, da, sa = base_sim.evaluate(x, (a, b))
                    rb, db, sb = base_sim.evaluate(x, (b, a))
                    order_rows.append({'mode':mode, 'start_id':i, 'A':names[a], 'B':names[b],
                                       'A_then_B_reward':ra, 'B_then_A_reward':rb,
                                       'A_then_B_distance':da, 'B_then_A_distance':db,
                                       'absolute_final_distance_difference':abs(da-db),
                                       'reward_difference':ra-rb,
                                       'state_difference_norm':float(np.linalg.norm(sa-sb))})
            for rule, sim in models.items():
                rowbase = {'mode':mode, 'start_id':i, 'repeat_rule':rule}
                for policy in ['greedy', 'dqn']:
                    if policy == 'dqn':
                        for seed in range(args.seeds):
                            path = Path(args.models_dir)/f'dqn_{mode}_seed{seed}.pt'
                            if not path.exists():
                                raise FileNotFoundError(path)
                            net = mod.QNet(len(pcs) + 1, len(names) + 1)
                            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                            net.eval()
                            score, distance, seq = run_policy(sim, x, 'dqn', net)
                            repeat_rows.append({**rowbase, 'policy':policy, 'seed':seed,
                                                'reward':score, 'final_distance':distance,
                                                'actions':len(seq), 'repeats':len(seq)-len(set(seq)),
                                                'sequence':' > '.join(names[j] for j in seq) or 'STOP'})
                    else:
                        score, distance, seq = run_policy(sim, x, 'greedy')
                        repeat_rows.append({**rowbase, 'policy':policy, 'seed':-1,
                                            'reward':score, 'final_distance':distance,
                                            'actions':len(seq), 'repeats':len(seq)-len(set(seq)),
                                            'sequence':' > '.join(names[j] for j in seq) or 'STOP'})
                # Both searches permit stopping early, including immediately.
                exact, exact_expanded = search(sim, x, args.exact_horizon, beam_width=None)
                planning_rows.append({**rowbase, 'method':f'exact_h{args.exact_horizon}',
                                      'reward':exact[0], 'final_distance':exact[1],
                                      'sequence':' > '.join(names[j] for j in exact[2]) or 'STOP',
                                      'expanded_nodes':exact_expanded})
                for width in args.beam_widths:
                    approx, expanded = search(sim, x, args.full_horizon, beam_width=width)
                    planning_rows.append({**rowbase, 'method':f'beam_h{args.full_horizon}_w{width}',
                                          'reward':approx[0], 'final_distance':approx[1],
                                          'sequence':' > '.join(names[j] for j in approx[2]) or 'STOP',
                                          'expanded_nodes':expanded})
            print(mode, f'{i+1}/{len(test)} starting states completed', flush=True)
    order = pd.DataFrame(order_rows)
    repeats = pd.DataFrame(repeat_rows)
    plans = pd.DataFrame(planning_rows)
    order.to_csv(out/'pair_order_comparison.csv', index=False)
    repeats.to_csv(out/'repeat_rule_policy_episodes.csv', index=False)
    plans.to_csv(out/'planning_benchmarks.csv', index=False)
    order.groupby('mode').agg(mean_abs_order_effect=('absolute_final_distance_difference','mean'),
                              max_abs_order_effect=('absolute_final_distance_difference','max'),
                              nonzero_fraction=('absolute_final_distance_difference',
                                                lambda x: (x > 1e-5).mean())).to_csv(out/'order_summary.csv')
    repeats.groupby(['mode','repeat_rule','policy']).agg(mean_reward=('reward','mean'),
                        mean_final_distance=('final_distance','mean'),mean_actions=('actions','mean'),
                        fraction_with_repeats=('repeats',lambda x: (x>0).mean())).to_csv(out/'repeat_rule_summary.csv')
    plans.groupby(['mode','repeat_rule','method']).agg(mean_reward=('reward','mean'),
                         mean_final_distance=('final_distance','mean')).to_csv(out/'planning_summary.csv')
    plot_order(order,out)
    plot_planning(plans,out)
    (out/'limitations.txt').write_text(
        'Deterministic sensitivity analyses: transition noise is zero.\n'
        'Simulator imports original 03 CellEnv.move; state dependence is hypothetical.\n'
        'Exact search enumerates all ordered sequences up to selected short horizon, including immediate STOP.\n'
        'Beam search at full horizon is approximate, and may prune beneficial early steps.\n'
        'For no_repeat, DQN uses externally masked actions although it was NOT retrained under that constraint.\n'
        'For diminishing effects, DQN was NOT retrained under the new transition model.\n'
        'Ordering comparisons use identical initial states and exactly two distinct actions.\n'
        'All perturbation effects are group-mean differences, not measured temporal interventions.\n'
        'Held-out splitting is cell-level, not independent animal-level.\n')
    print('Saved', out.resolve(), flush=True)


if __name__ == '__main__':
    main()
