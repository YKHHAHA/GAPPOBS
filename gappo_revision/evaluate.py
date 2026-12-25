"""Budgeted policy sampling and cumulative-log-probability beam search.

No simulator cache or ground-truth labels are used. Snapshot reuse is explicit;
actual calls, including reset work and unresolved attempts, are retained.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
import os
import traceback
from pathlib import Path

import numpy as np
import torch

from .budget import CandidateSet, WorkBudget
from .common import (atomic_json, make_env, prepare_observation, seed_everything,
                     evaluation_environment)
from .learning import OnPolicyLearner, action_distribution
from .models import build_model
from .ac_env import ACTransitionUnknown
from .dc_adapter import DCTransitionUnknown


def parse_cuts(cuts, budget):
    values = cuts.split(',') if isinstance(cuts, str) else cuts
    values = [int(v) for v in values]
    if any(v < 1 for v in values) or int(budget) < 1:
        raise ValueError('Budget cuts and maximum budget must be positive')
    return sorted({v for v in values if v <= budget} | {int(budget)})


def record_step_ledger(candidates, ledgers, prefix, action, info, done, step_number):
    prefix = tuple(prefix); path = (*prefix, int(action))
    if prefix not in ledgers:
        raise RuntimeError('Missing actual prefix ledger; terminal loss cannot reconstruct intermediate losses')
    trace = copy.deepcopy(ledgers[prefix])
    previous = trace[-1]['loss_mw'] if trace else 0.
    loss = float(info['loss_mw'])
    if not np.isfinite(loss) or loss < previous - 1e-5:
        raise RuntimeError('Physical loss ledger is nonfinite or decreases')
    trace.append(dict(action=int(action), loss_mw=loss, incremental_loss_mw=loss-previous))
    ledgers[path] = trace
    if done:
        candidates.add(path, info)
        row = candidates.rows[path]
        if 'steps' not in row:
            row.update(steps=copy.deepcopy(trace), initial_loss_mw=0.,
                       first_observed_env_step=int(step_number))


def capture_cut(evaluator, report_callback):
    count = evaluator.budget.counts['env_steps']
    if count in evaluator.cuts and count not in evaluator.budget_snapshots:
        frame = copy.deepcopy(report_callback())
        frame.update(budget_cut=count, requested_budget=count, captured_at_env_steps=count,
                     completed_search_reused=False)
        frame['work']['limit'] = count
        evaluator.budget_snapshots[count] = frame


def finish_cuts(evaluator, report_callback, stop):
    count = evaluator.budget.counts['env_steps']
    for cut in evaluator.cuts:
        if cut not in evaluator.budget_snapshots:
            if count > cut:
                raise RuntimeError('Missed a budget cut; cannot use later candidates for an earlier cap')
            frame = copy.deepcopy(report_callback())
            frame.update(budget_cut=cut, requested_budget=cut, captured_at_env_steps=count,
                         completed_search_reused=True, stop_reason=stop)
            frame['work']['limit'] = cut
            evaluator.budget_snapshots[cut] = frame
    return [evaluator.budget_snapshots[c] for c in evaluator.cuts]


class Evaluator:
    def __init__(self, env, learner, budget, output, cuts=(1200,3600,12000), universe='at_most_3', started=None):
        self.env, self.learner = env, learner
        self.budget = WorkBudget(budget)
        self.candidates = CandidateSet()
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic() if started is None else started
        self.budget.counts.update(env.work)
        self.cuts = parse_cuts(cuts, budget)
        self.budget_snapshots = {}
        self.ledgers = {(): []}
        self.universe = universe

    def reset(self):
        before = self.env.work.copy()
        try:
            return prepare_observation(self.env.reset())
        finally:
            self.budget.record({'work_delta': {k: v - before.get(k, 0) for k, v in self.env.work.items()}})
            self.budget.counts['resets'] += 1

    def step(self, action, prefix):
        self.budget.attempted_step()
        before = self.env.work.copy()
        snapshot = self.env.snapshot()
        error = None
        try:
            obs, reward, done, info = self.env.step(int(action))
            if info['status'] not in ('SOLVED', 'RESOLVED', 'PHYSICAL_TERMINAL', 'OK'):
                raise RuntimeError('Unresolved solver status: ' + str(info['status']))
            record_step_ledger(self.candidates, self.ledgers, prefix, action, info, done,
                               self.budget.counts['env_steps'])
            return prepare_observation(obs), reward, done, info
        except Exception as exc:
            diagnostic = {'path': [*prefix, int(action)], 'exception': repr(exc),
                          'before': snapshot, 'after': self.env.snapshot(),
                          'details': getattr(exc, 'info', None)}
            numerical_unknown = isinstance(exc, (ACTransitionUnknown, DCTransitionUnknown))
            if numerical_unknown:
                self.candidates.unknown.append({k: diagnostic[k] for k in ('path', 'exception')})
                name = f'unknown_{len(self.candidates.unknown):05d}.pkl'
            else:
                error = {'status': 'ERROR', 'path': diagnostic['path'], 'exception': repr(exc)}
                name = f'error_{time.time_ns()}.pkl'
            with (self.output / name).open('wb') as stream:
                pickle.dump(diagnostic, stream)
            if not numerical_unknown:
                raise
            return None
        finally:
            delta = {k: v - before.get(k, 0) for k, v in self.env.work.items()}
            self.budget.record({'work_delta': delta})
            if error is not None:
                error['work'] = self.budget.report()
                atomic_json(self.output / 'error.json', error)
            else:
                capture_cut(self, lambda: self.report(universe=self.universe))

    def sampling(self):
        prefix = ()
        obs = self.reset()
        while self.budget.available():
            if self.budget.counts['policy_decisions'] >= 10 * self.budget.limit:
                return 'POLICY_DECISION_LIMIT'
            action, _, _ = self.learner.act(obs)
            self.budget.counts['policy_decisions'] += 1
            self.budget.counts['network_calls'] += 1
            self.budget.counts['network_states'] += 1
            if not obs['mask'][action]:
                self.budget.counts['invalid_proposals'] += 1
                prefix, obs = (), self.reset()
                continue
            result = self.step(action, prefix)
            if result is None:
                if self.budget.available(): prefix, obs = (), self.reset()
                continue
            obs, _, done, _ = result
            if done:
                if self.budget.available(): prefix, obs = (), self.reset()
            else:
                prefix = (*prefix, int(action))
        return 'BUDGET_EXHAUSTED'

    @torch.no_grad()
    def beam(self, width=1200, score='log_probability'):
        if score not in ('log_probability', 'realized_loss'):
            raise ValueError('Beam score must name a documented, correctly interpreted quantity')
        obs = self.reset()
        active = [(0., (), self.env.snapshot(), obs)]
        for depth in range(3):
            proposals = []
            for start in range(0, len(active), 64):
                nodes = active[start:start + 64]
                observations = [node[3] for node in nodes]
                logits, _ = self.learner.model(observations)
                dist = action_distribution(logits, observations, use_mask=True)
                log_probs = dist.logits.cpu().numpy()
                self.budget.counts['network_calls'] += 1
                self.budget.counts['network_states'] += len(nodes)
                for node, lp in zip(nodes, log_probs):
                    cumulative, prefix, snapshot, obs = node
                    for action in np.flatnonzero(obs['mask']):
                        priority = cumulative + float(lp[action]) if score == 'log_probability' else cumulative
                        proposals.append((priority, (*prefix, int(action)), snapshot, int(action)))
            proposals.sort(key=lambda p: (-p[0], p[1]))
            # Probability pruning happens before child simulation, as in the
            # policy-guided beam. Realized-loss guidance must pay for children.
            if score == 'log_probability':
                proposals = proposals[:width]
            next_active = []
            for cumulative, prefix, snapshot, action in proposals:
                if not self.budget.available():
                    return 'BUDGET_EXHAUSTED'
                self.env.restore(snapshot)
                self.budget.counts['snapshot_restores'] += 1
                result = self.step(action, prefix[:-1])
                if result is None:
                    continue
                child_obs, _, done, info = result
                if not done:
                    rank = cumulative if score == 'log_probability' else float(info['loss_mw'])
                    next_active.append((rank, prefix, self.env.snapshot(), child_obs))
            if score == 'realized_loss':
                next_active.sort(key=lambda p: (-p[0], p[1]))
                next_active = next_active[:width]
            active = next_active
            if not active:
                return 'BEAM_COMPLETE'
        return 'BEAM_COMPLETE'

    def report(self, k=1200, universe='at_most_3'):
        if torch.cuda.is_available() and getattr(self.learner, 'model', None) is not None and next(self.learner.model.parameters()).is_cuda:
            torch.cuda.synchronize()
        report = self.candidates.report(k, exact_length=3 if universe == 'exactly_3' else None)
        report['universe_metrics'] = {
            name: {key: value for key, value in self.candidates.report(k, length).items() if key != 'candidates'}
            for name, length in [('exactly_3', 3), ('at_most_3', None)]}
        report['all_candidates'] = self.candidates.report(k)['candidates']
        report.update(work=self.budget.report(), elapsed_seconds=time.monotonic() - self.started,
                      uncertainty_status='UNRESOLVED_CONSEQUENCES' if self.candidates.unknown else 'NO_UNRESOLVED_ATTEMPTS',
                      unknown=self.candidates.unknown,
                      metric_scope='Top-K among valid observed ordered completions; no global-oracle claim')
        return report


def evaluate(run, output, decoder='sample', budget=12000, seed=0, width=1200,
             score='log_probability', device='cpu', cuts='1200,3600,12000', label=None,
             capacity_multiplier=None, reuse_evaluation_seeds=''):
    started = time.monotonic()
    run, output = Path(run), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Evaluation output is not empty; preserve earlier attempts and choose a new identity')
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'RUNNING.lock'
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    env = evaluator = None
    try:
        from .common import load_checkpoint_with_hash
        config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        checkpoint, checkpoint_sha = load_checkpoint_with_hash(run / 'checkpoint.pt', device)
        if checkpoint.get('config', config) != config:
            raise ValueError('Training config and checkpoint differ')
        if decoder not in ('sample', 'beam') or int(width) < 1:
            raise ValueError('Invalid decoder or beam width')
        parse_cuts(cuts, int(budget))
        reuse = [int(v) for v in reuse_evaluation_seeds.split(',') if v] if isinstance(reuse_evaluation_seeds, str) else list(reuse_evaluation_seeds)
        if reuse and decoder != 'beam':
            raise ValueError('Only deterministic beam results may declare seed reuse')
        if int(seed) in reuse or len(set(reuse)) != len(reuse):
            raise ValueError('Reused evaluation seed labels must be distinct from the executed seed')
        env, identities = evaluation_environment(config, checkpoint, run, capacity_multiplier, factory=make_env)
        obs = prepare_observation(env.reset())
        if checkpoint.get('kind') == 'offpolicy':
            if decoder != 'sample':
                raise ValueError('External value/continuous-preference baselines use native search, not beam')
            from .offpolicy import OffPolicyAgent
            agent = OffPolicyAgent(config['method'], len(obs['x']), obs['x'].shape[1], len(obs['mask']),
                config=config.get('learning', {}), model_config=config.get('model', {}), device=device)
            agent.load_state_dict(checkpoint['agent'])
            class NativePolicy:
                def act(self, observation):
                    return agent.act(observation, training=False, deterministic=False), 0., 0.
            learner = NativePolicy()
        else:
            if checkpoint.get('phase') not in (None, 'SAFE'):
                raise ValueError('On-policy checkpoint is not at a safe completed-update boundary')
            model = build_model(config['method'], len(obs['x']), obs['x'].shape[1], len(obs['mask']), **config.get('model', {})).to(device)
            learner = OnPolicyLearner(model, config.get('learning', {}))
            learner.model.load_state_dict(checkpoint['learner']['model'])
            learner.model.eval()
        seed_everything(seed)
        torch.set_num_threads(1)
        universe = 'exactly_3' if config['physics'] == 'dc' else 'at_most_3'
        evaluator = Evaluator(env, learner, int(budget), output, cuts, universe, started)
        evaluator.budget.record({'work_delta': identities['additional_identity_validation_work']})
        provenance = dict(**identities, evaluation_seed=int(seed), decoder=decoder,
            deterministic_evaluation=decoder == 'beam', evaluation_seed_reuse=reuse,
            seed_reuse_scope='One executed deterministic search; reused seed labels are not independent runs' if reuse else None,
            beam_width=width if decoder == 'beam' else None, beam_score=score if decoder == 'beam' else None,
            training_run=str(run.resolve()), training_checkpoint_sha256=checkpoint_sha,
            physics=config['physics'], case=str(config['case']), method=config['method'],
            comparison_label=label or config.get('variant_label') or config['method'],
            training_seed=int(config['seed']), training_transitions=int(checkpoint['counters']['env_steps']),
            requested_budget=int(budget), requested_budget_cuts=evaluator.cuts,
            capacity_scope='Frozen policy weights; no training at the changed capacity',
            training_reward_unit=config.get('reward_unit', 'fraction_initial_load' if config['physics']=='ac' else 'mw'))
        del checkpoint
        atomic_json(output / 'manifest.json', provenance)
        stop = evaluator.sampling() if decoder == 'sample' else evaluator.beam(width, score)
        snapshots = finish_cuts(evaluator, lambda: evaluator.report(universe=universe), stop)
        report = evaluator.report(universe=universe)
        report.update(provenance, stop_reason=stop, budget_snapshots=snapshots)
        atomic_json(output / 'chain_ledger.json', dict(chains=report['all_candidates'], environment_identity=identities['evaluation_environment_identity']))
        atomic_json(output / 'result.json', report)
        return {key: value for key, value in report.items() if key not in ('candidates', 'all_candidates', 'budget_snapshots')}
    except BaseException as exc:
        partial = evaluator.report(universe=evaluator.universe) if evaluator else {}
        partial.update(status='FAILED', exception=repr(exc), traceback=traceback.format_exc())
        atomic_json(output / 'failure.json', partial)
        raise
    finally:
        if env is not None and hasattr(env, 'close'): env.close()
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--decoder', choices=['sample', 'beam'], default='sample')
    parser.add_argument('--budget', type=int, default=12000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--width', type=int, default=1200)
    parser.add_argument('--score', default='log_probability')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--cuts', default='1200,3600,12000')
    parser.add_argument('--label')
    parser.add_argument('--capacity-multiplier', type=float)
    parser.add_argument('--reuse-evaluation-seeds', default='')
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2))


if __name__ == '__main__':
    main()
