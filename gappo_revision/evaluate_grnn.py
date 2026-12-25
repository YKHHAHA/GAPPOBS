"""Metered native GRNN search with online updates from a training checkpoint.

Training replay, optimizer, target and warmup eligibility are retained. Search
visits/completions/blocked branches and prefix histories start empty. No training
candidate is scored for free. Numerical UNKNOWN blocks only that attempted
subtree in this evaluation; it supplies neither a reward nor a replay sequence.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .budget import CandidateSet, WorkBudget
from .common import (atomic_json, make_env, prepare_observation, reward_to_unit, seed_everything,
                     source_identity, evaluation_environment, load_checkpoint_with_hash)
from .evaluate import parse_cuts, record_step_ledger, capture_cut, finish_cuts
from .grnn import GRNNLearner, NativeExplorer
from .grnn_reward import grnn_reward


def checkpoint_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class NativeEvaluator:
    """One native sequential search stream, with all physical attempts metered."""
    def __init__(self, env, learner, budget, output, warmup=100, started=None, universe='at_most_3',
                 physics='dc', reward_unit=None, cuts=(1200,3600,12000), reward_mode='dense'):
        if int(budget) <= 0 or int(warmup) < 0:
            raise ValueError('Positive evaluation budget and nonnegative warmup required')
        self.env, self.learner = env, learner
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.budget, self.candidates = WorkBudget(budget), CandidateSet()
        self.started = time.monotonic() if started is None else started
        self.warmup, self.kappa = int(warmup), 3
        if universe not in {'exactly_3', 'at_most_3'}:
            raise ValueError('Unknown candidate universe')
        self.universe = universe
        self.native_reward_unit = 'fraction_initial_load' if physics=='ac' else 'mw'
        self.reward_unit = reward_unit or self.native_reward_unit
        if reward_mode not in {'dense', 'terminal'}:
            raise ValueError('reward_mode must be dense or terminal')
        self.physics, self.reward_mode = physics, reward_mode
        self.prefix, self.transitions, self.frames = (), [], {}
        self.observation, self.pending = None, None
        self.stage = 'policy'
        self.cuts, self.budget_snapshots = parse_cuts(cuts, budget), {}
        self.ledgers = {(): []}
        self.training_episodes = learner.episodes
        self.training_updates = learner.update_count
        self.training_replay = len(learner.replay)
        self.training_search = dict(completed=len(learner.explorer.completed),
            visit_prefixes=len(learner.explorer.visits), blocked_prefixes=len(learner.explorer.blocked))
        # Evaluation has a new population of paths. Training statistics must not
        # suppress legal test paths, nor supply uncharged terminal candidates.
        learner.explorer = NativeExplorer(learner.n_actions, learner.config['epsilon_min'],
                                         learner.config['epsilon'])
        learner.begin_episode()
        self.budget.record({'work_delta': env.work.copy()})
        self.handles = [
            learner.model.register_forward_hook(self._forward),
            learner.target.register_forward_hook(self._forward),
            learner.model.register_full_backward_hook(self._backward),
            learner.optimizer.register_step_post_hook(self._optimizer_step),
        ]

    def _forward(self, module, inputs, output):
        name = 'target' if module is self.learner.target else self.stage
        counts = self.budget.counts
        counts['network_calls'] += 1
        counts['network_states'] += int(inputs[0].shape[0] * inputs[0].shape[1])
        counts[name + '_network_calls'] += 1

    def _backward(self, module, grad_input, grad_output):
        self.budget.counts['backward_calls'] += 1

    def _optimizer_step(self, optimizer, args, kwargs):
        self.budget.counts['optimizer_updates'] += 1

    def close(self):
        for handle in self.handles:
            handle.remove()

    def _work_since(self, before):
        delta = {key: int(self.env.work.get(key, 0)) - int(before.get(key, 0))
                 for key in set(before) | set(self.env.work)}
        if any(value < 0 for value in delta.values()):
            raise RuntimeError('Environment cumulative work decreased')
        self.budget.record({'work_delta': delta})

    def reset(self):
        before = self.env.work.copy()
        try:
            self.observation = prepare_observation(self.env.reset())
        finally:
            self._work_since(before)
            self.budget.counts['resets'] += 1
        self.prefix, self.transitions = (), []
        self.learner.begin_episode()
        self.frames = {(): (self.env.snapshot(), copy.deepcopy(self.observation))}

    def _unknown(self, info, exception, before):
        path = [*self.prefix, int(self.pending['action'])]
        diagnostic = dict(path=path, exception=exception, details=copy.deepcopy(info),
                          before=before, after=self.env.snapshot())
        index = len(self.candidates.unknown) + 1
        filename = f'unknown_{index:05d}.pkl'
        with (self.output / filename).open('wb') as stream:
            pickle.dump(diagnostic, stream)
        self.candidates.unknown.append(dict(path=path, exception=exception, diagnostic=filename,
            status='UNKNOWN', consequence=None, treatment='block_attempted_child_and_reset_no_learning'))
        self.learner.explorer.blocked.setdefault(self.prefix, set()).add(path[-1])
        self.budget.counts['unknown_blocked_children'] += 1
        self.pending = None
        return None

    def step(self, action):
        self.budget.attempted_step()
        before, work = self.env.snapshot(), self.env.work.copy()
        self.pending = dict(path=[*self.prefix, int(action)], action=int(action), before=before)
        try:
            try:
                raw, reward, done, info = self.env.step(int(action))
            except Exception as exc:
                # Only declared numerical-transition exceptions may continue.
                # Ordinary implementation errors cannot be relabelled UNKNOWN.
                from .ac_env import ACTransitionUnknown
                from .dc_adapter import DCTransitionUnknown
                if not isinstance(exc, (ACTransitionUnknown, DCTransitionUnknown)):
                    raise
                info = getattr(exc, 'info', {})
                if info.get('status') != 'UNKNOWN':
                    raise
                return self._unknown(info, repr(exc), before)
            if info.get('status') == 'UNKNOWN':
                return self._unknown(info, 'returned UNKNOWN status', before)
            if info.get('status') not in {'SOLVED', 'RESOLVED', 'PHYSICAL_TERMINAL', 'OK'}:
                raise RuntimeError('Unaccepted transition status: ' + repr(info.get('status')))
            if not np.isfinite(reward) or not np.isfinite(info['loss_mw']):
                raise FloatingPointError('Solved transition has nonfinite reward/consequence')
            record_step_ledger(self.candidates, self.ledgers, self.prefix, action, info, done,
                               self.budget.counts['env_steps'])
            self.pending = None
            return prepare_observation(raw), float(reward), bool(done), info
        finally:
            self._work_since(work)

    def search(self):
        self.reset()
        while self.budget.available():
            self.stage = 'policy'
            action = self.learner.act(self.observation, self.prefix, explore=True)
            self.budget.counts['policy_decisions'] += 1
            if action is None:
                if not self.prefix:
                    return 'SEARCH_EXHAUSTED'
                self.prefix = self.prefix[:-1]
                self.transitions = self.transitions[:len(self.prefix)]
                snapshot, observation = self.frames[self.prefix]
                before = self.env.work.copy()
                try:
                    self.env.restore(snapshot)
                finally:
                    self._work_since(before)
                    self.budget.counts['snapshot_restores'] += 1
                self.observation = copy.deepcopy(observation)
                continue
            result = self.step(action)
            if result is None:
                capture_cut(self, self.report)
                # Known partial transitions do not form a completed replay
                # sequence; UNKNOWN itself never triggers an online update.
                self.prefix, self.transitions, self.frames = (), [], {}
                self.observation = None
                if self.budget.available():
                    self.reset()
                continue
            after, reward, done, info = result
            reward = grnn_reward(reward, done, info, getattr(self.env, 'total_initial_load', None),
                                 self.physics, self.reward_unit, self.reward_mode)
            self.transitions.append(dict(obs=copy.deepcopy(self.observation), action=int(action),
                reward=reward, next_obs=copy.deepcopy(after), done=done))
            self.prefix += (int(action),)
            self.observation = after
            self.frames[self.prefix] = (self.env.snapshot(), copy.deepcopy(after))
            # Same native ordering as training: use already-completed replay,
            # then commit this completed sequence and synchronize target.
            self.stage = 'online'
            if self.learner.episodes > self.warmup and len(self.learner.replay):
                self.learner.update(self.kappa)
            if done:
                self.learner.observe_episode(self.transitions, self.prefix)
                self.budget.counts['completed_episodes'] += 1
                if self.learner.episodes % self.learner.config['target_interval'] == 0:
                    self.budget.counts['target_synchronizations'] += 1
            with (self.output / 'attempts.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(step=self.budget.counts['env_steps'], path=list(self.prefix),
                    status=info['status'], done=done, loss_mw=info['loss_mw'],
                    online_updates=self.budget.counts['optimizer_updates']), allow_nan=False) + '\n')
            capture_cut(self, self.report)
            if done and self.budget.available():
                self.reset()
        return 'BUDGET_EXHAUSTED'

    def report(self):
        if self.learner.device.type == 'cuda':
            torch.cuda.synchronize(self.learner.device)
        report = self.candidates.report(exact_length=3 if self.universe == 'exactly_3' else None)
        report['universe_metrics'] = {
            name: {key: value for key, value in self.candidates.report(exact_length=length).items()
                   if key != 'candidates'}
            for name, length in [('exactly_3', 3), ('at_most_3', None)]}
        report['all_candidates'] = self.candidates.report()['candidates']
        unfinished = bool(self.transitions and not self.transitions[-1]['done'])
        report.update(work=self.budget.report(), elapsed_seconds=time.monotonic() - self.started,
            uncertainty_status='UNRESOLVED_CONSEQUENCES' if self.candidates.unknown else 'NO_UNRESOLVED_ATTEMPTS',
            unknown=self.candidates.unknown, unfinished_path=list(self.prefix) if unfinished else [],
            unfinished_transitions=len(self.transitions) if unfinished else 0,
            native_backtracks=self.learner.explorer.backtracks,
            replay_contract=dict(retained_training_episodes=self.training_replay,
                training_completed_episodes=self.training_episodes, training_updates=self.training_updates,
                final_replay_episodes=len(self.learner.replay), warmup_episodes=self.warmup,
                warmup_rule='total_completed_episodes > warmup_episodes', updates_per_solved_transition=3,
                target_optimizer_retained=True, training_rng_retained=False,
                search_state_reset=['visits', 'completed', 'blocked', 'initial_flow', 'epsilon', 'histories', 'backtracks'],
                discarded_training_search=self.training_search, training_candidates_counted=0),
            unknown_contract='Each numerical UNKNOWN is metered and blocks its child subtree for this run; no reward/replay/update from it',
            metric_scope='Top-K among valid observed ordered completions; no global-oracle claim')
        return report


def evaluate(run, output, budget=12000, seed=0, device='cpu',
             cuts='1200,3600,12000', label=None, capacity_multiplier=None):
    started = time.monotonic()
    run, output = Path(run), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Evaluation output must be new or empty; preserve earlier evidence')
    lock = output / 'RUNNING.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    env = evaluator = None
    try:
        config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        if config['method'].lower() != 'grnn':
            raise ValueError('Native GRNN evaluation requires a GRNN training run')
        if int(budget) <= 0:
            raise ValueError('Evaluation budget must be positive')
        checkpoint_path = run / 'checkpoint.pt'
        checkpoint, checkpoint_sha = load_checkpoint_with_hash(checkpoint_path, device)
        if checkpoint.get('config', config) != config:
            raise ValueError('Training config and checkpoint differ')
        if checkpoint['phase'] not in {'READY', 'BUDGET_COMPLETE', 'SEARCH_EXHAUSTED'}:
            raise ValueError('Cannot evaluate an unresolved/in-flight training checkpoint')
        seed_everything(int(seed))
        torch.set_num_threads(1)
        env, identities = evaluation_environment(config, checkpoint, run, capacity_multiplier, factory=make_env)
        state = checkpoint['learner']
        learner = GRNNLearner(state['n_nodes'], state['n_features'], state['n_actions'], state['config'], device)
        learner.load_state_dict(state, restore_random=False)
        # Model construction is not part of the random search stream.
        seed_everything(int(seed))
        evaluator = NativeEvaluator(env, learner, budget, output, config.get('warmup_episodes', 100), started,
                                    universe='exactly_3' if config['physics'] == 'dc' else 'at_most_3',
                                    physics=config['physics'], reward_unit=config.get('reward_unit'), cuts=cuts,
                                    reward_mode=config.get('reward_mode', 'dense'))
        evaluator.budget.record({'work_delta': identities['additional_identity_validation_work']})
        provenance = dict(**identities, training_run=str(run.resolve()), physics=config['physics'], case=config['case'],
            method='GRNN', decoder='native_online_search', evaluation_seed=int(seed), training_seed=config['seed'],
            training_transitions=checkpoint['counters']['env_steps'], training_checkpoint_phase=checkpoint['phase'],
            comparison_label=label or config.get('variant_label') or 'GRNN',
            requested_budget=int(budget), requested_budget_cuts=evaluator.cuts,
            deterministic_evaluation=False, evaluation_seed_reuse=[],
            capacity_scope='Frozen initial checkpoint with native metered online updates; weights are not frozen throughout search',
            reward_contract='Configured dense/terminal task timing and fixed initial-demand unit; checkpoint reward_scale applied inside TD update',
            training_reward_mode=evaluator.reward_mode,
            training_reward_unit=evaluator.reward_unit,
            training_checkpoint_sha256=checkpoint_sha,
            source_identity=source_identity(Path(__file__).parents[1]),
            training_source_identity=json.loads((run / 'source_identity.json').read_text(encoding='utf-8'))
                if (run / 'source_identity.json').exists() else None)
        del state, checkpoint  # loaded replay has been copied into the learner
        atomic_json(output / 'manifest.json', provenance)
        stop = evaluator.search()
        snapshots = finish_cuts(evaluator, evaluator.report, stop)
        # Preserve the evolving search/replay/optimizer evidence for audit.
        torch.save(dict(learner=learner.serialization_state(), work=evaluator.budget.report(),
                        unfinished_transitions=evaluator.transitions if evaluator.transitions and
                        not evaluator.transitions[-1]['done'] else []), output / 'final_state.pt', pickle_protocol=5)
        report = evaluator.report()
        report.update(provenance, stop_reason=stop, budget_snapshots=snapshots)
        atomic_json(output / 'chain_ledger.json', dict(chains=report['all_candidates'],
            environment_identity=identities['evaluation_environment_identity']))
        atomic_json(output / 'result.json', report)
        return {key:value for key,value in report.items() if key not in
                {'candidates','all_candidates','source_identity','training_source_identity','budget_snapshots'}}
    except BaseException as exc:
        report = evaluator.report() if evaluator is not None else dict(
            work=dict(env.work) if env is not None else {}, elapsed_seconds=time.monotonic() - started)
        report.update(status='FAILED', exception=repr(exc), traceback=traceback.format_exc())
        if evaluator is not None:
            torch.save(dict(pending=evaluator.pending, environment=env.snapshot(),
                learner=evaluator.learner.serialization_state(), unfinished_transitions=evaluator.transitions),
                output / 'failure.pt', pickle_protocol=5)
        atomic_json(output / 'failure.json', report)
        raise
    finally:
        if evaluator is not None:
            evaluator.close()
        if env is not None and hasattr(env, 'close'):
            env.close()
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--budget', type=int, default=12000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--cuts', default='1200,3600,12000')
    parser.add_argument('--label')
    parser.add_argument('--capacity-multiplier', type=float)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))


if __name__ == '__main__':
    main()
