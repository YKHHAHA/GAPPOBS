"""Budgeted native GRNN training; complete sequences and interrupted prefixes.

One native search stream owns its environment, visits and backtracking stack.
Every actual env.step is charged before calling it. Snapshot restoration is
counted separately and never resets accumulated work. UNKNOWN stops the job.
Default per-step checkpoints preserve online updates, replay and prefix state;
with less frequent checkpoints an ahead-of-checkpoint journal blocks silent
hard-crash replay. Graceful interruption always saves the current safe state.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, make_env, prepare_observation, reward_to_unit, seed_everything, source_identity
from .grnn import GRNNLearner
from .grnn_reward import grnn_reward


def _save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary, pickle_protocol=5)
    os.replace(temporary, path)


def _append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, allow_nan=False, default=float) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def train(config, output, resume=False, *, stop_after_steps=None):
    """Same public configuration keys as train.train.

    GRNN-specific options: grnn (model/learner config), warmup_episodes,
    updates_per_transition, checkpoint_every_steps. workers must equal one.
    stop_after_steps is a development-only graceful stop for recovery checks;
    it limits this invocation and does not change the scientific target.
    """
    if str(config['method']).lower() != 'grnn':
        raise ValueError('This entry point is for GRNN only')
    if int(config.get('workers', 1)) != 1:
        raise ValueError('Native GRNN owns one search stream; set workers=1 explicitly')
    if int(config['transitions']) <= 0:
        raise ValueError('transitions must be positive')
    if config.get('reward_mode', 'dense') not in {'dense', 'terminal'}:
        raise ValueError('reward_mode must be dense or terminal')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    lock = output / 'RUNNING.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, f'{socket.gethostname()} {os.getpid()}'.encode()); os.close(descriptor)
    env = learner = None
    counts = Counter()
    prefix, transitions, frames = (), [], {}
    observation = None
    phase, pending = 'INITIALIZING', None
    previous_seconds, start = 0., time.monotonic()
    journal = output / 'work.jsonl'
    checkpoint_path = output / 'checkpoint.pt'
    current_info = None
    can_checkpoint = False
    journal_seq = 0

    def event(**record):
        nonlocal journal_seq
        journal_seq += 1
        _append(journal, dict(record, event_id=journal_seq))

    def work_difference(before):
        after = env.work
        for key in set(before) | set(after):
            delta = int(after.get(key, 0)) - int(before.get(key, 0))
            if delta < 0:
                raise RuntimeError('Environment cumulative work decreased')
            if key != 'env_steps':
                counts[key] += delta

    def reset_physics():
        before = env.work.copy()
        try:
            return prepare_observation(env.reset())
        finally:
            work_difference(before)
            counts['resets'] += 1

    def checkpoint():
        _save(checkpoint_path, dict(config=config, learner=learner.serialization_state(),
            environment=env.snapshot(), observation=observation, prefix=prefix,
            transitions=transitions, frames=frames, counters=dict(counts), phase=phase,
            pending=pending, current_info=current_info,
            journal_seq=journal_seq,
            elapsed_seconds=previous_seconds + time.monotonic() - start))

    def status(name, **extra):
        record = dict(status=name, method='GRNN', counts=dict(counts),
                      updates=learner.update_count if learner else 0,
                      elapsed_seconds=previous_seconds + time.monotonic() - start,
                      prefix=list(prefix), unfinished_transitions=len(transitions),
                      host=socket.gethostname(), **extra)
        atomic_json(output / 'status.json', record)
        return record

    try:
        identity = source_identity(Path(__file__).parents[1])
        cfg = output / 'config.json'
        if cfg.exists():
            if json.loads(cfg.read_text(encoding='utf-8')) != config:
                raise ValueError('Resume config differs from saved contract')
            if not resume:
                raise ValueError('Run exists; use --resume')
            previous_identity = json.loads((output / 'source_identity.json').read_text(encoding='utf-8'))
            if previous_identity['sha256'] != identity['sha256']:
                raise ValueError('Source identity differs from training checkpoint; refuse cross-version resume')
        else:
            if resume:
                raise ValueError('Cannot resume an absent run')
            atomic_json(cfg, config)
            atomic_json(output / 'source_identity.json', identity)
        seed_everything(int(config.get('seed', 0)))
        torch.set_num_threads(int(config.get('torch_threads', 1)))
        device = config.get('device', 'cpu')
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA device is unavailable')
        saved = None
        if resume:
            saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if saved['config'] != config:
                raise ValueError('Checkpoint config differs')
            if saved['phase'] not in {'READY', 'BUDGET_COMPLETE', 'SEARCH_EXHAUSTED'}:
                raise RuntimeError('Previous unresolved/in-flight step requires diagnosis; no automatic replay')
            records = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines() if line] if journal.exists() else []
            journal_seq = len(records)
            if journal_seq != saved.get('journal_seq', -1) or any(
                    record.get('event_id') != index for index, record in enumerate(records, 1)):
                raise RuntimeError('Uncheckpointed simulator work exists; refuse silent replay and budget rollback')
        # Initialization itself performs PF work. An interrupted initialization
        # must not be silently retried merely because env_steps did not change.
        event(counts=dict(counts), phase='INITIALIZING', event='initialization_started')
        env = make_env(config)
        # Construction may perform preprocessing PF; charge it, including resume.
        counts.update({k:int(v) for k,v in env.work.items() if k != 'env_steps'})
        observation = reset_physics()
        if source_identity(Path(__file__).parents[1])['sha256'] != identity['sha256']:
            raise RuntimeError('Source changed during environment initialization')
        event(counts=dict(counts), phase='INITIALIZING', event='initialization_completed')
        grnn_config = dict(config.get('learning', {}))
        grnn_config.update(config.get('model', {}))
        grnn_config.update(config.get('grnn', {}))
        learner = GRNNLearner(observation['x'].shape[0], observation['x'].shape[1],
                              len(observation['mask']), grnn_config, device)
        if resume:
            initialization_cost = counts.copy()
            counts = Counter(saved['counters']); counts.update(initialization_cost)
            counts['resume_initializations'] += 1
            learner.load_state_dict(saved['learner'])
            env.restore(saved['environment'])
            observation = saved['observation']; prefix = tuple(saved['prefix'])
            transitions = saved['transitions']; frames = saved['frames']
            current_info = saved['current_info']; previous_seconds = saved['elapsed_seconds']
            del saved  # learner owns replay; do not retain a second full archive
        else:
            learner.begin_episode()
            frames = {(): (env.snapshot(), copy.deepcopy(observation))}
        phase = 'READY'; can_checkpoint = True; checkpoint()
        target = int(config['transitions'])
        start_steps = counts['env_steps']
        warmup = int(config.get('warmup_episodes', 100))
        kappa = int(config.get('updates_per_transition', 3))
        every = int(config.get('checkpoint_every_steps', 1))
        if min(warmup, kappa) < 0 or every < 1:
            raise ValueError('Invalid GRNN warmup/update/checkpoint settings')
        while counts['env_steps'] < target:
            if stop_after_steps is not None and counts['env_steps'] - start_steps >= stop_after_steps:
                checkpoint()
                return status('INTERRUPTED', reason='development_graceful_stop', scientific_result='NOT_YET_EVALUATED')
            if not observation['mask'].any():
                raise RuntimeError('Nonterminal native search state has no physical legal action')
            action = learner.act(observation, prefix, explore=True)
            counts['network_calls'] += 1
            counts['network_states'] += len(prefix) + 1
            if action is None:
                if not prefix:
                    phase = 'SEARCH_EXHAUSTED'; checkpoint()
                    return status('SEARCH_EXHAUSTED', reason='all_native_search_branches_exhausted',
                                  scientific_result='NOT_YET_EVALUATED')
                prefix = prefix[:-1]
                transitions = transitions[:len(prefix)]
                snapshot, observation = frames[prefix]
                env.restore(snapshot)
                observation = copy.deepcopy(observation)
                counts['snapshot_restores'] += 1
                continue
            before_state = env.snapshot()
            pending = dict(action=int(action), prefix=prefix, before=before_state)
            phase = 'IN_FLIGHT'
            counts['env_steps'] += 1  # every attempted physical step, failures included
            event(counts=dict(counts), prefix=list(prefix), phase=phase, action=int(action))
            before_work = env.work.copy()
            try:
                raw, reward, done, info = env.step(int(action))
            finally:
                work_difference(before_work)
            current_info = info
            if info.get('status') in {'UNKNOWN','ERROR'} or not np.isfinite(reward):
                raise RuntimeError('Unresolved transition cannot enter replay: ' + str(info))
            native_unit = 'fraction_initial_load' if config['physics']=='ac' else 'mw'
            reward = grnn_reward(reward, done, info, getattr(env, 'total_initial_load', None),
                                 config['physics'], config.get('reward_unit', native_unit),
                                 config.get('reward_mode', 'dense'))
            after = prepare_observation(raw)
            transition = dict(obs=copy.deepcopy(observation), action=int(action), reward=float(reward),
                              next_obs=copy.deepcopy(after), done=bool(done))
            transitions.append(transition)
            prefix += (int(action),)
            observation = after
            frames[prefix] = (env.snapshot(), copy.deepcopy(observation))
            # Native online updates use completed sequences already in the pool.
            metrics = None
            if learner.episodes > warmup and len(learner.replay) and kappa:
                metrics = learner.update(kappa)
                counts['gradient_steps'] += metrics['gradient_steps']
            if done:
                learner.observe_episode(transitions, prefix)
                counts['episodes'] += 1
                _append(output / 'episodes.jsonl', dict(episode=learner.episodes,
                    path=list(prefix), length=len(prefix), loss_mw=float(info['loss_mw']),
                    reward=sum(t['reward'] for t in transitions),
                    terminal_reason=info['terminal_reason'], epsilon=learner.explorer.epsilon,
                    counts=dict(counts)))
                observation = reset_physics()
                prefix, transitions = (), []
                learner.begin_episode()
                frames = {(): (env.snapshot(), copy.deepcopy(observation))}
            phase, pending = 'READY', None
            event(counts=dict(counts), prefix=list(prefix), phase=phase,
                  metrics=metrics, unfinished_transitions=len(transitions))
            if counts['env_steps'] % every == 0:
                checkpoint()
            status('RUNNING', metrics=metrics)
        phase = 'BUDGET_COMPLETE'
        checkpoint()
        return status('COMPLETE', scientific_result='NOT_YET_EVALUATED',
                      stopping_reason='actual_env_step_budget_reached')
    except BaseException as exc:
        if can_checkpoint and env is not None and learner is not None and observation is not None:
            # IN_FLIGHT/failed updates are preserved for diagnosis, never resumed
            # as a legal completed transition or silently assigned a reward.
            if phase == 'IN_FLIGHT':
                phase = 'UNRESOLVED'
            checkpoint()
            _save(output / f'failure_{time.time_ns()}.pt', dict(exception=repr(exc),
                traceback=traceback.format_exc(), pending=pending, phase=phase,
                details=getattr(exc, 'diagnostic', getattr(exc, 'info', None)),
                environment=env.snapshot(), counters=dict(counts)))
        status('INTERRUPTED' if isinstance(exc, KeyboardInterrupt) and phase == 'READY' else 'FAILED',
               exception=repr(exc), traceback=traceback.format_exc(),
               resume_note='READY checkpoints may resume; UNRESOLVED requires diagnosis.')
        raise
    finally:
        if env is not None and hasattr(env, 'close'):
            env.close()
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    train(json.loads(Path(args.config).read_text(encoding='utf-8')), args.output, args.resume)


if __name__ == '__main__': main()
