"""Fixed physical-step budgets, proposal ablations, and audited update recovery."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import socket
import time
import traceback
from collections import Counter
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import torch

from .common import atomic_json, make_env, prepare_observation, reward_to_unit, seed_everything, source_identity
from .learning import OnPolicyLearner, capture_rng, restore_rng
from .models import build_model


def work_delta(before, after):
    delta = {k: int(after.get(k, 0) - before.get(k, 0)) for k in set(before) | set(after)}
    if any(v < 0 for v in delta.values()):
        raise RuntimeError('Environment cumulative work decreased')
    return delta


def reward_mapping(config, total_load, loss_mw, previous_loss_mw, done, invalid=False):
    """Loss and invalid penalties are distinct; dense/terminal units match."""
    unit = config.get('reward_unit', 'fraction_initial_load' if config['physics'] == 'ac' else 'mw')
    if unit not in {'mw', 'fraction_initial_load'}:
        raise ValueError('reward_unit must be mw or fraction_initial_load')
    if invalid:
        fraction = float(config.get('invalid_action_penalty_fraction', .01))
        if not 0 < fraction <= 1:
            raise ValueError('invalid_action_penalty_fraction must be in (0,1]')
        raw = -fraction * total_load
    else:
        mode = config.get('reward_mode', 'terminal' if config.get('terminal_reward', False) else 'dense')
        if mode not in {'dense', 'terminal'}:
            raise ValueError('reward_mode must be dense or terminal')
        raw = (loss_mw if done else 0.) if mode == 'terminal' else loss_mw - previous_loss_mw
    return reward_to_unit(raw, total_load, 'mw', unit), float(raw), unit


def environment_worker(connection, config, worker_id):
    env = None
    try:
        seed_everything(int(config.get('seed', 0)) + 100003 * (worker_id + 1))
        torch.set_num_threads(1)
        initial_source = source_identity(Path(__file__).parents[1])['sha256']
        env = make_env(config)
        observation = prepare_observation(env.reset())
        loaded_source = source_identity(Path(__file__).parents[1])['sha256']
        if loaded_source != initial_source:
            raise RuntimeError('Source changed during worker environment initialization')
        last_loss = 0.
        connection.send(('ok', {'observation': observation, 'initial_work': dict(env.work),
                                'source_sha256': loaded_source}))
        while True:
            command, payload = connection.recv()
            if command == 'close':
                return
            if command == 'snapshot':
                connection.send(('ok', dict(environment=env.snapshot(), rng=capture_rng(), last_loss=last_loss)))
            elif command == 'restore':
                env.restore(payload['snapshot']['environment'])
                restore_rng(payload['snapshot']['rng'])
                last_loss = float(payload['snapshot']['last_loss'])
                observation = payload['observation']
                # Restored cumulative work is not newly performed solver work.
                connection.send(('ok', None))
            elif command == 'step':
                before_state, before_work = env.snapshot(), env.work.copy()
                attempted_physical, result = False, None
                try:
                    action = int(payload)
                    legal = 0 <= action < len(observation['mask']) and observation['mask'][action]
                    if not legal:
                        if config.get('learning', {}).get('use_mask', True):
                            raise ValueError('Masked policy proposed an illegal physical action')
                        reward, raw_reward, unit = reward_mapping(
                            config, env.total_initial_load, last_loss, last_loss, True, invalid=True)
                        after, done = observation, True
                        info = dict(status='INVALID_PROPOSAL', terminal_reason='invalid_proposal',
                                    loss_mw=last_loss, physical_terminal=False, raw_reward_mw=raw_reward,
                                    training_reward_unit=unit, invalid_proposal=True)
                    else:
                        attempted_physical = True
                        raw, original_reward, done, info = env.step(action)
                        if info.get('status') in ('UNKNOWN', 'ERROR') or not np.isfinite(original_reward):
                            raise RuntimeError('Unresolved transition: ' + str(info))
                        after = prepare_observation(raw)
                        reward, raw_reward, unit = reward_mapping(
                            config, env.total_initial_load, float(info['loss_mw']), last_loss, bool(done))
                        info.update(raw_reward_mw=raw_reward, training_reward_unit=unit, invalid_proposal=False)
                        last_loss = float(info['loss_mw'])
                    result = (after, float(reward), bool(done), info)
                    if done:
                        observation = prepare_observation(env.reset())
                        last_loss = 0.
                    else:
                        observation = after
                    info['work_delta'] = work_delta(before_work, env.work)
                    info['physical_step_attempted'] = int(attempted_physical)
                    info['episode_resets'] = int(done)
                    connection.send(('ok', (result, observation)))
                except BaseException as exc:
                    connection.send(('failure', dict(
                        worker_id=worker_id, action=payload, exception=repr(exc),
                        traceback=traceback.format_exc(), before=before_state, after=env.snapshot(),
                        work_delta=work_delta(before_work, env.work),
                        physical_step_attempted=int(attempted_physical), partial_result=result,
                        details=getattr(exc, 'diagnostic', getattr(exc, 'info', None)))))
            else:
                raise ValueError('Unknown worker command: ' + command)
    except BaseException as exc:
        try:
            connection.send(('failure', dict(
                worker_id=worker_id, exception=repr(exc), traceback=traceback.format_exc(),
                initial_work=dict(env.work) if env is not None else {},
                details=getattr(exc, 'diagnostic', getattr(exc, 'info', None)))))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if env is not None and hasattr(env, 'close'):
            env.close()
        connection.close()


class WorkerFailure(RuntimeError):
    def __init__(self, diagnostic):
        super().__init__(diagnostic.get('exception', 'worker failure'))
        self.diagnostic = diagnostic


class WorkerPool:
    def __init__(self, config):
        self.connections, self.processes = [], []
        self.initial_work = Counter()
        self.source_sha256 = source_identity(Path(__file__).parents[1])['sha256']
        context = mp.get_context('spawn')
        try:
            for index in range(int(config['workers'])):
                parent, child = context.Pipe()
                process = context.Process(target=environment_worker, args=(child, config, index))
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    child.close()
                    raise
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            replies = self.receive()
            if any(r['source_sha256'] != self.source_sha256 for r in replies):
                raise WorkerFailure(dict(exception='Worker loaded a different source version',
                    worker_results=[dict(worker_id=i, kind='ok', payload=r) for i,r in enumerate(replies)]))
            self.observations = [r['observation'] for r in replies]
            for reply in replies:
                self.initial_work.update(reply['initial_work'])
        except BaseException:
            self.close()
            raise

    def receive(self, indices=None):
        indices = list(range(len(self.connections))) if indices is None else list(indices)
        results, records = [], []
        for index in indices:
            try:
                kind, payload = self.connections[index].recv()
            except (EOFError, OSError) as exc:
                kind, payload = 'failure', dict(worker_id=index, exception=repr(exc))
            results.append(payload)
            records.append(dict(worker_id=index, kind=kind, payload=payload))
        if any(r['kind'] != 'ok' for r in records):
            raise WorkerFailure(dict(exception='Simulator worker failure', worker_results=records))
        return results

    def step(self, actions):
        sent = []
        try:
            for index, action in enumerate(actions):
                self.connections[index].send(('step', int(action)))
                sent.append(index)
        except (BrokenPipeError, OSError) as exc:
            raise WorkerFailure(dict(exception=repr(exc), sent_workers=sent, unknown_in_flight=True)) from exc
        return self.receive(sent)

    def snapshots(self):
        for connection in self.connections:
            connection.send(('snapshot', None))
        return self.receive()

    def restore(self, snapshots, observations):
        if len(snapshots) != len(self.connections):
            raise ValueError('Worker count differs from checkpoint')
        for connection, snapshot, observation in zip(self.connections, snapshots, observations):
            connection.send(('restore', dict(snapshot=snapshot, observation=observation)))
        self.receive()
        self.observations = observations

    def close(self):
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                try:
                    connection.send(('close', None))
                except (BrokenPipeError, EOFError, OSError):
                    pass
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join()
            connection.close()


def save_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def budget_schedule(learner, config, used):
    progress = min(max(float(used) / int(config['transitions']), 0.), 1.)
    options = config.get('schedule', {})
    start = float(options.get('entropy_start', config.get('learning', {}).get('entropy_coeff', 1.2)))
    primary = str(config['method']).lower() in {'gappo', 'ppo', 'gat', 'a2c', 'gappo-gat', 'gappo-a2c'}
    end = float(options.get('entropy_end', .4 if primary else start))
    learner.config['entropy_coeff'] = start + (end - start) * progress
    if options.get('cosine_lr', False):
        high = float(config.get('learning', {}).get('learning_rate', OnPolicyLearner.DEFAULTS['learning_rate']))
        low = float(options.get('min_lr', 2e-6))
        for group in learner.optimizer.param_groups:
            group['lr'] = low + (high - low) * (1 + math.cos(math.pi * progress)) / 2
    return dict(progress=progress, entropy_coeff=learner.config['entropy_coeff'],
                learning_rate=learner.optimizer.param_groups[0]['lr'], basis='actual_env_steps')


def train(config, output, resume=False, *, stop_after_updates=None):
    """Resume complete updates; never replay uncheckpointed physical work."""
    if min(int(config['workers']), int(config['steps_per_worker']), int(config['transitions'])) < 1:
        raise ValueError('Positive workers, steps_per_worker and transitions required')
    if int(config.get('checkpoint_every_updates', 10)) < 1:
        raise ValueError('checkpoint_every_updates must be positive')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'RUNNING.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, f'{socket.gethostname()} {os.getpid()}'.encode())
    os.close(descriptor)
    pool = learner = None
    start, previous_seconds = time.monotonic(), 0.
    counters, updates, journal_seq = Counter(), 0, 0
    phase, rollout, current_batch, can_checkpoint = 'INITIALIZING', [], None, False
    journal = output / 'work.jsonl'

    def event(kind, **details):
        nonlocal journal_seq
        journal_seq += 1
        row = dict(event_id=journal_seq, event=kind, counts=dict(counters), updates=updates, **details)
        with journal.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False, default=float) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def report(name, **extra):
        row = dict(status=name, updates=updates, counts=dict(counters),
                   elapsed_seconds=previous_seconds + time.monotonic() - start,
                   host=socket.gethostname(), **extra)
        atomic_json(output / 'status.json', row)
        return row

    def checkpoint_now():
        if phase != 'SAFE':
            raise RuntimeError('Checkpoint must follow a complete update')
        save_checkpoint(output / 'checkpoint.pt', dict(
            config=config, learner=learner.state_dict(), workers=pool.snapshots(),
            observations=pool.observations, counters=dict(counters), updates=updates,
            journal_seq=journal_seq, phase=phase,
            elapsed_seconds=previous_seconds + time.monotonic() - start))

    def record_failure_work(diagnostic):
        for record in diagnostic.get('worker_results', []):
            payload = record['payload']
            if isinstance(payload, dict) and 'initial_work' in payload:
                counters.update({k: int(v) for k, v in payload['initial_work'].items()})
            elif record['kind'] == 'ok':
                info = payload[0][3]
                counters.update({k: int(v) for k, v in info.get('work_delta', {}).items() if k != 'env_steps'})
                counters['env_steps'] += info['physical_step_attempted']
            else:
                counters.update({k: int(v) for k, v in payload.get('work_delta', {}).items() if k != 'env_steps'})
                counters['env_steps'] += int(payload.get('physical_step_attempted', 0))

    try:
        cfg = output / 'config.json'
        identity = source_identity(Path(__file__).parents[1])
        saved = None
        if cfg.exists():
            if json.loads(cfg.read_text(encoding='utf-8')) != config:
                raise ValueError('Resume config differs from saved contract')
            if not resume:
                raise ValueError('Run exists; use --resume after diagnosis')
            previous_identity = json.loads((output / 'source_identity.json').read_text(encoding='utf-8'))
            if previous_identity['sha256'] != identity['sha256']:
                raise ValueError('Source identity changed; no cross-version resume')
            saved = torch.load(output / 'checkpoint.pt', map_location='cpu', weights_only=False)
            if saved.get('phase') != 'SAFE':
                raise ValueError('Checkpoint is not an audited update boundary')
            lines = journal.read_text(encoding='utf-8').splitlines() if journal.exists() else []
            last_id = max((json.loads(line)['event_id'] for line in lines if line), default=0)
            if last_id != saved.get('journal_seq', 0):
                raise RuntimeError('Journal leads checkpoint; uncheckpointed work requires diagnosis')
            counters.update(saved['counters'])
            updates, journal_seq, previous_seconds = saved['updates'], last_id, saved['elapsed_seconds']
        else:
            if resume:
                raise ValueError('Cannot resume an absent run')
            atomic_json(cfg, config)
            atomic_json(output / 'source_identity.json', identity)
        seed_everything(int(config.get('seed', 0)))
        torch.set_num_threads(int(config.get('torch_threads', 1)))
        event('initialization_started', resume=bool(resume))
        pool = WorkerPool(config)
        counters.update({k: int(v) for k, v in pool.initial_work.items()})
        counters['worker_initializations'] += len(pool.connections)
        if getattr(pool, 'source_sha256', identity['sha256']) != identity['sha256']:
            raise RuntimeError('Source changed between manifest creation and worker initialization')
        event('initialization_completed')
        observation = pool.observations[0]
        model = build_model(config['method'], observation['x'].shape[0], observation['x'].shape[1],
                            len(observation['mask']), **config.get('model', {}))
        device = config.get('device', 'cpu')
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA device unavailable')
        model.to(device)
        learner = OnPolicyLearner(model, config.get('learning', {}))
        if saved is not None:
            learner.load_state_dict(saved['learner'])
            pool.restore(saved['workers'], saved['observations'])
            counters['resume_initializations'] += 1
        phase, can_checkpoint = 'SAFE', True
        checkpoint_now()
        start_updates = updates
        target, worker_count = int(config['transitions']), int(config['workers'])
        max_decisions = int(config.get('max_policy_decisions', 10 * target))
        while counters['env_steps'] < target:
            if stop_after_updates is not None and updates - start_updates >= stop_after_updates:
                checkpoint_now()
                return report('INTERRUPTED', reason='development_graceful_stop', scientific_result='NOT_YET_EVALUATED')
            rollout, phase = [], 'COLLECTING'
            for _ in range(int(config['steps_per_worker'])):
                remaining = target - counters['env_steps']
                proposals_left = max_decisions - counters['policy_decisions']
                if remaining <= 0 or proposals_left <= 0:
                    break
                n = min(worker_count, remaining, proposals_left)
                before = pool.observations[:n]
                actions, log_probs, values = learner.act_batch(before)
                counters['network_calls'] += 1
                counters['network_states'] += n
                counters['policy_decisions'] += n
                current_batch = dict(actions=actions.tolist(), before=before, log_probs=log_probs, values=values)
                phase = 'IN_FLIGHT'
                event('batch_dispatched', actions=actions.tolist())
                results = pool.step(actions)
                phase = 'PROCESSING'
                for (_, _, _, info), _ in results:
                    counters.update({k: int(v) for k, v in info['work_delta'].items() if k != 'env_steps'})
                    counters['env_steps'] += int(info['physical_step_attempted'])
                    counters['invalid_proposals'] += int(info.get('invalid_proposal', False))
                    counters['episode_resets'] += int(info.get('episode_resets', 0))
                next_values = learner.values([r[0][0] for r in results])
                counters['network_calls'] += 1
                counters['network_states'] += n
                for index, ((after, reward, done, info), next_obs) in enumerate(results):
                    counters['episodes'] += int(done)
                    counters['physical_completions'] += int(done and not info.get('invalid_proposal', False))
                    rollout.append(dict(obs=before[index], action=int(actions[index]),
                        log_prob=float(log_probs[index]), value=float(values[index]), reward=reward,
                        done=done, trajectory_id=index, next_value=0. if done else float(next_values[index]),
                        raw_reward_mw=info['raw_reward_mw'], invalid_proposal=info.get('invalid_proposal', False)))
                    pool.observations[index] = next_obs
                current_batch, phase = None, 'COLLECTING'
                event('batch_received')
            if not rollout:
                break
            phase = 'UPDATING'
            schedule = budget_schedule(learner, config, counters['env_steps'])
            event('update_started', schedule=schedule)
            metrics = learner.update(rollout)
            learner.update_state_statistics([item['obs'] for item in rollout])
            updates += 1
            counters['optimizer_updates'] += int(metrics['gradient_steps'])
            phase = 'SAFE'
            event('update_completed')
            row = report('RUNNING', metrics=metrics, schedule=schedule)
            with (output / 'progress.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            if updates % int(config.get('checkpoint_every_updates', 10)) == 0:
                checkpoint_now()
            if updates % 10 == 0:
                print(json.dumps(dict(updates=updates, transitions=counters['env_steps'])), flush=True)
            if counters['policy_decisions'] >= max_decisions and counters['env_steps'] < target:
                checkpoint_now()
                return report('DECISION_LIMIT', reason='explicit_proposal_budget_reached', scientific_result='INCOMPLETE')
        phase = 'SAFE'
        checkpoint_now()
        if counters['env_steps'] < target:
            return report('DECISION_LIMIT', reason='explicit_proposal_budget_reached', scientific_result='INCOMPLETE')
        return report('COMPLETE', scientific_result='NOT_YET_EVALUATED')
    except BaseException as exc:
        diagnostic = getattr(exc, 'diagnostic', None)
        if diagnostic is not None:
            record_failure_work(diagnostic)
        safe_interrupt = isinstance(exc, KeyboardInterrupt) and phase == 'SAFE' and can_checkpoint
        if safe_interrupt:
            checkpoint_now()
        elif can_checkpoint:
            event('failure', phase=phase, exception=repr(exc))
        failure = dict(exception=repr(exc), traceback=traceback.format_exc(), diagnostic=diagnostic,
            phase=phase, counts=dict(counters), updates=updates, partial_rollout=rollout,
            current_batch=current_batch, rng=capture_rng())
        with (output / f'failure_{time.time_ns()}.pkl').open('wb') as stream:
            pickle.dump(failure, stream)
        report('INTERRUPTED' if safe_interrupt else 'FAILED', exception=repr(exc),
            resume_note='Only matching source/config and journal-aligned SAFE checkpoints may resume.')
        raise
    finally:
        if pool is not None:
            pool.close()
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    train(json.loads(Path(args.config).read_text(encoding='utf-8')), args.output, args.resume)


if __name__ == '__main__':
    main()
