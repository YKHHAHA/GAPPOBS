"""Shared observation, provenance, and durable-output helpers."""
from __future__ import annotations

import hashlib
import json
import os
import random
from copy import deepcopy
from pathlib import Path

import numpy as np


def prepare_observation(obs):
    """The original per-state, per-feature min/max; no fitted test statistics."""
    x = np.asarray(obs['x'], dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all():
        raise ValueError('Expected finite raw Va,Vm,Pd,Qd,Pg,Qg features')
    low = x.min(axis=0)
    span = x.max(axis=0) - low
    result = dict(obs)
    result['raw_x'] = x.copy()
    result['x'] = np.divide(x - low, span, out=np.zeros_like(x), where=span > 1e-8)
    result['mask'] = np.asarray(obs['mask'], dtype=bool)
    result['edge_index'] = np.asarray(obs['edge_index'], dtype=np.int64)
    return result


def reward_to_unit(reward, total_initial_load, source_unit, target_unit):
    """Convert by the fixed initial positive-demand ledger, never state load.

    This is a constant task-unit conversion, independent of optional running
    reward-variance, advantage, and return normalization in learning algorithms.
    Physical consequence scores remain MW. Entropy-regularized objectives are
    scale-sensitive, so adopting common units is an explicit task adaptation.
    """
    units = {'mw', 'fraction_initial_load'}
    if source_unit not in units or target_unit not in units:
        raise ValueError('Reward units must be mw or fraction_initial_load')
    reward = float(reward)
    if not np.isfinite(reward):
        raise ValueError('Reward must be finite')
    if source_unit == target_unit:
        return reward
    total = float(total_initial_load)
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Unit conversion requires a positive finite fixed initial demand')
    return reward / total if target_unit == 'fraction_initial_load' else reward * total


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(json_safe(data), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def source_identity(root):
    root = Path(root)
    files = {}
    for folder in ('gappo_revision', 'legacy_dc', 'configs'):
        for path in sorted((root / folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in ('.py', '.json', '.npy'):
                files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    encoded = json.dumps(files, sort_keys=True).encode()
    return {'sha256': hashlib.sha256(encoded).hexdigest(), 'files': files}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_with_hash(path, device='cpu'):
    """Hash and deserialize the same open file, including under atomic replacement."""
    import torch
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location=device, weights_only=False)
    return checkpoint, digest.hexdigest()


def environment_identity(env, config):
    """Physical identity only; evaluation/analysis edits do not redefine physics."""
    physics = config['physics']
    if physics == 'dc':
        if not getattr(env, 'env_hash', None) or not getattr(env, 'contract', None):
            raise ValueError('DC environment has no audited physical identity')
        return dict(physics=physics, case=str(config['case']), env_hash=env.env_hash,
                    contract=env.contract, environment_config=deepcopy(config.get('environment', {})))
    from .ac_env import MODEL_CONTRACT
    root = Path(__file__).resolve().parent
    identity = dict(physics='ac', case=str(config['case']), contract=MODEL_CONTRACT,
        prepared_case_hash=env.case_metadata['prepared_hash'], environment_config=deepcopy(env.config),
        physics_source_hashes={name: file_sha256(root / name) for name in ('ac_env.py', 'ac_solver.py', 'ac_recovery.py', 'ac_twoport.py', 'cases.py', 'ac_current_certificate.py', 'ac_ratio_certificate.py', 'ac_solver_memo.py')})
    identity['env_hash'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return identity


def verify_training_environment(env, config, checkpoint, run):
    """Reject changed physics, rather than silently evaluating incompatible weights."""
    current = environment_identity(env, config)
    snapshots = [checkpoint['environment']] if 'environment' in checkpoint else [
        worker['environment'] for worker in checkpoint.get('workers', [])]
    if config['physics'] == 'dc':
        hashes = {s['env_hash'] for s in snapshots if s.get('env_hash')}
        if checkpoint.get('env_hash'): hashes.add(checkpoint['env_hash'])
        if hashes != {current['env_hash']} or any(s.get('env_hash') != current['env_hash'] for s in snapshots):
            raise ValueError('Training DC identity is missing or differs from current physical contract')
    else:
        if not snapshots or any(s.get('case_hash') != current['prepared_case_hash'] or
                                s.get('config') != current['environment_config'] for s in snapshots):
            raise ValueError('Training AC prepared case/config differs or is unverified')
        source_path = Path(run) / 'source_identity.json'
        if not source_path.exists():
            raise ValueError('Training AC physical source identity is missing')
        sources = json.loads(source_path.read_text(encoding='utf-8'))['files']
        if any(sources.get('gappo_revision/' + name) != digest
               for name, digest in current['physics_source_hashes'].items()):
            raise ValueError('Training AC physical source changed; do not mix epochs')
    return current


def evaluation_environment(config, checkpoint, run, capacity_multiplier=None, factory=None):
    """Validate original training physics first, then apply an explicit DC stress."""
    factory = make_env if factory is None else factory
    env = factory(config)
    training = verify_training_environment(env, config, checkpoint, run)
    evaluation_config = deepcopy(config)
    validation_work = {}
    if capacity_multiplier is not None:
        if config['physics'] != 'dc':
            raise ValueError('E6 capacity overrides are scoped to DC; AC needs a separate declared protocol')
        value = float(capacity_multiplier)
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Capacity multiplier must be positive and finite')
        evaluation_config.setdefault('environment', {})['capacity_multiplier'] = value
        validation_work = dict(env.work)
        if hasattr(env, 'close'): env.close()
        env = factory(evaluation_config)
    evaluation = environment_identity(env, evaluation_config)
    return env, dict(training_environment_identity=training, evaluation_environment_identity=evaluation,
        environment_hash=evaluation['env_hash'], environment_contract=evaluation['contract'],
        environment_config=evaluation['environment_config'],
        additional_identity_validation_work=validation_work,
        capacity_multiplier_override=capacity_multiplier,
        physical_transfer=training['env_hash'] != evaluation['env_hash'])


def make_env(config):
    options = dict(config.get('environment', {}))
    if config['physics'] == 'ac':
        from .ac_env import ACEnv
        return ACEnv(case=str(config['case']), **options)
    if config['physics'] == 'dc':
        from .dc_adapter import DCEnv
        return DCEnv(case=str(config['case']), **options)
    raise ValueError('physics must be ac or dc')
