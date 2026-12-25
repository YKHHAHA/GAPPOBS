"""Sequential graph-recurrent Q learning and native fault-chain exploration.

Source mechanism: Dwivedi & Tajer, TPWRS 39(1):934--946 (2024), DOI
10.1109/TPWRS.2023.3258740; local GRNN_final/grqnSolver.py and its
alegnn LSIGF_DB/GRNN_DB. This compact independent implementation preserves
delayed, time-varying graph filters, recurrent hidden state, whole-sequence
replay, target Q network, visit-weighted Q/flow exploration and backtracking.
It does not import test ground truth. Corrections relative to the old driver:
full prefix histories at inference (T=1 previously discarded delayed taps),
history-consistent TD targets, legal-action target masks, sparse prefix counts,
proper replay capacity/variable terminal lengths and resumable search state.
No transition-extension teacher is added; it was an optional separate variant.
"""
from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np
import torch
from torch import nn

from .learning import capture_rng, restore_rng


def _delayed(signal, shifts, t, k):
    """Row-vector convention: x[t-k] S[t-k+1] ... S[t]."""
    if t - k < 0:
        return torch.zeros_like(signal[0])
    result = signal[t - k]
    for j in range(t - k + 1, t + 1):
        result = result @ shifts[:, j]
    return result


class TimeVaryingGraphQ(nn.Module):
    def __init__(self, n_nodes, n_features, n_actions, hidden_dim=48,
                 output_dim=48, filter_taps=3, output_taps=3, readout_dim=2):
        super().__init__()
        self.n_nodes, self.n_features, self.n_actions = n_nodes, n_features, n_actions
        self.hidden_dim, self.filter_taps, self.output_taps = hidden_dim, filter_taps, output_taps
        self.input_taps = nn.Parameter(torch.empty(filter_taps, hidden_dim, n_features))
        self.hidden_taps = nn.Parameter(torch.empty(filter_taps, hidden_dim, hidden_dim))
        self.output_filter = nn.Parameter(torch.empty(output_taps, output_dim, hidden_dim))
        self.input_bias = nn.Parameter(torch.zeros(hidden_dim, 1))
        self.hidden_bias = nn.Parameter(torch.zeros(hidden_dim, 1))
        self.output_bias = nn.Parameter(torch.zeros(output_dim, 1))
        self.readout = nn.Linear(output_dim, readout_dim)
        self.action_head = nn.Linear(n_nodes * readout_dim, n_actions)
        for p, fan in [(self.input_taps, n_features), (self.hidden_taps, hidden_dim),
                       (self.output_filter, hidden_dim)]:
            nn.init.uniform_(p, -1 / math.sqrt(fan * p.shape[0]), 1 / math.sqrt(fan * p.shape[0]))

    def forward(self, x, shifts, hidden=None):
        """x [B,T,F,N], shifts [B,T,N,N] -> Q [B,T,M], hidden [B,T,H,N]."""
        if x.ndim != 4 or shifts.shape != (x.shape[0], x.shape[1], self.n_nodes, self.n_nodes):
            raise ValueError('GRNN sequence/GSO shape mismatch')
        if x.shape[2:] != (self.n_features, self.n_nodes) or x.shape[1] < 1:
            raise ValueError('GRNN input feature/node shape mismatch')
        inputs = list(x.unbind(1))
        z0 = x.new_zeros(x.shape[0], self.hidden_dim, self.n_nodes) if hidden is None else hidden
        states = []
        outputs = []
        for t in range(x.shape[1]):
            a = self.input_bias.unsqueeze(0).expand(x.shape[0], -1, self.n_nodes)
            b = self.hidden_bias.unsqueeze(0).expand(x.shape[0], -1, self.n_nodes)
            for k in range(self.filter_taps):
                a = a + self.input_taps[k] @ _delayed(inputs, shifts, t, k)
                # Hidden sequence begins with z[-1]; higher unavailable lags are zero.
                source_index = t - 1 - k
                z = z0 if source_index == -1 else (states[source_index] if source_index >= 0 else torch.zeros_like(z0))
                for j in range(t - k + 1, t + 1):
                    if j >= 0:
                        z = z @ shifts[:, j]
                b = b + self.hidden_taps[k] @ z
            states.append(torch.tanh(a + b))
            y = self.output_bias.unsqueeze(0).expand(x.shape[0], -1, self.n_nodes)
            for k in range(self.output_taps):
                y = y + self.output_filter[k] @ _delayed(states, shifts, t, k)
            local = self.readout(torch.tanh(y).transpose(1, 2)).transpose(1, 2)
            outputs.append(torch.relu(self.action_head(local.reshape(x.shape[0], -1))))
        return torch.stack(outputs, 1), torch.stack(states, 1)


def encode_observations(observations, n_nodes, device, feature_indices=None,
                        use_raw_x=False, normalize_gso=False):
    xs, shifts = [], []
    for obs in observations:
        feature = obs['raw_x'] if use_raw_x else obs['x']
        x = np.asarray(feature, dtype=np.float32)
        if feature_indices is not None:
            x = x[:, feature_indices]
        if 'gso' in obs:
            shift = np.asarray(obs['gso'], dtype=np.float32)
        else:
            shift = np.zeros((n_nodes, n_nodes), dtype=np.float32)
            edges = np.asarray(obs['edge_index'], dtype=np.int64)
            np.add.at(shift, (edges[0], edges[1]), 1.)
        if normalize_gso:
            # Explicit adaptation, disabled by default; no hidden normalization.
            shift = shift / max(float(np.linalg.norm(shift, ord=np.inf)), 1.)
        if x.shape[0] != n_nodes or shift.shape != (n_nodes, n_nodes):
            raise ValueError('GRNN observation shape mismatch')
        if not np.isfinite(x).all() or not np.isfinite(shift).all():
            raise ValueError('Non-finite GRNN observation')
        xs.append(x.T); shifts.append(shift)
    return (torch.as_tensor(np.stack(xs), device=device).unsqueeze(0),
            torch.as_tensor(np.stack(shifts), device=device).unsqueeze(0))



def encode_replay_batch(sequences, n_nodes, device, feature_indices=None,
                        use_raw_x=False, normalize_gso=False):
    """Construct unweighted replay shifts on the device from compact edges.

    All additions are float32 integers no larger than 2**24, hence exact even
    for duplicate edges. Explicit weighted GSOs and normalization use the
    original encoder. The returned layout matches the original torch.cat.
    """
    def original():
        encoded = [encode_observations(s, n_nodes, device, feature_indices,
                                      use_raw_x, normalize_gso) for s in sequences]
        return torch.cat([v[0] for v in encoded]), torch.cat([v[1] for v in encoded])

    if normalize_gso or any('gso' in obs for seq in sequences for obs in seq):
        return original()
    length = len(sequences[0])
    if any(len(seq) != length for seq in sequences):
        return original()
    features, indices = [], []
    for batch, sequence in enumerate(sequences):
        xs = []
        for step, obs in enumerate(sequence):
            x = np.asarray(obs['raw_x'] if use_raw_x else obs['x'], dtype=np.float32)
            if feature_indices is not None:
                x = x[:, feature_indices]
            if x.shape[0] != n_nodes:
                raise ValueError('GRNN observation shape mismatch')
            if not np.isfinite(x).all():
                raise ValueError('Non-finite GRNN observation')
            edges = np.asarray(obs['edge_index'], dtype=np.int64)
            if (edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] > 2**24
                    or (edges < 0).any() or (edges >= n_nodes).any()):
                return original()
            offset = (batch * length + step) * n_nodes * n_nodes
            indices.append(offset + edges[0] * n_nodes + edges[1])
            xs.append(x.T)
        features.append(np.stack(xs))
    x = torch.as_tensor(np.ascontiguousarray(np.stack(features)), device=device)
    shifts = torch.zeros((len(sequences), length, n_nodes, n_nodes),
                         dtype=torch.float32, device=device)
    index = torch.as_tensor(np.concatenate(indices), device=device)
    shifts.view(-1).scatter_add_(0, index, torch.ones(index.shape, dtype=torch.float32, device=device))
    return x, shifts


class SequentialReplay:
    """Whole chronological episodes; early physical termination is valid."""
    def __init__(self, capacity=5000, horizon=3):
        self.capacity, self.horizon = int(capacity), int(horizon)
        self.episodes = deque(maxlen=self.capacity)

    def append(self, episode):
        if not episode or len(episode) > self.horizon or not episode[-1]['done']:
            raise ValueError('Replay requires a completed episode up to horizon')
        if any(t['done'] for t in episode[:-1]):
            raise ValueError('Replay sequence crosses an episode boundary')
        self.episodes.append(copy.deepcopy(episode))

    def sample(self, batch_size):
        if not self.episodes:
            raise ValueError('Empty sequential replay')
        indices = np.random.randint(len(self.episodes), size=batch_size)
        return [self.episodes[int(i)] for i in indices]

    def state_dict(self, *, copy_state=True):
        state = dict(capacity=self.capacity, horizon=self.horizon, episodes=list(self.episodes))
        return copy.deepcopy(state) if copy_state else state

    def load_state_dict(self, state):
        self.capacity, self.horizon = state['capacity'], state['horizon']
        self.episodes = deque(copy.deepcopy(state['episodes']), maxlen=self.capacity)

    def __len__(self):
        return len(self.episodes)


class NativeExplorer:
    """Sparse equivalent of the dense visit table plus exhausted-prefix masks.

    select returns None when this prefix must be backtracked. The caller must
    restore/replay its parent environment state and meter that cost. Completed
    terminal prefixes and exhausted child subtrees are excluded without a PF.
    """
    def __init__(self, n_actions, epsilon_min=.1, epsilon=1.):
        self.n_actions, self.epsilon_min, self.epsilon = n_actions, epsilon_min, epsilon
        self.visits = {}
        self.completed = set()
        self.blocked = {}
        self.initial_flow = None
        self.backtracks = 0

    def counts(self, prefix):
        return self.visits.get(tuple(prefix), np.zeros(self.n_actions, dtype=np.int64))

    def mark_exhausted(self, prefix):
        prefix = tuple(prefix)
        if prefix:
            self.blocked.setdefault(prefix[:-1], set()).add(prefix[-1])
        self.backtracks += 1

    def select(self, q, obs, prefix, explore=True):
        prefix = tuple(prefix)
        mask = np.asarray(obs['mask'], bool).copy()
        for a in self.blocked.get(prefix, set()):
            mask[a] = False
        for a in np.flatnonzero(mask):
            if prefix + (int(a),) in self.completed:
                mask[a] = False
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            return None
        if 'action_flow' not in obs:
            raise ValueError('Native GRNN exploration requires common observed action_flow')
        flow = np.abs(np.asarray(obs['action_flow'], dtype=np.float64))
        if flow.shape != (self.n_actions,) or not np.isfinite(flow).all():
            raise ValueError('Invalid native flow-prior vector')
        if not prefix and self.initial_flow is None:
            self.initial_flow = flow.copy()
        counts = self.counts(prefix)
        scores = flow if explore and np.random.random() < self.epsilon else np.asarray(q)
        selected = int(candidates[np.argmax(scores[candidates] / np.sqrt(counts[candidates] + 1))])
        self.visits.setdefault(prefix, np.zeros(self.n_actions, dtype=np.int64))[selected] += 1
        if self.initial_flow is not None:
            denominator = float(self.initial_flow.sum())
            if denominator > 0:
                ratio = np.sum(self.initial_flow / np.sqrt(self.counts(()) + 1)) / denominator
                self.epsilon = float(np.clip(ratio, self.epsilon_min, 1.))
            else:
                # Zero-flow prior has no information; explicit finite limit.
                self.epsilon = self.epsilon_min
        return selected

    def state_dict(self, *, copy_state=True):
        return copy.deepcopy(self.__dict__) if copy_state else dict(self.__dict__)

    def load_state_dict(self, state):
        self.__dict__.update(copy.deepcopy(state))


class GRNNLearner:
    DEFAULTS = dict(learning_rate=.005, gamma=.99, batch_size=32, replay_capacity=5000,
                    horizon=3, hidden_dim=48, output_dim=48, filter_taps=3, output_taps=3,
                    readout_dim=2, epsilon_min=.1, epsilon=1., target_interval=1,
                    feature_indices=None, use_raw_x=False, normalize_gso=False,
                    reward_scale=1., max_grad_norm=None)

    def __init__(self, n_nodes, n_features, n_actions, config=None, device='cpu'):
        self.config = dict(self.DEFAULTS); self.config.update(config or {})
        self.n_nodes, self.n_features, self.n_actions = n_nodes, n_features, n_actions
        chosen = self.config['feature_indices']
        width = len(chosen) if chosen is not None else n_features
        params = {k:self.config[k] for k in ['hidden_dim','output_dim','filter_taps','output_taps','readout_dim']}
        self.model = TimeVaryingGraphQ(n_nodes, width, n_actions, **params).to(device)
        self.target = copy.deepcopy(self.model).eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config['learning_rate'])
        self.replay = SequentialReplay(self.config['replay_capacity'], self.config['horizon'])
        self.explorer = NativeExplorer(n_actions, self.config['epsilon_min'], self.config['epsilon'])
        self.histories = {(): []}
        self.episodes = self.update_count = 0

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _encode(self, observations):
        return encode_observations(observations, self.n_nodes, self.device,
            self.config['feature_indices'], self.config['use_raw_x'], self.config['normalize_gso'])

    def begin_episode(self):
        self.histories = {(): []}

    @torch.no_grad()
    def q_values(self, observations):
        return self.model(*self._encode(observations))[0][0, -1].cpu().numpy()

    def act(self, obs, prefix=(), explore=True):
        prefix = tuple(prefix)
        if prefix not in self.histories:
            raise ValueError('GRNN prefix history absent; restore/replay observations first')
        history = self.histories[prefix] + [copy.deepcopy(obs)]
        q = self.q_values(history)
        action = self.explorer.select(q, obs, prefix, explore)
        if action is None:
            self.explorer.mark_exhausted(prefix)
        else:
            self.histories[prefix + (action,)] = history
        return action

    def observe_episode(self, transitions, prefix=None):
        self.replay.append(transitions)
        chain = tuple(t['action'] for t in transitions) if prefix is None else tuple(prefix)
        self.explorer.completed.add(chain)
        self.episodes += 1
        if self.episodes % self.config['target_interval'] == 0:
            self.target.load_state_dict(self.model.state_dict())

    def update(self, gradient_steps=1):
        losses = []
        if not self.replay:
            return dict(loss=None, gradient_steps=0, replay_episodes=0)
        for _ in range(gradient_steps):
            episodes = self.replay.sample(self.config['batch_size'])
            # Group by length: no padded observations can influence recurrence/loss.
            predictions, targets = [], []
            for length in sorted({len(e) for e in episodes}):
                group = [e for e in episodes if len(e) == length]
                sequences = [[e[0]['obs']] + [t['next_obs'] for t in e] for e in group]
                xs, gs = encode_replay_batch(sequences, self.n_nodes, self.device,
                    self.config['feature_indices'], self.config['use_raw_x'], self.config['normalize_gso'])
                current, _ = self.model(xs[:, :-1], gs[:, :-1])
                actions = torch.as_tensor([[t['action'] for t in e] for e in group], device=self.device)
                predictions.append(current.gather(-1, actions.unsqueeze(-1)).flatten())
                with torch.no_grad():
                    future, _ = self.target(xs, gs)
                    future = future[:, 1:]
                    mask = torch.as_tensor(np.stack([[t['next_obs']['mask'] for t in e] for e in group]),
                                           dtype=torch.bool, device=self.device)
                    dones = torch.as_tensor([[t['done'] for t in e] for e in group], device=self.device)
                    if ((~mask.any(-1)) & (~dones)).any():
                        raise ValueError('Nonterminal replay state has no legal action')
                    best = future.masked_fill(~mask, -torch.inf).max(-1).values
                    best = torch.where(dones, torch.zeros_like(best), best)
                    rewards = torch.as_tensor([[t['reward'] for t in e] for e in group],
                                              dtype=torch.float32, device=self.device)
                    targets.append((rewards * self.config['reward_scale'] + self.config['gamma'] * best).flatten())
            loss = nn.functional.mse_loss(torch.cat(predictions), torch.cat(targets))
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite recurrent TD loss')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.config['max_grad_norm'] is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'], error_if_nonfinite=True)
            elif any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise FloatingPointError('Non-finite recurrent TD gradient')
            self.optimizer.step()
            self.update_count += 1; losses.append(float(loss.item()))
        return dict(loss=float(np.mean(losses)), gradient_steps=len(losses), replay_episodes=len(self.replay))

    def state_dict(self, *, copy_state=True):
        state = dict(model=self.model.state_dict(), target=self.target.state_dict(),
            optimizer=self.optimizer.state_dict(), replay=self.replay.state_dict(copy_state=False),
            explorer=self.explorer.state_dict(copy_state=False),
            histories=self.histories, config=self.config, episodes=self.episodes, update_count=self.update_count,
            n_nodes=self.n_nodes, n_features=self.n_features, n_actions=self.n_actions, rng=capture_rng())
        return copy.deepcopy(state) if copy_state else state

    def serialization_state(self):
        """Live view for synchronous torch.save; never retain or save asynchronously.

        Training must not mutate learner/replay until serialization completes.
        Default state_dict() remains an independent deep-copied snapshot.
        """
        return self.state_dict(copy_state=False)

    def load_state_dict(self, state, restore_random=True):
        if (state['n_nodes'], state['n_features'], state['n_actions']) != (self.n_nodes, self.n_features, self.n_actions):
            raise ValueError('GRNN checkpoint dimensions differ')
        self.model.load_state_dict(state['model']); self.target.load_state_dict(state['target'])
        self.optimizer.load_state_dict(state['optimizer']); self.replay.load_state_dict(state['replay'])
        self.explorer.load_state_dict(state['explorer']); self.histories = copy.deepcopy(state['histories'])
        self.config = dict(state['config']); self.episodes = state['episodes']; self.update_count = state['update_count']
        if restore_random: restore_rng(state['rng'])
