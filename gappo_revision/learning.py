"""On-policy updates with explicit normalization and resumable random state."""
from __future__ import annotations

import copy
import random
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def action_distribution(logits, observations, use_mask=True):
    if isinstance(observations, dict):
        observations = [observations]
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Non-finite policy logits')
    if use_mask:
        mask = torch.as_tensor(np.stack([o['mask'] for o in observations]),
                               dtype=torch.bool, device=logits.device)
        if mask.shape != logits.shape or not mask.any(-1).all():
            raise ValueError('No legal action or incorrect action-mask shape')
        # -inf is clamped to float32.min by Categorical.entropy; entropy weights
        # >1 can overflow its backward path in torch 2.3. Finite -1e9 still gives
        # exactly zero invalid-action probability at our float32 precision.
        logits = logits.masked_fill(~mask, -1e9)
    return Categorical(logits=logits)


class RunningMoments:
    def __init__(self):
        self.mean, self.var, self.count = 0., 1., 0.

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        if not values.size:
            return
        delta = float(values.mean()) - self.mean
        total = self.count + values.size
        self.var = (self.var * self.count + float(values.var()) * values.size
                    + delta * delta * self.count * values.size / total) / total
        self.mean += delta * values.size / total
        self.count = total

    def state_dict(self):
        return dict(mean=self.mean, var=self.var, count=self.count)

    def load_state_dict(self, state):
        self.mean, self.var, self.count = state['mean'], state['var'], state['count']


def compute_gae(rollout, rewards, gamma, gae_lambda, last_value=0.):
    """Group interleaved workers by trajectory_id; never bridge completed episodes.

    next_value is required for each nonterminal segment tail if more than one
    trajectory is present. A trajectory_id may be a worker ID across completed
    episodes because done resets the reverse recursion. Truncations can provide
    trace_end=True and next_value to bootstrap without crossing a reset.
    """
    groups = defaultdict(list)
    for i, item in enumerate(rollout):
        groups[item.get('trajectory_id', 0)].append(i)
    advantages = np.zeros(len(rollout), dtype=np.float32)
    for indices in groups.values():
        running = 0.
        for position in range(len(indices) - 1, -1, -1):
            i = indices[position]
            item = rollout[i]
            done = bool(item['done'])
            tail = position == len(indices) - 1
            if done:
                nv = 0.
            elif 'next_value' in item:
                nv = float(item['next_value'])
            elif not tail:
                nv = float(rollout[indices[position + 1]]['value'])
            elif len(groups) == 1:
                nv = float(last_value)
            else:
                raise ValueError('Each worker segment tail needs next_value')
            delta = rewards[i] + gamma * nv * (not done) - float(item['value'])
            continuation = not done and not item.get('trace_end', False) and not tail
            running = delta + gamma * gae_lambda * continuation * running
            advantages[i] = running
    values = np.asarray([r['value'] for r in rollout], dtype=np.float32)
    return advantages, advantages + values


class OnPolicyLearner:
    DEFAULTS = dict(objective='kl_penalty', learning_rate=4.17e-3,
                    gamma=.9912, gae_lambda=.9070, epochs=9, minibatch_size=32,
                    clip_param=.2, target_kl=.01, initial_beta=1.,
                    entropy_coeff=1.2, value_coeff=.6589, max_grad_norm=.5,
                    reward_norm=False, advantage_norm=True, return_norm=True,
                    reward_scale=1., use_mask=True)

    def __init__(self, model, config=None, optimizer=None, scheduler=None):
        self.model = model
        self.config = dict(self.DEFAULTS)
        self.config.update(config or {})
        if self.config['objective'] not in {'kl_penalty', 'clip', 'a2c'}:
            raise ValueError('objective must be kl_penalty, clip, or a2c')
        self.optimizer = optimizer or torch.optim.Adam(model.parameters(),
                                                      lr=self.config['learning_rate'])
        self.scheduler = scheduler
        self.beta = float(self.config['initial_beta'])
        self.reward_moments = RunningMoments()
        self.update_count = self.gradient_steps = 0

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        actions, log_probs, values = self.act_batch([obs], deterministic)
        return int(actions[0]), float(log_probs[0]), float(values[0])

    @torch.no_grad()
    def act_batch(self, observations, deterministic=False):
        logits, values = self.model(observations)
        dist = action_distribution(logits, observations, self.config['use_mask'])
        actions = dist.probs.argmax(-1) if deterministic else dist.sample()
        return (actions.cpu().numpy(), dist.log_prob(actions).cpu().numpy(),
                values.cpu().numpy())

    @torch.no_grad()
    def values(self, observations):
        return self.model(observations)[1].cpu().numpy()

    def update_state_statistics(self, observations):
        """Call only AFTER update and BEFORE next rollout; evaluation never calls."""
        self.model.normalizer.update(observations)

    def update(self, rollout, last_value=0.):
        if not rollout:
            raise ValueError('Cannot update an empty rollout')
        rewards = np.asarray([item['reward'] for item in rollout], dtype=np.float64)
        if not np.isfinite(rewards).all():
            raise FloatingPointError('Unknown/non-finite reward cannot enter learning')
        raw_reward_mean = float(rewards.mean())
        if self.config['reward_norm']:
            self.reward_moments.update(rewards)
            rewards = rewards / np.sqrt(self.reward_moments.var + 1e-8)
        rewards = rewards * self.config['reward_scale']
        advantages, returns = compute_gae(rollout, rewards, self.config['gamma'],
                                          self.config['gae_lambda'], last_value)
        if self.config['advantage_norm']:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        if self.config['return_norm']:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        device = next(self.model.parameters()).device
        actions = torch.as_tensor([item['action'] for item in rollout], dtype=torch.long, device=device)
        old_lp = torch.as_tensor([item['log_prob'] for item in rollout], dtype=torch.float32, device=device)
        adv = torch.as_tensor(advantages, device=device)
        ret = torch.as_tensor(returns, device=device)
        stats = []
        # A2C is one on-policy update over the collected batch, never PPO epochs.
        epochs = 1 if self.config['objective'] == 'a2c' else self.config['epochs']
        batch_size = len(rollout) if self.config['objective'] == 'a2c' else self.config['minibatch_size']
        for _ in range(epochs):
            for ix in torch.randperm(len(rollout), device=device).split(batch_size):
                observations = [rollout[i]['obs'] for i in ix.tolist()]
                logits, values = self.model(observations)
                dist = action_distribution(logits, observations, self.config['use_mask'])
                lp = dist.log_prob(actions[ix])
                entropy = dist.entropy().mean()
                log_ratio = lp - old_lp[ix]
                ratio = log_ratio.exp()
                kl = (ratio - 1 - log_ratio).mean()
                if self.config['objective'] == 'a2c':
                    policy_loss = -(lp * adv[ix]).mean()
                elif self.config['objective'] == 'clip':
                    clipped = ratio.clamp(1 - self.config['clip_param'], 1 + self.config['clip_param'])
                    policy_loss = -torch.minimum(ratio * adv[ix], clipped * adv[ix]).mean()
                else:
                    policy_loss = -(ratio * adv[ix]).mean() + self.beta * kl
                value_loss = nn.functional.mse_loss(values, ret[ix])
                loss = policy_loss + self.config['value_coeff'] * value_loss - self.config['entropy_coeff'] * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite policy update')
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'], error_if_nonfinite=True)
                self.optimizer.step()
                self.gradient_steps += 1
                stats.append([policy_loss.item(), value_loss.item(), kl.item(), entropy.item()])
        mean = np.asarray(stats).mean(0)
        if self.config['objective'] == 'kl_penalty':
            if mean[2] > 1.5 * self.config['target_kl']:
                self.beta *= 2
            elif mean[2] < self.config['target_kl'] / 1.5:
                self.beta /= 2
            self.beta = float(np.clip(self.beta, 1e-6, 100))
        self.update_count += 1
        if self.scheduler is not None:
            self.scheduler.step()
        return dict(policy_loss=float(mean[0]), value_loss=float(mean[1]), kl=float(mean[2]),
                    entropy=float(mean[3]), beta=self.beta, gradient_steps=len(stats),
                    raw_reward_mean=raw_reward_mean, training_reward_mean=float(rewards.mean()),
                    reward_norm=self.config['reward_norm'], advantage_norm=self.config['advantage_norm'],
                    return_norm=self.config['return_norm'], objective=self.config['objective'])

    def state_dict(self):
        # Deep copy prevents a live optimizer update mutating an in-memory checkpoint.
        return copy.deepcopy(dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                                  scheduler=self.scheduler.state_dict() if self.scheduler else None,
                                  config=self.config, beta=self.beta, reward_moments=self.reward_moments.state_dict(),
                                  update_count=self.update_count, gradient_steps=self.gradient_steps,
                                  rng=capture_rng(), state_norm=self.model.normalizer.enabled))

    def load_state_dict(self, state, restore_random=True):
        if bool(state['state_norm']) != self.model.normalizer.enabled:
            raise ValueError('State-normalization configuration differs from checkpoint')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.config = dict(state['config'])
        self.beta = float(state['beta'])
        self.reward_moments.load_state_dict(state['reward_moments'])
        self.update_count, self.gradient_steps = state['update_count'], state['gradient_steps']
        if state['scheduler'] is not None:
            if self.scheduler is None:
                raise ValueError('Checkpoint requires its scheduler')
            self.scheduler.load_state_dict(state['scheduler'])
        if restore_random:
            restore_rng(state['rng'])
