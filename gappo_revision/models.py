"""Auditable actor/critic adaptations. Inputs always retain physical node order.

GAPPO follows final2/Agent.py (four GATv2 layers). PPO follows the original
comparison_algorithms/PPO/Agent.py flat-state MLP, not node-wise pooling.
Islanding is an independent implementation of Badakhshan et al. (2025).
GCAPS follows the executed RL_Training/bus_123 path of Jacob et al. (2024),
commit 489e5529c23910953abae0419e3d82a3f09a176c; see reference/GCAPS.
All external policies use adapted one-line categorical actions.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, global_mean_pool


class NodeNormalizer(nn.Module):
    """Training-only feature moments; forward never changes statistics."""
    def __init__(self, n_features, enabled=False, clip=10.0):
        super().__init__()
        self.enabled = bool(enabled)
        self.clip = float(clip)
        self.register_buffer('mean', torch.zeros(n_features, dtype=torch.float64))
        self.register_buffer('var', torch.ones(n_features, dtype=torch.float64))
        self.register_buffer('count', torch.tensor(0., dtype=torch.float64))

    @torch.no_grad()
    def update(self, observations):
        if not self.enabled or not observations:
            return
        x = torch.cat([torch.as_tensor(o['x'], dtype=torch.float64,
                                     device=self.mean.device) for o in observations])
        if not torch.isfinite(x).all():
            raise ValueError('Non-finite training observation')
        n = x.shape[0]
        delta = x.mean(0) - self.mean
        total = self.count + n
        variance = (self.var * self.count + x.var(0, unbiased=False) * n
                    + delta.square() * self.count * n / total) / total
        self.mean.add_(delta * n / total)
        self.var.copy_(variance)
        self.count.copy_(total)

    def forward(self, x):
        if self.enabled and self.count.item() > 0:
            return ((x - self.mean.to(x.dtype)) / torch.sqrt(
                self.var.to(x.dtype) + 1e-8)).clamp(-self.clip, self.clip)
        return x


class ActorCriticBase(nn.Module):
    def __init__(self, n_nodes, n_features, n_actions, state_norm=False, **kwargs):
        super().__init__()
        self.n_nodes, self.n_features, self.n_actions = n_nodes, n_features, n_actions
        self.normalizer = NodeNormalizer(n_features, state_norm)

    @property
    def device(self):
        return next(self.parameters()).device

    def tensors(self, observations):
        if isinstance(observations, dict):
            observations = [observations]
        if not observations:
            raise ValueError('Empty observation batch')
        xs, edges = [], []
        for i, o in enumerate(observations):
            x = torch.as_tensor(o['x'], dtype=torch.float32, device=self.device)
            if x.shape != (self.n_nodes, self.n_features) or not torch.isfinite(x).all():
                raise ValueError('Observation x shape/finite check failed')
            edge = torch.as_tensor(o['edge_index'], dtype=torch.long, device=self.device)
            if edge.ndim != 2 or edge.shape[0] != 2:
                raise ValueError('edge_index must be [2,E]')
            if edge.numel() and (edge.min() < 0 or edge.max() >= self.n_nodes):
                raise ValueError('edge_index out of range')
            xs.append(self.normalizer(x))
            edges.append(edge + i * self.n_nodes)
        batch = torch.arange(len(xs), device=self.device).repeat_interleave(self.n_nodes)
        return torch.cat(xs), torch.cat(edges, 1), batch


class GraphAttentionActorCritic(ActorCriticBase):
    def __init__(self, n_nodes, n_features, n_actions, hidden_dim=32, heads=2,
                 fc_hidden_dim=64, attention='gatv2', actor_readout='global', **kwargs):
        super().__init__(n_nodes, n_features, n_actions, **kwargs)
        if actor_readout not in {'global', 'line_endpoints'}:
            raise ValueError('actor_readout must be global or line_endpoints')
        self.actor_readout = actor_readout
        conv = GATv2Conv if attention == 'gatv2' else GATConv
        self.convs = nn.ModuleList([conv(n_features if i == 0 else hidden_dim * heads,
                                        hidden_dim, heads=heads) for i in range(4)])
        self.fc = nn.Linear(hidden_dim * heads, fc_hidden_dim)
        self.actor = nn.Linear(fc_hidden_dim, n_actions)
        self.critic = nn.Linear(fc_hidden_dim, 1)
        if actor_readout == 'line_endpoints':
            # Construct after the original heads so common trunk/critic initial
            # weights stay identical for a paired initialization seed.
            self.actor = nn.Sequential(
                nn.Linear(2 * hidden_dim * heads + fc_hidden_dim, fc_hidden_dim),
                nn.ReLU(), nn.Linear(fc_hidden_dim, 1))

    def forward(self, observations):
        if isinstance(observations, dict):
            observations = [observations]
        x, edge, batch = self.tensors(observations)
        for conv in self.convs:
            x = torch.relu(conv(x, edge))
        h = torch.relu(self.fc(global_mean_pool(x, batch)))
        if self.actor_readout == 'global':
            logits = self.actor(h)
        else:
            endpoints = []
            for i, obs in enumerate(observations):
                ends = torch.as_tensor(obs['action_edges'], dtype=torch.long, device=self.device)
                if ends.shape != (2, self.n_actions):
                    raise ValueError('action_edges must be [2,n_actions] in stable action order')
                if ends.min() < 0 or ends.max() >= self.n_nodes:
                    raise ValueError('action_edges out of range')
                endpoints.append(ends + i * self.n_nodes)
            ends = torch.stack(endpoints)
            left, right = x[ends[:, 0]], x[ends[:, 1]]
            # Undirected physical line: swapping its two endpoint labels must
            # not change its score. No flow, capacity or additional feature.
            features = torch.cat(((left + right) / 2, (left - right).abs(),
                                  h[:, None, :].expand(-1, self.n_actions, -1)), dim=-1)
            logits = self.actor(features).squeeze(-1)
        return logits, self.critic(h).squeeze(-1)


class FlatActorCritic(ActorCriticBase):
    def __init__(self, n_nodes, n_features, n_actions, fc_hidden_dim=64, **kwargs):
        super().__init__(n_nodes, n_features, n_actions, **kwargs)
        self.fc1 = nn.Linear(n_nodes * n_features, 2 * fc_hidden_dim)
        self.fc2 = nn.Linear(2 * fc_hidden_dim, fc_hidden_dim)
        self.actor = nn.Linear(fc_hidden_dim, n_actions)
        self.critic = nn.Linear(fc_hidden_dim, 1)

    def forward(self, observations):
        x, _, _ = self.tensors(observations)
        h = torch.relu(self.fc1(x.reshape(-1, self.n_nodes * self.n_features)))
        h = torch.relu(self.fc2(h))
        return self.actor(h), self.critic(h).squeeze(-1)


def _mlp(widths, activation=nn.Tanh):
    layers = []
    for a, b in zip(widths[:-1], widths[1:]):
        layers.extend([nn.Linear(a, b), activation()])
    return nn.Sequential(*layers)


class IslandingActorCritic(ActorCriticBase):
    """Normalized GCN -> ReLU -> GCN -> ReLU -> Linear/ReLU -> mean readout.

    No unlicensed author source is copied. Common six physical features replace
    original voltage features; stochastic categorical PPO replaces Bernoulli.
    training3.py passes pi/vf=[features_dim,features_dim] into CustomPolicy.
    Retain both 128-wide trunks and its two-linear-layer value head; remove
    only the source value head's final Tanh because the common task return is
    not bounded to [-1,1]. This is an explicit value-regression adaptation.
    """
    def __init__(self, n_nodes, n_features, n_actions, features_dim=128, **kwargs):
        super().__init__(n_nodes, n_features, n_actions, **kwargs)
        self.conv1 = GCNConv(n_features, features_dim)
        self.conv2 = GCNConv(features_dim, features_dim)
        self.projection = nn.Linear(features_dim, features_dim)
        self.pi = _mlp([features_dim, features_dim, features_dim])
        self.vf = _mlp([features_dim, features_dim, features_dim])
        self.actor = nn.Linear(features_dim, n_actions)
        self.critic = nn.Sequential(nn.Linear(features_dim, features_dim), nn.Linear(features_dim, 1))

    def forward(self, observations):
        x, edge, batch = self.tensors(observations)
        x = torch.relu(self.conv1(x, edge))
        x = torch.relu(self.conv2(x, edge))
        h = global_mean_pool(torch.relu(self.projection(x)), batch)
        return self.actor(self.pi(h)), self.critic(self.vf(h)).squeeze(-1)


class CapsuleActorCritic(ActorCriticBase):
    """Released 123-bus GCAPS polynomial capsules plus separate global context.

    Retains independent capsule projections of [F, LF, L^2F], learned node
    aggregation, context MLP, concatenation fusion and separate policy/value
    trunks. The author implementation does NOT exponentiate F per capsule;
    this adaptation deliberately follows that executable version. Context uses
    flattened COMMON node features instead of unavailable restoration fields.
    """
    def __init__(self, n_nodes, n_features, n_actions, features_dim=128,
                 capsule_dim=256, n_capsules=3, polynomial_order=2, **kwargs):
        super().__init__(n_nodes, n_features, n_actions, **kwargs)
        self.polynomial_order = polynomial_order
        width = capsule_dim * n_capsules
        self.init_embed = nn.Linear(n_features, width)
        self.capsules = nn.ModuleList([nn.Linear(width * (polynomial_order + 1),
                                                capsule_dim) for _ in range(n_capsules)])
        self.graph_projection = nn.Linear(width, features_dim)
        self.node_aggregation = nn.Sequential(nn.Linear(n_nodes, 2 * features_dim),
                                             nn.Linear(2 * features_dim, features_dim))
        self.global_context = nn.Sequential(nn.Linear(n_nodes * n_features, 2 * features_dim),
                                            nn.Linear(2 * features_dim, features_dim))
        self.fusion = nn.Sequential(nn.Linear(2 * features_dim, 4 * features_dim),
                                    nn.LeakyReLU(), nn.Linear(4 * features_dim, features_dim))
        widths = [features_dim, features_dim, 2 * features_dim, 2 * features_dim, features_dim]
        self.pi, self.vf = _mlp(widths), _mlp(widths)
        self.actor = nn.Linear(features_dim, n_actions)
        self.critic = nn.Sequential(nn.Linear(features_dim, 2 * features_dim),
                                    nn.Linear(2 * features_dim, 2 * features_dim),
                                    nn.Linear(2 * features_dim, 1))

    def forward(self, observations):
        x, edge, batch = self.tensors(observations)
        b = int(batch[-1].item()) + 1
        # Sparse combinatorial Laplacian multiplication avoids N^2 memory on IT.
        source, target = edge
        degree = torch.bincount(source, minlength=x.shape[0]).to(x.dtype).unsqueeze(1)
        f = self.init_embed(x)
        powers = [f]
        for _ in range(self.polynomial_order):
            neighbour_sum = torch.zeros_like(f).index_add_(0, source, f[target])
            f = degree * f - neighbour_sum
            powers.append(f)
        poly = torch.cat(powers, -1)
        capsules = torch.cat([layer(poly) for layer in self.capsules], -1)
        graph = self.graph_projection(capsules).reshape(b, self.n_nodes, -1)
        graph = self.node_aggregation(graph.transpose(1, 2)).mean(1)
        context = self.global_context(x.reshape(b, -1))
        h = self.fusion(torch.cat([graph, context], -1))
        return self.actor(self.pi(h)), self.critic(self.vf(h)).squeeze(-1)


def build_model(method, n_nodes, n_features, n_actions, **kwargs):
    key = method.lower().replace('_', '-').replace(' ', '-')
    if key in {'gappo', 'gappo+bs', 'gatv2', 'gatv2-ppo', 'a2c', 'gappo-a2c'}:
        return GraphAttentionActorCritic(n_nodes, n_features, n_actions, **kwargs)
    if key in {'gat', 'gat-ppo', 'gappo-gat'}:
        return GraphAttentionActorCritic(n_nodes, n_features, n_actions, attention='gat', **kwargs)
    if key in {'ppo', 'mlp', 'mlp-ppo', 'flat-ppo'}:
        return FlatActorCritic(n_nodes, n_features, n_actions, **kwargs)
    if key in {'islanding', 'islanding-gcn-ppo', 'gcn-ppo'}:
        return IslandingActorCritic(n_nodes, n_features, n_actions, **kwargs)
    if key in {'gcaps', 'gcaps-ppo'}:
        return CapsuleActorCritic(n_nodes, n_features, n_actions, **kwargs)
    raise ValueError(f'Unknown actor/critic method: {method}')
