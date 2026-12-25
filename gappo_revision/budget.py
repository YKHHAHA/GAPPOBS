"""Actual simulator work, distinct ordered candidates, and coverage."""
from __future__ import annotations

from collections import Counter


class WorkBudget:
    def __init__(self, env_step_limit):
        self.limit = int(env_step_limit)
        self.counts = Counter()

    def available(self):
        return self.counts['env_steps'] < self.limit

    def attempted_step(self):
        if not self.available():
            raise RuntimeError('Environment-transition budget exhausted')
        self.counts['env_steps'] += 1

    def record(self, info):
        # env_steps is charged before execution, including a failed attempt.
        for key, value in info.get('work_delta', {}).items():
            if key != 'env_steps':
                self.counts[key] += int(value)

    def report(self):
        return {'limit': self.limit, **dict(self.counts)}


class CandidateSet:
    def __init__(self):
        self.rows = {}
        self.duplicates = 0
        self.terminals = Counter()
        self.unknown = []

    def add(self, path, info):
        key = tuple(int(a) for a in path)
        if not key or len(key) > 3 or len(set(key)) != len(key):
            raise ValueError('A candidate must be an actual ordered physical-action prefix')
        if info.get('status') not in ('SOLVED', 'RESOLVED', 'OK', 'PHYSICAL_TERMINAL'):
            raise ValueError('Only solved physical completions can be scored')
        if key in self.rows:
            self.duplicates += 1
            if abs(self.rows[key]['loss_mw'] - float(info['loss_mw'])) > 1e-5:
                raise ValueError('Same ordered candidate has inconsistent deterministic consequence')
            return
        reason = info['terminal_reason']
        self.rows[key] = {'path': list(key), 'length': len(key),
                          'terminal_reason': reason, 'loss_mw': float(info['loss_mw'])}
        self.terminals[reason] += 1

    def report(self, k=1200, exact_length=None):
        rows = sorted((r for r in self.rows.values() if exact_length is None or r['length'] == exact_length),
                      key=lambda r: (-r['loss_mw'], r['path']))
        n = min(int(k), len(rows))
        return {'target_k': k, 'actual_distinct': len(rows), 'all_valid_distinct': len(self.rows), 'populated_k': n,
                'candidate_universe': 'exactly_3' if exact_length == 3 else 'at_most_3',
                'target_reached': len(rows) >= k,
                'stll_at_target': sum(r['loss_mw'] for r in rows[:k]) if len(rows) >= k else None,
                'stll_at_populated_k': sum(r['loss_mw'] for r in rows[:n]),
                'duplicates': self.duplicates, 'terminal_counts': dict(self.terminals),
                'length_counts': dict(Counter(r['length'] for r in self.rows.values())),
                'unknown_attempts': len(self.unknown), 'candidates': rows}
