"""Per-environment exact-input solver memo. Development candidate, opt-in.

Every search transition is still executed and charged. Keys bind complete solver
inputs/options, and the cache exists only within one fixed runtime process.
Only numerical results are reused; no UNKNOWN is turned into infeasibility.
"""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import pickle
import time


class SolverMemo:
    def __init__(self, max_entries=0):
        if not isinstance(max_entries, int) or max_entries < 0:
            raise ValueError('solver_cache_entries must be a nonnegative integer')
        self.max_entries = max_entries
        self.caches = {name: OrderedDict() for name in ('pf', 'opf', 'fallback')}

    @staticmethod
    def _add(work, key, value=1):
        work[key] = work.get(key, 0) + int(value)

    @staticmethod
    def _clear_old_times(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).endswith('elapsed_us'):
                    value[key] = 0
                else:
                    SolverMemo._clear_old_times(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                SolverMemo._clear_old_times(item)

    def call(self, kind, function, case, work, **options):
        from .ac_solver import residual_mva
        from .ac_recovery import check_solution
        self._add(work, kind + '_requests')
        started = time.perf_counter_ns()
        raw = pickle.dumps((kind, case, sorted(options.items())), protocol=5) if self.max_entries else None
        fingerprint = hashlib.sha256(raw).hexdigest() if raw is not None else None
        key = (function, fingerprint)
        cache = self.caches[kind]
        if key in cache and cache[key][0] == raw:
            _, stored = cache.pop(key)
            cache[key] = (raw, stored)
            result, diagnostic = deepcopy(stored)
            if diagnostic.get('accepted'):
                if kind == 'pf' and not residual_mva(result) <= 1e-4:
                    raise RuntimeError('Cached PF failed original residual acceptance')
                if kind == 'fallback' and not check_solution(case, result)['accepted']:
                    raise RuntimeError('Cached recovery failed original independent check')
            # Direct OPF still undergoes its original independent caller check.
            self._clear_old_times(diagnostic)
            diagnostic['solver_cache_hit'] = True
            diagnostic['solver_cache_input_sha256'] = fingerprint
            self._add(work, kind + '_cache_hits')
            self._add(work, kind + '_cache_wall_us', (time.perf_counter_ns()-started)//1000)
            return result, diagnostic
        self._add(work, kind + '_cache_misses')
        self._add(work, kind + '_cache_wall_us', (time.perf_counter_ns()-started)//1000)
        if kind in ('pf', 'opf'):
            self._add(work, kind + '_calls')
        else:
            self._add(work, 'recovery_fallback_calls')
        started = time.perf_counter_ns()
        try:
            value = function(case, work, **options) if kind == 'fallback' else function(case, **options)
        finally:
            self._add(work, kind + '_solver_wall_us', (time.perf_counter_ns()-started)//1000)
        # The fallback may depend on its own warm PIPS context. Cache only the
        # complete accepted endpoint; never intercept its internal calls.
        if self.max_entries and (kind != 'fallback' or value[1].get('accepted')):
            cache[key] = (raw, deepcopy(value))
            if len(cache) > self.max_entries:
                cache.popitem(last=False)
                self._add(work, kind + '_cache_evictions')
        if self.max_entries:
            value[1]['solver_cache_hit'] = False
            value[1]['solver_cache_input_sha256'] = fingerprint
        return value
