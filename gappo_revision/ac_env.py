"""Stateful, three-outage, quasi-static AC-CFM-based cascade.

Derived mechanisms: Noebels et al., AC-CFM, BSD-3-Clause, pinned in reference/.
See ac_contract.json for deliberate differences; this is not a dynamic simulator.
"""
from copy import deepcopy
import time

import numpy as np
from pypower.idx_bus import BUS_I, BUS_TYPE, PD, QD, GS, BS, VM, VA, VMIN, VMAX, PQ, PV, REF, NONE
from pypower.idx_gen import GEN_BUS, PG, QG, QMIN, QMAX, VG, GEN_STATUS, PMIN, PMAX, MBASE
from pypower.idx_brch import F_BUS, T_BUS, BR_STATUS, RATE_A, PF, QF, PT, QT
from .ac_solver import clean_case, solve_pf, solve_opf
from .cases import load_ac_case, apparent_mean, matrix_hash, constraint_diagnostics
from .ac_recovery import solve_recovery_fallback, check_solution
from .ac_twoport import certify_infeasible
from .ac_solver_memo import SolverMemo
from .ac_current_certificate import construct_witness as current_bound_witness
from .ac_ratio_certificate import construct_witness as ratio_bound_witness

MODEL_CONTRACT = "ac-cfm-sequential-dev-v9"


class ACTransitionUnknown(RuntimeError):
    """Unresolved numerical transition: contains evidence, never a reward."""
    def __init__(self, reason, snapshot, info):
        super().__init__(reason)
        self.snapshot, self.info = snapshot, info


class ACTransitionError(RuntimeError):
    """Implementation/data error, deliberately distinct from numerical UNKNOWN."""
    def __init__(self, reason, snapshot, info):
        super().__init__(reason)
        self.snapshot, self.info = snapshot, info


class ACEnv:
    def __init__(self, case="39", *, base_case=None, max_actions=3, max_rounds=100,
                 dP_limit=0.15, P_overhead=0.1, Q_tolerance=0.1,
                 uvls_per_step=0.05, uvls_max_steps=5, pf_max_iter=30,
                 recovery_opf=True, numerical_retries=True, recovery_fallback=True,
                 feasibility_max_nfev=300, recovery_cost_maxiter=500,
                 certified_island_shutdown=True, certificate_max_cells=20000, solver_cache_entries=0):
        self._solver_memo = SolverMemo(solver_cache_entries)
        self.config = dict(max_actions=max_actions, max_rounds=max_rounds,
                           dP_limit=dP_limit, P_overhead=P_overhead,
                           Q_tolerance=Q_tolerance, uvls_per_step=uvls_per_step,
                           uvls_max_steps=uvls_max_steps, pf_max_iter=pf_max_iter,
                           recovery_opf=recovery_opf, numerical_retries=numerical_retries,
                           recovery_fallback=recovery_fallback, feasibility_max_nfev=feasibility_max_nfev,
                           recovery_cost_maxiter=recovery_cost_maxiter,
                           certified_island_shutdown=certified_island_shutdown,
                           certificate_max_cells=certificate_max_cells)
        if max_actions < 1 or max_rounds < 1 or not 0 < uvls_per_step*uvls_max_steps < 1:
            raise ValueError("Invalid action/round limit or UVLS settings")
        if dP_limit < 0 or P_overhead < 0 or Q_tolerance < 0:
            raise ValueError("Protection thresholds must be nonnegative")
        if feasibility_max_nfev < 1 or recovery_cost_maxiter < 1 or certificate_max_cells < 1:
            raise ValueError("Recovery solver budgets must be positive")
        if base_case is None:
            self.base, self.case_metadata = load_ac_case(case)
        else:
            self.base = clean_case(base_case)
            self.case_metadata = {"source": "explicit control case", "prepared_hash": matrix_hash(self.base)}
        self._validate_case(self.base)
        self.n_actions = len(self.base["branch"])
        self.total_initial_load = float(self.base["bus"][:, PD].sum())
        if self.total_initial_load <= 0:
            raise ValueError("Positive initial active demand is required")
        self._bus_row = {int(v): i for i, v in enumerate(self.base["bus"][:, BUS_I])}
        self.action_edges = np.array([[self._bus_row[int(v)] for v in self.base["branch"][:, col]]
                                      for col in (F_BUS, T_BUS)], dtype=np.int64)
        self.work = dict.fromkeys(("pf_calls", "opf_calls", "env_steps", "env_resets",
                                 "pf_wall_us", "opf_wall_us", "feasibility_calls", "feasibility_nfev",
                                 "feasibility_function_calls", "feasibility_jacobian_calls",
                                 "feasibility_wall_us", "pips_fallback_calls", "slsqp_calls",
                                 "slsqp_iterations", "slsqp_wall_us", "slsqp_scale_retries",
                                 "recovery_fallback_wall_us", "infeasibility_certificate_calls",
                                 "infeasibility_certificate_wall_us", "infeasibility_certificate_cells"), 0)
        self.reset()

    @staticmethod
    def _validate_case(case):
        for key in ("bus", "gen", "branch"):
            if not np.isfinite(case[key]).all():
                raise ValueError(f"Non-finite input {key}")
        ids = case["bus"][:, BUS_I]
        if len(set(ids)) != len(ids) or np.any(ids != np.floor(ids)):
            raise ValueError("Bus IDs must be unique integers")
        if not np.isin(case["gen"][:, GEN_BUS], ids).all() or not np.isin(case["branch"][:, :2], ids).all():
            raise ValueError("Unknown device bus ID")
        if np.any(case["bus"][:, PD] < 0):
            raise ValueError("Negative active demand must be represented as explicit generation")
        if np.any(case["branch"][:, RATE_A] <= 0):
            raise ValueError("Every AC cascade line requires a positive MVA rating")
        if "gencost" not in case:
            case["gencost"] = np.tile([2, 0, 0, 3, 0.01, 1, 0], (len(case["gen"]), 1))
        if case["branch"].shape[1] < 17:
            case["branch"] = np.pad(case["branch"], ((0, 0), (0, 17-case["branch"].shape[1])))

    def reset(self):
        self.state = deepcopy(self.base)
        self.uvls_count = np.zeros(len(self.state["bus"]), dtype=np.int64)
        self.q_limited = np.zeros(len(self.state["bus"]), dtype=bool)
        self.decisions, self.events, self.diagnostics = [], [], []
        self.done, self.status, self.terminal_reason = False, "READY", None
        self.component_signatures = {tuple(rows.tolist()) for rows in self._components()}
        self.work["env_resets"] += 1
        self.last_valid_state = deepcopy(self.state)
        return self._obs()

    def snapshot(self):
        return deepcopy({"state": self.state, "uvls_count": self.uvls_count,
                         "q_limited": self.q_limited, "decisions": self.decisions,
                         "events": self.events, "diagnostics": self.diagnostics,
                         "done": self.done, "status": self.status,
                         "terminal_reason": self.terminal_reason, "work": self.work,
                         "last_valid_state": self.last_valid_state,
                         "component_signatures": [list(v) for v in sorted(self.component_signatures)],
                         "case_hash": self.case_metadata["prepared_hash"], "config": self.config,
                         "model_contract": MODEL_CONTRACT})

    def restore(self, snapshot):
        if (snapshot.get("model_contract") != MODEL_CONTRACT or
                snapshot["case_hash"] != self.case_metadata["prepared_hash"] or snapshot["config"] != self.config):
            raise ValueError("Snapshot case/contract differs")
        for key in ("state", "uvls_count", "q_limited", "decisions", "events", "diagnostics",
                    "done", "status", "terminal_reason", "last_valid_state"):
            setattr(self, key, deepcopy(snapshot[key]))
        self.component_signatures = {tuple(v) for v in snapshot["component_signatures"]}
        # Branch search cannot refund already executed simulations. A fresh worker
        # can restore the saved lifetime counter for checkpoint resume.
        self.work = {key: max(self.work.get(key, 0), snapshot["work"].get(key, 0))
                     for key in set(self.work) | set(snapshot["work"])}
        return self._obs()

    def _obs(self):
        bus, gen, branch = self.state["bus"], self.state["gen"], self.state["branch"]
        x = np.column_stack((bus[:, VA], bus[:, VM], bus[:, PD], bus[:, QD],
                             np.zeros((len(bus), 2))))
        for g in gen[gen[:, GEN_STATUS] > 0]:
            x[self._bus_row[int(g[GEN_BUS])], 4:6] += g[[PG, QG]]
        mask = branch[:, BR_STATUS] > 0
        live = self.action_edges[:, mask]
        if self.done:
            mask = np.zeros_like(mask)
        return {"x": x.astype(np.float32),
                "edge_index": np.concatenate((live, live[::-1]), axis=1).astype(np.int64),
                "mask": mask.copy(), "action_edges": self.action_edges.copy(),
                "action_flow": np.where(branch[:, BR_STATUS] > 0, apparent_mean(branch), 0).astype(np.float32)}

    def _info(self):
        return {"model_contract": MODEL_CONTRACT, "status": self.status, "terminal_reason": self.terminal_reason,
                "loss_mw": self.total_initial_load-float(self.state["bus"][:, PD].sum()),
                "events": deepcopy(self.events), "work": self.work.copy(),
                "diagnostics": deepcopy(self.diagnostics), "decisions": self.decisions.copy()}

    def _unknown(self, reason, rows=None):
        self.status, self.terminal_reason, self.done = "UNKNOWN", reason, True
        self.events.append({"type": "UNKNOWN", "reason": reason,
                            "bus_rows": [] if rows is None else list(map(int, rows)),
                            "decision": len(self.decisions)})
        raise ACTransitionUnknown(reason, self.snapshot(), self._info())

    def step(self, action):
        if self.done or not isinstance(action, (int, np.integer)) or not 0 <= action < self.n_actions or not self._obs()["mask"][action]:
            raise ValueError("Action must be an online original line ID in a live episode")
        previous_load = float(self.state["bus"][:, PD].sum())
        self.work["env_steps"] += 1
        self.decisions.append(int(action))
        self.state["branch"][action, BR_STATUS] = 0
        self.state["branch"][action, PF:QT+1] = 0
        self.events.append({"type": "EXTERNAL_OUTAGE", "line_ids": [int(action)], "decision": len(self.decisions)})
        try:
            self._settle()
        except ACTransitionUnknown:
            raise
        except Exception as exc:
            self.status, self.terminal_reason, self.done = "ERROR", f"{type(exc).__name__}: {exc}", True
            raise ACTransitionError(self.terminal_reason, self.snapshot(), self._info()) from exc
        load = float(self.state["bus"][:, PD].sum())
        if load <= 1e-8:
            self.done, self.terminal_reason = True, "NO_SERVED_LOAD"
        elif not np.any(self.state["branch"][:, BR_STATUS] > 0):
            self.done, self.terminal_reason = True, "NO_LEGAL_LINES"
        elif len(self.decisions) >= self.config["max_actions"]:
            self.done, self.terminal_reason = True, "ACTION_HORIZON"
        self.status = "RESOLVED"
        self.last_valid_state = deepcopy(self.state)
        return self._obs(), (previous_load-load)/self.total_initial_load, self.done, self._info()

    def _components(self):
        bus, br = self.state["bus"], self.state["branch"]
        remaining = set(np.flatnonzero(bus[:, BUS_TYPE] != NONE).tolist())
        adjacency = {i: [] for i in remaining}
        for line in np.flatnonzero(br[:, BR_STATUS] > 0):
            a, b = self.action_edges[:, line]
            if a in adjacency and b in adjacency:
                adjacency[a].append(b); adjacency[b].append(a)
        result = []
        while remaining:
            todo, component = [min(remaining)], []
            remaining.remove(todo[0])
            while todo:
                i = todo.pop(); component.append(i)
                for j in adjacency[i]:
                    if j in remaining:
                        remaining.remove(j); todo.append(j)
            result.append(np.array(sorted(component), dtype=int))
        return result

    def _extract(self, rows):
        ids = self.state["bus"][rows, BUS_I]
        gr = np.flatnonzero(np.isin(self.state["gen"][:, GEN_BUS], ids))
        lr = np.flatnonzero(np.isin(self.state["branch"][:, F_BUS], ids) & np.isin(self.state["branch"][:, T_BUS], ids))
        case = {"version": "2", "baseMVA": self.state["baseMVA"],
                "bus": self.state["bus"][rows].copy(), "gen": self.state["gen"][gr].copy(),
                "branch": self.state["branch"][lr].copy(), "gencost": self.state["gencost"][gr].copy()}
        return case, gr, lr

    def _store(self, case, rows, gr, lr):
        for key, indexes in (("bus", rows), ("gen", gr), ("branch", lr)):
            self.state[key][indexes] = case[key][:, :self.state[key].shape[1]]

    def _event(self, kind, rows, **details):
        self.events.append({"type": kind, "bus_rows": list(map(int, rows)),
                            "decision": len(self.decisions), **details})

    def _shed(self, case, local_rows, factor, reason, global_rows):
        before = float(case["bus"][local_rows, PD].sum())
        case["bus"][np.ix_(local_rows, [PD, QD])] *= np.asarray(factor).reshape(-1, 1)
        self._event(reason, global_rows[local_rows], loss_mw=before-float(case["bus"][local_rows, PD].sum()))

    def _deenergize(self, case, rows, reason):
        self._event(reason, rows, loss_mw=float(case["bus"][:, PD].sum()))
        case["bus"][:, [PD, QD, VM, VA]] = 0
        case["bus"][:, BUS_TYPE] = NONE
        case["gen"][:, [PG, QG, GEN_STATUS]] = 0
        case["branch"][:, BR_STATUS] = 0
        case["branch"][:, PF:QT+1] = 0

    def _reference(self, case, force=False):
        bus, gen = case["bus"], case["gen"]
        on = gen[:, GEN_STATUS] > 0
        gen_buses = gen[on, GEN_BUS]
        bus[(bus[:, BUS_TYPE] != NONE) & ~np.isin(bus[:, BUS_I], gen_buses), BUS_TYPE] = PQ
        refs = np.flatnonzero(bus[:, BUS_TYPE] == REF)
        if len(refs) == 1:
            return True
        bus[refs, BUS_TYPE] = PV
        eligible = np.flatnonzero(np.isin(bus[:, BUS_I], gen_buses) & ((bus[:, BUS_TYPE] == PV) | force))
        if not len(eligible):
            return False
        capacities = [gen[on & (gen[:, GEN_BUS] == bus[i, BUS_I]), PMAX].sum() for i in eligible]
        bus[eligible[int(np.argmax(capacities))], BUS_TYPE] = REF
        return True

    def _pf(self, case, rows):
        attempts = [("inherited", False)]
        if self.config["numerical_retries"]:
            attempts += [("flat", False), ("inherited", True)]
        for initialization, damped in attempts:
            started = time.perf_counter_ns()
            try:
                result, diag = self._solver_memo.call("pf", solve_pf, case, self.work, max_iter=self.config["pf_max_iter"],
                                       initialization=initialization, damped=damped)
            except RuntimeError as exc:
                # SuperLU may throw instead of returning a failed Newton solve.
                # Retain that failed attempt and use the declared initializations.
                # Unrelated runtime/physical/programming errors still propagate.
                if "failed to factorize matrix" not in str(exc):
                    raise
                result = case
                diag = dict(converged=False, accepted=False,
                            initialization=initialization, damped=damped,
                            numerical_exception="SUPERLU_FACTORIZATION",
                            exception=repr(exc))
            finally:
                elapsed = (time.perf_counter_ns()-started)//1000
                self.work["pf_wall_us"] += elapsed
            diag["elapsed_us"] = elapsed
            if diag["accepted"]:
                diag["limits"] = constraint_diagnostics(result)
            self.diagnostics.append({"kind": "PF", "bus_rows": rows.tolist(), **diag})
            if diag["accepted"]:
                break
        # PYPOWER redistributes Q at all generator buses; fixed PQ generators
        # must keep their individual fixed-Q injections (sum is unchanged).
        fixed = np.isin(case["gen"][:, GEN_BUS], case["bus"][case["bus"][:, BUS_TYPE] == PQ, BUS_I])
        if diag["accepted"]:
            result["gen"][fixed, QG] = case["gen"][fixed, QG]
        return clean_case(result), diag["accepted"]

    @staticmethod
    def _allocate(target, old, lower, upper, weights):
        """Capacity-weighted redistribution, saturating individual bounds."""
        if target < lower.sum()-1e-5 or target > upper.sum()+1e-5:
            return None
        value = np.clip(old, lower, upper)
        for _ in range(len(value)+2):
            delta = target-value.sum()
            if abs(delta) < 1e-7:
                return value
            free = value < upper-1e-9 if delta > 0 else value > lower+1e-9
            if not free.any():
                break
            w = weights[free]
            if w.sum() <= 0:
                w = np.ones_like(w)
            value[free] += delta*w/w.sum()
            value = np.clip(value, lower, upper)
        return value if abs(target-value.sum()) < 1e-5 else None

    def _settle(self):
        for round_id in range(self.config["max_rounds"]):
            changed = False
            components = self._components()
            signatures = {tuple(rows.tolist()) for rows in components}
            for rows in components:
                if tuple(rows.tolist()) not in self.component_signatures:
                    # Source AC-CFM permits voltage regulation again on a newly
                    # formed island, then checks Q limits anew. Do not release
                    # the same PQ clamp on every ordinary protection round.
                    bus, gen = self.state["bus"], self.state["gen"]
                    generating = gen[gen[:, GEN_STATUS] > 0, GEN_BUS]
                    released = rows[(bus[rows, BUS_TYPE] == PQ) & np.isin(bus[rows, BUS_I], generating)]
                    if len(released):
                        bus[released, BUS_TYPE] = PV
                        self.q_limited[released] = False
                        self._event("ISLAND_VOLTAGE_CONTROL_RECHECK", released)
                changed = self._island(rows, round_id) or changed
            self.component_signatures = signatures
            self._check_loss_ledger(round_id)
            if not changed:
                return
        self._unknown("CASCADE_ROUND_LIMIT")

    def _check_loss_ledger(self, round_id):
        bus, branch = self.state["bus"], self.state["branch"]
        loss = self.total_initial_load-float(bus[:, PD].sum())
        event_loss = sum(float(event.get("loss_mw", 0)) for event in self.events)
        if loss < -1e-6 or loss > self.total_initial_load+1e-6 or abs(loss-event_loss) > 1e-5:
            raise ValueError(f"Load-loss ledger mismatch: state={loss}, events={event_loss}")
        active_ends = self.action_edges[:, branch[:, BR_STATUS] > 0]
        if np.any(bus[active_ends, BUS_TYPE] == NONE):
            raise ValueError("Online branch touches a de-energized bus")
        self.diagnostics.append({"kind": "LOSS_LEDGER", "round": round_id,
                                 "loss_mw": loss, "event_loss_mw": event_loss,
                                 "difference_mw": loss-event_loss, "accepted": True})

    def _ufls_factor(self, source_factor, required, allowed, rows):
        """Ensure actual load reduction when the source loss allowance fails.

        Required PG is from the accepted post-contingency AC balance. Scaling
        P and Q by allowed/required is a control step, not a feasibility proof:
        nonlinear losses and fixed shunts are checked by the next AC solution.
        """
        factor = source_factor
        if factor >= 1 and required > allowed >= 0:
            factor = float(allowed / required)
            self._event("UFLS_REQUIRED_POWER_RATIO", rows,
                        source_factor=float(source_factor), factor=factor,
                        required_pg_mw=float(required), allowed_pg_mw=float(allowed))
        if not 0 <= factor < 1:
            self._unknown("UFLS_FACTOR_OUTSIDE_PHYSICAL_RANGE", rows)
        return factor

    def _ufls_stage_factor(self, case, rows, target, required):
        # DEVELOPMENT numerical grouping of a slow UFLS balance stage.
        # This may change old successful numerical trajectories. Outer cascade
        # cap and all original physical checks remain; compatibility is pending.
        # Seek a balance inside the ORIGINAL 1e-4 MW tolerance; never accept
        # an unsolved PF or switch to a different initialization for this retry.
        decision = len(self.decisions)
        used = sum(item.get("kind") == "UFLS_BOUNDED_NUMERICAL_STAGE" and
                   item.get("decision") == decision for item in self.diagnostics)
        if used >= 8:
            self.diagnostics.append(dict(kind="UFLS_NUMERICAL_STAGE_ABSTENTION",
                decision=decision, reason="EIGHT_STAGE_ATTEMPTS_PER_STEP_EXHAUSTED"))
            return None
        reference = self.diagnostics[-1]
        signature = (reference.get("initialization"), reference.get("damped"))
        on = case["gen"][:, GEN_STATUS] > 0
        load = float(case["bus"][:, PD].sum())
        aim = target+5e-5
        diag = dict(kind="UFLS_BOUNDED_NUMERICAL_STAGE", accepted=False,
                    max_extra_pf_calls=25, max_stage_calls_per_step=8,
                    decision=decision, target_pg_mw=target, aim_pg_mw=aim,
                    trials=[], full_physical_recheck_required=True)
        def evaluate(factor):
            trial = deepcopy(case)
            trial["bus"][:, [PD, QD]] *= factor
            solved, ok = self._pf(trial, rows)
            check = self.diagnostics[-1]
            same = (check.get("initialization"), check.get("damped")) == signature
            value = float(solved["gen"][on, PG].sum()) if ok else None
            diag["trials"].append(dict(factor=factor, accepted_pf=ok,
                same_initialization=same, required_pg_mw=value))
            return value if ok and same and np.isfinite(value) else None
        low, high = .99, 1.
        value = evaluate(low)
        if value is None or value > aim:
            diag["reason"] = "NO_SAME_INITIALIZATION_NARROW_BRACKET"
            self.diagnostics.append(diag)
            return None
        for iteration in range(24):
            middle = (low+high)/2
            value = evaluate(middle)
            if value is None:
                diag["reason"] = "PF_RETRY_ABSTENTION"
                self.diagnostics.append(diag)
                return None
            if value <= aim:
                low = middle
            else:
                high = middle
            if load*(high-low) <= 1e-7:
                break
        diag.update(accepted=True, factor=low, bracket=[low, high],
                    load_bracket_width_mw=load*(high-low))
        self.diagnostics.append(diag)
        return low

    def _redispatch_root(self, case, solved, rows, on, ref_gen):
        """Bounded scalar closure of the original capacity-weighted allocation.

        Called only where the previous numerical scheme would return UNKNOWN.
        Every trial uses the same allocation weights and original device bounds.
        Acceptance does not bypass the downstream Q, voltage or thermal checks.
        """
        old = case["gen"][on, PG].copy()
        lower, upper = case["gen"][on, PMIN], case["gen"][on, PMAX]
        pg = solved["gen"][on, PG]
        violation = max(np.max(pg-upper), np.max(lower-pg))
        if (not np.isfinite(violation) or violation <= 1e-4 or
                not np.isfinite(old).all() or np.any(old < lower) or np.any(old > upper)):
            return None
        reference = solved["gen"][ref_gen, PG]
        direction = 1 if reference > case["gen"][ref_gen, PMAX] else -1
        bound = case["gen"][ref_gen, PMAX if direction > 0 else PMIN]
        f_low = direction*(reference-bound)
        if f_low <= 1e-4 or abs(f_low-violation) > 1e-7:
            return None
        space = float((upper-old).sum() if direction > 0 else (old-lower).sum())
        if not np.isfinite(space) or space <= 0:
            return None
        diagnostic = dict(kind="BOUNDED_REDISPATCH_ROOT", accepted=False,
            max_pf_wrappers=12, original_p_tolerance_mw=1e-4,
            original_capacity_weights=True, trials=[],
            all_original_physical_rechecks_required=True)
        self.diagnostics.append(diagnostic)
        low, high, f_high = 0., None, None
        proposal = min(space, max(2*float(violation), 1e-4))
        for _ in range(12):
            if high is not None:
                secant = low-f_low*(high-low)/(f_high-f_low)
                proposal = float(np.clip(secant, low+.1*(high-low), high-.1*(high-low)))
            if not low < proposal <= space:
                diagnostic['reason'] = 'NO_BRACKET_PROGRESS'
                return None
            allocation = self._allocate(float(old.sum()+direction*proposal), old,
                                        lower, upper, upper)
            if allocation is None:
                diagnostic['reason'] = 'NO_BOUNDED_ALLOCATION'
                return None
            trial = deepcopy(case)
            trial['gen'][on, PG] = allocation
            checked, ok = self._pf(trial, rows)
            item = dict(generation_change_mw=direction*proposal, pf_accepted=bool(ok))
            diagnostic['trials'].append(item)
            if not ok:
                diagnostic['reason'] = 'PF_ABSTENTION'
                return None
            value = float(direction*(checked['gen'][ref_gen, PG]-bound))
            p = checked['gen'][on, PG]
            actual_violation = float(max(np.max(p-upper), np.max(lower-p)))
            item.update(reference_bound_residual_mw=value, p_violation_mw=actual_violation)
            if not np.isfinite(value) or not np.isfinite(actual_violation):
                diagnostic['reason'] = 'NONFINITE_ABSTENTION'
                return None
            if abs(value) <= 1e-4 and actual_violation <= 1e-4:
                diagnostic.update(accepted=True, reason='ORIGINAL_P_BOUNDS_SATISFIED')
                return checked
            if value > 0:
                low, f_low = proposal, value
                if high is None:
                    proposal = min(space, 2*proposal)
            else:
                high, f_high = proposal, value
        diagnostic['reason'] = 'BOUNDED_ROOT_BUDGET_EXHAUSTED'
        return None


    def _island(self, rows, round_id, _closing=False):
        case, gr, lr = self._extract(rows)
        bus, gen = case["bus"], case["gen"]
        on = np.flatnonzero(gen[:, GEN_STATUS] > 0)
        if not len(on) or gen[on, PMAX].sum() <= 0 or bus[:, PD].sum() <= 1e-10:
            self._deenergize(case, rows, "NO_SOURCE" if not len(on) or gen[on, PMAX].sum() <= 0 else "NO_LOAD_ISLAND")
            self._store(case, rows, gr, lr)
            return True
        if len(rows) == 1:
            changed = self._single_bus(case, rows, gr)
            self._store(case, rows, gr, lr)
            return changed
        if not self._reference(case):
            self._recover(case, rows, gr, lr, "NO_UNLIMITED_REFERENCE")
            return True
        previous = case["gen"][:, PG].copy()
        solved, ok = self._pf(case, rows)
        if not ok:
            self._recover(case, rows, gr, lr, "PF_NONCONVERGENCE")
            return True
        required = solved["gen"][on, PG].sum()
        previous_total = previous[on].sum()
        delta = required-previous_total
        load = bus[:, PD].sum()
        if delta > 0 and (required > gen[on, PMAX].sum()+1e-4 or
                          (delta > self.config["dP_limit"]*previous_total+1e-4 and delta >= 1)):
            target = min(gen[on, PMAX].sum(), previous_total*(1+self.config["dP_limit"]))
            factor = float(np.round(target/(1+self.config["P_overhead"])/load, 5))
            if (not _closing and round_id >= 2 and
                    factor >= 1 and target > 0 and 0 < (required-target)/required <= 1e-3):
                closed_factor = self._ufls_stage_factor(case, rows, target, required)
                if closed_factor is not None:
                    self._shed(case, np.arange(len(rows)), closed_factor, "UFLS_NUMERICAL_STAGE", rows)
                    self._store(case, rows, gr, lr)
                    # All existing P/Q/voltage/thermal and redispatch logic runs
                    # again on the actual shed state. Any further physical
                    # protection change still returns True and keeps UNKNOWN
                    # at the unchanged outer 100-round cap.
                    return self._island(rows, round_id, _closing=True)
            # Separate source epoch: when residual served load is already below
            # the original 1e-4 MW active-power acceptance scale, repeated UFLS
            # can leave a non-load PF requirement above the allowed ramp target.
            # Use the existing declared corrective P/Q/voltage control instead
            # of manufacturing zero load or accepting the unresolved PF state.
            # All actual PD/QD are retained; original post-OPF protection follows
            # on the next charged round inside the unchanged 100-round cap.
            if (0 < load <= 1e-4 and 0 <= target < required and
                    required > target+1e-4 and any(
                        event["type"] == "UFLS" and event["bus_rows"] == rows.tolist()
                        and event["decision"] == len(self.decisions)
                        for event in self.events)):
                self._recover(case, rows, gr, lr, "UFLS_RESIDUAL_LOAD_CORRECTIVE_CONTROL")
                return True
            factor = self._ufls_factor(factor, required, target, rows)
            self._shed(case, np.arange(len(rows)), factor, "UFLS", rows)
            self._store(case, rows, gr, lr)
            return True
        if delta < -self.config["dP_limit"]*max(previous_total, 0) and delta < -1e-6:
            order = on[np.argsort(gen[on, PMAX], kind="stable")]
            counts = np.flatnonzero(np.cumsum(np.maximum(solved["gen"][order, PG], 0)) > -delta)
            count = max(1, int(counts[0])) if len(counts) else 1
            tripped = order[:count]
            case["gen"][np.ix_(tripped, [PG, QG, GEN_STATUS])] = 0
            self._event("OFGS", rows, generator_ids=gr[tripped].tolist())
            self._store(case, rows, gr, lr)
            return True
        # Rebalance within physical generator bounds, then re-solve. This replaces
        # the source's nonterminating/incorrect surplus-deficit redistribution.
        # Check the twelfth re-solve too: a for/else after range(12) discarded
        # its valid endpoint without checking the original P-bound tolerance.
        redispatch_violations = []
        for redistribution in range(17):
            pg = solved["gen"][on, PG]
            violation = max(np.max(pg-gen[on, PMAX]), np.max(gen[on, PMIN]-pg))
            ref_bus = solved["bus"][solved["bus"][:, BUS_TYPE] == REF, BUS_I][0]
            ref_gen = on[np.flatnonzero(gen[on, GEN_BUS] == ref_bus)[0]]
            # After redistribution a converged PF already balances real power.
            # Repeat only to repair an actual generator-bound violation, not
            # merely to drive the slack's change below an arbitrary 1 MW.
            if (redistribution > 0 or abs(solved["gen"][ref_gen, PG]-case["gen"][ref_gen, PG]) < 1) and violation <= 1e-4:
                break
            redispatch_violations.append(float(violation))
            if redistribution == 12:
                tail = redispatch_violations[-3:]
                contracting = (len(tail) == 3 and np.isfinite(tail).all() and
                    1e-4 < tail[-1] <= 1e-3 and
                    all(0 < b <= .5*a for a, b in zip(tail, tail[1:])))
                if not contracting:
                    closed = self._redispatch_root(case, solved, rows, on, ref_gen)
                    if closed is not None:
                        solved = closed
                        break
                    self._unknown("REDISPATCH_ITERATION_LIMIT", rows)
                self.diagnostics.append(dict(kind="BOUNDED_REDISPATCH_CONTINUATION",
                    original_pf_wrappers=12, max_extra_pf_wrappers=4,
                    original_p_tolerance_mw=1e-4, entry_violations_mw=tail,
                    all_original_physical_rechecks_required=True))
            if redistribution > 12:
                if (not np.isfinite(violation) or violation <= 0 or
                        violation > .5*redispatch_violations[-2] or redistribution == 16):
                    closed = self._redispatch_root(case, solved, rows, on, ref_gen)
                    if closed is not None:
                        solved = closed
                        break
                    self._unknown("REDISPATCH_ITERATION_LIMIT", rows)
            allocation = self._allocate(pg.sum(), case["gen"][on, PG], gen[on, PMIN], gen[on, PMAX], gen[on, PMAX])
            if allocation is None:
                self._recover(case, rows, gr, lr, "ACTIVE_BALANCE_LIMIT")
                return True
            case["gen"][on, PG] = allocation
            solved, ok = self._pf(case, rows)
            if not ok:
                self._recover(case, rows, gr, lr, "REDISPATCH_PF_FAILURE")
                return True
        case = solved
        bus, gen, branch = case["bus"], case["gen"], case["branch"]
        qbad = on[(gen[on, QG] < gen[on, QMIN]-abs(self.config["Q_tolerance"]*gen[on, QMIN])-1e-5) |
                  (gen[on, QG] > gen[on, QMAX]+abs(self.config["Q_tolerance"]*gen[on, QMAX])+1e-5)]
        lowp = on[gen[on, PG] < gen[on, PMIN]-1e-4]
        lowv = np.flatnonzero((np.round(bus[:, VM], 3) < bus[:, VMIN]) & ((bus[:, PD] > 0) | (bus[:, QD] > 0)))
        over = np.flatnonzero((branch[:, BR_STATUS] > 0) &
                              (np.round(apparent_mean(branch), 5) > np.round(1.01*branch[:, RATE_A], 5)))
        if len(qbad):
            bad_buses = np.flatnonzero(np.isin(bus[:, BUS_I], gen[qbad, GEN_BUS]))
            bus[bad_buses, BUS_TYPE] = PQ
            gen[qbad, QG] = np.clip(gen[qbad, QG], gen[qbad, QMIN], gen[qbad, QMAX])
            self.q_limited[rows[bad_buses]] = True
            self._event("Q_LIMIT", rows[bad_buses], generator_ids=gr[qbad].tolist())
        if len(lowp):
            gen[np.ix_(lowp, [PG, QG, GEN_STATUS])] = 0
            self._event("UNDERLOAD_GENERATOR_TRIP", rows, generator_ids=gr[lowp].tolist())
        if len(lowv):
            counts = self.uvls_count[rows[lowv]]
            factors = np.where(counts < self.config["uvls_max_steps"],
                               1-self.config["uvls_per_step"]/(1-self.config["uvls_per_step"]*counts), 0)
            self._shed(case, lowv, factors, "UVLS", rows)
            self.uvls_count[rows[lowv]] += 1
        if len(over):
            branch[over, BR_STATUS] = 0
            branch[over, PF:QT+1] = 0
            self._event("OVERLOAD_TRIP", rows, line_ids=lr[over].tolist(), round=int(round_id))
        self._store(case, rows, gr, lr)
        return bool(len(qbad) or len(lowp) or len(lowv) or len(over))

    def _single_bus(self, case, rows, gr):
        bus, gen = case["bus"], case["gen"]
        on = np.flatnonzero(gen[:, GEN_STATUS] > 0)
        vm2 = bus[0, VM]**2
        p = float(bus[0, PD] + bus[0, GS]*vm2)
        q = float(bus[0, QD] - bus[0, BS]*vm2)
        prev = gen[on, PG].sum()
        if p > gen[on, PMAX].sum()+1e-5 or p-prev > max(1, self.config["dP_limit"]*prev)+1e-5:
            target = min(gen[on, PMAX].sum(), prev*(1+self.config["dP_limit"]))
            factor = float(np.round((target/(1+self.config["P_overhead"])-bus[0, GS]*vm2)/bus[0, PD], 5))
            factor = self._ufls_factor(factor, p, target, rows)
            self._shed(case, np.array([0]), factor, "UFLS", rows)
            return True
        if p-prev < -self.config["dP_limit"]*max(prev, 0) and p-prev < -1e-6:
            order = on[np.argsort(gen[on, PMAX], kind="stable")]
            counts = np.flatnonzero(np.cumsum(np.maximum(gen[order, PG], 0)) > prev-p)
            count = max(1, int(counts[0])) if len(counts) else 1
            tripped = order[:count]
            gen[np.ix_(tripped, [PG, QG, GEN_STATUS])] = 0
            self._event("OFGS", rows, generator_ids=gr[tripped].tolist())
            return True
        allocation = self._allocate(p, gen[on, PG], gen[on, PMIN], gen[on, PMAX], gen[on, PMAX])
        if allocation is None:
            self._unknown("SINGLE_BUS_MINIMUM_GENERATION", rows)
        qallocation = self._allocate(q, gen[on, QG], gen[on, QMIN], gen[on, QMAX], gen[on, QMAX]-gen[on, QMIN])
        if qallocation is None:
            targetq = np.clip(q, gen[on, QMIN].sum(), gen[on, QMAX].sum())
            # A Q-limited isolated bus is a one-node PQ equation, not an
            # unlimited voltage-regulating slack. Its shunt permits an exact
            # voltage response without changing equipment or shedding demand.
            if bus[0, BS] != 0:
                target_vm2 = (bus[0, QD]-targetq)/bus[0, BS]
                if 0.2**2 <= target_vm2 <= bus[0, VMAX]**2:
                    target_vm = float(np.sqrt(target_vm2))
                    bus[0, VM] = target_vm
                    gen[on, VG] = target_vm
                    self.q_limited[rows] = True
                    self._event("SINGLE_BUS_Q_VOLTAGE_RESPONSE", rows,
                                voltage_pu=target_vm, q_limit_mvar=float(targetq))
                    return True
            factor = (targetq+bus[0, BS]*vm2)/bus[0, QD] if bus[0, QD] != 0 else float("nan")
            if not 0 <= factor < 1:
                self._unknown("SINGLE_BUS_REACTIVE_RECOVERY", rows)
            self._shed(case, np.array([0]), factor, "Q_LIMIT_SHEDDING", rows)
            self.q_limited[rows] = True
            return True
        gen[on, PG], gen[on, QG] = allocation, qallocation
        bus[0, BUS_TYPE] = REF
        p_residual = float(gen[on, PG].sum()-bus[0, PD]-bus[0, GS]*vm2)
        q_residual = float(gen[on, QG].sum()-bus[0, QD]+bus[0, BS]*vm2)
        self.diagnostics.append({"kind": "ANALYTIC_SINGLE_BUS", "bus_rows": rows.tolist(),
                                 "p_residual_mw": p_residual, "q_residual_mvar": q_residual,
                                 "residual_mva": float(np.hypot(p_residual, q_residual)),
                                 "accepted": bool(np.hypot(p_residual, q_residual) <= 1e-5)})
        if np.hypot(p_residual, q_residual) > 1e-5:
            raise ValueError("Analytic single-node balance residual exceeded tolerance")
        if round(bus[0, VM], 3) < bus[0, VMIN] and (bus[0, PD] > 0 or bus[0, QD] > 0):
            count = self.uvls_count[rows[0]]
            factor = 1-self.config["uvls_per_step"]/(1-self.config["uvls_per_step"]*count) if count < self.config["uvls_max_steps"] else 0
            self._shed(case, np.array([0]), factor, "UVLS", rows)
            self.uvls_count[rows] += 1
            return True
        return False

    def _recover(self, case, rows, gr, lr, trigger):
        if not self.config["recovery_opf"]:
            self._unknown(trigger, rows)
        recovery = deepcopy(case)
        # Declared corrective-control adaptation: the emergency OPF may move
        # Q away from its previous saturation value within original equipment
        # Q bounds and restore voltage up to original device VMAX. Ordinary
        # PQ saturation persists until this explicit recovery action or a new
        # island; it is not reset on every protection round. Neither original
        # device capability nor shunts are relaxed to obtain convergence.
        recovery["bus"][:, VMIN] = 0.2
        recovery["branch"][:, RATE_A] = 0
        self._reference(recovery, force=True)
        loads = np.flatnonzero(recovery["bus"][:, PD] > 0)
        ng = len(recovery["gen"])
        dispatchable = np.zeros((len(loads), recovery["gen"].shape[1]))
        dispatchable[:, GEN_BUS] = recovery["bus"][loads, BUS_I]
        dispatchable[:, PG] = dispatchable[:, PMIN] = -recovery["bus"][loads, PD]
        dispatchable[:, QG] = -recovery["bus"][loads, QD]
        dispatchable[:, QMIN] = np.minimum(dispatchable[:, QG], 0)
        dispatchable[:, QMAX] = np.maximum(dispatchable[:, QG], 0)
        dispatchable[:, VG] = recovery["bus"][loads, VM]
        dispatchable[:, MBASE] = recovery["baseMVA"]
        dispatchable[:, GEN_STATUS] = 1
        recovery["gen"] = np.vstack((recovery["gen"], dispatchable))
        # MATPOWER load2disp's default value of lost load: 5000 per MWh.
        costs = np.zeros((len(loads), recovery["gencost"].shape[1]))
        costs[:, :4] = [2, 0, 0, 2]
        costs[:, 4] = 5000
        recovery["gencost"] = np.vstack((recovery["gencost"], costs))
        recovery["bus"][np.ix_(loads, [PD, QD])] = 0
        attempts = [("midpoint", False)]
        if self.config["numerical_retries"]:
            attempts += [("inherited", False), ("inherited", True),
                         ("matpower_midpoint", False), ("matpower_midpoint", True)]
        for initialization, step_control in attempts:
            started = time.perf_counter_ns()
            try:
                result, diag = self._solver_memo.call("opf", solve_opf, recovery, self.work, initialization=initialization, step_control=step_control)
                if diag["accepted"]:
                    diag["independent_check"] = check_solution(recovery, result)
                    diag["accepted"] = diag["independent_check"]["accepted"]
            finally:
                elapsed = (time.perf_counter_ns()-started)//1000
                self.work["opf_wall_us"] += elapsed
            diag["elapsed_us"] = elapsed
            self.diagnostics.append({"kind": "VCLS_OPF", "trigger": trigger, "bus_rows": rows.tolist(), **diag})
            if diag["accepted"]:
                break
        if not diag["accepted"] and self.config["certified_island_shutdown"]:
            proof_input = deepcopy(recovery)
            # Prove impossibility in the wider original device capability box,
            # never just under the source's state-derived fixed-Q heuristic.
            proof_input["gen"][:ng, [QMIN, QMAX]] = case["gen"][:, [QMIN, QMAX]]
            self.work["infeasibility_certificate_calls"] += 1
            started = time.perf_counter_ns()
            try:
                certificate = certify_infeasible(proof_input, max_cells=self.config["certificate_max_cells"])
            finally:
                self.work["infeasibility_certificate_wall_us"] += (time.perf_counter_ns()-started)//1000
            self.work["infeasibility_certificate_cells"] += certificate.get("visited_cells", 0)
            self.diagnostics.append({"kind": "AC_RECOVERY_INFEASIBILITY", "trigger": trigger,
                                     "bus_rows": rows.tolist(), **certificate})
            if certificate["status"] == "CERTIFIED_INFEASIBLE":
                # Explicit protective shutdown policy for a certified island,
                # not a reward inferred from a numerical solver failure.
                self._deenergize(case, rows, "CERTIFIED_NO_ENERGIZED_AC_STATE")
                self._store(case, rows, gr, lr)
                return
        if not diag["accepted"] and self.config["numerical_retries"] and self.config["recovery_fallback"]:
            try:
                result, diag = self._solver_memo.call("fallback", solve_recovery_fallback, recovery, self.work,
                    max_nfev=self.config["feasibility_max_nfev"], cost_maxiter=self.config["recovery_cost_maxiter"])
            except Exception as exc:
                self.diagnostics.append({"kind": "VCLS_FALLBACK_ERROR", "trigger": trigger,
                    "bus_rows": rows.tolist(), "details": getattr(exc, "recovery_diagnostic", None)})
                raise
            self.diagnostics.append({"kind": "VCLS_FALLBACK", "trigger": trigger, "bus_rows": rows.tolist(), **diag})
        if (not diag["accepted"] and self.config["certified_island_shutdown"]
                and len(recovery["bus"]) <= 32):
            # Additional necessary certificates run only after every original
            # solver/certificate attempt failed, never before an old success.
            for label, construct in (("EXACT_CURRENT_BOUND", current_bound_witness),
                                     ("EXACT_RATIO_DISCS", ratio_bound_witness)):
                self.work["infeasibility_certificate_calls"] += 1
                started = time.perf_counter_ns()
                try:
                    witness, certificate = construct(proof_input)
                finally:
                    self.work["infeasibility_certificate_wall_us"] += (time.perf_counter_ns()-started)//1000
                self.work["infeasibility_certificate_cells"] += certificate.get("interval_count", 0)
                self.diagnostics.append(dict(kind="AC_RECOVERY_GENERAL_CERTIFICATE",
                    method=label, trigger=trigger, bus_rows=rows.tolist(),
                    report=certificate, exact_witness=witness))
                if certificate["status"] == "CERTIFIED_INFEASIBLE":
                    self._deenergize(case, rows, "CERTIFIED_NO_ENERGIZED_AC_STATE")
                    self._store(case, rows, gr, lr)
                    return
        if not diag["accepted"]:
            self._unknown("VCLS_OPF_UNRESOLVED", rows)
        candidate = deepcopy(case)
        candidate["bus"][:, [BUS_TYPE, VM, VA]] = result["bus"][:, [BUS_TYPE, VM, VA]]
        candidate["gen"][:, [PG, QG, VG]] = result["gen"][:ng, [PG, QG, VG]]
        old_load = float(candidate["bus"][:, PD].sum())
        retained = np.clip(-result["gen"][ng:, PG], 0, case["bus"][loads, PD])
        ratios = retained/case["bus"][loads, PD]
        candidate["bus"][np.ix_(loads, [PD, QD])] *= ratios[:, None]
        checked, ok = self._pf(candidate, rows)
        if not ok:
            self._unknown("VCLS_POST_OPF_PF_UNRESOLVED", rows)
        self._event("VCLS", rows, trigger=trigger, loss_mw=old_load-float(checked["bus"][:, PD].sum()),
                    policy="bounded corrective P/Q/voltage control; original equipment bounds, thermal limits omitted, VMIN=0.2 during recovery only; no PMIN/shunt fallback")
        self._store(checked, rows, gr, lr)
