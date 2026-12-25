"""Audited adapter for the corrected, stateful historical DC cascade model.

The original files and their ground truth are not changed.  This contract is
``dc-corrected-v1``: old scores/checkpoints/GT require a separate reuse review.
Observations are raw Va(deg), Vm(pu), Pd,Qd,Pg,Qg(MW/MVAr); common.py owns the
historical per-state, per-column min/max preprocessing.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from pypower.idx_bus import BUS_I, BUS_TYPE, PD, QD, GS, VA, VM, PQ, PV, REF
from pypower.idx_brch import F_BUS, T_BUS, RATE_A, PF
from pypower.idx_gen import GEN_BUS, GEN_STATUS, PG, QG, PMAX, PMIN

from legacy_dc.environment import FaultChainEnv
from legacy_dc.power_functions.rundcpf_my import rundcpf_my


class DCTransitionUnknown(RuntimeError):
    """Unresolved transition; never convert this into a reward or blackout."""

    def __init__(self, message, *, info, snapshot):
        super().__init__(message)
        self.info = info
        self.snapshot = snapshot


class _SolverFailure(RuntimeError):
    pass


class DCTransitionError(RuntimeError):
    """Implementation/invariant failure, distinct from numerical UNKNOWN."""
    def __init__(self, message, *, info, snapshot):
        super().__init__(message)
        self.info, self.snapshot = info, snapshot


class _CountedDC(FaultChainEnv):
    def __init__(self, **kwargs):
        self.work = {"env_steps": 0, "pf_calls": 0, "opf_calls": 0}
        self.last_solver_failure = None
        super().__init__(**kwargs)

    def _balance_island(self, ppc, buses, generators):
        """Bounded proportional headroom dispatch; fixed injections only curtail.

        Negative PD remains a signed fixed injection in the historical case
        representation. It is never increased or counted as served demand.
        The adapter explicitly sets effective PMIN to zero: emergency active
        power curtailment is allowed; discrete commitment/ramping is not modeled.
        """
        buses=np.asarray(buses,dtype=int)
        generators=np.asarray(generators,dtype=int)
        before=ppc['bus'][buses,PD].copy()
        if not len(generators):
            ppc['bus'][np.ix_(buses,[PD,QD,GS])]=0
            return
        gen=ppc['gen']
        if np.any(np.abs(gen[generators,PMIN])>1e-9):
            raise ValueError('Nonzero PMIN requires an explicit commitment rule')
        maximum=gen[generators,PMAX]
        current=np.clip(gen[generators,PG],0,maximum)
        demand=float(before.sum()+ppc['bus'][buses,GS].sum())
        positive=before>0
        fixed=before<0
        if demand>maximum.sum()+1e-8:
            # Shed positive demand only, retaining its P/Q ratio.
            needed=demand-float(maximum.sum())
            available=float(before[positive].sum())
            if needed>available+1e-8:
                ppc['bus'][np.ix_(buses,[PD,QD,GS])]=0
                gen[np.ix_(generators,[PG,QG])]=0
                return
            ppc['bus'][buses[positive],PD]=before[positive]*(1-needed/available)
            demand=float(ppc['bus'][buses,PD].sum()+ppc['bus'][buses,GS].sum())
        if demand < -1e-8:
            # Surplus from fixed negative-PD injections: curtail them, never
            # "restore" positive load or increase generation beyond its base.
            injection=-float(before[fixed].sum())
            ppc['bus'][buses[fixed],PD]=before[fixed]*(1+demand/injection)
            demand=0.
        target=max(0.,demand)
        difference=target-float(current.sum())
        if difference>1e-8:
            headroom=maximum-current
            if headroom.sum()+1e-7<difference:
                raise RuntimeError('Insufficient declared generation headroom after balancing')
            current+=headroom*(difference/headroom.sum())
        elif difference < -1e-8:
            current*=target/current.sum()
        gen[generators,PG]=current
        after=ppc['bus'][buses,PD]
        changed=np.abs(before)>1e-12
        ppc['bus'][buses[changed],QD]*=after[changed]/before[changed]

    def _solve_dc(self, ppc):
        # Each island must reference an active generator, not a minimum-load
        # bus.  This also prevents a fabricated slack injection at a load bus.
        ppc = copy.deepcopy(ppc)
        gens = ppc["gen"][ppc["gen"][:, GEN_STATUS] > 0]
        if not len(gens):
            raise RuntimeError("DC solver called on an island without generation")
        gen_buses = set(gens[:, GEN_BUS].astype(int))
        bus = ppc["bus"]
        valid_refs = [i for i, row in enumerate(bus)
                      if row[BUS_TYPE] == REF and int(row[BUS_I]) in gen_buses]
        ref_index = valid_refs[0] if valid_refs else next(
            i for i, row in enumerate(bus) if int(row[BUS_I]) in gen_buses)
        bus[bus[:, BUS_TYPE] == REF, BUS_TYPE] = PQ
        for i, row in enumerate(bus):
            if int(row[BUS_I]) in gen_buses:
                bus[i, BUS_TYPE] = PV
        bus[ref_index, BUS_TYPE] = REF
        # A one-bus island has no network equations. Its local power balance
        # was already processed by the cascade's generation/load balancing.
        if len(bus) == 1 and not len(ppc["branch"]):
            ppc["branch"] = np.zeros((0, 17), dtype=float)
            bus[:, VA], bus[:, VM] = 0.0, 1.0
            ppc["success"] = True
            return ppc, True
        self.work["pf_calls"] += 1
        result, success = rundcpf_my(ppc)
        finite = all(np.isfinite(result.get(key, np.array([np.nan]))).all()
                     for key in ("bus", "gen", "branch"))
        if not success or not finite:
            self.last_solver_failure = {
                "bus_ids": bus[:, BUS_I].astype(int).tolist(),
                "branch_count": int(len(ppc["branch"])),
                "solver_success": bool(success), "finite": bool(finite),
            }
            raise _SolverFailure("DC power flow did not produce a finite solved state")
        solved_gen=result['gen']
        active=solved_gen[:,GEN_STATUS]>0
        residual=float(solved_gen[active,PG].sum()-result['bus'][:,PD].sum()-result['bus'][:,GS].sum())
        if abs(residual)>1e-5 or np.any(solved_gen[active,PG]<-1e-6) or np.any(solved_gen[active,PG]-solved_gen[active,PMAX]>1e-6):
            raise RuntimeError(f'DC solved island violates power balance or effective generator bounds: residual={residual}')
        return result, True


class DCEnv:
    """Fixed-ID DC environment. Snapshot restores physics, never spent work.

    ``allowed_action_ids`` is an explicit restriction of physical IDs. The
    public action width always remains the number of initial merged branches.
    A legal early terminal is an actual prefix; no synthetic no-op is added.
    """

    contract = "dc-corrected-v1"
    feature_names = ("Va_deg", "Vm_pu", "Pd_MW", "Qd_MVAr", "Pg_MW", "Qg_MVAr")
    _mutable = ("current_ppc", "current_adjacency", "action_sequence",
                "total_load_shed", "step_load_shed", "reward_env", "link_flag_vector")

    def __init__(self, case="39", **config):
        self.case = str(case)
        if self.case not in {"39", "118", "300", "IT"}:
            raise ValueError(f"Unsupported DC case: {case}")
        self.max_steps = int(config.pop("max_steps", 3))
        self.loading_factor = float(config.pop("loading_factor", 1.0))
        capacity_multiplier = float(config.pop("capacity_multiplier", 1.0))
        allowed = config.pop("allowed_action_ids", None)
        mode = config.pop("action_space_mode", "all_lines")
        config.pop("seed", None)  # Deterministic physics; policy RNG is external.
        if config:
            raise TypeError(f"Unknown DC config keys: {sorted(config)}")
        if self.max_steps < 1 or self.loading_factor <= 0 or capacity_multiplier <= 0:
            raise ValueError("max_steps/loading_factor/capacity_multiplier must be positive")
        if mode not in {"all_lines", "GRNN", "restricted"}:
            raise ValueError(f"Unknown action_space_mode: {mode}")
        self._legacy = _CountedDC(select_case=self.case, loading_factor=self.loading_factor,
                                 max_steps=self.max_steps, action_space_mode="all_lines",
                                 work_mode="evaluate", edge_feature="noE")
        gen=self._legacy.initial_ppc['gen']
        original_pmax=gen[:,PMAX].copy()
        effective=np.maximum(original_pmax,gen[:,PG])
        self.capacity_reconciliation=[{"generator_row":int(i),"bus_id":int(gen[i,GEN_BUS]),
            "pmax_original_mw":float(original_pmax[i]),"pg_initial_mw":float(gen[i,PG]),
            "pmax_effective_mw":float(effective[i])}
            for i in np.flatnonzero(effective>original_pmax+1e-9)]
        gen[:,PMAX]=effective
        self.minimum_reconciliation=[{"generator_row":int(i),"bus_id":int(gen[i,GEN_BUS]),
            "pmin_original_mw":float(gen[i,PMIN]),"pmin_effective_mw":0.}
            for i in np.flatnonzero(np.abs(gen[:,PMIN])>1e-9)]
        gen[:,PMIN]=0.
        source_cap = np.load(self._legacy.capacity_file)
        self.n_actions = len(self._legacy.initial_ppc["branch"])
        if source_cap.shape != (self.n_actions,):
            raise ValueError("Capacity file and stable branch universe do not match")
        self._legacy.initial_ppc["branch"][:, RATE_A] *= capacity_multiplier
        (self._legacy.initial_adjacency, self._legacy.initial_capacity_matrix,
         self._legacy.initial_capacity_vector, self._legacy.initial_link_set
         ) = self._legacy._build_matrices(self._legacy.initial_ppc)
        self.total_initial_load = float(np.maximum(self._legacy.initial_ppc['bus'][:,PD],0).sum())
        self._legacy.total_initial_load=self.total_initial_load
        self.action_edges = self._legacy.initial_ppc["branch"][:, [F_BUS, T_BUS]].T.astype(np.int64) - 1
        if mode == "GRNN" and allowed is None and self.case == "118":
            allowed = [2,3,4,6,7,8,9,10,20,22,30,31,32,35,36,37,40,49,50,51,
                       52,53,65,69,86,89,90,92,93,94,97,98,99,103,111,113,118,
                       119,120,121,123,129,130,131,132,134,155,159,169,175]
        elif mode != "all_lines" and allowed is None:
            raise ValueError("No verified restriction for this case; supply allowed_action_ids")
        self._allowed = np.ones(self.n_actions, dtype=bool)
        if allowed is not None:
            ids = np.asarray(allowed, dtype=np.int64)
            if ids.ndim != 1 or not len(ids) or np.any(ids < 0) or np.any(ids >= self.n_actions):
                raise ValueError("allowed_action_ids must be nonempty valid physical IDs")
            self._allowed[:] = False
            self._allowed[ids] = True
        identity = {"contract": self.contract, "case": self.case,
                    "loading_factor": self.loading_factor, "max_steps": self.max_steps,
                    "capacity_multiplier": capacity_multiplier,
                    "allowed_action_ids": np.flatnonzero(self._allowed).tolist()}
        root = Path(__file__).resolve().parents[1]
        physics_files = [Path(__file__).resolve(), root / "legacy_dc/environment.py",
                         root / f"legacy_dc/case_data/case{self.case}.py",
                         Path(self._legacy.capacity_file)]
        physics_files += sorted((root / "legacy_dc/power_functions").glob("*.py"))
        identity["physics_files"] = {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in physics_files}
        self.env_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self._done = False
        self._raw = None
        self.last_info = None

    @property
    def work(self):
        return self._legacy.work.copy()

    @property
    def action_sequence(self):
        return tuple(int(a) for a in self._legacy.action_sequence)

    def _observation(self):
        x = np.stack(self._raw[1:7], axis=1).astype(np.float32)
        branches = self._legacy.current_ppc["branch"]
        ids = branches[:, 13].astype(np.int64)
        edges = self.action_edges[:, ids]
        edge_index = np.concatenate((edges, edges[::-1]), axis=1)
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[ids] = True
        mask &= self._allowed
        mask[list(self.action_sequence)] = False
        flow = np.zeros(self.n_actions, dtype=np.float32)
        ad = self._raw[11]
        if ad.size:
            flow[ad[:, 0].astype(np.int64)] = ad[:, 2]
        return {"x": x, "edge_index": edge_index, "mask": mask,
                "action_edges": self.action_edges.copy(), "action_flow": flow}

    def _info(self, status, reason=None):
        return {"status": status, "terminal_reason": reason,
                "loss_mw": float(self._legacy.total_load_shed), "work": self.work,
                "ordered_actions": list(self.action_sequence), "length": len(self.action_sequence),
                "env_contract": self.contract, "env_hash": self.env_hash,
                "loss_definition": "positive_served_demand_only",
                "synthetic_pmax_reconciled_generators": len(self.capacity_reconciliation),
                "emergency_pmin_relaxed_generators": len(self.minimum_reconciliation),
                "candidate_universe": "valid_completed_ordered_prefixes_up_to_horizon"}

    def _unknown(self, exc, before):
        self._done = True
        info = self._info("UNKNOWN", "numerical_or_state_validation_failure")
        info["loss_mw"] = None
        info["error"] = f"{type(exc).__name__}: {exc}"
        info["solver_failure"] = copy.deepcopy(self._legacy.last_solver_failure)
        self.last_info = info
        raise DCTransitionUnknown(str(exc), info=info, snapshot=before) from exc

    def _error(self, exc, before):
        self._done = True
        info = self._info('ERROR', 'implementation_or_invariant_failure')
        info['loss_mw'] = None
        info['error'] = f'{type(exc).__name__}: {exc}'
        self.last_info = info
        raise DCTransitionError(str(exc), info=info, snapshot=before) from exc

    def reset(self):
        self._done = False
        self._legacy.last_solver_failure = None
        try:
            self._raw = self._legacy.reset()
            obs = self._observation()
            if not np.isfinite(obs["x"]).all():
                raise RuntimeError("nonfinite initial observation after solved reset")
        except _SolverFailure as exc:
            self._unknown(exc, None)
        except Exception as exc:
            self._error(exc, None)
        self.last_info = self._info("SOLVED")
        return obs

    def step(self, action):
        if self._raw is None:
            raise RuntimeError("reset() is required before step()")
        if self._done:
            raise RuntimeError("Episode is terminal; reset or restore before step")
        if not isinstance(action, (int, np.integer)) or isinstance(action, bool):
            raise ValueError("Action must be an integer stable physical ID")
        action = int(action)
        if action < 0 or action >= self.n_actions or not self._observation()["mask"][action]:
            raise ValueError(f"Illegal/inactive action {action}; transition not executed")
        before = self.snapshot()
        self._legacy.work["env_steps"] += 1
        try:
            self._raw = self._legacy.step(action)
            obs = self._observation()
            reward = float(self._raw[14])
            branches=self._legacy.current_ppc['branch']
            ids=branches[:,13].astype(int)
            if not np.isfinite(obs['action_flow']).all() or np.any(np.abs(obs['action_flow'][ids])>branches[:,RATE_A]*(1+1e-5)+1e-6):
                raise RuntimeError('Cascade returned with nonfinite flows or remaining overloaded lines')
            previous_pd=before['state']['current_ppc']['bus'][:,PD]
            current_pd=self._legacy.current_ppc['bus'][:,PD]
            if np.any(np.maximum(current_pd,0)-np.maximum(previous_pd,0)>1e-6) or np.any(np.minimum(current_pd,0)-np.minimum(previous_pd,0)<-1e-6):
                raise RuntimeError('Load was restored or fixed negative-PD injection increased during a failure chain')
            loss = float(self.total_initial_load - np.maximum(self._legacy.current_ppc["bus"][:, PD],0).sum())
            if (not np.isfinite(obs["x"]).all() or not np.isfinite(reward)
                    or reward < -1e-6 or not np.isclose(loss, self._legacy.total_load_shed, atol=1e-5)):
                raise RuntimeError("DC observation/reward/load conservation check failed")
            reason = None
            status = "SOLVED"
            if loss >= self.total_initial_load - 1e-6:
                reason, status = "all_load_lost", "PHYSICAL_TERMINAL"
            elif not obs["mask"].any():
                reason, status = "no_legal_actions", "PHYSICAL_TERMINAL"
            elif len(self.action_sequence) >= self.max_steps:
                reason = "horizon_completed"
            self._done = reason is not None
            self.last_info = self._info(status, reason)
            return obs, reward, self._done, copy.deepcopy(self.last_info)
        except _SolverFailure as exc:
            self._unknown(exc, before)
        except Exception as exc:
            self._error(exc, before)

    def snapshot(self):
        return {"env_hash": self.env_hash,
                "state": {key: copy.deepcopy(getattr(self._legacy, key)) for key in self._mutable},
                "raw": copy.deepcopy(self._raw), "done": self._done,
                "last_info": copy.deepcopy(self.last_info)}

    def restore(self, snapshot):
        if snapshot["env_hash"] != self.env_hash:
            raise ValueError("Snapshot belongs to a different DC environment contract")
        for key, value in snapshot["state"].items():
            setattr(self._legacy, key, copy.deepcopy(value))
        self._raw = copy.deepcopy(snapshot["raw"])
        self._done = bool(snapshot["done"])
        self.last_info = copy.deepcopy(snapshot["last_info"])
        self._legacy.last_solver_failure = None
        return self._observation() if self._raw is not None else None
