"""Candidate-independent AC base points and explicit synthetic missing ratings."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from pypower.api import case39, case118
from pypower.idx_bus import BUS_I, BUS_TYPE, PD, QD, VM, VMIN, VMAX
from pypower.idx_gen import PG, QG, PMAX, PMIN, QMAX, QMIN, GEN_STATUS
from pypower.idx_brch import BR_STATUS, RATE_A, PF, QF, PT, QT
from .ac_solver import clean_case, solve_opf, solve_pf


def matrix_hash(case):
    digest = hashlib.sha256()
    for key in ("bus", "gen", "branch", "gencost"):
        if key in case:
            arr = np.ascontiguousarray(case[key], dtype="<f8")
            digest.update(key.encode())
            digest.update(str(arr.shape).encode())
            digest.update(arr.tobytes())
    digest.update(str(float(case["baseMVA"])).encode())
    return digest.hexdigest()


def apparent_mean(branch):
    return (np.hypot(branch[:, PF], branch[:, QF]) +
            np.hypot(branch[:, PT], branch[:, QT])) / 2


def constraint_diagnostics(case):
    bus, gen, br = case["bus"], case["gen"], case["branch"]
    on = gen[:, GEN_STATUS] > 0
    rated = (br[:, BR_STATUS] > 0) & (br[:, RATE_A] > 0)
    return {
        "p_violation_mw": float(np.max(np.maximum(gen[on, PG]-gen[on, PMAX], gen[on, PMIN]-gen[on, PG]), initial=0)),
        "q_violation_mvar": float(np.max(np.maximum(gen[on, QG]-gen[on, QMAX], gen[on, QMIN]-gen[on, QG]), initial=0)),
        "voltage_violation_pu": float(np.max(np.maximum(bus[:, VM]-bus[:, VMAX], bus[:, VMIN]-bus[:, VM]), initial=0)),
        "max_endpoint_rating_ratio": float(np.max(np.maximum(np.hypot(br[rated, PF], br[rated, QF]), np.hypot(br[rated, PT], br[rated, QT])) / br[rated, RATE_A], initial=0)),
    }


@lru_cache(maxsize=2)
def _prepared(case_name):
    if str(case_name) not in ("39", "118"):
        raise ValueError("AC cases are exactly '39' and '118'")
    original = (case39 if str(case_name) == "39" else case118)()
    original_hash = matrix_hash(original)
    missing = original["branch"][:, RATE_A] <= 0
    # PYPOWER's old CDF conversion substitutes 9900 for IEEE-118's missing
    # ratings. These are not traceable equipment ratings (MATPOWER uses 0).
    if str(case_name) == "118":
        missing |= original["branch"][:, RATE_A] == 9900
    opf_input = deepcopy(original)
    opf_input["branch"][missing, RATE_A] = 0
    solved, diagnostic = solve_opf(opf_input)
    if not diagnostic["accepted"]:
        raise RuntimeError(f"AC base OPF failed: {case_name}: {diagnostic}")
    prepared = clean_case(solved)
    # OPF Lagrange multipliers are not state or data identities.
    prepared["bus"] = prepared["bus"][:, :13]
    prepared["gen"] = prepared["gen"][:, :21]
    prepared["branch"] = prepared["branch"][:, :17]
    rating_log = {"method": "original positive RATE_A retained", "missing_count": int(missing.sum()),
                  "n1_success": [], "n1_unresolved": [], "n1_pf_calls": 0}
    if missing.any():
        # Synthetic AC capacity protocol, fixed before any candidate/method evaluation.
        # Solved N-1 PFs screen apparent power, not proven secure N-1 operation.
        envelope = apparent_mean(prepared["branch"])
        base_floor = np.maximum(1.2 * envelope, 10.0)
        for line in np.flatnonzero(prepared["branch"][:, BR_STATUS] > 0):
            outage = deepcopy(prepared)
            outage["branch"][line, BR_STATUS] = 0
            result, diag = solve_pf(outage)
            rating_log["n1_pf_calls"] += 1
            if diag["accepted"]:
                envelope = np.maximum(envelope, apparent_mean(result["branch"]))
                rating_log["n1_success"].append(int(line))
            else:
                rating_log["n1_unresolved"].append({"line": int(line), "diagnostic": diag})
        prepared["branch"][missing, RATE_A] = np.maximum(base_floor, envelope)[missing]
        rating_log["method"] = "missing MVA ratings = max(10 MVA, 1.2 * base mean-end MVA, maximum converged fixed-dispatch AC N-1 mean-end MVA); no claim of N-1 feasibility"
    limits = constraint_diagnostics(prepared)
    if limits["p_violation_mw"] > 1e-3 or limits["q_violation_mvar"] > 1e-3 or limits["voltage_violation_pu"] > 1e-5 or limits["max_endpoint_rating_ratio"] > 1.0001:
        raise RuntimeError(f"Prepared AC base violates limits: {limits}")
    metadata = {"contract": "ac-cfm-sequential-dev-v1", "source": f"PYPOWER case{case_name}",
                "original_hash": original_hash, "prepared_hash": matrix_hash(prepared),
                "base_preparation": "AC economic OPF with original generator/voltage limits; no load shedding; original positive thermal limits",
                "base_opf": diagnostic, "base_constraints": limits,
                "missing_rating_input_rule": "RATE_A <= 0; additionally IEEE-118 PYPOWER 9900 placeholders are missing, not equipment ratings",
                "rating_protocol": rating_log, "prepared_base_mva": prepared["baseMVA"],
                "initial_load_mw": float(prepared["bus"][:, PD].sum()),
                "pg_change_mw": (prepared["gen"][:, PG] - original["gen"][:, PG]).tolist(),
                "vm_change_pu": (prepared["bus"][:, VM] - original["bus"][:, VM]).tolist()}
    return prepared, metadata


def load_ac_case(case_name="39"):
    folder = Path(__file__).resolve().parents[1] / "reference" / "AC-CFM" / "prepared_cases"
    npz = folder / f"case{case_name}.npz"
    meta = folder / f"case{case_name}.json"
    if npz.exists() and meta.exists():
        with np.load(npz, allow_pickle=False) as data:
            case = {key: data[key].copy() for key in data.files}
        case["baseMVA"] = float(case["baseMVA"])
        case["version"] = "2"
        metadata = json.loads(meta.read_text(encoding="utf-8"))
        if matrix_hash(case) != metadata["prepared_hash"]:
            raise ValueError("Prepared AC case hash mismatch")
        return case, metadata
    return deepcopy(_prepared(str(case_name)))
