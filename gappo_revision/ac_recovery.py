"""Bounded same-constraint feasibility and local-cost recovery for AC OPF.

Only a successful cost solver with independently checked constraints is accepted.
A bounded non-feasible start is allowed; it is never an accepted endpoint itself.
"""
from copy import deepcopy
import hashlib
import time
import warnings

import numpy as np
from scipy.optimize import least_squares, minimize
from pypower.api import ppoption
from pypower.ext2int import ext2int
from pypower.int2ext import int2ext
from pypower.makeYbus import makeYbus
from pypower.opf_setup import opf_setup
from pypower.opf_costfcn import opf_costfcn

from . import ac_solver as solver


def _add(work, key, value=1):
    work[key] = work.get(key, 0) + int(value)


def check_solution(source, result):
    """Check against input bounds and equations, not solver-written limit data."""
    bus, gen, branch = result["bus"], result["gen"], result["branch"]
    for key in ("bus", "gen", "branch"):
        if len(result[key]) != len(source[key]) or not np.isfinite(result[key]).all():
            return {"accepted": False, "reason": "NONFINITE_OR_ROW_COUNT_MISMATCH"}
    if not np.array_equal(bus[:, 0], source["bus"][:, 0]) or not np.array_equal(gen[:, 0], source["gen"][:, 0]):
        raise ValueError("OPF solution device order changed")
    if not np.array_equal(gen[:, 7], source["gen"][:, 7]) or not np.array_equal(branch[:, 10], source["branch"][:, 10]):
        raise ValueError("OPF solution changed device status")
    fixed_bus = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12]
    fixed_gen = [col for col in range(min(21, source["gen"].shape[1])) if col not in (1, 2, 5)]
    if (float(result["baseMVA"]) != float(source["baseMVA"]) or
            not np.array_equal(bus[:, fixed_bus], source["bus"][:, fixed_bus]) or
            not np.array_equal(gen[:, fixed_gen], source["gen"][:, fixed_gen]) or
            not np.array_equal(branch[:, :13], source["branch"][:, :13])):
        return {"accepted": False, "reason": "INPUT_PHYSICS_OR_BOUNDS_CHANGED"}
    on = source["gen"][:, 7] > 0
    active = source["bus"][:, 1] != 4
    p = max(0., np.max(gen[on, 1]-source["gen"][on, 8], initial=0),
            np.max(source["gen"][on, 9]-gen[on, 1], initial=0))
    q = max(0., np.max(gen[on, 2]-source["gen"][on, 3], initial=0),
            np.max(source["gen"][on, 4]-gen[on, 2], initial=0))
    voltage = max(0., np.max(bus[active, 7]-source["bus"][active, 11], initial=0),
                  np.max(source["bus"][active, 12]-bus[active, 7], initial=0))
    loads = on & (source["gen"][:, 9] < 0) & (source["gen"][:, 8] == 0)
    qlimit = source["gen"][loads, 4]+source["gen"][loads, 3]
    constant_pf = np.max(np.abs(gen[loads, 2]-gen[loads, 1]*qlimit/source["gen"][loads, 9]), initial=0)
    refs = source["bus"][:, 1] == 3
    reference_angle = np.max(np.abs(bus[refs, 8]-source["bus"][refs, 8]), initial=0)
    mapping = {int(value): i for i, value in enumerate(bus[:, 0])}
    angles = np.array([bus[mapping[int(a)], 8]-bus[mapping[int(b)], 8] for a, b in branch[:, :2]])
    live = source["branch"][:, 10] > 0
    # PYPOWER makeAang interprets a zero angle limit as absent.
    lower = live & (source["branch"][:, 11] != 0) & (source["branch"][:, 11] > -360)
    upper = live & (source["branch"][:, 12] != 0) & (source["branch"][:, 12] < 360)
    angle_violation = max(0., np.max(source["branch"][lower, 11]-angles[lower], initial=0),
                          np.max(angles[upper]-source["branch"][upper, 12], initial=0))
    residual = solver.residual_mva(result)
    return {"accepted": bool(residual <= 1e-3 and p <= 1e-3 and q <= 1e-3 and voltage <= 1e-6
                             and constant_pf <= 1e-4 and reference_angle <= 1e-6 and angle_violation <= 1e-6),
            "residual_mva": residual, "p_violation_mw": float(p), "q_violation_mvar": float(q),
            "voltage_violation_pu": float(voltage), "constant_pf_error_mvar": float(constant_pf),
            "reference_angle_error_deg": float(reference_angle), "branch_angle_violation_deg": float(angle_violation)}


def solve_recovery_fallback(case, work, max_nfev=300, cost_maxiter=500):
    """Three bounded starts; feasibility initialization, then original-cost solvers."""
    begun = time.perf_counter_ns()
    report = {"accepted": False, "solver": "bounded_initialization_then_local_cost", "trials": [],
              "budgets": {"starts": 3, "feasibility_max_nfev_per_start": max_nfev,
                          "pips_maxiter_per_start": 150, "slsqp_maxiter_per_attempt": cost_maxiter,
                          "slsqp_objective_scales": [1e-4, 1e-5], "slsqp_attempts_per_start": 2},
              "claim": "Accepted local-cost solution only, never a global optimality certificate"}
    report["budgets"]["slsqp_original_attempts_per_start"] = report["budgets"]["slsqp_attempts_per_start"]
    report["budgets"]["slsqp_constant_linear_max_extra_attempts_per_start"] = 2
    report["budgets"]["slsqp_attempts_per_start"] = 4
    try:
        return _fallback(case, work, report, max_nfev, cost_maxiter)
    except Exception as exc:
        exc.recovery_diagnostic = report
        raise
    finally:
        elapsed = (time.perf_counter_ns()-begun)//1000
        _add(work, "recovery_fallback_wall_us", elapsed)
        report["elapsed_us"] = elapsed


def _fallback(case, work, report, max_nfev, cost_maxiter):
    internal = ext2int(solver.clean_case(case))
    options = ppoption(VERBOSE=0, OUT_ALL=0, OPF_ALG=560)
    model = opf_setup(internal, options)
    model.build_cost_params()
    initial, lower, upper = model.getv()
    if np.any(lower > upper):
        report["reason"] = "INCONSISTENT_OPTIMIZATION_BOUNDS"
        return solver.clean_case(case), report
    vv = model.get_idx()[0]
    A, l, u = model.linear_constraints()
    A = A.toarray()
    equal = np.isfinite(l) & np.isfinite(u) & (np.abs(u-l) <= np.finfo(float).eps)
    lower_rows, upper_rows = np.isfinite(l) & ~equal, np.isfinite(u) & ~equal
    Ae, be = A[equal], u[equal]
    fixed = np.isfinite(lower) & np.isfinite(upper) & (upper-lower <= np.finfo(float).eps)
    free = ~fixed
    Y, Yf, Yt = makeYbus(internal["baseMVA"], internal["bus"], internal["branch"])
    il = np.flatnonzero((internal["branch"][:, 5] > 0) & (internal["branch"][:, 5] < 1e10))
    if len(il):
        raise ValueError("Recovery fallback requires the declared unlimited-thermal VCLS input")
    vm = slice(vv["i1"]["Vm"], vv["iN"]["Vm"])
    va = slice(vv["i1"]["Va"], vv["iN"]["Va"])

    def complete(y):
        x = initial.copy()
        x[fixed], x[free] = lower[fixed], y
        return x

    def equations(y, jacobian=False):
        x = complete(y)
        _, g, _, dg = solver._ORIGINAL_CONSTRAINTS(x, model, Y, Yf[il], Yt[il], options, il)
        values = A @ x
        if jacobian:
            return np.vstack((dg.T.toarray()[:, free], Ae[:, free],
                              -A[lower_rows][:, free]*(values[lower_rows] < l[lower_rows])[:, None],
                              A[upper_rows][:, free]*(values[upper_rows] > u[upper_rows])[:, None]))
        return np.r_[g, Ae @ x-be, np.maximum(l[lower_rows]-values[lower_rows], 0),
                     np.maximum(values[upper_rows]-u[upper_rows], 0)]

    def reconstruct(x):
        solved = deepcopy(internal)
        solved["bus"][:, 7], solved["bus"][:, 8] = x[vm], np.rad2deg(x[va])
        for key, col in (("Pg", 1), ("Qg", 2)):
            solved["gen"][:, col] = x[vv["i1"][key]:vv["iN"][key]]*solved["baseMVA"]
        solved["gen"][:, 5] = solved["bus"][solved["gen"][:, 0].astype(int), 7]
        V = x[vm]*np.exp(1j*x[va])
        sf = V[solved["branch"][:, 0].astype(int)]*np.conj(Yf @ V)*solved["baseMVA"]
        st = V[solved["branch"][:, 1].astype(int)]*np.conj(Yt @ V)*solved["baseMVA"]
        solved["branch"][:, 13:17] = np.column_stack((sf.real, sf.imag, st.real, st.imag))
        return solver.clean_case(int2ext(solved))

    for mode in ("inherited", "bounded_midpoint", "high_voltage"):
        trial = {"start": mode}
        report["trials"].append(trial)
        start = initial.copy()
        if mode != "inherited":
            finite = np.isfinite(lower) & np.isfinite(upper)
            start[finite] = (lower[finite]+upper[finite])/2
            start[va] = initial[va][np.flatnonzero(fixed[va])[0]]
            if mode == "high_voltage":
                start[vm] = .05*lower[vm]+.95*upper[vm]
        # A fixed absolute interior margin can invert a very narrow interval.
        # SciPy makes a bound-feasible start strictly interior using the actual
        # interval width; preserve every original bound here.
        y0 = np.clip(start[free], lower[free], upper[free])
        _add(work, "feasibility_calls")
        phase_start = time.perf_counter_ns()
        def residual(y):
            _add(work, "feasibility_function_calls")
            return equations(y)
        def jacobian(y):
            _add(work, "feasibility_jacobian_calls")
            return equations(y, True)
        try:
            answer = least_squares(residual, y0, jac=jacobian, bounds=(lower[free], upper[free]),
                                   method="trf", x_scale="jac", max_nfev=max_nfev,
                                   ftol=1e-11, xtol=1e-11, gtol=1e-11)
        finally:
            elapsed = (time.perf_counter_ns()-phase_start)//1000
            _add(work, "feasibility_wall_us", elapsed)
            trial["feasibility_elapsed_us"] = elapsed
        error = float(np.max(np.abs(equations(answer.x)), initial=0))
        trial.update(feasibility_nfev=int(answer.nfev), feasibility_message=answer.message,
                     feasibility_residual_pu=error)
        _add(work, "feasibility_nfev", answer.nfev)
        if not np.isfinite(error):
            continue
        # A feasibility pre-solver exhausting its budget does not prove the
        # original OPF infeasible. PIPS/SLSQP may restore feasibility while
        # optimizing; only their fully checked final solutions are accepted.
        trial["cost_start_feasible"] = error <= 1e-6
        cost_start = complete(answer.x)
        prefix = "feasible_then_" if trial["cost_start_feasible"] else "bounded_start_then_"
        _add(work, "opf_calls")
        _add(work, "pips_fallback_calls")
        phase_start = time.perf_counter_ns()
        with solver._LOCK:
            previous = solver._opf_solver.pips
            def warm(f_fcn, x0, *args):
                return solver._ORIGINAL_PIPS(f_fcn, cost_start.copy(), *args)
            solver._opf_solver.pips = warm
            try:
                result, diag = solver.solve_opf(case)
            finally:
                solver._opf_solver.pips = previous
                elapsed = (time.perf_counter_ns()-phase_start)//1000
                _add(work, "opf_wall_us", elapsed)
        diag["elapsed_us"] = elapsed
        trial["pips_cost"] = diag
        if diag["accepted"]:
            checked = check_solution(case, result)
            trial["independent_check"] = checked
            if checked["accepted"]:
                report["accepted"], report["accepted_method"] = True, prefix+"PIPS"
                return solver.clean_case(result), report
        neq = 2*len(internal["bus"])+len(Ae)
        constraints = [{"type": "eq", "fun": lambda y: equations(y)[:neq],
                        "jac": lambda y: equations(y, True)[:neq]}]
        if lower_rows.any():
            constraints.append({"type": "ineq", "fun": lambda y: A[lower_rows] @ complete(y)-l[lower_rows],
                                "jac": lambda y: A[lower_rows][:, free]})
        if upper_rows.any():
            constraints.append({"type": "ineq", "fun": lambda y: u[upper_rows]-A[upper_rows] @ complete(y),
                                "jac": lambda y: -A[upper_rows][:, free]})
        initial_point_hash = hashlib.sha256(np.ascontiguousarray(answer.x, dtype="<f8").tobytes()).hexdigest()
        for scale, label in ((1e-4, "slsqp_cost"), (1e-5, "slsqp_cost_rescaled")):
            def objective(y):
                f, gradient = opf_costfcn(complete(y), model)
                return float(f)*scale, gradient[free]*scale
            _add(work, "opf_calls")
            _add(work, "slsqp_calls")
            if scale == 1e-5:
                _add(work, "slsqp_scale_retries")
            phase_start = time.perf_counter_ns()
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    refined = minimize(objective, answer.x.copy(), jac=True, method="SLSQP",
                                       bounds=list(zip(lower[free], upper[free])), constraints=constraints,
                                       options={"maxiter": cost_maxiter, "ftol": 1e-9})
            finally:
                elapsed = (time.perf_counter_ns()-phase_start)//1000
                _add(work, "opf_wall_us", elapsed)
                _add(work, "slsqp_wall_us", elapsed)
            _add(work, "slsqp_iterations", refined.nit)
            result = reconstruct(complete(refined.x))
            checked = check_solution(case, result)
            trial[label] = {"success": bool(refined.success), "message": refined.message,
                            "objective_scale": scale, "initial_point_sha256": initial_point_hash,
                            "iterations": int(refined.nit), "elapsed_us": elapsed,
                            "warnings": [str(w.message) for w in caught],
                            "cost_before": float(objective(answer.x)[0]/scale),
                            "cost_after": float(refined.fun/scale), "independent_check": checked}
            if refined.success and checked["accepted"]:
                report["accepted"] = True
                report["accepted_method"] = prefix+("SLSQP" if scale == 1e-4 else "SLSQP_rescaled")
                return result, report
            # Retry only a failed SLSQP factorization. Linear equalities that
            # became constant under the EXISTING fixed-variable reduction can
            # give SLSQP a singular constraint Jacobian. Keep all original
            # equations in feasibility initialization and physical acceptance.
            if not refined.success and "Singular matrix C" in str(refined.message):
                constants = Ae[:, fixed] @ lower[fixed]-be
                rows = np.flatnonzero(np.all(Ae[:, free] == 0, axis=1) &
                                      (np.abs(constants) <= np.finfo(float).eps))
                if not len(rows):
                    continue
                keep = np.ones(neq, dtype=bool)
                keep[2*len(internal["bus"])+rows] = False
                reduced = {"type": "eq", "fun": lambda y: equations(y)[:neq][keep],
                           "jac": lambda y: equations(y, True)[:neq][keep]}
                _add(work, "opf_calls")
                _add(work, "slsqp_calls")
                _add(work, "slsqp_constant_row_retries")
                phase_start = time.perf_counter_ns()
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        retried = minimize(objective, answer.x.copy(), jac=True, method="SLSQP",
                                           bounds=list(zip(lower[free], upper[free])),
                                           constraints=[reduced, *constraints[1:]],
                                           options={"maxiter": cost_maxiter, "ftol": 1e-9})
                finally:
                    elapsed = (time.perf_counter_ns()-phase_start)//1000
                    _add(work, "opf_wall_us", elapsed)
                    _add(work, "slsqp_wall_us", elapsed)
                _add(work, "slsqp_iterations", retried.nit)
                result = reconstruct(complete(retried.x))
                checked = check_solution(case, result)
                residuals = (Ae @ complete(retried.x)-be)[rows]
                constant_rows_checked = bool(np.isfinite(residuals).all() and
                    np.all(np.abs(residuals) <= np.finfo(float).eps))
                trial[label+"_constant_rows"] = {
                    "success": bool(retried.success), "message": str(retried.message),
                    "objective_scale": scale, "initial_point_sha256": initial_point_hash,
                    "iterations": int(retried.nit), "elapsed_us": elapsed,
                    "warnings": [str(w.message) for w in caught],
                    "cost_before": float(objective(answer.x)[0]/scale),
                    "cost_after": float(retried.fun/scale), "independent_check": checked,
                    "linear_rows": rows.tolist(), "fixed_residuals": constants[rows].tolist(),
                    "endpoint_original_residuals": residuals.tolist(),
                    "constant_rows_checked": constant_rows_checked}
                if retried.success and checked["accepted"] and constant_rows_checked:
                    report["accepted"] = True
                    report["accepted_method"] = prefix+"SLSQP_constant_linear_presolve"
                    return result, report
    report["reason"] = "BOUNDED_SAME_CONSTRAINT_SOLVERS_UNRESOLVED"
    return solver.clean_case(case), report
