"""PYPOWER AC solves with an explicit, reversible SciPy linear backend.

Only numerical linear algebra is changed; installed PYPOWER files are untouched.
PF deliberately does not enforce Q limits: the cascade owns persistent PV/PQ state.
"""
from contextlib import contextmanager
from copy import deepcopy
from threading import RLock
import warnings

import numpy as np
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from scipy.sparse import csr_matrix
import pypower.newtonpf as _newton
import pypower.pips as _pips
import pypower.pipsopf_solver as _opf_solver
import pypower.opf_hessfcn as _hess
from pypower.api import ppoption, runopf, runpf
from pypower.ext2int import ext2int
from pypower.makeYbus import makeYbus
from pypower.makeSbus import makeSbus
from pypower.idx_bus import VM, VA
from pypower.dSbus_dV import dSbus_dV
import pypower.runpf as _runpf_module
from scipy.sparse import bmat

_LOCK = RLock()
_ORIGINAL_CONSTRAINTS = _opf_solver.opf_consfcn
_ORIGINAL_DS = _hess.dSbr_dV
_ORIGINAL_D2 = _hess.d2ASbr_dV2
_ORIGINAL_PIPS = _opf_solver.pips


def _warm_pips(f_fcn, x0, *args):
    model = next(cell.cell_contents for cell in f_fcn.__closure__
                 if hasattr(cell.cell_contents, "getv"))
    initial, lower, upper = model.getv()
    finite = np.isfinite(lower) & np.isfinite(upper)
    margin = np.zeros_like(initial)
    margin[finite] = 1e-3*(upper[finite]-lower[finite])
    initial = np.maximum(np.minimum(initial, upper-margin), lower+margin)
    return _ORIGINAL_PIPS(f_fcn, initial, *args)


def _matpower_midpoint_pips(f_fcn, x0, *args):
    """MATPOWER 8 nlpopf_solver's voltage start; actual bounds stay unchanged."""
    model = next(cell.cell_contents for cell in f_fcn.__closure__
                 if hasattr(cell.cell_contents, "getv"))
    _, lower, upper = model.getv()
    vv = model.get_idx()[0]
    section = slice(vv["i1"]["Vm"], vv["iN"]["Vm"])
    initial = x0.copy()
    initial[section] = (np.minimum(upper[section], 1.5) + np.maximum(lower[section], 0.5)) / 2
    return _ORIGINAL_PIPS(f_fcn, initial, *args)


def _damped_newton(ybus, sbus, v0, ref, pv, pq, options):
    """Newton with residual-decreasing backtracking; identical PF equations."""
    voltage = v0.copy()
    pvpq = np.r_[pv, pq]
    n_pv, n_pq = len(pv), len(pq)
    def mismatch(v):
        mis = v*np.conj(ybus@v)-sbus
        return np.r_[mis[pvpq].real, mis[pq].imag]
    for iteration in range(max(60, options["PF_MAX_IT"])):
        f = mismatch(voltage)
        norm = np.max(np.abs(f), initial=0)
        if norm < options["PF_TOL"]:
            return voltage, True, iteration
        dvm, dva = dSbus_dV(ybus, voltage)
        jacobian = bmat([[dva[pvpq][:, pvpq].real, dvm[pvpq][:, pq].real],
                         [dva[pq][:, pvpq].imag, dvm[pq][:, pq].imag]], format="csr")
        delta = -spsolve(jacobian, f)
        if not np.isfinite(delta).all():
            break
        magnitude, angle = np.abs(voltage), np.angle(voltage)
        for trial in range(14):
            alpha = 0.5**trial
            m, a = magnitude.copy(), angle.copy()
            a[pvpq] += alpha*delta[:n_pv+n_pq]
            m[pq] += alpha*delta[n_pv+n_pq:]
            candidate = m*np.exp(1j*a)
            if np.all(m[pq] > 0) and np.max(np.abs(mismatch(candidate)), initial=0) < norm:
                voltage = candidate
                break
        else:
            break
    return voltage, False, iteration


def _constraints_1d(*args):
    h, g, dh, dg = _ORIGINAL_CONSTRAINTS(*args)
    # PYPOWER returns shape (0, 1) when RATE_A is unlimited on every line.
    # PIPS concatenates a 1-D vector, so normalize the empty value's shape.
    return np.asarray(h).reshape(-1), np.asarray(g).reshape(-1), dh, dg


def _branch_derivatives(branch, yf, yt, voltage):
    if len(branch) == 0:
        return (*[csr_matrix((0, len(voltage))) for _ in range(4)], np.zeros(0), np.zeros(0))
    return _ORIGINAL_DS(branch, yf, yt, voltage)


def _branch_hessian(da, dm, flow, connection, admittance, voltage, multipliers):
    if len(multipliers) == 0:
        return tuple(csr_matrix((len(voltage), len(voltage))) for _ in range(4))
    return _ORIGINAL_D2(da, dm, flow, connection, admittance, voltage, multipliers)


@contextmanager
def scipy_backend(opf_start="midpoint", damped=False):
    with _LOCK:
        old = (_newton.pplinsolve, _pips.pplinsolve, _opf_solver.opf_consfcn,
               _hess.dSbr_dV, _hess.d2ASbr_dV2, _opf_solver.pips, _runpf_module.newtonpf)
        _newton.pplinsolve = spsolve
        _pips.pplinsolve = spsolve
        _opf_solver.opf_consfcn = _constraints_1d
        _hess.dSbr_dV, _hess.d2ASbr_dV2 = _branch_derivatives, _branch_hessian
        if opf_start == "inherited":
            _opf_solver.pips = _warm_pips
        elif opf_start == "matpower_midpoint":
            _opf_solver.pips = _matpower_midpoint_pips
        if damped:
            _runpf_module.newtonpf = _damped_newton
        try:
            yield
        finally:
            (_newton.pplinsolve, _pips.pplinsolve, _opf_solver.opf_consfcn,
             _hess.dSbr_dV, _hess.d2ASbr_dV2, _opf_solver.pips, _runpf_module.newtonpf) = old


def solve_pf(case, max_iter=30, tol=1e-8, initialization="inherited", damped=False):
    source = deepcopy(case)
    if initialization == "flat":
        source["bus"][:, VM] = 1.0
        source["bus"][:, VA] = 0.0
    with scipy_backend(damped=damped), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", MatrixRankWarning)
        result, ok = runpf(source, ppoption(
            VERBOSE=0, OUT_ALL=0, ENFORCE_Q_LIMS=0,
            PF_MAX_IT=max_iter, PF_TOL=tol))
    diagnostic = {"converged": bool(ok), "initialization": initialization,
                  "damped": damped, "warnings": [str(w.message) for w in caught]}
    if ok:
        diagnostic["residual_mva"] = residual_mva(result)
        ok = np.isfinite(diagnostic["residual_mva"]) and diagnostic["residual_mva"] <= 1e-4
    diagnostic["accepted"] = bool(ok)
    return result, diagnostic


def solve_opf(case, max_iter=150, initialization="midpoint", step_control=False):
    with scipy_backend(opf_start=initialization), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", MatrixRankWarning)
        result = runopf(deepcopy(case), ppoption(
            VERBOSE=0, OUT_ALL=0, OPF_ALG=565 if step_control else 560, PDIPM_MAX_IT=max_iter,
            OPF_VIOLATION=1e-6, PDIPM_FEASTOL=1e-7))
    diagnostic = {"converged": bool(result["success"]),
                  "initialization": initialization, "step_control": step_control,
                  "warnings": [str(w.message) for w in caught],
                  "iterations": int(result.get("raw", {}).get("output", {}).get("iterations", -1))}
    if result["success"]:
        diagnostic["residual_mva"] = residual_mva(result)
    diagnostic["accepted"] = bool(result["success"] and
                                   diagnostic.get("residual_mva", float("inf")) <= 1e-3)
    return result, diagnostic


def residual_mva(case):
    internal = ext2int(deepcopy(case))
    ybus, _, _ = makeYbus(internal["baseMVA"], internal["bus"], internal["branch"])
    voltage = internal["bus"][:, VM] * np.exp(1j * np.deg2rad(internal["bus"][:, VA]))
    mismatch = voltage * np.conj(ybus @ voltage) - makeSbus(
        internal["baseMVA"], internal["bus"], internal["gen"])
    return float(np.max(np.abs(mismatch), initial=0) * internal["baseMVA"])


def clean_case(case):
    """Retain physical matrices, excluding previous OPF's solver internals."""
    return {"version": "2", "baseMVA": float(case["baseMVA"]),
            **{key: np.asarray(case[key], dtype=float).copy()
               for key in ("bus", "gen", "branch", "gencost") if key in case}}
