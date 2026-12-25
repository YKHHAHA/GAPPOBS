"""Explicit small controls/export. This module never starts training."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.io import savemat
from .cases import _prepared
from .ac_env import ACEnv, ACTransitionUnknown


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def export_reference_inputs(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for name in ("39", "118"):
        started = time.perf_counter()
        case, meta = _prepared(name)
        savemat(output / f"case{name}.mat", {"mpc": case})
        np.savez(output / f"case{name}.npz", **{k: v for k, v in case.items() if k != "version"})
        (output / f"case{name}.json").write_text(json.dumps(meta, indent=2, default=json_default), encoding="utf-8")
        metadata[name] = {"seconds": time.perf_counter()-started, "case_hash": meta["prepared_hash"],
                          "base_constraints": meta["base_constraints"],
                          "n1_unresolved_count": len(meta["rating_protocol"]["n1_unresolved"])}
        print(json.dumps({name: metadata[name]}), flush=True)
    receipt = {"reference_commit": "48eebaa19b96b00ee40d7a86f5c1132be74efd8b",
               "scope": "prepared inputs only; no MATLAB equivalence claim", "cases": metadata}
    (output / "export_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def bounded_candidates(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    sequences = {"39": [[8], [0, 1, 2], [4, 9, 12], [20, 25, 30]],
                 "118": [[0, 1, 2], [10, 20, 30], [50, 70, 90], [120, 140, 160]]}
    records = []
    for name, candidates in sequences.items():
        env = ACEnv(name)
        for candidate in candidates:
            env.reset(); begin = time.perf_counter(); results = []
            try:
                for action in candidate:
                    if env.done:
                        break
                    if not env._obs()["mask"][action]:
                        results.append({"status": "INVALID_PROPOSED_NEXT_ACTION", "action": action})
                        break
                    _, reward, done, info = env.step(action)
                    results.append({"action": action, "reward": reward, "info": info})
            except ACTransitionUnknown as exc:
                results.append({"info": exc.info, "unknown_snapshot": exc.snapshot})
            record = {"case": name, "proposed_sequence": candidate, "seconds": time.perf_counter()-begin,
                      "status": env.status, "actual_decisions": env.decisions, "results": results,
                      "snapshot": env.snapshot()}
            records.append(record)
            print(json.dumps({"case": name, "candidate": candidate, "status": env.status,
                              "loss_mw": env._info()["loss_mw"], "seconds": record["seconds"]}), flush=True)
    (output / "bounded_candidates.json").write_text(json.dumps(records, indent=2, default=json_default), encoding="utf-8")


def feasibility_pilot(output, episodes=32):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name in ("39", "118"):
        rng = np.random.default_rng(0)
        env = ACEnv(name)
        counts, losses, seconds = {}, [], []
        with (output / f"case{name}.jsonl").open("w", encoding="utf-8") as handle:
            for episode in range(episodes):
                env.reset(); start = time.perf_counter(); before = env.work.copy()
                try:
                    for _ in range(3):
                        legal = np.flatnonzero(env._obs()["mask"])
                        if not len(legal):
                            break
                        _, _, done, _ = env.step(int(rng.choice(legal)))
                        if done:
                            break
                except ACTransitionUnknown:
                    pass
                elapsed = time.perf_counter()-start
                counts[env.status] = counts.get(env.status, 0)+1
                if env.status == "RESOLVED":
                    losses.append(env._info()["loss_mw"])
                seconds.append(elapsed)
                record = {"case": name, "episode": episode, "seed": 0,
                          "seconds": elapsed, "status": env.status,
                          "work_delta": {k: env.work[k]-before[k] for k in before},
                          "snapshot": env.snapshot(), "info": env._info()}
                handle.write(json.dumps(record, default=json_default)+"\n"); handle.flush()
                if (episode+1) % 8 == 0:
                    print(json.dumps({"case": name, "completed": episode+1, "counts": counts}), flush=True)
        summaries.append({"case": name, "sampling": "uniform currently legal action; fixed diagnostic seed 0",
                          "episodes": episodes, "counts": counts, "resolved_losses_mw": losses,
                          "mean_seconds": float(np.mean(seconds)), "total_seconds": sum(seconds),
                          "scope": "bounded feasibility/throughput diagnostic, not formal training or exhaustive ground truth"})
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


def compare_reference(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "runs/reference_ac/legacy_core/source_receipts.json").read_text(encoding="utf-8"))
    comparisons = []
    for record in reference:
        env = ACEnv(record["case"])
        outage = record["outages_one_based"]
        try:
            if outage == []:
                env._settle(); env.status = "RESOLVED"
            else:
                env.step(int(outage)-1)
        except ACTransitionUnknown:
            pass
        physical = {}
        if record["status"] == "REFERENCE_COMPLETED" and env.status == "RESOLVED":
            for key, cols in (("bus", [1, 2, 3, 7, 8]), ("gen", [1, 2, 7]), ("branch", [10, 13, 14, 15, 16])):
                old, new = np.array(record[key]), env.state[key]
                physical[key+"_max_abs_column_differences"] = dict(zip(map(str, cols), np.max(np.abs(old[:, cols]-new[:, cols]), axis=0).tolist()))
        info = env._info()
        comparison = {"case": record["case"], "outages_one_based": outage,
                      "source_status": record["status"], "source_loss_mw": record.get("loss_mw"),
                      "python_status": env.status, "python_loss_mw": info["loss_mw"],
                      "source_event_types": [v["Type"] for v in (record["events"] if isinstance(record.get("events"), list) else [record.get("events", {})]) if "Type" in v],
                      "python_events": env.events, "python_work": env.work, "state_comparison": physical,
                      "interpretation": "AC-CFM-based adapted model; exact cascade consequence equivalence is not claimed. All deviations require the documented mechanism audit."}
        comparisons.append(comparison)
        print(json.dumps({k: comparison[k] for k in ("case", "outages_one_based", "source_loss_mw", "python_status", "python_loss_mw")}), flush=True)
    (output / "reference_comparison.json").write_text(json.dumps(comparisons, indent=2, default=json_default), encoding="utf-8")


def source_receipt(output):
    folder = Path(output)
    commit = "48eebaa19b96b00ee40d7a86f5c1132be74efd8b"
    files = ["accfm.m", "get_default_settings.m", "LICENSE", "README.md", "disp2load.m"]
    receipt = {"repository": "https://github.com/mnoebels/AC-CFM", "commit": commit,
               "license": "BSD-3-Clause", "files": {
                   name: {"sha256": hashlib.sha256((folder/name).read_bytes()).hexdigest(),
                          "source_url": f"https://raw.githubusercontent.com/mnoebels/AC-CFM/{commit}/{name}"}
                   for name in files}}
    (folder / "SOURCE_RECEIPT.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def run_controls(output):
    import io
    import sys
    import unittest
    import scipy
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_ac_environment.py")
    transcript = io.StringIO()
    started = time.perf_counter()
    result = unittest.TextTestRunner(stream=transcript, verbosity=2).run(suite)
    receipt = {"success": result.wasSuccessful(), "tests_run": result.testsRun,
               "failures": len(result.failures), "errors": len(result.errors),
               "seconds": time.perf_counter()-started, "python": sys.version,
               "numpy": np.__version__, "scipy": scipy.__version__,
               "command": "python -m gappo_revision.ac_validation controls --output " + str(output),
               "working_directory": str(Path.cwd())}
    (output / "control_tests.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    (output / "control_tests.log").write_text(transcript.getvalue(), encoding="utf-8")
    print(json.dumps(receipt))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["export", "candidates", "pilot", "compare", "source_receipt", "controls"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    {"export": export_reference_inputs, "candidates": bounded_candidates, "pilot": feasibility_pilot,
     "compare": compare_reference, "source_receipt": source_receipt, "controls": run_controls}[args.mode](args.output)
