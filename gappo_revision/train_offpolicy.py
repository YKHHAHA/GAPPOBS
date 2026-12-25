"""Single-environment, exact-interaction-budget off-policy training.

Independent jobs can run in parallel. A checkpoint retains optimizer/target
networks, replay, all RNG states and the current physical episode. UNKNOWN
transitions stop the job and produce a receipt; they never enter replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import socket
import time
import traceback

import numpy as np
import torch

from .common import atomic_json, environment_identity, make_env, prepare_observation, reward_to_unit, seed_everything, source_identity
from .offpolicy import OffPolicyAgent
from .task_reward import transition_reward


def _save(path,state):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    # Protocol 5 avoids protocol-2 NumPy byte/string conversion intermediates.
    # All supported runtimes use Python >=3.8 and explicit weights_only=False.
    torch.save(state,tmp,pickle_protocol=5)
    os.replace(tmp,path)


def _agent_source():
    folder=Path(__file__).resolve().parent
    return {name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
            for name in ("offpolicy.py","train_offpolicy.py","common.py","task_reward.py")}


def train(config,output,resume=False,*,max_new_steps=None):
    """max_new_steps is a test/drain boundary; it does not alter the run budget."""
    if int(config.get("workers",1))!=1:
        raise ValueError("Off-policy trainer currently requires workers=1; parallelize independent jobs")
    if config.get("reward_mode", "dense") not in {"dense", "terminal"}:
        raise ValueError("reward_mode must be dense or terminal")
    target=int(config["transitions"])
    if target < 1:
        raise ValueError("transitions must be positive")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    lock=output/"RUNNING.lock"
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,f"{socket.gethostname()} {os.getpid()}".encode())
    os.close(fd)
    start=time.monotonic()
    previous_seconds=0.
    counters=Counter()
    env=agent=None
    pre_action=None
    last_work={}
    observed=None
    implementation_source=_agent_source()
    run_started=False

    def charge_physics():
        nonlocal last_work
        current=env.work
        for key,value in current.items():
            delta=int(value)-int(last_work.get(key,0))
            if delta < 0:
                raise RuntimeError("Environment work counters must be monotonic")
            counters[key]+=delta
        last_work=dict(current)

    try:
        cfg_path=output/"config.json"
        if cfg_path.exists():
            old=json.loads(cfg_path.read_text(encoding="utf-8"))
            if old!=config:
                raise ValueError("Saved run config differs; use a new run for a changed contract")
            if not resume:
                raise ValueError("Run already exists; use --resume")
            status_file=output/"status.json"
            status=json.loads(status_file.read_text(encoding="utf-8")).get("status") if status_file.exists() else None
            if status=="FAILED_UNKNOWN":
                raise ValueError("This run stopped at UNKNOWN; diagnose and version the repair before restarting")
            if status not in {"CHECKPOINTED","COMPLETE"}:
                raise ValueError("Resume requires a clean saved boundary; failed/running work cannot be silently refunded")
        else:
            if resume:
                raise FileNotFoundError("No saved run to resume")
            atomic_json(cfg_path,config)
            atomic_json(output/"source_identity.json",source_identity(Path(__file__).parents[1]))
        atomic_json(output/'status.json',{'status':'RUNNING','counts':dict(counters),
            'resume_note':'Only a clean CHECKPOINTED/COMPLETE boundary may resume; unclean work requires audit'})
        run_started=True
        seed_everything(int(config.get("seed", 0)))
        torch.set_num_threads(int(config.get("torch_threads",1)))
        env=make_env(config)
        identity=environment_identity(env,config)
        observed=prepare_observation(env.reset())
        agent=OffPolicyAgent(config["method"],observed["x"].shape[0],observed["x"].shape[1],
            len(observed["mask"]),config=config.get("learning"),model_config=config.get("model"),
            device=config.get("device","cpu"))
        if resume:
            checkpoint=torch.load(output/"checkpoint.pt",map_location=agent.device,weights_only=False)
            if checkpoint["agent_source"]!=implementation_source:
                raise ValueError("Off-policy implementation changed since checkpoint")
            if checkpoint["env_hash"]!=identity["env_hash"]:
                raise ValueError("Physical environment contract changed since checkpoint")
            agent.load_state_dict(checkpoint["agent"])
            initialization_work=dict(env.work)
            env.restore(checkpoint["environment"])
            observed=checkpoint["observation"]
            counters.update(checkpoint["counters"])
            if config["physics"]=="ac":
                # AC restore retains saved lifetime counters. Bill only the actual
                # initialization performed in this process, then count new deltas.
                counters.update(initialization_work)
                last_work=dict(env.work)
            previous_seconds=float(checkpoint["elapsed_seconds"])
            del checkpoint  # replay was copied into the agent; release loaded archive
        charge_physics()  # Count initial/reset solve, including restart overhead.
        start_count=counters["env_steps"]

        def checkpoint_now():
            if _agent_source()!=implementation_source:
                raise RuntimeError('Off-policy source changed during execution; do not relabel loaded code with new hashes')
            _save(output/"checkpoint.pt",{"kind":"offpolicy","config":config,
                "agent_source":implementation_source,"env_hash":identity["env_hash"],
                "agent":agent.serialization_state(),"environment":env.snapshot(),"observation":observed,
                "counters":dict(counters),"elapsed_seconds":previous_seconds+time.monotonic()-start})

        checkpoint_now()
        completed=True
        while counters["env_steps"] < target:
            if max_new_steps is not None and counters["env_steps"]-start_count >= int(max_new_steps):
                completed=False
                break
            pre_action=env.snapshot()
            calls_before=agent.network_calls
            action=agent.act(observed,training=True)
            counters["network_calls"]+=agent.network_calls-calls_before
            try:
                raw_next,reward,done,info=env.step(action)
            finally:
                charge_physics()  # A failed transition is still a real attempt.
            if info.get("status") not in {"SOLVED","RESOLVED","PHYSICAL_TERMINAL","OK"}:
                raise RuntimeError(f"Unresolved environment transition: {info}")
            if not np.isfinite(reward):
                raise FloatingPointError("Environment returned nonfinite reward")
            native_unit = 'fraction_initial_load' if config['physics']=='ac' else 'mw'
            reward = transition_reward(reward, done, info, env.total_initial_load, config['physics'],
                                       config.get('reward_unit', native_unit), config.get('reward_mode', 'dense'))
            next_obs=prepare_observation(raw_next)
            agent.observe(observed,action,reward,next_obs,done)
            calls_before=agent.network_calls
            metrics=agent.update()
            counters["network_calls"]+=agent.network_calls-calls_before
            counters["updates"]=agent.updates
            counters["gradient_steps"]=agent.gradient_steps
            observed=next_obs
            if done:
                counters["episodes"]+=1
                observed=prepare_observation(env.reset())
                charge_physics()
            if counters["env_steps"]%int(config.get("log_every_steps",100))==0:
                record={"status":"RUNNING","counts":dict(counters),"metrics":metrics,
                    "elapsed_seconds":previous_seconds+time.monotonic()-start}
                with (output/"progress.jsonl").open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps(record,allow_nan=False)+"\n")
                atomic_json(output/"status.json",record)
            if counters["env_steps"]%int(config.get("checkpoint_every_steps",1000))==0:
                checkpoint_now()
        checkpoint_now()
        result={"status":"COMPLETE" if completed else "CHECKPOINTED",
            "kind":"offpolicy","method":agent.method,"method_contract":agent.contract,
            "env_contract":identity["contract"],"env_hash":identity["env_hash"],
            "counts":dict(counters),"elapsed_seconds":previous_seconds+time.monotonic()-start,
            "workers_actual":1,"target_transitions":target,"host":socket.gethostname(),
            "scientific_result":"NOT_YET_EVALUATED"}
        atomic_json(output/"status.json",result)
        return result
    except Exception as exc:
        detail=getattr(exc,"info",getattr(exc,"diagnostic",None))
        unknown=isinstance(detail,dict) and detail.get("status")=="UNKNOWN"
        receipt={"exception":repr(exc),"traceback":traceback.format_exc(),
                 "diagnostic":detail,"before":pre_action,
                 "after":env.snapshot() if env is not None else None,
                 "counts":dict(counters)}
        with (output/f"failure_{time.time_ns()}.pkl").open("wb") as stream:
            pickle.dump(receipt,stream)
        # A resume/config refusal must not overwrite an existing UNKNOWN guard.
        status_path=output/"status.json"
        guarded=status_path.exists() and json.loads(status_path.read_text(encoding="utf-8")).get("status")=="FAILED_UNKNOWN"
        if not guarded and run_started:
            atomic_json(status_path,{"status":"FAILED_UNKNOWN" if unknown else "FAILED",
                "exception":repr(exc),"counts":dict(counters),
                "elapsed_seconds":previous_seconds+time.monotonic()-start,
                "resume_note":"No UNKNOWN reward was stored. Diagnose failure; never change seeds to bypass it."})
        raise
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text(encoding="utf-8"))
    print(json.dumps(train(config,args.output,args.resume),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
