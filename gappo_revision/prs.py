"""E6 uniform initial ordered-triple proposals; an estimate, never exact truth.

This is a separately versioned analysis tool, not a training module. A clean
proposal-boundary stop can resume. An interrupted/in-flight run retains a guard
and requires an audit rather than silently discarding already spent work.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
import traceback

import numpy as np

from .analyze import prs_summary
from .common import atomic_json, file_sha256
from .dc_adapter import DCEnv, DCTransitionUnknown

TOOL_CONTRACT = 'e6-uniform-ordered-triple-prs-v1'


def proposal_stream(seed, n_actions):
    """Independent draws with replacement across triples, without within one."""
    if n_actions < 3:
        raise ValueError('The initial physical action set must contain at least three IDs')
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    while True:
        yield rng.choice(n_actions, size=3, replace=False).astype(int).tolist()


def execute_proposal(env, proposal, diagnostic_dir, index):
    """Execute only legal real branch steps; never replace or pad a proposal."""
    proposal = [int(a) for a in proposal]
    if len(proposal) != 3 or len(set(proposal)) != 3 or any(a < 0 or a >= env.n_actions for a in proposal):
        raise ValueError('Proposal must contain three distinct initial physical IDs')
    path, steps = [], []
    row = dict(proposal_index=int(index), proposal_actions=proposal, path=path, steps=steps)
    try:
        obs = env.reset()
        for position, action in enumerate(proposal):
            mask = np.asarray(obs['mask'], dtype=bool)
            if mask.shape != (env.n_actions,):
                raise RuntimeError('Physical ID/action-mask width changed')
            if not mask[action]:
                row.update(status='INVALID_LATER_ACTION' if position else 'INVALID', done=False,
                    invalid_position=position, invalid_action=action,
                    reason='proposed_physical_line_offline_or_illegal', loss_mw=None)
                return row
            raw, reward, done, info = env.step(action)
            if info.get('status') not in {'SOLVED', 'RESOLVED', 'PHYSICAL_TERMINAL', 'OK'}:
                raise RuntimeError('Undeclared transition status: ' + repr(info.get('status')))
            loss = float(info['loss_mw'])
            previous = steps[-1]['loss_mw'] if steps else 0.
            if not np.isfinite(loss) or loss < previous-1e-5 or loss > env.total_initial_load+1e-5:
                raise RuntimeError('Invalid positive-demand loss ledger')
            path.append(action)
            steps.append(dict(action=action, loss_mw=loss, incremental_loss_mw=loss-previous))
            if done:
                if not info.get('terminal_reason'):
                    raise RuntimeError('Physical completion has no terminal reason')
                row.update(status='EARLY_TERMINAL' if len(path) < 3 else 'PHYSICAL_TERMINAL',
                           done=True, terminal_reason=info['terminal_reason'], loss_mw=loss)
                return row
            obs = raw
        raise RuntimeError('Three real actions did not complete the declared horizon')
    except DCTransitionUnknown as exc:
        if exc.info.get('status') != 'UNKNOWN':
            raise
        name = f'unknown_{index:06d}.pkl'
        with (Path(diagnostic_dir)/name).open('wb') as stream:
            pickle.dump(dict(proposal_actions=proposal, executed_path=path,
                info=exc.info, before=exc.snapshot, after=env.snapshot()), stream,
                protocol=pickle.HIGHEST_PROTOCOL)
        row.update(status='UNKNOWN', done=False, loss_mw=None, consequence=None,
                   reason=repr(exc), diagnostic=name,
                   membership='unresolved_exactly3_membership_and_consequence')
        return row


def run_prs(case, capacity_multiplier, proposal_seed, output, target_resolved=10000,
            max_attempts=50000, max_new_proposals=None, resume=False,
            checkpoint_every=500, _env_factory=DCEnv):
    """One case/capacity stream. max_new_proposals is a clean invocation cap."""
    if str(case) not in {'39','118'} or float(capacity_multiplier) not in {.8,1.,1.2}:
        raise ValueError('E6 is predeclared for DC39/DC118 and capacities .8/1/1.2')
    if target_resolved < 1 or max_attempts < 1 or checkpoint_every < 1 or (
            max_new_proposals is not None and max_new_proposals < 0):
        raise ValueError('Positive target/attempt/checkpoint counts and nonnegative invocation cap required')
    output=Path(output); guard=output/'ACTIVE.lock'; checkpoint=output/'checkpoint.json'
    if guard.exists():
        raise RuntimeError('Unclean or active PRS run; audit in-flight work before resuming')
    if resume and not checkpoint.exists():
        raise FileNotFoundError('No clean PRS checkpoint')
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError('Preserve prior evidence; use a new directory or explicit clean resume')
    output.mkdir(parents=True,exist_ok=True)
    os.close(os.open(guard,os.O_CREAT|os.O_EXCL|os.O_WRONLY))
    begun=time.monotonic(); env=None; state=None; records=[]; pending=None
    previous_work={}; initial_new=0

    def charge():
        nonlocal previous_work
        now=dict(env.work)
        delta={key:int(now.get(key,0))-int(previous_work.get(key,0)) for key in set(now)|set(previous_work)}
        if any(v < 0 for v in delta.values()):
            raise RuntimeError('Environment cumulative work decreased')
        for key,value in delta.items(): state['work'][key]=state['work'].get(key,0)+value
        previous_work=now
        return delta

    def save(status):
        state['completed_proposals']=len(records)
        state['elapsed_seconds']=past_elapsed+time.monotonic()-begun
        state['rng_state']=rng.bit_generator.state
        summary=prs_summary(records,env.total_initial_load)
        digest=hashlib.sha256()
        for row in records: digest.update(np.asarray(row['proposal_actions'],dtype='<i8').tobytes())
        result=dict(status=status,header=header,summary=summary,work=state['work'],
            elapsed_seconds=state['elapsed_seconds'],proposal_records='proposals.jsonl',
            completed_proposals=len(records),proposal_stream_prefix_sha256=digest.hexdigest(),
            target_reached=summary['resolved_legal_exactly3']>=target_resolved,
            attempt_cap_reached=len(records)>=max_attempts,
            outcome_counts=dict(Counter(r['status'] for r in records)),
            early_terminal_reasons=dict(Counter(r['terminal_reason'] for r in records if r['status']=='EARLY_TERMINAL')),
            invalid_positions=dict(Counter(str(r['invalid_position']) for r in records if r['status'] in {'INVALID','INVALID_LATER_ACTION'})),
            scope='Monte Carlo estimate conditional on legal exactly3; different capacities have different eligible sets. UNKNOWN remains unresolved. No exact-ground-truth claim.')
        atomic_json(checkpoint,state)
        atomic_json(output/'result.json',result)
        return result

    try:
        env=_env_factory(case=str(case),capacity_multiplier=float(capacity_multiplier),max_steps=3)
        obs=env.reset()
        if env.n_actions < 3 or not np.isfinite(env.total_initial_load) or env.total_initial_load <= 0:
            raise RuntimeError('Invalid initial physical population/demand')
        tools=Path(__file__).resolve().parent
        header=dict(tool_contract=TOOL_CONTRACT,physics='dc',case=str(case),
            environment_hash=env.env_hash,environment_contract=env.contract,
            capacity_multiplier=float(capacity_multiplier),proposal_seed=int(proposal_seed),
            n_initial_physical_ids=env.n_actions,initial_legal_ids=np.flatnonzero(obs['mask']).astype(int).tolist(),
            initial_positive_demand_mw=float(env.total_initial_load),horizon=3,
            target_resolved_legal_exactly3=int(target_resolved),maximum_proposal_attempts=int(max_attempts),
            risk_threshold='final_loss_mw > 0.20 * initial_positive_demand_mw',
            sampling='Independent uniform ordered three distinct IDs from 0..M-1; reject illegal/short episodes, never replace actions; repeated triples remain separate draws',
            proposal_generator=dict(bit_generator='PCG64',numpy_version=np.__version__,operation='Generator.choice(M,size=3,replace=False)'),
            analysis_tool_sha256={name:file_sha256(tools/name) for name in ('prs.py','analyze.py','common.py')},
            version_scope='Separate analysis-tool version; these hashes do not replace the frozen training-source identity')
        rng=np.random.Generator(np.random.PCG64(int(proposal_seed)))
        past_elapsed=0.
        if resume:
            state=json.loads(checkpoint.read_text(encoding='utf-8'))
            if state['header']!=header:
                raise ValueError('PRS source, environment, seed or prespecified design changed')
            records=[json.loads(line) for line in (output/'proposals.jsonl').read_text(encoding='utf-8').splitlines()]
            if len(records)!=state['completed_proposals'] or any(r['proposal_index']!=i+1 for i,r in enumerate(records)):
                raise ValueError('Journal/checkpoint boundary differs; do not silently drop or repeat proposals')
            rng.bit_generator.state=state['rng_state']
            past_elapsed=float(state['elapsed_seconds'])
        else:
            state=dict(header=header,work={},completed_proposals=0,elapsed_seconds=0.)
            (output/'proposals.jsonl').touch()
        charge()  # Constructor and initial/reset validation are real PF work.
        state['work']['resets']=state['work'].get('resets',0)+1
        initial_new=len(records)
        resolved=sum(r['status']=='PHYSICAL_TERMINAL' for r in records)
        save('RUNNING')
        while resolved<target_resolved and len(records)<max_attempts:
            if max_new_proposals is not None and len(records)-initial_new>=max_new_proposals:
                break
            proposal=rng.choice(env.n_actions,size=3,replace=False).astype(int).tolist()
            pending=dict(proposal_index=len(records)+1,proposal_actions=proposal)
            proposal_begun=time.monotonic()
            try:
                row=execute_proposal(env,proposal,output,len(records)+1)
            finally:
                delta=charge()
                state['work']['resets']=state['work'].get('resets',0)+1
            row.update(work_delta=delta,elapsed_seconds=time.monotonic()-proposal_begun)
            with (output/'proposals.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row,allow_nan=False)+'\n')
                stream.flush()
            records.append(row);pending=None
            resolved+=row['status']=='PHYSICAL_TERMINAL'
            if len(records)%checkpoint_every==0: save('RUNNING')
        status='TARGET_REACHED' if resolved>=target_resolved else 'ATTEMPT_CAP_REACHED' if len(records)>=max_attempts else 'CHECKPOINTED'
        result=save(status)
        guard.unlink()
        return result
    except BaseException as exc:
        failure=dict(status='FAILED',exception=repr(exc),traceback=traceback.format_exc(),
            pending_proposal=pending,completed_proposals=len(records),
            work=state['work'] if state is not None else dict(env.work) if env is not None else {},
            scope='Implementation/interruption failure, not numerical UNKNOWN and not a PRS result')
        atomic_json(output/'failure.json',failure)
        if env is not None:
            with (output/'failure.pkl').open('wb') as stream:
                pickle.dump(dict(pending=pending,environment=env.snapshot()),stream,protocol=pickle.HIGHEST_PROTOCOL)
        raise
    finally:
        if env is not None and hasattr(env,'close'): env.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',required=True,choices=['39','118'])
    parser.add_argument('--capacity-multiplier',required=True,type=float,choices=[.8,1.,1.2])
    parser.add_argument('--proposal-seed',required=True,type=int)
    parser.add_argument('--output',required=True)
    parser.add_argument('--target-resolved',type=int,default=10000)
    parser.add_argument('--max-attempts',type=int,default=50000)
    parser.add_argument('--max-new-proposals',type=int)
    parser.add_argument('--checkpoint-every',type=int,default=500)
    parser.add_argument('--resume',action='store_true')
    result=run_prs(**vars(parser.parse_args()))
    print(json.dumps({key:result[key] for key in ('status','summary','work','elapsed_seconds')},indent=2))


if __name__=='__main__':main()
