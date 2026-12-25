"""Offline ordered-chain truth, sharded by first action; never used by policies.

Only a merged result covering every legal first action, with every DFS finished
and no UNKNOWN, is exact. Graceful budget stops/KeyboardInterrupt are resumable.
An unclean process death leaves a guard: uncheckpointed work is not silently lost.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import heapq
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np

from .common import atomic_json
from .dc_adapter import DCEnv, DCTransitionUnknown


CONTRACT='ordered-dc-truth-v1'
UNIVERSES=('exactly3','atmost3')


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _empty_stats():
    return {'count':0,'loss_sum_mw':0.,'loss_square_sum':0.,'min_loss_mw':None,
            'max_loss_mw':None,'terminal_reasons':{},'length_counts':{},'heap':[]}


def _record(stats,path,loss,reason,k):
    stats['count']+=1
    stats['loss_sum_mw']+=loss
    stats['loss_square_sum']+=loss*loss
    stats['min_loss_mw']=loss if stats['min_loss_mw'] is None else min(stats['min_loss_mw'],loss)
    stats['max_loss_mw']=loss if stats['max_loss_mw'] is None else max(stats['max_loss_mw'],loss)
    stats['terminal_reasons'][reason]=stats['terminal_reasons'].get(reason,0)+1
    stats['length_counts'][str(len(path))]=stats['length_counts'].get(str(len(path)),0)+1
    item=(loss,tuple(-a for a in path),tuple(path))
    if len(stats['heap'])<k:
        heapq.heappush(stats['heap'],item)
    elif item>stats['heap'][0]:
        heapq.heapreplace(stats['heap'],item)


def _summary(stats):
    result={k:copy.deepcopy(v) for k,v in stats.items() if k!='heap'}
    result['topk']=[{'ordered_actions':list(item[2]),'loss_mw':item[0]}
                    for item in sorted(stats['heap'],key=lambda x:(-x[0],x[2]))]
    result['topk_stll_mw']=sum(row['loss_mw'] for row in result['topk'])
    result['mean_loss_mw']=stats['loss_sum_mw']/stats['count'] if stats['count'] else None
    return result


def _atomic_pickle(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as stream:
        pickle.dump(value,stream,protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp,path)


def enumerate_shard(case,first_action,output,*,environment=None,top_k=1200,
                    max_new_steps=None,resume=False,checkpoint_every=100):
    """Run one first-action subtree. max_new_steps is a per-invocation work cap.

    Local pickle checkpoints are trusted program artifacts, never external input.
    Both universes contain completed episodes; atmost3 additionally contains
    legal physical/action-exhaustion terminals of length one or two. No padding.
    """
    if str(case) not in {'39','118'}:
        raise ValueError('Exact truth is scoped to IEEE39 and IEEE118')
    if top_k<1 or checkpoint_every<1 or (max_new_steps is not None and max_new_steps<0):
        raise ValueError('Invalid top_k/checkpoint/budget')
    options=dict(environment or {})
    if int(options.get('max_steps',3))!=3:
        raise ValueError('Both named truth universes require horizon 3')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'checkpoint.pkl'
    guard=output/'ACTIVE.lock'
    if guard.exists():
        raise RuntimeError('Unclean/in-progress shard: ACTIVE.lock exists; audit uncheckpointed work before resume')
    if not resume and checkpoint.exists():
        raise FileExistsError('Existing shard; use --resume')
    if resume and not checkpoint.exists():
        raise FileNotFoundError('No shard checkpoint')
    # Reset work is real, including the reset needed to construct a resumed env.
    env=DCEnv(case=str(case),**options)
    obs=env.reset()
    first_actions=np.flatnonzero(obs['mask']).astype(int).tolist()
    first_action=int(first_action)
    if first_action not in first_actions:
        raise ValueError('first_action must be a legal initial physical ID')
    header={'contract':CONTRACT,'case':str(case),'env_contract':env.contract,
            'env_hash':env.env_hash,'enumerator_hash':_source_hash(),
            'environment':options,'first_action':first_action,'first_actions':first_actions,
            'top_k':int(top_k),'horizon':3,
            'universes':{'exactly3':'legal completed ordered episodes of length 3',
                         'atmost3':'legal completed ordered episodes of length 1 to 3; no nonterminal prefixes'}}
    if resume:
        with checkpoint.open('rb') as stream:
            state=pickle.load(stream)
        if state['header']!=header:
            raise ValueError('Checkpoint environment/source/universe differs; do not mix truth contracts')
        for key,value in env.work.items():
            state['work'][key]+=value
    else:
        state={'header':header,'stack':[{'snapshot':env.snapshot(),'path':(),
                    'actions':[first_action],'cursor':0}],
               'stats':{u:_empty_stats() for u in UNIVERSES},'unknown':[],
               'work':env.work,'elapsed_seconds':0.}
    os.close(os.open(guard,os.O_CREAT|os.O_EXCL|os.O_WRONLY))
    start=time.monotonic()
    previous_work=env.work
    initial_steps=state['work']['env_steps']

    def charge():
        nonlocal previous_work
        now=env.work
        for key in now:
            state['work'][key]+=now[key]-previous_work[key]
        previous_work=now

    def save(status):
        elapsed=state['elapsed_seconds']+time.monotonic()-start
        saved=dict(state,elapsed_seconds=elapsed)
        _atomic_pickle(checkpoint,saved)
        result={'header':header,'status':status,'shard_complete':not state['stack'],
            'coverage_known_complete':not state['stack'] and not state['unknown'],
            'global_exact':False,'work':state['work'],'elapsed_seconds':elapsed,
            'unknown_prefix_count':len(state['unknown']),'unknown_prefixes':state['unknown'],
            'remaining_dfs_frames':len(state['stack']),
            'universes':{u:_summary(state['stats'][u]) for u in UNIVERSES},
            'evidence_scope':'Offline first-action subtree only; merged full coverage required for exact global truth'}
        atomic_json(output/'result.json',result)
        return result

    try:
        save('RUNNING')
        while state['stack']:
            if max_new_steps is not None and state['work']['env_steps']-initial_steps>=max_new_steps:
                break
            frame=state['stack'][-1]
            if frame['cursor']>=len(frame['actions']):
                state['stack'].pop()
                continue
            env.restore(frame['snapshot'])
            action=frame['actions'][frame['cursor']]
            path=frame['path']+(action,)
            try:
                obs,_,done,info=env.step(action)
            except DCTransitionUnknown as exc:
                number=len(state['unknown'])
                _atomic_pickle(output/f'unknown_{number:06d}.pkl',
                    {'path':path,'info':exc.info,'before':exc.snapshot,'after':env.snapshot()})
                state['unknown'].append({'ordered_prefix':list(path),'info':exc.info,
                                        'receipt':f'unknown_{number:06d}.pkl'})
                frame['cursor']+=1
            else:
                frame['cursor']+=1
                if done:
                    loss=float(info['loss_mw'])
                    reason=info['terminal_reason']
                    _record(state['stats']['atmost3'],path,loss,reason,top_k)
                    if len(path)==3:
                        _record(state['stats']['exactly3'],path,loss,reason,top_k)
                else:
                    state['stack'].append({'snapshot':env.snapshot(),'path':path,
                        'actions':np.flatnonzero(obs['mask']).astype(int).tolist(),'cursor':0})
            finally:
                charge()
            if state['work']['env_steps']%checkpoint_every==0:
                save('RUNNING')
        # Draining exhausted frames does not spend transitions.
        while state['stack'] and state['stack'][-1]['cursor']>=len(state['stack'][-1]['actions']):
            state['stack'].pop()
        result=save('DONE' if not state['stack'] else 'CHECKPOINTED')
    except KeyboardInterrupt:
        charge()
        result=save('CHECKPOINTED_INTERRUPT')
    except Exception:
        charge()
        save('FAILED')
        # Keep the guard: unexpected failure needs an explicit audit.
        raise
    else:
        guard.unlink()
        return result
    guard.unlink()
    return result


def merge_shards(paths,output=None):
    results=[json.loads(Path(p).read_text(encoding='utf-8')) for p in paths]
    if not results:
        raise ValueError('At least one shard is required')
    common={k:v for k,v in results[0]['header'].items() if k!='first_action'}
    ids=[r['header']['first_action'] for r in results]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate first-action shards')
    for r in results:
        if {k:v for k,v in r['header'].items() if k!='first_action'}!=common:
            raise ValueError('Incompatible shard contracts/sources')
    expected=set(common['first_actions'])
    if set(ids)-expected:
        raise ValueError('Unexpected first-action shard')
    merged={u:_empty_stats() for u in UNIVERSES}
    for r in results:
        for u in UNIVERSES:
            s=merged[u]; item=r['universes'][u]
            for key in ('count','loss_sum_mw','loss_square_sum'):
                s[key]+=item[key]
            for key,fn in (('min_loss_mw',min),('max_loss_mw',max)):
                if item[key] is not None:
                    s[key]=item[key] if s[key] is None else fn(s[key],item[key])
            for key in ('terminal_reasons','length_counts'):
                for name,count in item[key].items():
                    s[key][name]=s[key].get(name,0)+count
            for row in item['topk']:
                path=tuple(row['ordered_actions'])
                heapq.heappush(s['heap'],(row['loss_mw'],tuple(-a for a in path),path))
                if len(s['heap'])>common['top_k']:
                    heapq.heappop(s['heap'])
    unknown=sum(r['unknown_prefix_count'] for r in results)
    exact=set(ids)==expected and all(r['status']=='DONE' and r['shard_complete'] for r in results) and unknown==0
    merged_result={'header':common,'status':'EXACT' if exact else 'NOT_EXACT',
        'global_exact':exact,'missing_first_actions':sorted(expected-set(ids)),
        'unfinished_first_actions':[r['header']['first_action'] for r in results if not r['shard_complete']],
        'unknown_prefix_count':unknown,'provided_shards':len(results),'expected_shards':len(expected),
        'work':{key:sum(r['work'][key] for r in results) for key in ('env_steps','pf_calls','opf_calls')},
        'universes':{u:_summary(merged[u]) for u in UNIVERSES},
        'ground_truth_claim':'Exact only for declared environment and legal completed-chain universes' if exact else 'Partial evidence; not ground truth'}
    if output:
        atomic_json(output,merged_result)
    return merged_result


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run')
    run.add_argument('--case',required=True,choices=['39','118'])
    run.add_argument('--first-action',required=True,type=int)
    run.add_argument('--output',required=True)
    run.add_argument('--top-k',type=int,default=1200)
    run.add_argument('--environment-json')
    run.add_argument('--max-new-steps',type=int)
    run.add_argument('--checkpoint-every',type=int,default=100)
    run.add_argument('--resume',action='store_true')
    merge=sub.add_parser('merge')
    merge.add_argument('--shards',nargs='+',required=True,help='Explicit shard result.json paths')
    merge.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.command=='run':
        env=json.loads(Path(args.environment_json).read_text(encoding='utf-8')) if args.environment_json else None
        result=enumerate_shard(args.case,args.first_action,args.output,environment=env,
            top_k=args.top_k,max_new_steps=args.max_new_steps,resume=args.resume,
            checkpoint_every=args.checkpoint_every)
    else:
        result=merge_shards(args.shards,args.output)
    print(json.dumps({k:v for k,v in result.items() if k not in {'header','universes','unknown_prefixes'}},ensure_ascii=False))


if __name__=='__main__':
    main()
