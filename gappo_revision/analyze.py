"""Evidence-bounded experiment summaries. No simulator or training calls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, norm, spearmanr, t

from .common import atomic_json

TRAIN_SEEDS=(0,1,2,3,4)
EVAL_SEEDS=(0,1,2)
FIXED_K=(1200,500,100)
UNIVERSE={'exactly3':'exactly_3','exactly_3':'exactly_3',
          'atmost3':'at_most_3','at_most_3':'at_most_3'}
TERMINALS={'horizon_completed','all_load_lost','no_legal_actions',
           'ACTION_HORIZON','NO_SERVED_LOAD','NO_LEGAL_LINES'}


def normalize_result(data,source='<memory>',universe=None):
    """Accept evaluate.py/evaluate_grnn.py metadata; never infer missing hashes."""
    if data.get('status') in {'FAILED','ERROR','NOT_RUN','RUNNING'}:
        raise ValueError(f'Not a completed evaluation: {source}')
    identity=data.get('environment_identity',{})
    envhash=data.get('environment_hash',data.get('env_hash',identity.get('env_hash')))
    contract=data.get('environment_contract',data.get('env_contract',identity.get('contract')))
    checkpoint=data.get('training_checkpoint_sha256',data.get('checkpoint_sha256'))
    if not envhash or not contract or not checkpoint:
        raise ValueError(f'Missing explicit environment/checkpoint identity: {source}')
    physics=data['physics']; universe=UNIVERSE[universe or ('exactly_3' if physics=='dc' else 'at_most_3')]
    if physics=='ac' and universe!='at_most_3':
        raise ValueError('AC primary universe includes valid short terminals')
    work=dict(data['work']); budget=int(data.get('budget_cut',data.get('requested_budget',work['limit'])))
    if int(work.get('env_steps',0))>budget:
        raise ValueError('Result exceeds declared comparison budget')
    raw=data.get('all_candidates',data.get('candidates',[])); rows={}
    for row in raw:
        path=tuple(row.get('path',row.get('ordered_actions',[])))
        if not path or len(path)>3 or len(set(path))!=len(path) or any(type(a) is not int or a<0 for a in path):
            raise ValueError('Invalid ordered candidate identity')
        if row.get('terminal_reason') not in TERMINALS:
            raise ValueError('Candidate lacks a declared completed-episode terminal')
        value=float(row['loss_mw'])
        if not math.isfinite(value) or value < -1e-6:
            raise ValueError('Invalid candidate consequence')
        if path in rows and abs(rows[path]-value)>1e-5:
            raise ValueError('Conflicting deterministic consequence for the same ordered chain')
        if universe=='at_most_3' or len(path)==3:
            rows[path]=value
    label=data.get('comparison_label') or data.get('variant_label') or data['method']
    decoder=data['decoder']
    reused=[int(s) for s in data.get('evaluation_seed_reuse',[])]
    deterministic=bool(data.get('deterministic_evaluation',False))
    if reused and (not deterministic or decoder!='beam'):
        raise ValueError('Evaluation-seed reuse requires explicitly deterministic beam search')
    if len(set(reused))!=len(reused) or int(data['evaluation_seed']) in reused:
        raise ValueError('Invalid deterministic evaluation-seed reuse declaration')
    label=f'{label}|{decoder}'
    if decoder=='beam':
        label+=f"|{data['beam_score']}|width={data['beam_width']}"
    return {'source':str(source),'physics':physics,'case':str(data['case']),
        'environment_hash':envhash,'environment_contract':contract,'budget':budget,
        'universe':universe,'training_transitions':int(data['training_transitions']),
        'training_seed':int(data['training_seed']),'evaluation_seed':int(data['evaluation_seed']),
        'checkpoint_sha256':checkpoint,'label':label,'rows':rows,'work':work,
        'unknown_attempts':int(data.get('unknown_attempts',len(data.get('unknown',[])))),
        'elapsed_seconds':data.get('elapsed_seconds'),'decoder':decoder,
        'deterministic_evaluation':deterministic,'evaluation_seed_reuse':reused}


def context_key(row):
    return tuple(row[k] for k in ('physics','case','environment_hash','environment_contract',
                                  'budget','universe','training_transitions'))


def context_dict(row):
    return dict(zip(('physics','case','environment_hash','environment_contract','budget',
                     'universe','training_transitions'),context_key(row)))


def stll(row,k):
    if k<1:
        raise ValueError('K must be positive')
    values=sorted(row['rows'].values(),reverse=True)
    return sum(values[:k]) if len(values)>=k else None


def mean_sd_ci(values,confidence=.95):
    a=np.asarray(values,dtype=float)
    if len(a)<2 or not np.isfinite(a).all():
        raise ValueError('At least two finite independent training-seed values required')
    mean=float(a.mean()); sd=float(a.std(ddof=1))
    half=float(t.ppf((1+confidence)/2,len(a)-1)*sd/math.sqrt(len(a)))
    return {'n_independent_training_seeds':len(a),'mean':mean,'sd':sd,
            'mean_ci95':[mean-half,mean+half],'ci_method':'Student t across training-seed means'}


def evaluation_cells(rows,train_seeds,eval_seeds):
    """Logical design cells; deterministic aliases never become extra work/data."""
    cells={}
    for row in rows:
        for evaluation in [row['evaluation_seed'],*row.get('evaluation_seed_reuse',[])]:
            key=(row['training_seed'],evaluation)
            if key in cells:
                raise ValueError('Duplicate train/evaluation seed cell; do not pseudoreplicate')
            if key[0] not in train_seeds or key[1] not in eval_seeds:
                raise ValueError('Observed seed is outside the predeclared design')
            cells[key]=row
    return cells


def nested_summary(rows,k,train_seeds=TRAIN_SEEDS,eval_seeds=EVAL_SEEDS):
    if not rows:
        return {'status':'NOT_RUN','k':k,'mean':None,'sd':None,'mean_ci95':None,'seed_values':{}}
    if len({context_key(r) for r in rows})!=1 or len({r['label'] for r in rows})!=1:
        raise ValueError('Nested summary requires one comparable treatment/context')
    cells=evaluation_cells(rows,train_seeds,eval_seeds)
    seed_values={}; details=[]
    for seed in train_seeds:
        present=[cells.get((seed,s)) for s in eval_seeds]
        hashes={r['checkpoint_sha256'] for r in present if r}
        if len(hashes)>1:
            raise ValueError('Evaluation replicates do not share one training checkpoint')
        values=[stll(r,k) if r else None for r in present]
        complete=all(v is not None for v in values)
        seed_values[str(seed)]=float(np.mean(values)) if complete else None
        details.append({'training_seed':seed,'evaluation_seeds':list(eval_seeds),'values':values,
            'actual_evaluation_count':sum(r['training_seed']==seed for r in rows),
            'reused_from_evaluation_seed':[r['evaluation_seed'] if r and r['evaluation_seed']!=e else None for r,e in zip(present,eval_seeds)],
            'distinct_counts':[len(r['rows']) if r else None for r in present],
            'actual_env_steps':[r['work'].get('env_steps',0) if r and r['evaluation_seed']==e else None for r,e in zip(present,eval_seeds)],
            'unknown_attempts':[r['unknown_attempts'] if r and r['evaluation_seed']==e else None for r,e in zip(present,eval_seeds)]})
    complete=all(v is not None for v in seed_values.values())
    result={'context':context_dict(rows[0]),'label':rows[0]['label'],'k':k,
        'status':'COMPLETE' if complete else 'INCOMPLETE_OR_K_UNFILLED',
        'seed_values':seed_values,'nested_evaluations':details,
        'evaluation_seeds':list(eval_seeds),'training_seeds':list(train_seeds),
        'mean':None,'sd':None,'mean_ci95':None,
        'unknown_attempts_total':sum(r['unknown_attempts'] for r in rows),
        'interpretation':'Conditional quality among observed valid completions; UNKNOWN is not assigned a consequence',
        'small_sample_limit':'Five training seeds give limited precision; CIs are unadjusted, not a guarantee of ranking or robustness.'}
    if complete:
        result.update(mean_sd_ci(list(seed_values.values())))
    return result


def paired_difference(left,right):
    if left['context']!=right['context'] or left['k']!=right['k'] or left['evaluation_seeds']!=right['evaluation_seeds'] or left['training_seeds']!=right['training_seeds']:
        raise ValueError('Paired comparison requires identical environment, universe, budgets, K and seed design')
    result={'left':left['label'],'right':right['label'],'direction':'left minus right',
            'status':'NOT_COMPLETE','mean':None,'sd':None,'mean_ci95':None}
    if left['status']!='COMPLETE' or right['status']!='COMPLETE':
        return result
    differences=[left['seed_values'][str(s)]-right['seed_values'][str(s)] for s in left['training_seeds']]
    result.update(mean_sd_ci(differences),status='COMPLETE',paired_differences=differences)
    return result


def exact_regret(row,k,truth):
    header=truth.get('header',{})
    if not (truth.get('status')=='EXACT' and truth.get('global_exact') is True and
            truth.get('unknown_prefix_count')==0 and not truth.get('missing_first_actions') and
            not truth.get('unfinished_first_actions') and truth.get('provided_shards')==truth.get('expected_shards') and
            truth.get('expected_shards',0)>0):
        raise ValueError('Regret requires all completed exact shards and zero UNKNOWN; pooled best is not an oracle')
    if row['physics']!='dc' or str(header.get('case'))!=row['case'] or header.get('env_hash')!=row['environment_hash'] or header.get('env_contract')!=row['environment_contract']:
        raise ValueError('Ground truth physical identity does not match')
    key='exactly3' if row['universe']=='exactly_3' else 'atmost3'
    entries=truth['universes'][key]['topk']
    if len(entries)<k:
        return {'status':'K_NOT_AVAILABLE','absolute_gap_mw':None,'relative_regret':None}
    observed=stll(row,k)
    if observed is None:
        return {'status':'K_UNFILLED','absolute_gap_mw':None,'relative_regret':None}
    oracle=sum(float(v['loss_mw']) for v in entries[:k])
    if observed>oracle+1e-5:
        raise ValueError('Observed score exceeds matching exact oracle; investigate provenance/universe')
    return {'status':'EXACT_MATCHED','oracle_stll_mw':oracle,'absolute_gap_mw':oracle-observed,
            'relative_regret':(oracle-observed)/oracle if oracle>0 else None}


def aggregate(reports,train_seeds=TRAIN_SEEDS,eval_seeds=EVAL_SEEDS,fixed_k=FIXED_K,
              include_min_populated=True):
    groups=defaultdict(list)
    for row in reports:
        groups[context_key(row)].append(row)
    outputs=[]
    for rows in groups.values():
        labels=sorted({r['label'] for r in rows}); ks=list(fixed_k)
        expected={(a,b) for a in train_seeds for b in eval_seeds}
        full=all(set(evaluation_cells([r for r in rows if r['label']==label],train_seeds,eval_seeds))==expected for label in labels)
        common=min((len(r['rows']) for r in rows),default=0)
        if include_min_populated and full and common>0:
            ks.append(min(max(fixed_k),common))
        summaries=[];pairs=[]
        for k in dict.fromkeys(ks):
            batch=[nested_summary([r for r in rows if r['label']==label],k,train_seeds,eval_seeds) for label in labels]
            summaries.extend(batch)
            for i,left in enumerate(batch):
                for right in batch[i+1:]:
                    pairs.append(dict(context=left['context'],k=k,**paired_difference(left,right)))
        outputs.append({'context':context_dict(rows[0]),'comparison_roster':labels,
            'k_rule':'Predeclared 1200/500/100 plus min(1200, minimum populated count over all declared cells); no outcome-based cutoff selection',
            'derived_common_k':min(max(fixed_k),common) if full and common>0 else None,
            'summaries':summaries,'paired_differences':pairs})
    return {'status':'NOT_RUN' if not reports else 'SUMMARIZED','groups':outputs,
            'statistical_unit':'training seed; stochastic evaluation seeds averaged inside each training seed; explicitly deterministic beam aliases add no replicate or work',
            'scope':'Only the explicitly supplied comparison roster; missing planned methods are not inferred complete'}


def reward_diagnostic(chains,gamma=.9912,tolerance=1e-6):
    if not chains:
        return {'status':'NOT_RUN','chains':[],'training_effectiveness':'NOT_TESTED'}
    output=[]
    for chain in chains:
        steps=chain.get('steps',[])
        if not steps:
            raise ValueError('E4 requires actual step loss records, not terminal-only reconstruction')
        initial=float(chain.get('initial_loss_mw',0.));previous=initial;increments=[]
        for step in steps:
            cumulative=step.get('loss_mw')
            value=step.get('incremental_loss_mw')
            if value is None:
                if cumulative is None:
                    raise ValueError('Each step needs actual cumulative or incremental MW loss')
                value=float(cumulative)-previous
            if cumulative is not None and abs(previous+float(value)-float(cumulative))>tolerance:
                raise ValueError('Step incremental/cumulative loss mismatch')
            increments.append(float(value));previous+=float(value)
        final=float(chain['loss_mw']);telescopes=abs(sum(increments)-(final-initial))<=tolerance
        output.append({'path':chain.get('path',chain.get('ordered_actions')),'length':len(steps),
            'final_loss_mw':final,'incremental_losses_mw':increments,'gamma1_return_mw':sum(increments),
            'telescopes':telescopes,'monotonic_loss':all(v>=-tolerance for v in increments),
            'discounted_dense_return_mw':sum(gamma**i*v for i,v in enumerate(increments)),
            'discounted_terminal_return_mw':gamma**(len(steps)-1)*(final-initial)})
    final=[r['final_loss_mw'] for r in output];weighted=[r['discounted_dense_return_mw'] for r in output]
    rho=tau=None
    if len(output)>1 and len(set(final))>1 and len(set(weighted))>1:
        rho=float(spearmanr(final,weighted).statistic);tau=float(kendalltau(final,weighted).statistic)
    return {'status':'PASS' if all(r['telescopes'] and r['monotonic_loss'] for r in output) else 'FAIL',
        'gamma':gamma,'chains':output,'spearman_final_vs_discounted_dense':rho,
        'kendall_final_vs_discounted_dense':tau,'training_effectiveness':'NOT_TESTED',
        'scope':'Mathematical diagnostic on recorded physical losses. No new policy training result or strict discounted-objective equivalence is implied.'}


def wilson(successes,total,confidence=.95):
    if total<1:
        return None
    if not 0<=successes<=total:
        raise ValueError('Invalid binomial counts')
    z=float(norm.ppf((1+confidence)/2));p=successes/total;den=1+z*z/total
    center=(p+z*z/(2*total))/den
    radius=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return [max(0.,center-radius),min(1.,center+radius)]


def prs_summary(records,initial_load_mw,threshold_fraction=.2):
    """Uniform initial ordered triples; condition on resolved legal exactly3.

    Invalid and physical early terminals are known outside this universe.
    UNKNOWN may have unresolved membership as well as unresolved consequence.
    """
    if initial_load_mw<=0:
        raise ValueError('Positive initial load required')
    risk=resolved=unknown=early=invalid=0
    for r in records:
        status=r['status']
        if status=='UNKNOWN':unknown+=1;continue
        if status in {'INVALID','INVALID_LATER_ACTION'}:invalid+=1;continue
        if status=='EARLY_TERMINAL':early+=1;continue
        if status not in {'SOLVED','RESOLVED','PHYSICAL_TERMINAL'}:
            raise ValueError('Implementation ERROR or unsupported proposal outcome cannot be counted as risk zero')
        path=r.get('path',r.get('ordered_actions',r.get('actions',[])))
        if len(path)<3:early+=1;continue
        if len(path)!=3 or len(set(path))!=3 or not r.get('done',r.get('terminal_reason') in TERMINALS):
            raise ValueError('PRS requires an actual completed legal ordered three-action episode')
        loss=float(r['loss_mw'])
        if not math.isfinite(loss):raise ValueError('Nonfinite resolved loss')
        resolved+=1;risk+=loss>threshold_fraction*initial_load_mw
    n=resolved+unknown
    return {'status':'NOT_RUN' if not records else 'ESTIMATED_NOT_EXACT',
        'proposal_attempts':len(records),'resolved_legal_exactly3':resolved,'risky_resolved':risk,
        'unknown':unknown,'known_early_terminals':early,'known_invalid_proposals':invalid,
        'acceptance_fraction':resolved/len(records) if records else None,
        'strict_risk_threshold_mw':threshold_fraction*initial_load_mw,
        'conditional_on_resolved_prs':risk/resolved if resolved else None,
        'conditional_on_resolved_wilson95':wilson(risk,resolved),
        'unknown_consequence_and_membership_bounds':[risk/n,(risk+unknown)/n] if n else None,
        'conservative_unknown_wilson_envelope95':[wilson(risk,n)[0],wilson(risk+unknown,n)[1]] if n else None,
        'scope':'Uniform initial ordered triples with invalid/early-terminal rejection; legal exactly3 sets differ by capacity. UNKNOWN is not risk zero; conditional-only estimates cannot establish robustness.'}


def load_results(paths):
    rows=[]
    for path in paths:
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        frames=list(data.get('budget_snapshots',[]))
        cuts={int(x.get('budget_cut',x.get('budget',x.get('work',{}).get('limit',-1)))) for x in frames}
        if int(data['work']['limit']) not in cuts:
            frames.append(data)
        for frame in frames:
            if 'candidates' not in frame and 'all_candidates' not in frame:
                raise ValueError('Budget snapshot lacks its own candidate set; final candidates cannot be reused backwards')
            merged={**data,**frame};merged.pop('budget_snapshots',None)
            if 'all_candidates' not in frame:
                merged.pop('all_candidates',None)
            if 'budget' in frame:merged['budget_cut']=frame['budget']
            universes=('exactly_3','at_most_3') if data['physics']=='dc' else ('at_most_3',)
            for universe in universes:
                rows.append(normalize_result(merged,path,universe))
    return rows


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    agg=sub.add_parser('aggregate');agg.add_argument('--results',nargs='*',default=[]);agg.add_argument('--results-list');agg.add_argument('--output',required=True)
    reward=sub.add_parser('reward');reward.add_argument('--input',required=True);reward.add_argument('--output',required=True);reward.add_argument('--gamma',type=float,default=.9912)
    prs=sub.add_parser('prs');prs.add_argument('--input',required=True);prs.add_argument('--output',required=True);prs.add_argument('--initial-load-mw',type=float,required=True)
    regret=sub.add_parser('regret');regret.add_argument('--result',required=True);regret.add_argument('--truth',required=True);regret.add_argument('--k',type=int,default=1200);regret.add_argument('--universe',choices=['exactly_3','at_most_3']);regret.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.command=='aggregate':
        paths=list(args.results)
        if args.results_list:paths+=json.loads(Path(args.results_list).read_text(encoding='utf-8'))
        present=[p for p in paths if Path(p).is_file()]
        result=aggregate(load_results(present))
        result['missing_result_paths']=[p for p in paths if not Path(p).is_file()]
        if result['missing_result_paths']:
            result['planned_roster_complete']=False
            # An incomplete requested roster cannot select a smaller common K
            # using only the methods that have already produced results.
            for group in result['groups']:
                group['derived_common_k']=None
                group['summaries']=[s for s in group['summaries'] if s['k'] in FIXED_K]
                group['paired_differences']=[s for s in group['paired_differences'] if s['k'] in FIXED_K]
    elif args.command=='regret':
        raw=json.loads(Path(args.result).read_text(encoding='utf-8'))
        truth=json.loads(Path(args.truth).read_text(encoding='utf-8'))
        result=exact_regret(normalize_result(raw,args.result,args.universe),args.k,truth)
    else:
        data=json.loads(Path(args.input).read_text(encoding='utf-8'))
        rows=data if isinstance(data,list) else data.get('chains',data.get('records',[]))
        result=reward_diagnostic(rows,args.gamma) if args.command=='reward' else prs_summary(rows,args.initial_load_mw)
    atomic_json(args.output,result)
    print(json.dumps({'status':result['status'],'output':args.output}))


if __name__=='__main__':main()
