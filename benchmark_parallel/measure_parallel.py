import argparse,collections,functools,hashlib,json,os,sys,time
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
B=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('index',type=int);p.add_argument('--budget',type=int,default=2446);p.add_argument('--width',type=int,default=1200);p.add_argument('--seed',type=int,default=0);p.add_argument('--output');p.add_argument('--serial-validation',action='store_true');args=p.parse_args()
    plan=json.loads((B/'EVALUATION_PLAN.json').read_bytes());job=plan['jobs'][args.index]
    out=Path(args.output) if args.output else B/'outputs'/job['id'];assert not out.exists(),str(out)
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert torch.cuda.is_available() and torch.__version__=='2.3.1+cu121'
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from runtime_setup import setup
    checks=setup(job)
    from gappo_revision.common import load_checkpoint_with_hash,atomic_json
    config=json.loads((Path(job['model_folder'])/'config.json').read_bytes())
    checkpoint,digest=load_checkpoint_with_hash(Path(job['model_folder'])/'checkpoint.pt','cpu');assert digest==job['checkpoint_sha256']
    snapshots=[checkpoint['environment']] if 'environment' in checkpoint else [w['environment'] for w in checkpoint.get('workers',[])]
    metadata=dict(workers=[dict(environment={k:s[k] for k in ['env_hash','case_hash','config'] if k in s}) for s in snapshots])
    if checkpoint.get('env_hash'):metadata['env_hash']=checkpoint['env_hash']
    del checkpoint
    affinity=json.loads((B/'CPU_ASSIGNMENT.json').read_bytes());os.sched_setaffinity(0,{affinity['coordinator_cpu']})
    counter=collections.Counter();measurements=[];network_devices=[]
    if job['method']=='GRNN':
        from gappo_revision import evaluate_grnn as module
        cls=module.NativeEvaluator;method='search'
    else:
        from gappo_revision import evaluate as module
        from gappo_revision.offpolicy import OffPolicyAgent
        init_agent=OffPolicyAgent.__init__
        def init(agent,*a,**kw):
            init_agent(agent,*a,**kw)
            def forward(m,inputs,output):
                counter['network_calls']+=1;counter['network_states']+=int(inputs[0].shape[0]);network_devices.append(str(next(m.parameters()).device))
            for net in agent.networks.values():net.register_forward_hook(forward)
        OffPolicyAgent.__init__=init
        if not args.serial_validation:
            import parallel_eval
            parallel_eval.install(module,job,config,metadata,affinity['worker_cpus'],counter)
        cls=module.Evaluator;method='beam' if job['decoder']=='beam' else 'sampling'
    original=getattr(cls,method)
    @functools.wraps(original)
    def timed(e,*a,**kw):
        if hasattr(e.learner,'model'):assert next(e.learner.model.parameters()).is_cuda
        if hasattr(e.learner,'device'):assert e.learner.device.type=='cuda'
        before=dict(e.budget.counts);torch.cuda.synchronize();start=time.perf_counter_ns()
        result=original(e,*a,**kw)
        torch.cuda.synchronize();stop=time.perf_counter_ns()
        delta={k:e.budget.counts.get(k,0)-before.get(k,0) for k in set(before)|set(e.budget.counts)}
        for k in ['env_steps','pf_calls','opf_calls','network_calls']:delta.setdefault(k,0)
        assert all(v>=0 for v in delta.values())
        measurements.append(dict(elapsed_seconds=(stop-start)/1e9,work=delta,initialization_work_excluded=before,
            worker_initialization_excluded=getattr(getattr(e,'pool',None),'ready',[]),stop_reason=result,
            device='cuda',environment_workers=1 if job['method']=='GRNN' or args.serial_validation else 8,
            scope=plan['protocol']['elapsed_scope'],cuda_synchronized=True))
        return result
    setattr(cls,method,timed)
    kwargs=dict(run=job['model_folder'],output=str(out),budget=args.budget,seed=args.seed,device='cuda',cuts=str(args.budget))
    if job['method']!='GRNN':kwargs.update(decoder=job['decoder'],width=args.width,score='log_probability')
    try:
        module.evaluate(**kwargs)
        result=json.loads((out/'result.json').read_bytes());assert result['training_checkpoint_sha256']==digest and result['evaluation_seed']==args.seed
        assert result.get('unknown_attempts',len(result.get('unknown',[])))==0 and len(measurements)==1
        assert measurements[0]['work']['env_steps']==result['work']['env_steps']<=args.budget
        assert all(x.startswith('cuda') for x in network_devices)
        atomic_json(out/'TIMING.json',dict(status='COMPLETE',job=job,measurement=measurements[0],platform_identity_checks=checks,
            result_sha256=hashlib.sha256((out/'result.json').read_bytes()).hexdigest(),exported_checkpoint_sha256=digest,
            original_checkpoint_sha256=job['original_checkpoint_sha256'],torch=torch.__version__,cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            serial_validation=args.serial_validation,completed_unix=time.time()))
        print(json.dumps(dict(id=job['id'],status='COMPLETE',seconds=measurements[0]['elapsed_seconds'],work=measurements[0]['work'])),flush=True)
    finally:
        if 'parallel_eval' in sys.modules:
            for pool in sys.modules['parallel_eval'].POOLS:pool.close()

if __name__=='__main__':main()
