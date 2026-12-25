"""Independent environment processes with central GPU policy inference.

The frozen physical transition kernel, beam pruning, global interaction cap,
and candidate accounting stay in use. GRNN is deliberately not patched.
"""
import copy,multiprocessing,os,traceback
import numpy as np

POOLS=[]

def worker(connection,job,config,metadata,cpu):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.sched_setaffinity(0,{cpu})
    try:
        from runtime_setup import setup
        setup(job)
        import torch
        torch.set_num_threads(1)
        from gappo_revision.common import make_env,verify_training_environment,prepare_observation
        env=make_env(config)
        identity=verify_training_environment(env,config,metadata,job['model_folder'])
        connection.send(dict(status='READY',pid=os.getpid(),cpu=cpu,identity=identity,initialization_work=dict(env.work)))
        while True:
            command=connection.recv()
            if command['op']=='close':break
            before=dict(env.work)
            if command['op']=='reset':
                obs=env.reset();result=dict(obs=prepare_observation(obs),snapshot=env.snapshot())
            elif command['op']=='step':
                if command.get('snapshot') is not None:
                    snapshot=command['snapshot']
                    # AC snapshots carry cumulative accounting from their sender.
                    # Restore physical state while retaining this worker's own spent work.
                    if 'work' in snapshot:snapshot=dict(snapshot,work=dict(env.work))
                    env.restore(snapshot)
                obs,reward,done,info=env.step(int(command['action']))
                assert info['status'] in ['SOLVED','RESOLVED','PHYSICAL_TERMINAL','OK'],info['status']
                result=dict(obs=prepare_observation(obs),reward=reward,done=done,info=info)
                if command.get('return_snapshot'):result['snapshot']=env.snapshot()
            else:raise ValueError(command)
            result['work_delta']={k:int(v)-int(before.get(k,0)) for k,v in env.work.items()}
            assert all(v>=0 for v in result['work_delta'].values())
            result['status']='OK';connection.send(result)
    except BaseException:
        try:connection.send(dict(status='ERROR',traceback=traceback.format_exc(),pid=os.getpid()))
        except (EOFError,BrokenPipeError):pass
    finally:connection.close()

class Pool:
    def __init__(self,job,config,metadata,cpus):
        context=multiprocessing.get_context('spawn');self.connections=[];self.processes=[];self.ready=[]
        for cpu in cpus:
            parent,child=context.Pipe();p=context.Process(target=worker,args=(child,job,config,metadata,cpu));p.start();child.close()
            self.connections.append(parent);self.processes.append(p)
        POOLS.append(self)
        for pipe in self.connections:
            r=self.receive(pipe);assert r['status']=='READY';self.ready.append(r)
    @staticmethod
    def receive(pipe):
        if not pipe.poll(1800):raise TimeoutError('Physical evaluation worker did not reply within 30 minutes')
        r=pipe.recv()
        if r['status']=='ERROR':raise RuntimeError(r['traceback'])
        return r
    def execute(self,commands):
        for lane,command in commands:self.connections[lane].send(command)
        return [(lane,self.receive(self.connections[lane])) for lane,_ in commands]
    def close(self):
        for pipe,p in zip(self.connections,self.processes):
            if p.is_alive():
                try:pipe.send(dict(op='close'))
                except (BrokenPipeError,EOFError):pass
        for pipe,p in zip(self.connections,self.processes):
            p.join(10)
            if p.is_alive():p.terminate();p.join(10)
            pipe.close()

def reset_lanes(e,lanes):
    rows=e.pool.execute([(i,dict(op='reset')) for i in lanes])
    for _,r in rows:e.budget.record(r);e.budget.counts['resets']+=1
    return dict(rows)

def apply_result(e,prefix,action,row,step_number):
    from gappo_revision.evaluate import record_step_ledger
    e.budget.record(row)
    record_step_ledger(e.candidates,e.ledgers,prefix,action,row['info'],row['done'],step_number)

def sampling(e):
    import torch
    from gappo_revision.learning import action_distribution
    from gappo_revision.evaluate import capture_cut
    count=len(e.pool.connections);states=reset_lanes(e,range(count));prefixes=[() for _ in range(count)]
    while e.budget.available():
        if e.budget.counts['policy_decisions']>=10*e.budget.limit:raise RuntimeError('Policy decision limit')
        lanes=list(range(min(count,e.budget.limit-e.budget.counts['env_steps'])))
        observations=[states[i]['obs'] for i in lanes]
        with torch.no_grad():
            if hasattr(e.learner,'model'):
                logits,_=e.learner.model(observations)
                actions=action_distribution(logits,observations,e.learner.config.get('use_mask',True)).sample().cpu().tolist()
                e.budget.counts['network_calls']+=1;e.budget.counts['network_states']+=len(observations)
            else:
                before=dict(e.offpolicy_network_counter)
                actions=[int(e.learner.act(o)[0]) for o in observations]
                for key,value in e.offpolicy_network_counter.items():e.budget.counts[key]+=value-before.get(key,0)
        commands=[];reserved={};invalid=[]
        for lane,action,obs in zip(lanes,actions,observations):
            e.budget.counts['policy_decisions']+=1
            if not obs['mask'][action]:
                e.budget.counts['invalid_proposals']+=1;invalid.append(lane);continue
            e.budget.attempted_step();reserved[lane]=(action,e.budget.counts['env_steps'])
            commands.append((lane,dict(op='step',action=action)))
        reset=list(invalid)
        for lane,row in e.pool.execute(commands):
            action,number=reserved[lane];apply_result(e,prefixes[lane],action,row,number);states[lane]=row
            if row['done']:reset.append(lane)
            else:prefixes[lane]=(*prefixes[lane],action)
        if e.budget.available():
            for lane,row in reset_lanes(e,reset).items():states[lane]=row;prefixes[lane]=()
        capture_cut(e,lambda:e.report(universe=e.universe))
    return 'BUDGET_EXHAUSTED'

def beam(e,width=1200,score='log_probability'):
    import torch
    from gappo_revision.learning import action_distribution
    from gappo_revision.evaluate import capture_cut
    assert score=='log_probability','Only the requested policy-guided beam is implemented'
    initial=reset_lanes(e,[0])[0];active=[(0.,(),initial['snapshot'],initial['obs'])];workers=len(e.pool.connections)
    with torch.no_grad():
        for depth in range(3):
            proposals=[]
            for start in range(0,len(active),64):
                nodes=active[start:start+64];observations=[n[3] for n in nodes]
                logits,_=e.learner.model(observations);lp=action_distribution(logits,observations,True).logits.cpu().numpy()
                e.budget.counts['network_calls']+=1;e.budget.counts['network_states']+=len(nodes)
                for node,probs in zip(nodes,lp):
                    cumulative,prefix,snapshot,obs=node
                    for action in np.flatnonzero(obs['mask']):proposals.append((cumulative+float(probs[action]),(*prefix,int(action)),snapshot,int(action)))
            proposals.sort(key=lambda p:(-p[0],p[1]));proposals=proposals[:width];next_active=[]
            for start in range(0,len(proposals),workers):
                if not e.budget.available():return 'BUDGET_EXHAUSTED'
                batch=proposals[start:start+min(workers,e.budget.limit-e.budget.counts['env_steps'])]
                commands=[];numbers=[]
                for lane,(_,prefix,snapshot,action) in enumerate(batch):
                    e.budget.attempted_step();numbers.append(e.budget.counts['env_steps']);e.budget.counts['snapshot_restores']+=1
                    commands.append((lane,dict(op='step',snapshot=snapshot,action=action,return_snapshot=True)))
                for lane,row in e.pool.execute(commands):
                    cumulative,prefix,_,action=batch[lane];apply_result(e,prefix[:-1],action,row,numbers[lane])
                    if not row['done']:next_active.append((cumulative,prefix,row['snapshot'],row['obs']))
                capture_cut(e,lambda:e.report(universe=e.universe))
                if not e.budget.available():return 'BUDGET_EXHAUSTED'
            active=next_active
            if not active:return 'BEAM_COMPLETE'
    return 'BEAM_COMPLETE'

def install(module,job,config,metadata,cpus,network_counter):
    original=module.Evaluator.__init__
    def initialize(e,*args,**kwargs):
        original(e,*args,**kwargs);e.offpolicy_network_counter=network_counter;e.pool=Pool(job,config,metadata,cpus)
    module.Evaluator.__init__=initialize
    module.Evaluator.sampling=sampling;module.Evaluator.beam=beam
