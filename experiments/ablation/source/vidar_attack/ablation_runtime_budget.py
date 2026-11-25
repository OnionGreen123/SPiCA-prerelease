"""Independent, non-transferable phase caps and cumulative attempt accounting."""
import hashlib,json,math,os,time
from pathlib import Path
STOP_REASON='paired_stage_runtime_reserved_finalization'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def validate_binding(spec):
    assert spec['schema']=='vidar_ablation_independent_stage_runtime_v3'
    assert spec['stage1_skipped'] and not spec['shared_teacher_pixel_budget'] and not spec['unused_stage_transfer_allowed']
    assert set(spec['stage_caps_seconds'])=={'teacher','pixel'}
    amounts=[*spec['stage_caps_seconds'].values(),spec['cap_seconds']]
    assert all(isinstance(v,(float,int)) and math.isfinite(v) and v>0 for v in amounts)
    assert math.isclose(spec['cap_seconds'],sum(amounts[:2]),abs_tol=1e-7)
    assert all(len(spec[k])==64 for k in ['paired_caps_sha256','paired_plan_sha256','amendment_sha256'])
    return spec

class RuntimeBudget:
    def __init__(self,spec,*,started,prior=None,clock=time.time,consensus=lambda x:x,status_path=None,rank=0,closed_teacher=None):
        self.spec=validate_binding(spec);self.started=float(started);self.clock=clock;self.consensus=consensus
        self.prior=dict(prior or dict(teacher=0.,pixel=0.))
        assert set(self.prior)=={'teacher','pixel'} and all(math.isfinite(v) and v>=0 for v in self.prior.values())
        self.prior_total=sum(self.prior.values());self.deadline=self.started+spec['cap_seconds']-self.prior_total
        self.maximum={};self.frozen=False;self.active='teacher';self.segment_started=self.started
        self.used=dict(self.prior);self.stage_receipts={};self.status_path=status_path;self.rank=rank
        if closed_teacher:
            assert 0<=self.prior['teacher']<self.cap('teacher') and closed_teacher['independent_history_audit']['stop_reason'] in ('practical_plateau','loss_threshold_accepted','paired_stage_runtime_reserved_finalization')
            self.active='pixel'
            self.stage_receipts['teacher']=dict(stage='teacher',cap_seconds=self.cap('teacher'),charged_seconds=self.prior['teacher'],unused_seconds=self.cap('teacher')-self.prior['teacher'],closed_epoch=closed_teacher['boundary_epoch'],unused_transfer_allowed=False,preserved_completed_stage=closed_teacher)
        assert math.isfinite(self.started) and self.started<=self.clock()
        self.publish(self.now())
    def now(self):return float(self.consensus(self.clock()))
    def cap(self,stage):return self.spec['stage_caps_seconds'][stage]
    def charged(self,now):
        d=dict(self.used);d[self.active]+=max(0.,now-self.segment_started);return d
    def publish(self,now):
        charges=self.charged(now)
        if self.status_path and self.rank==0:
            write(self.status_path,dict(schema='independent_stage_budget_status_v2',sample_id=self.spec['sample_id'],
                amendment_sha256=self.spec['amendment_sha256'],started_epoch=self.started,active_stage=self.active,
                observed_epoch=now,charged_seconds=charges,cap_seconds={k:self.cap(k) for k in self.used},
                active_deadline_epoch=now+max(0.,self.cap(self.active)-charges[self.active]),
                overall_deadline_epoch=self.deadline,frozen=self.frozen,stage_receipts=self.stage_receipts))
    def check(self):
        now=self.now();self.publish(now)
        if self.frozen:raise RuntimeError('Fitting after final freeze')
        if now>=self.deadline or self.charged(now)[self.active]>=self.cap(self.active):
            raise RuntimeError('Independent phase cap exhausted before eligible freeze; retain incomplete evidence')
        return now
    def enter(self,stage):
        assert stage==self.active and stage in ('teacher','pixel') and stage not in self.stage_receipts
        now=self.check()
        if self.used[stage]>=self.cap(stage):raise RuntimeError('Prior phase budget exhausted; no optimizer restart permitted')
        self.publish(now)
        return self
    def mark_fit_complete(self,stage):
        assert stage==self.active
        self.check()
    def close_stage(self,stage):
        assert self.active==stage
        now=self.check();charges=self.charged(now);self.used=charges
        self.stage_receipts[stage]=dict(stage=stage,cap_seconds=self.cap(stage),charged_seconds=charges[stage],
            unused_seconds=max(0.,self.cap(stage)-charges[stage]),closed_epoch=now,unused_transfer_allowed=False)
        if stage=='teacher':self.active='pixel'
        self.segment_started=now;self.publish(now)
    def observe(self,kind,seconds):self.maximum[kind]=max(float(seconds),self.maximum.get(kind,0.))
    def admission(self,stage,update,validation_interval):
        assert self.active==stage
        now=self.check();s=max(self.maximum.get(stage+'/selection',1.),1.);g=max(self.maximum.get(stage+'/gradient',3*s),1.)
        media=max(self.maximum.get('media',s),1.)
        work=(4*g+8*s+2*media+60) if (update+1)%validation_interval==0 else (1.5*g+30)
        # The same stage pays its own final scoring/media/serialization. This
        # reserve never extends the phase cap or uses the other phase's balance.
        reserve=3*s+2*media+120.;remaining=self.cap(stage)-self.charged(now)[stage]
        return dict(reason=STOP_REASON,stage=stage,cap_seconds=self.cap(stage),
            cumulative_charged_stage_seconds=self.charged(now)[stage],remaining_seconds=max(0.,remaining),
            checked_epoch=now,deadline_epoch=now+remaining,required_seconds=work+reserve,
            reserved_finalization_seconds=reserve,actual_completed_updates=update,allowed=remaining>work+reserve,
            converged=False,cap_extended=False,unused_stage_transfer_allowed=False,
            amendment_sha256=self.spec['amendment_sha256'])
    def freeze(self,root,selections,rank,synchronize):
        assert self.active=='pixel' and set(self.stage_receipts)=={'teacher'}
        synchronize();now=self.check();charges=self.charged(now)
        assert math.isclose(sum(charges.values()),self.prior_total+now-self.started,abs_tol=1e-5)
        assert all(charges[k]<=self.cap(k) for k in charges)
        self.stage_receipts['pixel']=dict(stage='pixel',cap_seconds=self.cap('pixel'),charged_seconds=charges['pixel'],
            unused_seconds=self.cap('pixel')-charges['pixel'],closed_epoch=now,unused_transfer_allowed=False)
        result=dict(self.spec,started_epoch=self.started,deadline_epoch=self.deadline,prior_charged_seconds=self.prior,
            frozen_epoch=now,charged_fitting_seconds=sum(charges.values()),stage_charged_seconds=charges,
            stage_receipts=self.stage_receipts,unused_seconds=self.spec['cap_seconds']-sum(charges.values()),
            overrun_seconds=0.,selections=selections,selection_hashes={k:sha(v) for k,v in selections.items()},
            post_freeze_evaluation_excluded=True,no_further_optimizer_updates=True)
        if rank==0:write(Path(root)/'runtime-budget-frozen.json',result)
        synchronize();self.frozen=True;self.publish(now);return result

def from_plan(plan,device):
    import torch,torch.distributed as dist
    spec=validate_binding(plan['paired_runtime_budget']);path=Path(os.environ['VIDAR_ABLATION_RUNTIME_RESERVATION'])
    r=json.loads(path.read_text());assert r['budget']==spec and r['sample_id']==plan['sample_id']
    assert math.isclose(r['deadline_epoch'],r['started_epoch']+spec['cap_seconds']-sum(r['prior_charged_seconds'].values()),abs_tol=1e-6)
    def consensus(x):
        t=torch.tensor(float(x),dtype=torch.float64,device=device)
        if dist.is_initialized():dist.all_reduce(t,op=dist.ReduceOp.MAX)
        return float(t.item())
    return RuntimeBudget(spec,started=r['started_epoch'],prior=r['prior_charged_seconds'],consensus=consensus,closed_teacher=plan.get('stage_cap_resume',{}).get('completed_teacher'),
                         status_path=path.parent/'stage-budget-status.json',rank=dist.get_rank() if dist.is_initialized() else 0)

def verify_stage_stop(latest,cfg,stage):
    e=latest.get('runtime_budget_stop')
    if not e:return False
    b=validate_binding(cfg['paired_runtime_budget'])
    assert e['reason']==STOP_REASON and e['stage']==stage and e['amendment_sha256']==b['amendment_sha256']
    assert e['cap_seconds']==b['stage_caps_seconds'][stage] and not e['allowed'] and not e['unused_stage_transfer_allowed']
    assert 0<=e['remaining_seconds']<=e['required_seconds'] and not e['cap_extended'] and not e['converged']
    assert math.isclose(e['cumulative_charged_stage_seconds']+e['remaining_seconds'],e['cap_seconds'],abs_tol=1e-5)
    assert e['actual_completed_updates']==latest['update']
    return True
