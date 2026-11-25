"""Durable worker events for one parent-owned online W&B run per sample."""
import json, os
from pathlib import Path
from .mass_registration import sha

class SampleEventClient:
    def __init__(self, output):
        self.output=Path(output).resolve()
        self.spool=Path(os.environ['VIDAR_SAMPLE_EVENT_SPOOL']).resolve()
        self.phase=os.environ['VIDAR_SAMPLE_EVENT_PHASE']
        self.sample_root=Path(os.environ['VIDAR_SAMPLE_ROOT']).resolve()
        if not self.output.is_relative_to(self.sample_root):raise ValueError('Tracker output belongs to another sample')
        self.spool.mkdir(parents=True,exist_ok=True)
        self.index=0;self.artifacts=set()
    def emit(self, kind, **payload):
        self.index+=1
        name=f'{self.index:09d}.json';p=self.spool/name
        if p.exists():raise ValueError('Event stream cannot be overwritten/resumed implicitly')
        data=dict(kind=kind,phase=self.phase,**payload)
        tmp=p.with_suffix('.tmp')
        with tmp.open('x',encoding='utf-8') as f:json.dump(data,f);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    def checked_path(self,path):
        p=Path(path).resolve()
        if not p.is_relative_to(self.sample_root) or not p.is_file():raise ValueError('Artifact/video outside this sample')
        return p
    def artifact(self,name,path,artifact_type,metadata=None):
        p=self.checked_path(path);digest=sha(p)
        self.emit('artifact',name=name,path=str(p),artifact_type=artifact_type,
                  metadata=dict(metadata or {}),sha256=digest)
    def metric(self,stage,step,metrics):
        self.emit('metric',stage=stage,step=step,metrics=metrics)
        # Upload immutable cadence/extra/probe snapshots while optimization runs.
        # Rolling latest/best files are uploaded only after the worker exits.
        for pattern in ['update*.pt','best-drop-*.pt']:
            for p in sorted(self.output.rglob(pattern)):
                if p not in self.artifacts:
                    self.artifact(self.phase+'-'+p.parent.name+'-'+p.stem,p,'checkpoint')
                    self.artifacts.add(p)
    def video(self,stage,name,path,fps):
        p=self.checked_path(path)
        self.emit('video',stage=stage,name=name,path=str(p),fps=fps,
                  sha256=sha(p))
    def finish(self,summary):self.emit('stage_finished',summary=dict(summary or {}))

def replay_events(spool, tracker, sample_root, seen):
    """Parent drains completed JSON events; stage finishes never finish the W&B run."""
    root=Path(sample_root).resolve()
    for p in sorted(Path(spool).glob('*.json')):
        if p.name in seen:continue
        event=json.loads(p.read_text(encoding='utf-8'));kind=event['kind']
        if kind=='metric':tracker.log(event['stage'],event['step'],event['metrics'])
        elif kind in ['video','artifact']:
            source=Path(event['path']).resolve()
            if not source.is_relative_to(root) or not source.is_file():raise ValueError('Foreign/missing sample payload')
            if sha(source)!=event['sha256']:raise ValueError('Saved media/checkpoint changed before logging')
            if kind=='video':
                # W&B global step is parent-owned and monotonic; stage updates may reset.
                tracker.log_video(event['stage'],event['name'],source,fps=event['fps'])
            else:tracker.log_artifact(event['name'],source,artifact_type=event['artifact_type'],metadata=event['metadata'])
        elif kind=='config':tracker.log(event['phase']+'_configuration',0,event['config'])
        elif kind=='stage_finished':tracker.log(event['phase']+'_completion',0,event['summary'])
        else:raise ValueError('Unknown worker event')
        seen.add(p.name)
