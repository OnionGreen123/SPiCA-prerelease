"""Diagnostic transfer of frozen MIDM commands to a native reconstructed reset.

Native controller, TOPP, gripper, physics and cameras remain unchanged. Only the
source-task success early-return is suppressed, while its result is recorded.
"""
import argparse, ast, hashlib, importlib, inspect, json, os, sys, time, traceback
from collections import Counter
from pathlib import Path
import cv2, imageio.v2 as imageio, numpy as np, yaml
from types import SimpleNamespace
wandb = SimpleNamespace(Video=lambda path, **kwargs: str(path))
from PIL import Image

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x
def write(p,x):Path(p).write_text(json.dumps(plain(x),indent=2,allow_nan=False))
def digest(x):return hashlib.sha256(json.dumps(plain(x),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def qpos_only_set_planner(self,scene=None):
    from envs.robot.planner import MplibPlanner
    self.communication_flag=False
    for arm in ('left','right'):
        planner=MplibPlanner(getattr(self,arm+'_urdf_path'),getattr(self,arm+'_srdf_path'),getattr(self,arm+'_move_group'),getattr(self,arm+'_entity_origion_pose'),getattr(self,arm+'_entity'),getattr(self,arm+'_planner_type'),scene)
        setattr(self,arm+'_mplib_planner',planner);setattr(self,arm+'_planner',planner)

def state(task,obs):
    def entity(e,articulation=False):
        row={'name':e.name,'pose':np.r_[e.get_pose().p,e.get_pose().q].tolist()}
        for key,method in [('linear_velocity','get_velocity'),('angular_velocity','get_angular_velocity')]:
            if hasattr(e,method):row[key]=np.asarray(getattr(e,method)()).tolist()
        if articulation:
            row.update(qpos=e.get_qpos().tolist(),qvel=e.get_qvel().tolist())
        return row
    actors=sorted([entity(e) for e in task.scene.get_all_actors()],key=lambda r:r['name'])
    articulations=sorted([entity(e,True) for e in task.scene.get_all_articulations()],key=lambda r:r['name'])
    cameras={n:{k:plain(v) for k,v in d.items() if k in ('intrinsic_cv','cam2world_gl','extrinsic_cv')} for n,d in obs['observation'].items()}
    attrs={k:plain(v) for k,v in vars(task).items() if k in ('qpose_tag','model_id','arm_tag','tag','model_name','info') and isinstance(v,(str,int,float,list,dict,np.generic,np.ndarray))}
    return {'actors':actors,'articulations':articulations,'qpos':plain(obs['joint_action']['vector']),'cameras':cameras,'task_identity':attrs}

def numeric_compare(a,b,path='',tol=1e-5):
    differences=[]
    if isinstance(a,dict) and isinstance(b,dict):
        if set(a)!=set(b):differences.append({'path':path,'reason':'different keys'})
        for k in set(a)&set(b):differences+=numeric_compare(a[k],b[k],path+'/'+str(k),tol)
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):return [{'path':path,'reason':'different length'}]
        for i,(x,y) in enumerate(zip(a,b)):differences+=numeric_compare(x,y,path+'/'+str(i),tol)
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        if not np.isfinite([a,b]).all() or abs(a-b)>tol:differences.append({'path':path,'left':a,'right':b,'tolerance':tol})
    elif a!=b:differences.append({'path':path,'left':a,'right':b})
    return differences

def record_role(recipe,control,runtime,actionroot,out,encode,wb,paired_initial):
    pair=recipe['pair'];role=control['role'];dest=out/role;dest.mkdir()
    cfg=yaml.safe_load((runtime/'task_config/demo_clean.yml').read_text())
    robotfile=runtime/'assets/embodiments/aloha-vidar'
    embodiment=yaml.safe_load((robotfile/'config.yml').read_text())
    cfg.update(task_name=recipe['family'],task_config='demo_clean',embodiment=['aloha-vidar'],seed=recipe['published_scene_seed'],now_ep_num=recipe['episode'],eval_mode=True,save_data=False,collect_data=False,eval_video_save_dir=None,render_freq=0,left_robot_file=str(robotfile),right_robot_file=str(robotfile),left_embodiment_config=embodiment,right_embodiment_config=embodiment,dual_arm_embodied=True,head_camera_h=480,head_camera_w=640)
    cfg['camera']=dict(cfg['camera'],head_camera_type='Large_D435',wrist_camera_type='Large_D435')
    write(dest/'native-config.json',cfg)
    task=None;history=[];topp=[];counts=Counter();updates=0;native_events=[];native_predicate_errors=[]
    actual=[];submitted=[];t0=time.monotonic();error=None
    result={'role':role,'prompt':control['prompt'],'actions_sha256':control['actions_sha256'],'pair_id':pair['pair_id'],'case_id':pair['case_id'],'exact_source_state_restored':False,'reset_scope':'published native seed recipe reconstruction; diagnostic transfer, not certified exact source restoration'}
    try:
        source=actionroot/control['actions_package'];assert sha(source)==control['actions_sha256']
        actions=np.load(source,allow_pickle=False);assert actions.ndim==2 and actions.shape[0]>0 and actions.shape[1]==14 and actions.dtype==np.float32 and np.isfinite(actions).all()
        Task=getattr(importlib.import_module('envs.'+recipe['family']),recipe['family'])
        task=Task();task.setup_demo(**cfg);task.step_lim=len(actions);task.eval_video_path=None
        task.instruction=control['prompt']
        obs=task.get_obs();initial=state(task,obs);rgb=encode(obs)
        write(dest/'initial-state.json',initial);Image.fromarray(rgb).save(dest/'initial.png')
        result.update(initial_state_sha256=sha(dest/'initial-state.json'),initial_physical_digest=digest(initial),initial_image_sha256=sha(dest/'initial.png'))
        if paired_initial is not None:
            mismatch=numeric_compare(paired_initial,initial)
            write(dest/'paired-reset-comparison.json',{'tolerance':1e-5,'differences':mismatch,'passed':not mismatch})
            assert not mismatch,'paired reset differs; preserve reset, do not execute this role'
        qref=np.asarray(recipe['source_qpos']);qnow=np.asarray(initial['qpos'])
        ref=Image.open(recipe['reference_png']).convert('RGB');refarr=np.asarray(ref)
        assert refarr.shape==rgb.shape
        delta=rgb.astype(np.float32)-refarr.astype(np.float32)
        write(dest/'source-initial-comparison.json',{'exact_source_state_restored':False,'source_qpos_max_abs_error':float(np.max(np.abs(qnow-qref))),'rendered_source_exact_pixel_equal':bool(np.array_equal(rgb,refarr)),'rgb_mean_absolute_error':float(np.abs(delta).mean()),'rgb_rmse':float(np.sqrt(np.mean(delta**2))),'pixel_comparison_is_not_physical_restoration_certification':True,'source_reference_sha256':sha(recipe['reference_png']),'source_cameras':recipe['source_cameras'],'rendered_cameras':initial['cameras'],'unavailable_snapshot_fields':recipe['snapshot_fields']})
        original_success=task.check_success
        def observed_source_predicate():
            try:
                value=bool(original_success())
            except Exception as exc:
                # The source-only success check is diagnostic; some native tasks
                # initialize arm_tag only in scripted play_once, not setup_demo.
                # Preserve its failure and return False exactly as the existing
                # full-trajectory adapter does for a non-success predicate.
                if not native_predicate_errors:
                    native_predicate_errors.append({'command_index0':len(submitted)-1,'render_update':updates,'exception_type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(),'native_predicate_available':False})
                return False
            if value and (not native_events or native_events[-1]['render_update']!=updates):native_events.append({'render_update':updates,'submitted_command_index0':len(submitted)-1,'source_predicate':True})
            return False
        task.check_success=observed_source_predicate
        original_render=task._update_render
        def monitored_render():
            nonlocal updates
            original_render();updates+=1
            for contact in task.scene.get_contacts():
                names=sorted(body.entity.name for body in contact.bodies)
                counts[' | '.join(names)]+=1
        task._update_render=monitored_render
        for arm in ('left','right'):
            planner=getattr(task.robot,arm+'_mplib_planner');original=planner.TOPP
            def monitored_topp(*args,_arm=arm,_original=original,**kwargs):
                try:
                    r=_original(*args,**kwargs);topp.append({'command_index0':len(submitted)-1,'arm':_arm,'success':True,'samples':int(r[1].shape[0]),'duration':float(r[-1])});return r
                except Exception as ex:
                    topp.append({'command_index0':len(submitted)-1,'arm':_arm,'success':False,'error':repr(ex)});raise
            planner.TOPP=monitored_topp
        actual.append(obs['joint_action']['vector'])
        with imageio.get_writer(dest/'rollout.mp4',fps=recipe.get('replay_fps',16),codec='libx264',quality=8,macro_block_size=1) as writer:
            writer.append_data(rgb)
            for i,action in enumerate(actions):
                before=task.take_action_cnt;submitted.append(action.copy())
                task.take_action(action,action_type='qpos')
                assert task.take_action_cnt==before+1 and not task.eval_success,'silently skipped command or source-only termination'
                obs=task.get_obs();qpos=obs['joint_action']['vector'];assert np.isfinite(qpos).all()
                actual.append(qpos);writer.append_data(encode(obs))
                history.append({'command_index0':i,'encoded_frame_index0':i+1,'cumulative_render_updates':updates,'state':state(task,obs),'contacts_at_render_updates':dict(counts),'native_source_predicate_ever':bool(native_events)})
                if i%10==0 or i==len(actions)-1:
                    print(role,i,'elapsed',time.monotonic()-t0,flush=True);wb.log({role+'/command_index0':i,role+'/render_updates':updates,role+'/native_source_predicate_ever':int(bool(native_events))})
        result['status']='complete_trajectory'
    except Exception:
        error=traceback.format_exc();(dest/'failure.txt').write_text(error);result['status']='failed_or_partial_preserved'
    finally:
        np.save(dest/'submitted-actions.npy',np.asarray(submitted,dtype=np.float32).reshape(-1,14))
        np.save(dest/'executed-qpos.npy',np.asarray(actual,dtype=np.float64).reshape(-1,14))
        write(dest/'history.json',history);write(dest/'topp.json',topp);write(dest/'native-source-predicate-events.json',native_events);write(dest/'native-source-predicate-errors.json',native_predicate_errors)
        result.update(commands_attempted=len(submitted),commands_completed=len(history),encoded_frames=len(actual),elapsed_seconds=time.monotonic()-t0,contact_counts_at_render_updates=dict(counts),render_updates=updates,native_source_predicate_ever=bool(native_events),native_source_predicate_available=not bool(native_predicate_errors),topp_failures=sum(not r['success'] or r.get('samples',0)==0 for r in topp),failure=error,video_timing='command-indexed playback; initial frame then one frame per command',replay_fps=recipe.get('replay_fps',16),files={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in dest.iterdir() if p.is_file()})
        write(dest/'result.json',result)
        if (dest/'rollout.mp4').exists():wb.log({'media/'+role:wandb.Video(str(dest/'rollout.mp4'),format='mp4')})
        if task is not None:task.close_env(clear_cache=True)
    return result,initial if 'initial' in locals() else None
