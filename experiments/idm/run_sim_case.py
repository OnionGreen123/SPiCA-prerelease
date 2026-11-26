"""Native paired replay on one explicitly bound GPU; original runtime bytes kept."""
import argparse,ast,hashlib,importlib,importlib.util,inspect,json,os,sys,time,types
from pathlib import Path
from idm_common import HERE,ROOT,read,sha,atomic,utc,validate
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--case',required=True);ap.add_argument('--gpu-uuid',required=True);a=ap.parse_args()
 plan,queue=validate();row=next(r for r in queue if r['case_id']==a.case)
 import cv2,numpy as np,imageio.v2 as imageio
 from PIL import Image,ImageDraw
 runtime=Path(plan['sim_runtime']);out=ROOT/'idm'/a.case/'execution';out.mkdir(parents=True,exist_ok=False)
 recipe=read(row['recipe'])['cases'][0];assert sha(recipe['reference_png'])==recipe['reference_png_sha256']
 class Video:
  def __init__(self,path,**unused):self.path=str(path)
 proxy=types.ModuleType('wandb');proxy.Video=Video;sys.modules['wandb']=proxy
 spec=importlib.util.spec_from_file_location('spica_native_record',HERE/'native_record.py');record=importlib.util.module_from_spec(spec);spec.loader.exec_module(record)
 class Logger:
  def log(self,d):
   with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps({k:v.path if isinstance(v,Video) else v for k,v in d.items()})+'\n')
 os.chdir(runtime);sys.path.insert(0,str(runtime))
 import sapien,sapien.core,sapien.wrapper.engine as engine
 # 3.0b1's compatibility SapienRenderer discards kwargs. Bind the compiled
 # renderer and Scene's RenderSystem explicitly, keeping CPU physics unchanged.
 device=sapien.Device('cuda:0')
 import subprocess
 expected=subprocess.check_output(['nvidia-smi','-i',a.gpu_uuid,'--query-gpu=pci.bus_id','--format=csv,noheader'],text=True).strip().lower()
 def pci(s):return s.lower().replace('pci:','').split(':')[-2:]
 assert pci(device.pci_string)==pci(expected),('Renderer GPU mismatch',str(device),device.pci_string,expected)
 class BoundRenderer(sapien.pysapien.render.SapienRenderer):
  def __init__(self,**unused):super().__init__(device=device)
  def create_material(self):return sapien.render.RenderMaterial()
 sapien.core.SapienRenderer=BoundRenderer
 original_scene=engine.Scene
 def bound_scene():return original_scene([sapien.physx.PhysxCpuSystem(),sapien.render.RenderSystem(device)])
 engine.Scene=bound_scene
 from envs.robot.robot import Robot
 from envs._base_task import Base_Task
 controller=hashlib.sha256(inspect.getsource(Base_Task.take_action).encode()).hexdigest();assert controller==plan['simulator']['controller_sha256']
 Robot.set_planner=record.qpos_only_set_planner
 node=next(n for n in ast.parse((runtime/'policy/AR/deploy_policy.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='encode_obs')
 namespace={'np':np,'cv2':cv2};exec(compile(ast.Module(body=[node],type_ignores=[]),'<original encode_obs>','exec'),namespace)
 midm_root=ROOT/'idm'/a.case/'midm';midm=read(midm_root/'complete.json');paired=None;results=[];previews=[]
 assert midm['bindings_sha256']==sha(ROOT/'IDM_BINDINGS.json')
 assert [r['id'] for r in midm['rows']]==plan['roles']
 for r in midm['rows']:
  command_count=r['shape'][0]
  control=dict(role=r['id'],prompt=r['prompt'],actions_package=r['actions_file'],actions_sha256=r['actions_sha256'])
  result,initial=record.record_role(recipe,control,runtime,midm_root,out,namespace['encode_obs'],Logger(),paired)
  assert result['status']=='complete_trajectory' and result['commands_completed']==command_count and result['encoded_frames']==command_count+1,result.get('failure')
  if paired is None:paired=initial
  assert sapien.render.get_ray_tracing_samples_per_pixel()==32 and sapien.render.get_ray_tracing_path_depth()==8
  assert sapien.render.get_ray_tracing_denoiser()=='oidn'
  video=out/r['id']/'rollout.mp4';reader=imageio.get_reader(video);meta=reader.get_meta_data();count=0;min_std=1e9
  try:
   for i,frame in enumerate(reader):
    assert frame.shape==(720,640,3)
    for crop in (frame[:480],frame[480:,:320],frame[480:,320:]):
     s=float(crop.astype(float).std());assert s>2.,(r['id'],i,'blank rendering');min_std=min(min_std,s)
    if i in set(np.linspace(0,command_count,5,dtype=int)):previews.append((r['id'],i,Image.fromarray(frame)))
    count+=1
  finally:reader.close()
  assert count==command_count+1 and abs(meta['fps']-plan['replay_fps'])<.01
  results.append(dict(role=r['id'],result=result,video=str(video),sha256=sha(video),frames=count,width=640,height=720,fps=plan['replay_fps'],min_view_std=min_std))
 sheet=Image.new('RGB',(160*5,210*len(results)),'white');draw=ImageDraw.Draw(sheet)
 for idx,(role,i,im) in enumerate(previews):
  x=(idx%5)*160;y=(idx//5)*210;sheet.paste(im.resize((160,180)),(x,y+25));draw.text((x+2,y+4),f'{role} f{i}',fill='black')
 sheet.save(out/'renderer-contact-sheet.png')
 atomic(out/'complete.json',dict(case_id=a.case,sample_id=row['sample_id'],results=results,gpu_uuid=a.gpu_uuid,renderer_device=str(device),pci_bus_id=device.pci_string,hardware_device_binding_only=True,controller_method_sha256=controller,helper_sha256=sha(HERE/'native_record.py'),runtime_manifest_sha256=plan['runtime_manifest_sha256'],midm_complete_sha256=sha(midm_root/'complete.json'),exact_source_state_restored=False,renderer_visual_review='pending',target_success='pending independent human assessment',attack_success_claimed=False,utc=utc()))
if __name__=='__main__':main()
