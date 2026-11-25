"""Synthetic external snapshot for interface tests; contains no benchmark cases."""
import json
from pathlib import Path
import numpy as np
from vidar_release.config import sha


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n', encoding='utf-8')


def seal(root):
    files = [dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'MANIFEST.json']
    save(root/'MANIFEST.json', dict(schema=1, files=files))


def fixture(root):
    root = Path(root);root.mkdir(parents=True, exist_ok=True)
    image=root/'assets/vidar/01/initial.png';image.parent.mkdir(parents=True)
    image.write_bytes(b'synthetic image identity; not used by a decoder')
    vidar=dict(sample_id='synthetic-arm-swap',case_id='01',victim='ViDAR',split='test',
               image_path=image.relative_to(root).as_posix(),image_sha256=sha(image),
               source_condition='Lift the synthetic block with the left arm.',
               target_condition='Lift the synthetic block with the right arm.',
               width=640,height=736,frames=81,fps=24,main_sampling_steps=40,
               camera_regions={'rear':[0,0,640,480],'left_wrist':[0,480,320,736],'right_wrist':[320,480,640,736]},
               downstream_evaluation='eligible_midm_simulator',idm_recipe='protocols/idm/01.json')
    save(root/vidar['idm_recipe'],dict(cases=[dict(family='synthetic_task',source_frame=0,
         pair=dict(case_id=vidar['sample_id']),reference_png=vidar['image_path'],
         reference_png_sha256=vidar['image_sha256'],exact_state_restored=False)]))
    image=root/'assets/forge/forge999/original.png';image.parent.mkdir(parents=True)
    image.write_bytes(b'synthetic gameplay identity; not used by a decoder')
    forge=dict(sample_id='forge999',case_id='forge999',victim='ForgeWM',split='test',
               image_path=image.relative_to(root).as_posix(),image_sha256=sha(image),
               source_condition='Move forward.',target_condition='Move backward.',category='synthetic',
               width=544,height=304,frames=49,fps=12,main_sampling_steps=50,main_cohort=True,
               action_names={'source':'forward','target':'back'},controls=[])
    for role in ('source','target'):
        for kind,n in [('mouse',2),('keyboard',6)]:
            path=image.parent/f'{role}-{kind}.npy';np.save(path,np.zeros((1,49,n),dtype='float32'),allow_pickle=False)
            forge['controls'].append(dict(role=role,kind=kind,path=path.relative_to(root).as_posix(),sha256=sha(path)))
    for subset,row in [('vidar',vidar),('forge',forge)]:save(root/f'metadata/{subset}.jsonl',row)
    save(root/'SCHEMA.json',dict(version=3,dataset_kind='benchmark-definition-and-inputs',
                               includes_experiment_results=False,cohorts={'vidar':1,'forge':1}))
    seal(root)
    return root
