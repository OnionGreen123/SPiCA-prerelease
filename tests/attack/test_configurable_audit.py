"""Exercise the actual result audit with a different pool, horizon and step count."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from vidar_attack.mass_registration import make_policy, sha
from vidar_attack.noise_pool_audit import audit_noise_extension
from vidar_attack.teacher_lr_study import tensor_sha


class AuditTests(unittest.TestCase):
    def test_primary_outside_fitting_pool_and_empty_heldout(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            def save(name,value):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(value));return p
            teacher=root/'teacher/best.pt';teacher.parent.mkdir();teacher.write_bytes(b'fixture')
            policy=make_policy(dict(seed=17,native_settings=dict(sampling_steps=3,frame_num=9),
                noise_pool=dict(primary_media_seed=17,training_seeds=[29],selection_seeds=[31],heldout_seeds=[])))
            records={};banks={}
            # Sharing storage keeps this CPU fixture small; the audit still checks
            # every native feature site's key, shape and finite values.
            target=torch.ones(1,3,4,3072)
            for seed in (17,29,31):
                noise=torch.tensor([float(seed)])
                p=root/f'noise-{seed}.pt';torch.save(dict(seed=seed,noise=noise),p)
                records[str(seed)]=dict(path=str(p),sha256=sha(p),tensor_sha256=tensor_sha(noise))
                state={i:dict(targets={f'site{k}/noise={seed}/H':target for k in range(60)},
                              normalizers={f'site{k}/noise={seed}/H':torch.tensor(1.) for k in range(60)},
                              metadata=dict(cell=f'seed={seed}/frames=9/timestep_index={i:04d}',normalizer_mode='reference_to_target_gap')) for i in range(3)}
                p=root/('own-frozen-H-banks.pt' if seed==17 else f'bank-{seed}.pt');torch.save(state,p)
                banks[str(seed)]=dict(path=str(p),bank_sha256=sha(p),noise_sha256=tensor_sha(noise),teacher_checkpoint_sha256=sha(teacher))
            noise_policy=policy['noise_pool']
            save('noise-pool.json',dict(policy=noise_policy,seeds=records))
            save('noise-banks.json',dict(policy=noise_policy,banks=banks))
            heldout=dict(policy=noise_policy,scores={},media=[])
            save('heldout-evaluation.json',heldout)
            save('native-call-ledger.json',dict(rows=[],primary_media_CFG_forwards=12,primary_bank_CFG_forwards=12,total_after_controls=24,original_control_CFG_forwards=36))
            plan=dict(policy=policy,native_video_shape=[9,32,48,3])
            complete=dict(noise_pool=noise_policy,heldout=heldout,total_CFG_forwards_including_controls=60)
            result=audit_noise_extension(root,plan,complete,dict(noise_pool=noise_policy),None,None,None,[])
            self.assertEqual(len(result['noise_hashes']),3)
            self.assertEqual(result['heldout_media_checked'],[])
            self.assertTrue(result['all_saved_noise_banks_checked'])
