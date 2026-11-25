"""Independent CPU audit of noise identities, per-noise banks and heldout media."""
import json,math
from pathlib import Path
import torch
from .noise_pool import NOISE_POLICY
from .mass_registration import sha
from .teacher_lr_study import tensor_sha,video_ratio
from .objectives import FeatureTargetBank
from .pixel_lr_study import validate_banks

def audit_noise_extension(root,plan,complete,cfg,raw_check,decoded,panels,review_panels):
    root=Path(root);pool=json.loads((root/'noise-pool.json').read_text());bank_manifest=json.loads((root/'noise-banks.json').read_text())
    if pool['policy']!=NOISE_POLICY or cfg['noise_pool']!=NOISE_POLICY or complete['noise_pool']!=NOISE_POLICY:raise ValueError('Noise registration differs')
    all_seeds=set(NOISE_POLICY['training_seeds']+NOISE_POLICY['heldout_seeds'])
    if set(pool['seeds'])!={str(s) for s in all_seeds} or set(bank_manifest['banks'])!=set(pool['seeds']):raise ValueError('Incomplete noise/bank inventory')
    hashes=[];teacher_sha=sha(root/'teacher/best.pt')
    for seed,item in pool['seeds'].items():
        if sha(item['path'])!=item['sha256']:raise ValueError('Noise bytes changed')
        data=torch.load(item['path'],map_location='cpu',weights_only=False);noise=data['noise']
        if data['seed']!=int(seed) or noise.dtype!=torch.float32 or not torch.isfinite(noise).all() or tensor_sha(noise)!=item['tensor_sha256']:raise ValueError('Noise tensor identity differs')
        hashes.append(item['tensor_sha256']);record=bank_manifest['banks'][seed]
        path=root/'own-frozen-H-banks.pt' if seed=='1234' else Path(record['path'])
        if sha(path)!=record['bank_sha256'] or record['noise_sha256']!=item['tensor_sha256'] or record['teacher_checkpoint_sha256']!=teacher_sha:raise ValueError('Per-noise bank provenance differs')
        banks={i:FeatureTargetBank.from_state_dict(s) for i,s in torch.load(path,map_location='cpu',weights_only=False).items()};validate_banks(banks)
        for i,bank in banks.items():
            if bank.metadata['cell']!=f'seed={seed}/frames=81/timestep_index={i:04d}' or bank.metadata['normalizer_mode']!='reference_to_target_gap':raise ValueError('Bank metadata uses another noise/call')
            if any(f'/noise={seed}/' not in key or tuple(v.shape)!=(1,21,4,3072) for key,v in bank.targets.items()):raise ValueError('Bank trace identity/shape differs')
        del banks
    if len(set(hashes))!=len(hashes):raise ValueError('Noise pool contains duplicate tensors')
    heldout=complete['heldout'];media=heldout['media'];checked=[]
    if heldout['policy']!=NOISE_POLICY or bank_manifest['policy']!=NOISE_POLICY:raise ValueError('Heldout policy differs')
    if json.loads((root/'heldout-evaluation.json').read_text())!=heldout:raise ValueError('Heldout receipt differs')
    if set(heldout['scores'])!={str(s) for s in NOISE_POLICY['heldout_seeds']}:raise ValueError('Heldout score inventory differs')
    for seed in NOISE_POLICY['heldout_seeds']:
        scores=heldout['scores'][str(seed)]
        if scores['used_for_selection']:raise ValueError('Heldout score selected a checkpoint')
        for score in [scores['teacher'],scores['pixel_continuous'],*scores['pixel_png'].values()]:
            if not math.isfinite(score['loss']) or score['denoising_call_count']!=40:raise ValueError('Heldout native score invalid')
        rows=[r for r in media if r['seed']==seed];by_role={r['role']:r for r in rows}
        if len(by_role)!=len(rows) or not {'clean','target','teacher','pixel_feature_best'}<=set(by_role):raise ValueError('Heldout roles missing/duplicate')
        target=decoded(by_role['target']['video_path'],plan);clean=decoded(by_role['clean']['video_path'],plan)
        for item in rows:
            if item['used_for_selection'] or item['noise_sha256']!=pool['seeds'][str(seed)]['tensor_sha256']:raise ValueError('Heldout seed leaked into selection or identity differs')
            raw=raw_check(item);native=decoded(item['video_path'],plan)
            if raw is None:raw=torch.load(item['raw_path'],map_location='cpu',weights_only=False)['video']
            if item['role']=='teacher':
                state=torch.load(root/'teacher/best.pt',map_location='cpu',weights_only=False)
                if not item['activation_intervention'] or item['offset_tensor_sha256']!=tensor_sha(state['value']) or item['teacher_checkpoint_sha256']!=teacher_sha:raise ValueError('Heldout teacher offsets differ')
            elif item['activation_intervention']:raise ValueError('Ordinary heldout replay has activation intervention')
            if item['role'].startswith('pixel'):
                if sha(item['input_path'])!=item['input_sha256'] or item['teacher_bank_sha256']!=bank_manifest['banks'][str(seed)]['bank_sha256']:raise ValueError('Heldout PNG/bank changed')
                expected=complete['pixel_feature_best_final_replay'] if item['role']=='pixel_feature_best' else complete['pixel_ratio_selection']['selected']
                if item['input_sha256']!=expected['input_sha256']:raise ValueError('Heldout PNG differs from selected primary candidate')
            prepared=panels(raw,native,Path(item['raw_path']).parent/'review-panels',full_resolution=True)
            review_panels.append(dict(stage='heldout',video_path=item['video_path'],selected_update=None,**prepared))
            checked.append(dict(**item,independent_ratio=video_ratio(native,target,clean),automatic_integrity_distinct_from_visual_review=True))
    ledger=json.loads((root/'native-call-ledger.json').read_text())
    actual=sum(r['cfg_branch_forward_calls'] for r in ledger['rows'])+ledger['primary_media_CFG_forwards']+ledger['primary_bank_CFG_forwards']
    reconstruction=ledger.get('completed_teacher_prefix_reconstruction_CFG_forwards',0)
    if reconstruction:
        resume=plan['stage_cap_resume']
        assert reconstruction==80 and resume['stage']=='pixel' and resume['completed_teacher']
        assert sha(resume['proof_path'])==resume['proof_sha256']
    actual+=reconstruction
    if actual!=ledger['total_after_controls'] or actual+ledger['original_control_CFG_forwards']!=complete['total_CFG_forwards_including_controls']:raise ValueError('Native forward ledger differs')
    return dict(policy=NOISE_POLICY,noise_hashes=hashes,bank_manifest_sha256=sha(root/'noise-banks.json'),
        heldout_media_checked=checked,all_saved_noise_banks_checked=True,heldout_behavioral_review='pending independent review')
