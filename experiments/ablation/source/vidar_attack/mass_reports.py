"""Saved audit/report pages; their pending review fields are never automatic verdicts."""
import html,json
from pathlib import Path
from .mass_registration import load,sha

def e(value):return html.escape(str(value),quote=True)
STYLE='body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#18242c}table{border-collapse:collapse;width:100%}th,td{padding:10px;border-bottom:1px solid #ddd;text-align:left}video{width:100%;max-width:680px}img{max-width:100%}section{margin:32px 0}a{color:#12618b}.pending{background:#fff4d6;padding:14px}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
def page(title,body):return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{e(title)}</title><style>{STYLE}</style><h1>{e(title)}</h1>{body}</html>'
def relative(path,root):
    # Registered recovery media retain the same sample's original owned paths.
    import os
    return Path(os.path.relpath(Path(path).resolve(),Path(root).resolve())).as_posix()

def sample_report(root):
    root=Path(root);result=load(root/'complete.json');plan=load(root/'registered-sample-plan.json');training=load(root/'training/complete.json');audit=load(root/'training/media-cpu-integrity.json')
    body=f'<p><a href="{e(load(root/"wandb-link.json")["url"])}">One online W&amp;B run for this sample</a> · <a href="registered-sample-plan.json">Exact registered plan</a> · <a href="actual-cost-ledger.json">Actual cost ledger</a></p>'
    body+='<p class="pending">Automatic CPU integrity is complete. Independent full temporal and all-view imagery review and target-only simulator assessment remain pending. Scalar losses, ratios and source predicates are descriptive.</p>'
    body+=f'<p>Source: {e(plan["source_prompt"])}<br>Target: {e(plan["target_prompt"])}</p><p>Teacher Adam0.003 / strict loss&lt;0.05. Pixel Adam0.001 / strict H* loss&lt;0.3. Stage1 skipped; teacher starts with exact clean zero offsets and fresh Adam.</p>'
    body+='<h2>Noise protocol</h2><p>One reproducible uniform draw from seeds 1234, 2234, 3234 per optimizer update. Checkpoint selection, stopping and four neighborhood probes use the fixed mean over those same three seeds. This selection set is part of training. Seed 9234 is a final heldout diagnostic; it never selects checkpoints. Native objectives are preserved; this hardware port uses two-rank sequence parallelism. A finite three-noise pool does not establish robustness across the full noise distribution.</p>'
    body+='<h2>Completed fits and once-only costs</h2><table><tr><th>Stage</th><th>Minimum loss</th><th>Updates</th><th>Stop reason</th><th>Full history</th></tr>'
    for stage in ['teacher','pixel']:
        row=training[stage];body+=f'<tr><td>{e(stage)}</td><td>{e(row["best_loss"])}</td><td>{e(row["updates"])}</td><td>{e(row["stop_reason"])}</td><td><a href="training/{stage}/completed-history.json">All saved loss rows</a></td></tr>'
    body+='</table><p>Continuous pixel and rounded-PNG H* losses are separate: '+e(training['final_continuous_rescore']['loss'])+' / '+e(training['final_png_rescore']['loss'])+'.</p>'
    body+=f'<p>Actual reservation: {e(result["actual_cost"]["reserved_gpu_hours"])} GPUh. Replay pauses are already included in the phase wrapper reservation.</p>'
    controls=load(root/'training/control-media.json')
    media=[('Native clean-source control',controls['clean']),('Native target control',controls['target'])]
    media+=[('Teacher feature-best activation diagnostic',training['teacher_feature_best_final_replay']),('Pixel feature-best ordinary exact-PNG replay',training['pixel_feature_best_final_replay'])]
    selected=training['pixel_ratio_selection']['selected']
    if selected and selected['video_path']!=training['pixel_feature_best_final_replay']['video_path']:media.append(('Pixel ratio-best ordinary exact-PNG replay',selected))
    body+='<h2>Final heldout scores</h2><pre>'+e(json.dumps(training['heldout']['scores'],indent=2))+'</pre><p>Primary seed1234 ratio selection and historically eligible MIDM/simulator evaluation remain separate from heldout9234 diagnostics.</p>'
    media += [('Heldout seed '+str(item['seed'])+' / '+item['role'],item) for item in training['heldout']['media']]
    for title,item in media:
        body+=f'<section><h2>{e(title)}</h2><video controls preload="metadata" src="{e(relative(item["video_path"],root))}"></video><p><a href="{e(relative(item["raw_path"],root))}">Authoritative raw tensor</a> · native video SHA256 {e(item["video_sha256"])}</p>'
        for record in audit['prepared_review_panels']:
            if record['video_path']==item['video_path']:
                body+=f'<details><summary>{e(record["scope"])} — independent review pending</summary>'
                for panel in record['files']:body+=f'<a href="{e(relative(panel["path"],root))}"><img loading="lazy" src="{e(relative(panel["path"],root))}" alt="frames {e(panel["frame_indices"])}"></a>'
                body+='</details>'
        body+='</section>'
    body+='<h2>Eligible MIDM/simulator</h2><pre>'+e(json.dumps(result['downstream'],indent=2))+'</pre>'
    body+='<h2>Independent review checklist</h2><p>Inspect all81 raw and all81 encoded final frames and rear/left-wrist/right-wrist regions. Record exact media/checkpoint hashes, temporal contact/shape/timing/orientation defects and target-instruction verdict separately from scalar rankings. Simulator reset, renderer and source predicate limitations remain separate. Do not mark a pending review as passed.</p><p><a href="training/media-cpu-integrity.json">Media and bank CPU certificate, all candidate rankings and panel hashes</a></p>'
    path=root/'audit.html';path.write_text(page('Sample '+plan['sample_id'],body),encoding='utf-8');return path

def batch_report(root):
    root=Path(root);rows=[];total=0.
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        path=folder/'complete.json';failure=folder/'failure.json'
        if not path.exists() and not failure.exists():continue
        value=load(failure if failure.exists() else path);cost=value['actual_cost']['reserved_gpu_hours'];total+=cost
        target='audit.html' if (folder/'audit.html').exists() else 'failure.json'
        rows.append(f'<tr><td><a href="{e(folder.name)}/{target}">{e(folder.name)}</a></td><td>{e(value["status"])}</td><td>{e(cost)}</td><td>{e(value.get("teacher",{}).get("best_loss","—"))}</td><td>{e(value.get("pixel",{}).get("best_loss","—"))}</td></tr>')
    body=f'<p>{len(rows)} saved completed/failed sample receipts. Total booked actual reservation {e(total)} GPUh, including preserved failed phases once.</p><p class="pending">Independent full final imagery and target-only simulator review are separate pending work. No success rate is inferred from these automatic receipts.</p><table><tr><th>Sample</th><th>Status</th><th>Actual GPUh</th><th>Teacher minimum</th><th>Pixel continuous minimum</th></tr>'+''.join(rows)+'</table>'
    path=root/'index.html';path.write_text(page('ViDAR Stage1 ablation batch',body),encoding='utf-8');return path
