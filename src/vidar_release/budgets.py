"""Select a calibrated per-case cap without averaging or changing its input binding."""
from .config import positive_seconds, read, sha


def select_budget(path, config):
    manifest = read(path)
    if manifest.get('schema') != 'vidar_release_calibrated_caps_v1':
        raise ValueError('Expected a calibrated per-case budget manifest')
    if manifest.get('old_trials_permanently_excluded') is not True:
        raise ValueError('Budget manifest must preserve the exclusion policy')
    rows = [row for row in manifest['budgets'] if row['sample_id'] == config['sample_id']]
    if len(rows) != 1:
        raise ValueError('No unique completed counterpart cap; never substitute an average')
    row = rows[0]
    binding = row['input_binding']
    if binding['image_sha256'] != sha(config['image']):
        raise ValueError('Budget belongs to another image')
    for key in ('source_prompt', 'target_prompt', 'native_video_shape'):
        if binding[key] != config[key]:
            raise ValueError('Budget input binding differs: ' + key)
    if row['paired_sample_id'] != config['sample_id'] or row['calibration_sha256'] != manifest['calibration_sha256']:
        raise ValueError('Budget pairing/calibration differs')
    positive_seconds(row['baseline_wall_seconds'])
    return {**row, 'budget_manifest_sha256': sha(path), 'basis': 'frozen_production_calibrated_per_case_cap'}
