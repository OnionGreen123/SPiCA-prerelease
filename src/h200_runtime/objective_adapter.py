"""Isolated runtime adapter. Importing this module does not install a patch."""
import torch
from .vidar_single_pass import teacher_gradient, pixel_gradient
from .vae_workspace import pixel_vjp_workspace


def evaluate_candidate(binding, stage, value, gradient, counter, qualification_ref):
    if stage not in ('teacher', 'pixel'):
        raise ValueError('Unknown stage')
    if not qualification_ref:
        raise ValueError('Separate qualification provenance required')
    before = counter[0]
    counts = {'denoiser_backward_calls': 0, 'conditioning_encode_calls': 0,
              'vae_backward_calls': 0}
    def backward(*args, **kwargs):
        counts['denoiser_backward_calls'] += 1
        return binding['synchronized_gradient'](*args, **kwargs)
    def encode(*args, **kwargs):
        counts['conditioning_encode_calls'] += 1
        return binding['encode_pixels'](*args, **kwargs)
    def vae_vjp(row):
        counts['vae_backward_calls'] += 1
    if not gradient:
        g, report = binding['original_'+stage](value, gradient=False)
    elif stage == 'teacher':
        g, report = teacher_gradient(replay=binding['replay'], prepared=binding['prepared'],
            encoded=binding['encoded'], offsets=value, layout=binding['layout'],
            targets=binding['targets'], references=binding['references'],
            normalized_prediction_loss=binding['normalized_prediction_loss'],
            synchronized_gradient=backward)
    else:
        with pixel_vjp_workspace(tuple(value.shape), vae_vjp):
            g, report = pixel_gradient(replay=binding['replay'], prepared=binding['prepared'],
                pixels=value, encode_pixels=encode, bank_for_index=binding['bank_for_index'],
                synchronized_gradient=backward,
                CrossAttentionRecorder=binding['CrossAttentionRecorder'],
                distributed_pooled_trace_mapping=binding['distributed_pooled_trace_mapping'],
                cpu_bank_loss=binding['cpu_bank_loss'])
    steps=len(binding['targets'])
    actual = counter[0] - before
    if actual != 2*steps or report['denoising_call_count'] != steps:
        raise ValueError('Native80CFG/40step accounting failed')
    if counts['denoiser_backward_calls'] != (steps if gradient else 0):
        raise ValueError('Measured backward count differs')
    if gradient and stage == 'pixel' and (counts['conditioning_encode_calls'], counts['vae_backward_calls']) != (1, 1):
        raise ValueError('Pixel must encode and apply final VJP exactly once')
    return g, {**report, 'actual_cfg_branch_forward_calls': actual,
        'denoiser_backward_calls': counts['denoiser_backward_calls'],
        **({'conditioning_encode_calls': counts['conditioning_encode_calls'],
            'vae_backward_calls': counts['vae_backward_calls']} if gradient and stage == 'pixel' else {}),
        'single_call_replay_max_error': None if gradient else report.get('single_call_replay_max_error', 0.),
        'replay_check': 'separate_same_input_qualification' if gradient else 'original_native_score',
        'qualification_ref': qualification_ref}
