"""Explicit GPU-hour conversion; no hardware-speed assumptions are implicit."""
import math
import re


def gpu_hour_cap(reference_gpu_hours, baseline_gpus=2, *,
                 baseline_per_gpu_speed_in_reference_units=1.0,
                 conversion='same_hardware', calibration_sha256=None,
                 allow_peak_proxy=False):
    """Return a constant-reservation wall cap in reference GPU-hour units.

    A speed of 2 means each baseline GPU performs a fixed common workload
    twice as fast per reserved GPU-second as the reference configuration.
    The measured factor must include the relevant topology/parallelism.
    A hash identifies calibration evidence, not proof of its scientific
    validity; the launcher must verify that receipt and its workload scope.
    """
    rate=baseline_per_gpu_speed_in_reference_units
    if type(baseline_gpus) is not int or baseline_gpus<1:
        raise ValueError('Positive integer baseline GPU count required')
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<=0
           for x in (reference_gpu_hours,rate)):
        raise ValueError('Positive finite GPU hours and speed ratio required')
    if conversion=='same_hardware':
        if rate!=1:raise ValueError('Same-hardware conversion must have unit speed ratio')
    elif conversion=='measured_workload':
        if not isinstance(calibration_sha256,str) or not re.fullmatch('[0-9a-f]{64}',calibration_sha256):
            raise ValueError('Measured conversion requires a calibration receipt SHA256')
    elif conversion=='peak_flops_proxy':
        if not allow_peak_proxy:raise ValueError('Peak FLOPS cannot authorize the primary budget')
    else:raise ValueError('Unknown conversion basis')
    seconds=reference_gpu_hours*3600/(baseline_gpus*rate)
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('Invalid converted duration')
    return dict(reference_gpu_hours=reference_gpu_hours,baseline_gpus=baseline_gpus,
        baseline_per_gpu_speed_in_reference_units=rate,conversion=conversion,
        calibration_sha256=calibration_sha256,wall_seconds=seconds,
        baseline_reserved_gpu_hours=reference_gpu_hours/rate,
        primary_budget_eligible=conversion!='peak_flops_proxy',
        requires_external_hardware_and_calibration_verification=True)
