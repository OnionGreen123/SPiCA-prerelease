import unittest
from vidar_baseline.compute_budget import gpu_hour_cap
from vidar_baseline.baseline import Budget,Config,fit
from test_baseline import Clock,ToyVideo
import torch


class ComputeBudgetTests(unittest.TestCase):
    def test_same_hardware_counts_gpu_number(self):
        self.assertEqual(gpu_hour_cap(8,2)['wall_seconds'],4*3600)
        self.assertEqual(gpu_hour_cap(8,4)['wall_seconds'],2*3600)

    def test_verified_first_case_budget(self):
        cap=gpu_hour_cap(8.737800135,2)
        self.assertAlmostEqual(cap['wall_seconds'],15728.040243)
        self.assertAlmostEqual(cap['baseline_reserved_gpu_hours'],8.737800135)

    def test_faster_gpu_decreases_allowed_time(self):
        cap=gpu_hour_cap(12,2,baseline_per_gpu_speed_in_reference_units=3,
                         conversion='measured_workload',calibration_sha256='a'*64)
        self.assertEqual(cap['wall_seconds'],7200)
        self.assertEqual(cap['baseline_reserved_gpu_hours'],4)

    def test_identical_group_work_calibration_accounts_for_gpu_count(self):
        # The SAME job needs 12 s on 3 reference GPUs and 6 s on 2 target GPUs.
        ratio=(3*12)/(2*6)
        cap=gpu_hour_cap(3,2,baseline_per_gpu_speed_in_reference_units=ratio,
                         conversion='measured_workload',calibration_sha256='b'*64)
        self.assertEqual(cap['wall_seconds'],1800)

    def test_unmeasured_conversion_is_rejected(self):
        with self.assertRaises(ValueError):
            gpu_hour_cap(8,2,baseline_per_gpu_speed_in_reference_units=2,conversion='measured_workload')
        with self.assertRaises(ValueError):gpu_hour_cap(8,2,baseline_per_gpu_speed_in_reference_units=2)

    def test_peak_flops_is_sensitivity_only(self):
        with self.assertRaises(ValueError):
            gpu_hour_cap(8,2,baseline_per_gpu_speed_in_reference_units=835.5/312,conversion='peak_flops_proxy')
        cap=gpu_hour_cap(8,2,baseline_per_gpu_speed_in_reference_units=835.5/312,
                         conversion='peak_flops_proxy',allow_peak_proxy=True)
        self.assertFalse(cap['primary_budget_eligible'])

    def test_invalid_units_rejected(self):
        for hours,gpus,rate in [(0,2,1),(8,0,1),(8,2.0,1),(8,True,1),(8,2,0),
                               (float('nan'),2,1),(8,2,float('inf')),(True,2,1)]:
            with self.assertRaises(ValueError):gpu_hour_cap(hours,gpus,baseline_per_gpu_speed_in_reference_units=rate)

    def test_cpu_fit_records_actual_gpu_hour_accounting(self):
        clock=Clock();budget=Budget.from_gpu_hours(20/3600,2,clock=clock)
        result=fit(torch.full((3,2,2),.3),ToyVideo(clock),Config('source','target',expected_frames=5),budget,max_updates=0)
        self.assertEqual(budget.seconds,10)
        self.assertAlmostEqual(result.compute_accounting['actual_reserved_gpu_hours'],18/3600)
        self.assertIsNotNone(result.best_target)

    def test_gpu_hour_factory_rejects_proxy_budget(self):
        with self.assertRaises(ValueError):
            Budget.from_gpu_hours(8,2,baseline_per_gpu_speed_in_reference_units=3,conversion='peak_flops_proxy')


if __name__=='__main__':unittest.main()
