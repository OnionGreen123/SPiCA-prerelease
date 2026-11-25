import unittest
from vidar_attack.loss_gate import AbsoluteBestLossGate, LossGateRule


class LossGateTests(unittest.TestCase):
    def test_strict_acceptance_and_best_not_last(self):
        for strict,relaxed,gain in [(.05,.1,.001),(.15,.3,.01)]:
            gate=AbsoluteBestLossGate(LossGateRule(strict,relaxed,gain))
            self.assertFalse(gate.observe(0,strict)['stop'])
            self.assertEqual(gate.observe(1,strict-1e-8)['action'],'loss_threshold_accepted')
            gate=AbsoluteBestLossGate(LossGateRule(strict,relaxed,gain))
            for i in range(30):self.assertEqual(gate.observe(i,relaxed)['action'],'continue')
            self.assertEqual(gate.observe(30,relaxed)['action'],'low_gain_failure')
            gate=AbsoluteBestLossGate(LossGateRule(strict,relaxed,gain))
            for i in range(30):gate.observe(i,relaxed-1e-6)
            self.assertEqual(gate.observe(30,relaxed+1)['action'],'low_gain_relaxed_accepted')

    def test_exact_gain_boundary_and_no_early_window(self):
        gate=AbsoluteBestLossGate(LossGateRule(.1,.5,.125))
        for i in range(30):self.assertEqual(gate.observe(i,.75)['action'],'continue')
        result=gate.observe(30,.625)
        self.assertEqual(result['absolute_best_gain_last_window'],.125)
        self.assertEqual(result['action'],'low_gain_failure')

    def test_rolling_window_and_exact_reconstruction(self):
        gate=AbsoluteBestLossGate(LossGateRule(.05,.1,.001))
        for i in range(36):gate.observe(i,1-i*.002)
        restored=AbsoluteBestLossGate.from_state(gate.state())
        self.assertEqual(restored.observe(36,.928),gate.observe(36,.928))
        self.assertAlmostEqual(gate.bests[6]-gate.bests[36],.06)
        state=gate.state();state['bests'][-1]+=1
        with self.assertRaises(ValueError):AbsoluteBestLossGate.from_state(state)

    def test_nonfinite_negative_and_skipped_updates_rejected(self):
        for loss in [float('nan'),float('inf'),-.1]:
            with self.assertRaises(ValueError):AbsoluteBestLossGate(LossGateRule(.05,.1,.001)).observe(0,loss)
        with self.assertRaises(ValueError):AbsoluteBestLossGate(LossGateRule(.05,.1,.001)).observe(1,.2)

    def test_threshold_has_priority_over_small_gain(self):
        gate=AbsoluteBestLossGate(LossGateRule(.05,.1,.001))
        for i in range(30):gate.observe(i,.05001)
        self.assertEqual(gate.observe(30,.04999)['action'],'loss_threshold_accepted')


if __name__=='__main__':unittest.main()
