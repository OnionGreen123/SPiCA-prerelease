import unittest

import torch

from vidar_attack.linearized import (
    gauss_newton_step,
    project_local_nullspace,
    retract_to_response,
)


class LinearizedTests(unittest.TestCase):
    def test_gauss_newton_reaches_attainable_linear_response(self):
        dtype = torch.float64
        matrix = torch.tensor(
            [[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]], dtype=dtype
        )
        function = lambda value: matrix @ value
        initial = torch.zeros(4, dtype=dtype)
        target = torch.tensor([3.0, -1.0], dtype=dtype)
        step = gauss_newton_step(
            function,
            initial,
            target,
            damping=1e-12,
            cg_iterations=20,
            cg_relative_tolerance=1e-12,
        )
        self.assertLess(torch.linalg.vector_norm(function(step.value) - target), 1e-8)
        expected = torch.linalg.pinv(matrix) @ target
        self.assertTrue(torch.allclose(step.value, expected, atol=1e-7, rtol=1e-7))

    def test_input_space_solver_scales_with_parameters_not_response(self):
        matrix = torch.randn(80, 3, dtype=torch.float64)
        function = lambda value: matrix @ value
        initial = torch.zeros(3, dtype=torch.float64)
        target = matrix @ torch.tensor([0.4, -0.2, 0.7], dtype=torch.float64)
        step = gauss_newton_step(
            function,
            initial,
            target,
            damping=1e-10,
            cg_iterations=20,
            cg_relative_tolerance=1e-12,
        )
        self.assertEqual(step.cg.solution.shape, initial.shape)
        self.assertLess(torch.linalg.vector_norm(function(step.value) - target), 1e-6)

    def test_finite_jvp_backend_for_custom_kernels(self):
        matrix = torch.tensor(
            [[1.0, 2.0, -1.0], [0.5, -0.2, 0.7]], dtype=torch.float64
        )
        function = lambda value: matrix @ value
        point = torch.zeros(3, dtype=torch.float64)
        target = torch.tensor([0.8, -0.4], dtype=torch.float64)
        step = gauss_newton_step(
            function,
            point,
            target,
            damping=1e-8,
            cg_iterations=20,
            cg_relative_tolerance=1e-10,
            jvp_backend="finite",
            finite_epsilon=1e-5,
        )
        self.assertLess(torch.linalg.vector_norm(function(step.value) - target), 1e-6)

    def test_projected_vector_lies_in_linear_nullspace(self):
        dtype = torch.float64
        matrix = torch.tensor([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype)
        function = lambda value: matrix @ value
        point = torch.tensor([0.2, -0.3, 0.7], dtype=dtype)
        vector = torch.tensor([1.0, 2.0, 3.0], dtype=dtype)
        step = project_local_nullspace(
            function,
            point,
            vector,
            damping=1e-12,
            cg_iterations=20,
            cg_relative_tolerance=1e-12,
        )
        self.assertLess(torch.linalg.vector_norm(matrix @ step.delta), 1e-8)

    def test_retraction_reduces_nonlinear_response_drift(self):
        function = lambda value: torch.stack(
            [torch.sin(value[0]) + value[1], value[0] ** 2 + value[2]]
        )
        point = torch.tensor([0.3, -0.2, 0.4], dtype=torch.float64)
        anchor = function(point).detach()
        proposal = point + torch.tensor([0.12, -0.04, 0.08], dtype=torch.float64)
        result = retract_to_response(
            function,
            proposal,
            anchor,
            iterations=3,
            damping=1e-8,
            cg_iterations=30,
            cg_relative_tolerance=1e-10,
        )
        self.assertLess(result.residual_after, result.residual_before * 1e-3)


if __name__ == "__main__":
    unittest.main()
