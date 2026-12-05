"""Check projection arithmetic, parameter storage, and the transformer default."""
import unittest
from unittest.mock import patch

import torch

from theory_atoms import _polar_project_stiefel_, ConstrainedResidualAtom
from state_map_stack import StateMapRegressionModel


class PolarPrecisionTests(unittest.TestCase):
    def test_fp64_arithmetic_and_copy_back(self):
        torch.manual_seed(13)
        initial = torch.randn(11, 4)
        u, _, vh = torch.linalg.svd(initial.double(), full_matrices=False)
        expected = (u @ vh).float()
        result = initial.clone()
        pointer = result.data_ptr()
        original_svd = torch.linalg.svd
        with patch('torch.linalg.svd', wraps=original_svd) as svd:
            _polar_project_stiefel_(result, 'float64')
            self.assertEqual(svd.call_args.args[0].dtype, torch.float64)
        self.assertEqual(result.dtype, initial.dtype)
        self.assertEqual(result.data_ptr(), pointer)
        self.assertTrue(torch.equal(result, expected))
        error = (result.double().T @ result.double() - torch.eye(4, dtype=torch.float64)).abs().max()
        self.assertLess(error.item(), 1e-7)
        double_result = initial.double()
        _polar_project_stiefel_(double_result, 'float64')
        error = (double_result.T @ double_result - torch.eye(4, dtype=torch.float64)).abs().max()
        self.assertLess(error.item(), 1e-12)

    def test_default_remains_fp32(self):
        torch.manual_seed(14)
        initial = torch.randn(11, 4, dtype=torch.float64)
        u, _, vh = torch.linalg.svd(initial.float(), full_matrices=False)
        expected = (u @ vh).double()
        result = initial.clone()
        original_svd = torch.linalg.svd
        with patch('torch.linalg.svd', wraps=original_svd) as svd:
            _polar_project_stiefel_(result)
            self.assertEqual(svd.call_args.args[0].dtype, torch.float32)
        self.assertTrue(torch.equal(result, expected))
        atom = ConstrainedResidualAtom(dim=5, rank=2, family='grassmann_qqt')
        self.assertEqual(atom.polar_precision, 'float32')

    def test_model_propagates_fp64_to_atoms(self):
        model = StateMapRegressionModel(d_in=3, n_atoms=2, rank=2,
                                        family='grassmann_qqt', polar_precision='float64')
        atoms = [module for module in model.modules() if isinstance(module, ConstrainedResidualAtom)]
        self.assertEqual(len(atoms), 2)
        self.assertTrue(all(atom.polar_precision == 'float64' for atom in atoms))
        original_svd = torch.linalg.svd
        with patch('torch.linalg.svd', wraps=original_svd) as svd:
            for atom in atoms:
                atom.polar_step()
            self.assertEqual(svd.call_count, 4)
            self.assertTrue(all(call.args[0].dtype == torch.float64 for call in svd.call_args_list))


if __name__ == '__main__':
    unittest.main()
