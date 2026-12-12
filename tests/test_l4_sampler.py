import os
import tempfile
import unittest

import torch

from l4_sampler import FewStepStudentSampler, MuthuFastConceptSampler


class TestL4Runtime(unittest.TestCase):
    def test_1step_student_load_and_unit_output(self) -> None:
        model = FewStepStudentSampler(dim=1024, hidden_dim=64, num_steps=1)
        z = torch.randn(4, 1024)
        z /= torch.linalg.norm(z, dim=-1, keepdim=True)
        out = model(z)
        self.assertEqual(out.shape, (4, 1024))
        norms = torch.linalg.norm(out, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_wrapper_load_from_checkpoint(self) -> None:
        model = FewStepStudentSampler(dim=1024, hidden_dim=64, num_steps=1)
        payload = {
            "dim": 1024,
            "hidden_dim": 64,
            "steps": 1,
            "teacher_steps": 5,
            "benchmark": {"mean_cosine": 0.99},
            "state_dict": model.state_dict(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "student.pt")
            torch.save(payload, path)
            wrapper = MuthuFastConceptSampler(path, device="cpu")
            z = torch.randn(1024)
            z /= torch.linalg.norm(z)
            out = wrapper(z)
            self.assertEqual(out.shape, (1024,))
            self.assertAlmostEqual(float(torch.linalg.norm(out)), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
