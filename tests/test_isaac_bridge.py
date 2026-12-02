"""Frame and DLPack tests; no running Isaac Sim is needed.

Use Isaac's bundled torch on PYTHONPATH, with mpx_env site-packages first.
"""

import unittest

import jax
import numpy as np
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires torch from the Isaac Sim binary distribution")
class IsaacBridgeTest(unittest.TestCase):
    def test_world_angular_velocity_is_rotated_into_body_axes(self):
        from mpx.utils.isaac_sim import rotate_inverse

        # A base yawed +90 degrees sees world +Y as its local +X axis.
        s = 2 ** -0.5
        quat = torch.tensor([[s, 0., 0., s]], dtype=torch.float32)
        world = torch.tensor([[0., 1., 0.]], dtype=torch.float32)
        body = rotate_inverse(quat, world)
        np.testing.assert_allclose(body.numpy(), [[1., 0., 0.]], atol=2e-7)
        conjugate = torch.cat((quat[:, :1], -quat[:, 1:]), dim=1)
        np.testing.assert_allclose(rotate_inverse(conjugate, body).numpy(), world, atol=2e-7)

    def test_dlpack_roundtrip_keeps_storage_and_values(self):
        tensor = torch.arange(24, dtype=torch.float32).reshape(2, 12)
        array = jax.dlpack.from_dlpack(tensor)
        result = torch.utils.dlpack.from_dlpack(array)
        self.assertEqual(result.data_ptr(), tensor.data_ptr())
        np.testing.assert_array_equal(result.numpy(), tensor.numpy())

    def test_com_velocity_is_translated_to_link_origin(self):
        from mpx.utils.isaac_sim import link_origin_velocity

        quat = torch.tensor([[1., 0., 0., 0.]])
        offset = torch.tensor([[0.1, 0., 0.]])
        omega = torch.tensor([[0., 0., 2.]])
        # Pure rotation about the link origin produces COM velocity +0.2 Y.
        com_velocity = torch.tensor([[0., 0.2, 0.]])
        np.testing.assert_allclose(link_origin_velocity(quat, com_velocity, omega, offset), 0., atol=1e-7)


if __name__ == "__main__":
    unittest.main()
