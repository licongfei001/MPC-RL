"""Check Go2 foot contacts and independent native physics environments."""

from pathlib import Path
import unittest

import mujoco
import numpy as np

from mpx.utils.batch_sim import MujocoBatchSimulation


class Go2ContactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene = Path(__file__).resolve().parents[1] / "mpx/data/go2/scene_mjx.xml"
        cls.model = mujoco.MjModel.from_xml_path(str(scene))
        cls.model.opt.timestep = 0.002
        cls.contact_ids = np.array([
            mujoco.mj_name2id(cls.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("FL", "FR", "RL", "RR")
        ])
        cls.qpos = cls.model.qpos0.copy()
        cls.qpos[2] = 0.27
        cls.qpos[7:] = np.tile([0.0, 0.9, -1.8], 4)

    def make_simulation(self):
        positions = np.stack([self.qpos, self.qpos.copy()])
        positions[1, 0] = 1.0
        return MujocoBatchSimulation(self.model, positions, self.contact_ids, 12)

    def test_only_foot_spheres_generate_robot_contacts(self):
        active = (self.model.geom_contype | self.model.geom_conaffinity) != 0
        robot = self.model.geom_bodyid != 0
        self.assertEqual(set(np.flatnonzero(active & robot)), set(self.contact_ids))
        np.testing.assert_array_equal(
            self.model.geom_type[self.contact_ids], mujoco.mjtGeom.mjGEOM_SPHERE,
        )
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.qpos
        data.qpos[2] -= 0.04
        mujoco.mj_forward(self.model, data)
        self.assertGreater(data.ncon, 0)
        touched_feet = set()
        for contact in data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            feet = pair.intersection(self.contact_ids)
            self.assertEqual(len(feet), 1)
            touched_feet.update(feet)
            world_geom = next(iter(pair - feet))
            self.assertEqual(self.model.geom_bodyid[world_geom], 0)
        self.assertEqual(touched_feet, set(self.contact_ids))

    def test_batch_step_matches_native_mujoco_with_velocity_feedback(self):
        simulation = self.make_simulation()
        simulation.data[0].qvel[6:] = 0.2
        reference = mujoco.MjData(self.model)
        reference.qpos[:] = simulation.data[0].qpos
        reference.qvel[:] = simulation.data[0].qvel
        mujoco.mj_forward(self.model, reference)
        action = np.zeros((2, 12))
        action[0] = np.linspace(-1.0, 1.0, 12)
        joint_vel_ref = np.stack([np.linspace(0.1, 0.9, 12), np.zeros(12)])
        for _ in range(2):
            reference.ctrl[:] = action[0] + 3.0 * (joint_vel_ref[0] - reference.qvel[6:])
            mujoco.mj_step(self.model, reference)
            simulation.step(action, joint_vel_ref)
            np.testing.assert_allclose(simulation.qpos[0], reference.qpos)
            np.testing.assert_allclose(simulation.qvel[0], reference.qvel)
        # Stepping one environment cannot mutate a second one's state.
        alone = MujocoBatchSimulation(self.model, simulation.qpos[1:2], self.contact_ids, 12)
        alone.data[0].qvel[:] = simulation.qvel[1]
        alone.step(action[1:2], joint_vel_ref[1:2])
        simulation.step(action, joint_vel_ref)
        np.testing.assert_allclose(simulation.qpos[1], alone.qpos[0])

    def test_reset_restores_each_environment_and_measured_feet(self):
        simulation = self.make_simulation()
        initial = simulation.qpos.copy()
        simulation.step(np.ones((2, 12)))
        simulation.reset(initial)
        qpos, qvel, foot = simulation.measurements()
        np.testing.assert_allclose(qpos, initial)
        np.testing.assert_allclose(qvel, 0.0)
        np.testing.assert_allclose(
            foot[1] - foot[0], np.tile([1.0, 0.0, 0.0], 4), atol=1e-12,
        )
        self.assertEqual([data.time for data in simulation.data], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
