"""Native MuJoCo observation, ray-casting, history and motor ABI tests."""

import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from mpx_rl.actuation import go2_joint_armature
from mpx_rl.deployment import load_deployment_spec
from mpx_rl.mujoco_deployment import (MPC_JOINTS, OBS_FUNCTIONS, CheckpointPolicy, MujocoDeployment, ObservationHistory,
                                       dc_motor_effort, grid_pattern, make_model, rotation)
from mpx_rl.runtime import add_project_args, contract, restore_contract, weight_options
from mpx_rl.weights import ACTION_DIM, WEIGHT_PARAMS, WEIGHT_SIZES, WeightParameterization

ROBOT = Path(__file__).resolve().parents[3] / "mpx/data/go2/go2_mjx.xml"


def fixture(history=1):
    joints = [f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
    sizes = [3, 3, 3, 3, 12, 12, ACTION_DIM, 15, 7]
    terms = [{"name": name, "function": func, "history": history, "output_dim": size * history,
              "clip": [-1, 1] if name == "height_scan" else None, "scale": None, "noise": None}
             for (name, func), size in zip(OBS_FUNCTIONS.items(), sizes)]
    return {"policy_joint_names": joints, "default_joint_pos": [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1, 1] + [-1.5] * 4,
            "default_joint_vel": [0] * 12, "default_base_height": 0.4, "terms": terms,
            "observation_dim": sum(sizes) * history,
            "height_scanner": {"size": [0.4, 0.2], "resolution": 0.1, "ordering": "xy", "offset": [0, 0, 20],
                               "direction": [0, 0, -1], "attach_yaw_only": True},
            "height_observation_offset": 0.5,
            "motor": {"joint_names": joints, "effort_limit": [23.5] * 12, "velocity_limit": [30] * 12,
                      "saturation_effort": 23.5, "joint_damping": 3, "armature": [0] * 12, "friction": [0] * 12}}


class MujocoDeploymentTest(unittest.TestCase):
    def test_checkpoint_and_history_use_logged_actor_dimensions_for_every_mapping(self):
        cli = argparse.ArgumentParser()
        add_project_args(cli)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoint = directory / "model.pt"
            (directory / "agent.yaml").write_text(
                "empirical_normalization: false\n"
                "policy:\n  class_name: ActorCritic\n  actor_hidden_dims: [8]\n  activation: elu\n"
            )
            for size in WEIGHT_SIZES:
                for method in WEIGHT_PARAMS:
                    with self.subTest(weight_size=size, weight_param=method):
                        args = cli.parse_args(["--weight-size", str(size), "--weight-param", method, "--scale-max", "1000"])
                        saved = contract(args)
                        num_actions = size - 1 if method == "solp" else size
                        self.assertEqual(saved["num_actions"], num_actions)
                        (directory / "contract.json").write_text(json.dumps(saved))
                        restore_args = argparse.Namespace(checkpoint=checkpoint)
                        restore_contract(restore_args)
                        weights = weight_options(restore_args)

                        spec = fixture(history=3)
                        spec.update(schema=1, weight_config=weights.metadata())
                        action = next(term for term in spec["terms"] if term["name"] == "actions")
                        action["output_dim"] = 3 * num_actions
                        spec["observation_dim"] = sum(term["output_dim"] for term in spec["terms"])
                        (directory / "deployment.json").write_text(json.dumps(spec))
                        spec = load_deployment_spec(directory, weights)
                        actor = torch.nn.Sequential(torch.nn.Linear(spec["observation_dim"], 8), torch.nn.ELU(),
                                                    torch.nn.Linear(8, num_actions))
                        torch.save({"model_state_dict": {f"actor.{name}": value
                                                        for name, value in actor.state_dict().items()}}, checkpoint)
                        frame = {term["name"]: np.zeros(term["output_dim"] // term["history"], dtype=np.float32)
                                 for term in spec["terms"]}
                        observation = ObservationHistory(spec).append(frame)
                        policy = CheckpointPolicy(checkpoint, spec["observation_dim"], "cpu")
                        prediction = policy(observation)
                        torch.testing.assert_close(prediction, actor(torch.from_numpy(observation)[None]))
                        self.assertEqual(weights(prediction).shape, (1, size))

                        if size == 12 and method == "solp":
                            with self.assertRaisesRegex(ValueError, r"actor outputs 11 .* specifies 48"):
                                CheckpointPolicy(checkpoint, spec["observation_dim"], "cpu", num_actions=48)
                            with self.assertRaisesRegex(ValueError, r"actor takes .* observations"):
                                CheckpointPolicy(checkpoint, spec["observation_dim"] + 1, "cpu")

    def test_deployment_rejects_mismatched_weights_and_accepts_legacy_export(self):
        weights = WeightParameterization(48, "blp", 7)
        spec = dict(fixture(history=3), schema=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "deployment.json"
            path.write_text(json.dumps(spec))
            self.assertEqual(load_deployment_spec(path.parent, weights), spec)
            with self.assertRaisesRegex(ValueError, "11 values per frame"):
                load_deployment_spec(path.parent, WeightParameterization(12, "solp", 7))
            spec["weight_config"] = WeightParameterization(48, "linear", 7).metadata()
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, r"differ from contract\.json"):
                load_deployment_spec(path.parent, weights)

    def test_history_is_per_term_oldest_first_and_reset_has_no_old_frames(self):
        spec = fixture(3)
        history = ObservationHistory(spec)
        frames = []
        for index in range(4):
            frame = {t["name"]: np.full(t["output_dim"] // 3, index * 0.1 + number * 0.01, dtype=np.float32)
                     for number, t in enumerate(spec["terms"])}
            frames.append(frame)
            actual = history.append(frame)
        expected = np.concatenate([frames[i][t["name"]] for t in spec["terms"] for i in (1, 2, 3)])
        np.testing.assert_allclose(actual, expected)
        history.reset()
        actual = history.append(frames[-1])
        expected = np.concatenate([frames[-1][t["name"]] for t in spec["terms"] for _ in range(3)])
        np.testing.assert_allclose(actual, expected)

    def test_joint_mapping_root_frames_and_com_velocity_by_finite_difference(self):
        spec = fixture()
        sim = MujocoDeployment(make_model(ROBOT, 0.002), spec, origin=(1, -2, 0))
        sim.reset(yaw=np.pi / 2)
        np.testing.assert_allclose(sim.data.qpos[sim.policy_qadr], spec["default_joint_pos"])
        self.assertNotEqual(sim.policy_qadr.tolist(), sim.mpc_qadr.tolist())
        sim.data.qvel[sim.root_vadr:sim.root_vadr + 6] = [1, 2, 3, 0.3, -0.2, 0.5]
        sim.data.qvel[sim.policy_vadr] = np.arange(12) * 0.1
        mujoco.mj_forward(sim.model, sim.data)
        frame = sim.frame(np.array([0.2, -0.1, 0.3]), np.arange(ACTION_DIM))
        before = sim.data.xipos[sim.base].copy()
        epsilon = 1e-7
        advanced = mujoco.MjData(sim.model)
        advanced.qpos[:] = sim.data.qpos
        mujoco.mj_integratePos(sim.model, advanced.qpos, sim.data.qvel, epsilon)
        mujoco.mj_kinematics(sim.model, advanced)
        measured_com_velocity = (advanced.xipos[sim.base] - before) / epsilon
        np.testing.assert_allclose(rotation(sim.measurements()[0][3:7]) @ frame["base_lin_vel"], measured_com_velocity, atol=1e-6)
        np.testing.assert_allclose(frame["base_ang_vel"], [0.3, -0.2, 0.5])
        np.testing.assert_allclose(frame["projected_gravity"], [0, 0, -1], atol=1e-6)
        np.testing.assert_allclose(frame["base_pose"][:3], [0, 0, 0.4], atol=1e-6)
        np.testing.assert_allclose(frame["joint_pos"], 0, atol=1e-7)
        np.testing.assert_allclose(frame["joint_vel"], np.arange(12) * 0.1)
        np.testing.assert_array_equal(frame["actions"], np.arange(ACTION_DIM))

    def test_contact_observation_uses_one_physics_step_of_delay_and_resets(self):
        spec = fixture()
        spec.pop("height_scanner")
        spec["terms"] = [term for term in spec["terms"] if term["name"] != "height_scan"]
        spec["terms"].append({"name": "foot_contact", "function": "foot_contact", "history": 1,
                              "output_dim": 4, "clip": None, "scale": None, "noise": None})
        spec["observation_dim"] += 4 - 15
        spec["foot_contact"] = {"delay_steps": 1, "force_threshold": 1.0,
                                "body_names": [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]}
        sim = MujocoDeployment(make_model(ROBOT, 0.002), spec)
        sim.reset(height=0.6)
        action = np.zeros(ACTION_DIM)
        command = np.zeros(3)
        for _ in range(200):
            sim.step(np.zeros(12), 1)
            previous, current = sim.contact_history
            if np.any(previous != current):
                frame = sim.frame(command, action)
                np.testing.assert_array_equal(ObservationHistory(spec).append(frame)[-4:], previous)
                self.assertNotIn("height_scan", frame)
                break
        else:
            self.fail("No foot contact transition occurred during the drop")
        sim.reset()
        np.testing.assert_array_equal(sim.frame(command, action)["foot_contact"], np.zeros(4))

    def test_height_rays_exclude_robot_and_rotate_grid_with_yaw(self):
        model = make_model(ROBOT, 0.002)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.xml"
            mujoco.mj_saveLastXML(str(path), model)
            root = ET.parse(path).getroot()
            ET.SubElement(root.find("worldbody"), "geom", name="step", type="box", pos=".1 0 .1", size=".06 .06 .1")
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        spec = fixture()
        sim = MujocoDeployment(model, spec)
        for yaw in (0, np.pi / 2):
            sim.reset(yaw=yaw)
            coordinates = grid_pattern(spec["height_scanner"]) @ rotation([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]).T
            on_step = (abs(coordinates[:, 0] - .1) < .06) & (abs(coordinates[:, 1]) < .06)
            self.assertTrue(on_step.any())
            expected = -.1 - np.where(on_step, .2, 0)
            np.testing.assert_allclose(sim.heights(), expected, atol=2e-7)

    def test_dc_motor_speed_limits_and_physics_actuator_order(self):
        motor = copy.deepcopy(fixture()["motor"])
        motor["joint_damping"] = 0
        velocity = np.array([0, 15, 30, 40, -15, -30] * 2)
        positive = dc_motor_effort(np.full(12, 100), velocity, motor)
        negative = dc_motor_effort(np.full(12, -100), velocity, motor)
        np.testing.assert_allclose(positive[:6], [23.5, 11.75, 0, 0, 23.5, 23.5])
        np.testing.assert_allclose(negative[:6], [-23.5, -23.5, -23.5, -23.5, -11.75, 0])
        spec = fixture()
        sim = MujocoDeployment(make_model(ROBOT, 0.002), spec)
        sim.reset()
        torque = np.arange(1, 13)
        sim.step(torque, 1)
        np.testing.assert_allclose(sim.last_effort, torque[sim.motor_from_mpc])
        self.assertLessEqual(abs(sim.data.ctrl).max(), 23.5)

        sim.reset()
        joint_pos, joint_vel, _ = sim.measurements()
        pos_error = np.linspace(-0.1, 0.1, 12)
        vel_error = np.linspace(0.2, 0.4, 12)
        sim.step(torque, 1, joint_targets=(joint_pos[7:] + pos_error, joint_vel[6:] + vel_error))
        expected = torque + 3 * vel_error
        np.testing.assert_allclose(sim.last_effort, expected[sim.motor_from_mpc], atol=1e-7)

    def test_mjcf_armature_round_trips_through_training_motor_order(self):
        armature = go2_joint_armature(ROBOT)
        self.assertEqual(set(armature), set(MPC_JOINTS))
        self.assertAlmostEqual(armature["FL_hip_joint"], 0.0010)
        self.assertAlmostEqual(armature["FR_calf_joint"], 0.0371)
        self.assertTrue(all(value > 0.0 for value in armature.values()))
        spec = fixture()
        spec["motor"]["armature"] = [armature[name] for name in spec["motor"]["joint_names"]]
        model = make_model(ROBOT, 0.002)
        model.dof_armature[:] = 0
        sim = MujocoDeployment(model, spec)
        np.testing.assert_allclose(model.dof_armature[sim.mpc_vadr], [armature[name] for name in MPC_JOINTS])

    def test_rough_heightfield_is_seeded_and_nonflat(self):
        first = make_model(ROBOT, 0.002, terrain="rough", seed=2)
        second = make_model(ROBOT, 0.002, terrain="rough", seed=2)
        np.testing.assert_array_equal(first.hfield_data, second.hfield_data)
        self.assertGreater(np.ptp(first.hfield_data), .1)
        heights = first.hfield_data.reshape(101, 101)
        self.assertGreater(heights[50, 50], 0)
        np.testing.assert_array_equal(heights[[0, -1], :], 0)
        np.testing.assert_array_equal(heights[:, [0, -1]], 0)

    def test_rough_is_ahead_of_spawn_and_blends_into_plane(self):
        for origin, yaw in (((0, 0, 0), 0.), ((2, -3, 0), np.pi / 2), ((2, -3, 0), np.pi)):
            with self.subTest(origin=origin, yaw=yaw):
                model = make_model(ROBOT, .002, terrain="rough", spawn_origin=origin, spawn_yaw=yaw)
                orientation = rotation([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])[:2, :2]
                # Positions are relative to the robot's spawn and heading.
                flat = [(-5, 0), (0, 0), (.9, 0), (1, 0), (11, 0), (12, 0), (6, 5.1)]
                positions = np.asarray(flat + [(1.001, 0), (2, 0), (6, 0), (10, 0)]) @ orientation.T
                positions += np.asarray(origin[:2])
                heights = self.terrain_heights(model, positions)
                np.testing.assert_allclose(heights[:len(flat)], 0, atol=1e-7)
                self.assertLess(heights[len(flat)], .0002)
                self.assertTrue(all(height > 0 for height in heights[len(flat) + 1:]))
                sim = MujocoDeployment(model, fixture(), origin=origin)
                sim.reset(yaw=yaw)
                np.testing.assert_allclose(sim.heights(), -.1, atol=1e-6)

    def test_rough_surface_is_above_ground_including_its_valleys(self):
        for seed, maximum, roughness in ((2, .06, .25), (42, .12, 1), (7, .03, 4)):
            with self.subTest(seed=seed, maximum=maximum, roughness=roughness):
                model = make_model(ROBOT, .002, terrain="rough", seed=seed,
                                   rough_height=maximum, roughness=roughness)
                # Ray hits must be the heightfield itself, so the floor cannot
                # conceal an accidentally submerged rough surface.
                positions = [(x, y) for x in np.arange(1.5, 10.51, .5)
                             for y in np.arange(-4.5, 4.51, .5)]
                heights = self.terrain_heights(model, positions, expected_geom="rough_terrain")
                self.assertGreaterEqual(min(heights), .25 * maximum - 1e-7)
                self.assertLessEqual(max(heights), maximum + 1e-7)
                self.assertGreaterEqual(model.hfield_data.min(), 0)
                self.assertAlmostEqual(float(model.hfield_data.max()) * model.hfield_size[0, 2], maximum)

    def test_roughness_increases_actual_bump_density_at_fixed_height(self):
        from scipy.ndimage import maximum_filter

        for seed in (2, 42):
            previous_count = 0
            for roughness in (.5, 1, 2, 4):
                with self.subTest(seed=seed, roughness=roughness):
                    model = make_model(ROBOT, .002, terrain="rough", seed=seed, roughness=roughness)
                    rows, cols = int(model.hfield_nrow[0]), int(model.hfield_ncol[0])
                    heights = model.hfield_data.reshape(rows, cols)
                    # Compare peaks in the same physical 8x8 m interior,
                    # excluding the edge transition at every grid resolution.
                    margin = int(np.ceil((rows - 1) / 10))
                    peaks = heights == maximum_filter(heights, size=3)
                    count = np.count_nonzero(peaks[margin:-margin, margin:-margin])
                    self.assertGreater(count, 1.5 * previous_count)
                    previous_count = count
                    self.assertAlmostEqual(float(heights.max()) * model.hfield_size[0, 2], .06)
                    if roughness == 4:
                        repeat = make_model(ROBOT, .002, terrain="rough", seed=seed, roughness=roughness)
                        np.testing.assert_array_equal(model.hfield_data, repeat.hfield_data)

    def terrain_heights(self, model, positions, expected_geom=None):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        geom = np.empty(1, dtype=np.int32)
        heights = []
        for x, y in positions:
            distance = mujoco.mj_ray(model, data, np.array([x, y, 10.]), np.array([0., 0., -1.]),
                                     groups, True, -1, geom)
            self.assertGreaterEqual(distance, 0)
            if expected_geom is not None:
                self.assertEqual(geom[0], mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, expected_geom))
            heights.append(10. - distance)
        return heights

    def test_stairs_have_expected_treads_landing_descent_and_flat_spawn(self):
        model = make_model(ROBOT, 0.002, terrain="stair", stair_height=.08, stair_depth=.4)
        positions = [(0, 0), (.9, 0), (1.2, 0), (1.6, 0), (4., 0),
                     (4.8, 0), (5.6, 0), (8.4, 0), (8.7, 0), (1.2, 1.6)]
        np.testing.assert_allclose(self.terrain_heights(model, positions),
                                   [0, 0, .08, .16, .64, .64, .64, .08, 0, 0], atol=1e-6)
        sim = MujocoDeployment(model, fixture())
        sim.reset()
        np.testing.assert_allclose(sim.heights(), -.1, atol=1e-6)
        sim.step(np.zeros(12), 10)
        self.assertTrue(np.isfinite(sim.data.qpos).all())

    def test_slope_is_continuous_from_floor_through_landing_and_back(self):
        model = make_model(ROBOT, 0.002, terrain="slop", slope_angle=15)
        gradient = np.tan(np.deg2rad(15))
        positions = [(0, 0), (.999, 0), (1.001, 0), (2.5, 0), (3.999, 0),
                     (4.6, 0), (5.201, 0), (6.7, 0), (8.199, 0), (8.201, 0), (2.5, 10.1)]
        expected = np.array([0, 0, .001, 1.5, 2.999, 3, 2.999, 1.5, .001, 0, 0]) * gradient
        np.testing.assert_allclose(self.terrain_heights(model, positions), expected, atol=1e-6)
        sim = MujocoDeployment(model, fixture())
        sim.reset()
        np.testing.assert_allclose(sim.heights(), -.1, atol=1e-6)
        sim.step(np.zeros(12), 10)
        self.assertTrue(np.isfinite(sim.data.qpos).all())

    def test_full_course_default_sections_and_training_heights(self):
        model = make_model(ROBOT, .002, terrain="full")
        for name, points, expected in (
            ("floor", [(0, 0), (.999, 0), (16.001, 0), (7, 1.501), (10, -1.501)], [0] * 5),
            ("full_slope_up", [(1.001, 0), (3.5, 0), (5.999, 0)], [.0001, .25, .4999]),
            ("full_slope_down", [(11.001, 0), (13.5, 0), (15.999, 0)], [.4999, .25, .0001]),
        ):
            np.testing.assert_allclose(self.terrain_heights(model, points, name), expected, atol=1e-6)
        heights = self.terrain_heights(model, [(6.001, 0), (7, 0), (8.999, 0)], "full_rough")
        np.testing.assert_allclose([heights[0], heights[-1]], .5, atol=.00016)
        np.testing.assert_allclose(np.unique(model.hfield_data) * .015, [0, .005, .01, .015], atol=1e-8)
        box_centers = [(x, y) for x in (9.5, 10.5) for y in (-1, 0, 1)]
        heights = self.terrain_heights(model, box_centers)
        self.assertTrue(all(.485 <= z <= .515 for z in heights))
        self.assertGreater(np.ptp(heights), 0)

    def test_full_course_dimensions_follow_spawn_and_seed(self):
        settings = dict(terrain="full", slope_angle=30, terrain_width=2.3, rough_length=1.8,
                        rough_height=.04, rough_noise_step=.01, rough_grid_size=.2,
                        boxes_length=1.3, box_size=.7, box_height=.025,
                        spawn_origin=(3, -2, 0), spawn_yaw=np.pi / 2)
        model = make_model(ROBOT, .002, seed=12, **settings)
        repeat = make_model(ROBOT, .002, seed=12, **settings)
        other = make_model(ROBOT, .002, seed=13, **settings)
        np.testing.assert_array_equal(model.hfield_data, repeat.hfield_data)
        np.testing.assert_array_equal(model.geom_size, repeat.geom_size)
        self.assertFalse(np.array_equal(model.hfield_data, other.hfield_data))
        self.assertFalse(np.array_equal(model.geom_size, other.geom_size))
        self.assertEqual((int(model.hfield_nrow[0]), int(model.hfield_ncol[0])), (13, 10))
        self.assertAlmostEqual(model.hfield_size[0, 2], .04)

        ramp_length = np.sqrt(3) / 2
        rough_start = 1 + ramp_length
        boxes_start = rough_start + 1.8
        descent_start = boxes_start + 1.3
        heights = self.terrain_heights(model, [(3, -1 + ramp_length / 2),
                                                (3, -2 + descent_start + ramp_length / 2)])
        np.testing.assert_allclose(heights, [.25, .25], atol=1e-6)
        self.terrain_heights(model, [(3 - 1.149, -2 + rough_start + .5)], "full_rough")
        heights = self.terrain_heights(model, [(3 - 1.149, -2 + boxes_start + 1.299)], "full_box_1_3")
        self.assertLessEqual(abs(heights[0] - .5), .025)
        np.testing.assert_allclose(self.terrain_heights(
            model, [(3 - 1.151, -2 + boxes_start + .5), (3, -2 + descent_start + ramp_length + .001)],
            "floor",
        ), 0, atol=1e-6)

    def test_full_box_bevels_connect_longitudinal_edges_lateral_edges_and_corners(self):
        settings = dict(terrain="full", seed=12, terrain_width=1.6, boxes_length=1.7,
                        spawn_origin=(3, -2, 0), spawn_yaw=np.pi / 2)
        # The box section starts 9 m along the rotated course. The final cells are cropped.
        centers = [(x, y) for x in (0.5, 1.35) for y in (0.5, 1.3)]

        def world(points):
            return [(3.8 - y, 7. + x) for x, y in points]

        vertical = make_model(ROBOT, .002, **settings)
        tops = np.array(self.terrain_heights(vertical, world(centers))).reshape(2, 2)
        for angle in (10, 45):
            with self.subTest(angle=angle):
                beveled = make_model(ROBOT, .002, boxes_angle=angle, **settings)
                np.testing.assert_allclose(self.terrain_heights(beveled, world(centers)), tops.ravel(), atol=1e-6)
                gradient = np.tan(np.deg2rad(angle))
                # Sample the full bevel profile in both axes, starting from the high cell.
                for axis, pair in enumerate((tops[:, 0], tops[0, :])):
                    run = abs(pair[1] - pair[0]) / gradient
                    offsets = np.array([-.2, .25, .5, .75, 1.2]) * run * np.sign(pair[0] - pair[1])
                    points = np.full((len(offsets), 2), .5)
                    points[:, axis] = 1 + offsets
                    expected = max(pair) - np.clip([-.2, .25, .5, .75, 1.2], 0, 1) * abs(pair[1] - pair[0])
                    np.testing.assert_allclose(self.terrain_heights(beveled, world(points)), expected, atol=1e-6)

                # The highest of the four platforms meets the chamfers from both axes at the corner.
                offset = (tops.max() - np.sort(tops.ravel())[-2]) / (3 * gradient)
                corners = [(1 + dx, 1 + dy) for dx in (-offset, offset) for dy in (-offset, offset)]
                expected = np.full((2, 2), tops.max() - offset * gradient)
                expected.flat[tops.argmax()] = tops.max()
                np.testing.assert_allclose(self.terrain_heights(beveled, world(corners)), expected.ravel(), atol=1e-6)
                np.testing.assert_allclose(self.terrain_heights(beveled, world([(1.701, .5), (.5, 1.601)])),
                                           [.4999, 0], atol=1e-6)

    def test_terrain_aliases_and_invalid_settings(self):
        for terrain, alias in (("flat", "plane"), ("slop", "slope")):
            with self.subTest(alias=alias):
                first = make_model(ROBOT, .002, terrain=terrain)
                second = make_model(ROBOT, .002, terrain=alias)
                np.testing.assert_array_equal(first.geom_pos, second.geom_pos)
                np.testing.assert_array_equal(first.geom_type, second.geom_type)
        for settings in ({"terrain": "typo"}, {"stair_height": 0}, {"stair_depth": -1},
                         {"slope_angle": 45}, {"slope_angle": float("nan")}, {"rough_height": float("inf")},
                         {"roughness": 0}, {"roughness": 4.1}, {"roughness": float("nan")}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                make_model(ROBOT, .002, **settings)
        for key, value in (("terrain_width", 0), ("rough_length", float("inf")), ("rough_grid_size", -1),
                           ("rough_noise_step", 0), ("boxes_length", -1), ("box_size", 0), ("box_height", 1),
                           ("boxes_angle", 0), ("boxes_angle", 90), ("boxes_angle", float("nan"))):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"--{key.replace('_', '-')}"):
                make_model(ROBOT, .002, terrain="full", **{key: value})


if __name__ == "__main__":
    unittest.main()
