"""Isaac Sim 4.2 GPU physics and a DLPack bridge to the existing MPX solver.

Import after SimulationApp has started. MuJoCo remains the controller's
kinematic/dynamic model; all actual environment stepping uses PhysX.
"""

from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import torch


def rotate_inverse(quaternion, vector):
    """World vector to local frame; scalar-first unit quaternion (w,x,y,z)."""
    xyz = quaternion[..., 1:]
    t = 2 * torch.cross(xyz, vector, dim=-1)
    return vector - quaternion[..., :1] * t + torch.cross(xyz, t, dim=-1)


def link_origin_velocity(quaternion, com_velocity, angular_velocity, com_offset):
    """Translate PhysX's COM linear velocity to the base link origin."""
    conjugate = torch.cat((quaternion[..., :1], -quaternion[..., 1:]), dim=-1)
    offset_world = rotate_inverse(conjugate, com_offset)
    return com_velocity - torch.cross(angular_velocity, offset_world, dim=-1)


class IsaacBatchSimulation:
    def __init__(self, config, n_env, physics_hz=500, spacing=3.0, self_collision=False,
                 headless=False):
        import omni.kit.commands
        import omni.usd
        from omni.isaac.cloner import GridCloner
        from omni.isaac.core import World
        from omni.isaac.core.articulations import ArticulationView
        from omni.isaac.core.prims import RigidPrimView
        from omni.isaac.core.utils.extensions import enable_extension
        from pxr import UsdGeom, UsdPhysics

        self.config = config
        self.n_env = n_env
        self.world = World(physics_dt=1 / physics_hz, rendering_dt=1 / 50,
                           stage_units_in_meters=1.0, backend="torch", device="cuda:0")
        physics = self.world.get_physics_context()
        physics.enable_gpu_dynamics(True)
        physics.set_broadphase_type("GPU")
        physics.enable_fabric(True)
        physics.set_gpu_found_lost_pairs_capacity(2 ** 22)
        physics.set_gpu_found_lost_aggregate_pairs_capacity(2 ** 22)
        physics.set_gpu_total_aggregate_pairs_capacity(2 ** 22)
        self.world.scene.add_default_ground_plane(static_friction=0.8, dynamic_friction=0.6)
        stage = omni.usd.get_context().get_stage()
        cloner = GridCloner(spacing=spacing)
        cloner.define_base_env("/World/envs")
        UsdGeom.Xform.Define(stage, "/World/envs/env_0")

        # Canonicalize MJCF defaults/includes with MuJoCo before importing into
        # Isaac. This also keeps the simulator model consistent with MPX.
        model = mujoco.MjModel.from_xml_path(config.model_path)
        enable_extension("omni.importer.mjcf")
        success, import_config = omni.kit.commands.execute("MJCFCreateImportConfig")
        if not success:
            raise RuntimeError("MJCF importer is unavailable")
        import_config.set_fix_base(False)
        import_config.set_import_inertia_tensor(True)
        import_config.set_self_collision(self_collision)
        import_config.set_default_drive_strength(0.0)
        robot_path = "/World/envs/env_0/Go2"
        with tempfile.TemporaryDirectory(prefix="mpx_mjcf_") as tmp:
            # The 4.2 importer prefixes even absolute mesh paths with the XML
            # directory. Provide relative symlinks in the temporary directory.
            xml_path = Path(tmp) / "go2.xml"
            mujoco.mj_saveLastXML(str(xml_path), model)
            import xml.etree.ElementTree as ET

            tree = ET.parse(xml_path)
            compiler = tree.getroot().find("compiler")
            meshdir = compiler.get("meshdir", "")
            for index, mesh in enumerate(tree.findall("./asset/mesh")):
                source = Path(mesh.get("file"))
                if not source.is_absolute():
                    source = Path(config.model_path).parent / meshdir / source
                local_mesh = Path(tmp) / f"mesh_{index}{source.suffix}"
                local_mesh.symlink_to(source.resolve(strict=True))
                mesh.set("file", local_mesh.name)
            compiler.attrib.pop("meshdir", None)
            tree.write(xml_path)
            success, _ = omni.kit.commands.execute(
                "MJCFCreateAsset", mjcf_path=str(xml_path),
                import_config=import_config, prim_path=robot_path,
            )
            if not success:
                raise RuntimeError("Go2 MJCF import failed")

        # Find the articulation and calf rigid bodies by name rather than rely
        # on Isaac importer's hierarchy or PhysX's breadth-first DOF order.
        prims = list(stage.Traverse())
        if headless:
            # This benchmark has no cameras. Avoid compiling thousands of
            # cloned visual materials during World's initial render/reset.
            visual_paths = [prim.GetPath() for prim in prims
                            if str(prim.GetPath()).startswith(robot_path) and prim.GetName() == "visuals"]
            for path in visual_paths:
                stage.RemovePrim(path)
            prims = list(stage.Traverse())
        roots = [p for p in prims if str(p.GetPath()).startswith(robot_path)
                 and p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        # The 4.2 MJCF importer also creates an empty worldBody articulation
        # for the MJCF world. The ground is managed separately by World.
        if not np.any(model.geom_bodyid == 0):
            for root in roots:
                if root.GetName() == "worldBody":
                    stage.RemovePrim(root.GetPath())
            prims = list(stage.Traverse())
            roots = [p for p in prims if str(p.GetPath()).startswith(robot_path)
                     and p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if len(roots) != 1:
            raise RuntimeError(f"Expected one articulation root, got {[str(p.GetPath()) for p in roots]}")
        root_suffix = str(roots[0].GetPath()).removeprefix("/World/envs/env_0")
        calf_suffixes = []
        for name in config.body_name:
            matches = [p for p in prims if str(p.GetPath()).startswith(robot_path)
                       and p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(matches) != 1:
                raise RuntimeError(f"Cannot locate unique rigid body {name}")
            calf_suffixes.append(str(matches[0].GetPath()).removeprefix("/World/envs/env_0"))
        paths = cloner.generate_paths("/World/envs/env", n_env)
        origins = cloner.clone(source_prim_path="/World/envs/env_0", prim_paths=paths,
                               replicate_physics=True)
        cloner.filter_collisions(physics.prim_path, "/World/collisionGroups", paths,
                                 global_paths=["/World/defaultGroundPlane"])
        self.origins = torch.as_tensor(origins, dtype=torch.float32, device="cuda:0")
        self.robots = self.world.scene.add(ArticulationView(
            prim_paths_expr="/World/envs/env_.*" + root_suffix, name="robots",
            reset_xform_properties=False,
        ))
        self.calves = [self.world.scene.add(RigidPrimView(
            prim_paths_expr="/World/envs/env_.*" + suffix, name=f"calf_{i}",
            reset_xform_properties=False,
        )) for i, suffix in enumerate(calf_suffixes)]
        # MJCF import can change global physics settings. Select the GPU
        # tensor pipeline again before starting the timeline.
        import carb
        carb.settings.get_settings().set_bool("/physics/suppressReadback", True)
        physics.enable_gpu_dynamics(True)
        physics.set_broadphase_type("GPU")
        print(f"PhysX GPU dynamics: {physics.is_gpu_dynamics_enabled()}; "
              f"pipeline: {carb.settings.get_settings().get('/physics/suppressReadback')}", flush=True)
        self.world.reset()
        if self.robots.count != n_env or any(view.count != n_env for view in self.calves):
            raise RuntimeError("Cloned articulation/foot count does not match n_env")
        def environment_ids(view):
            return [int(path.split('/')[3].removeprefix('env_')) for path in view.prim_paths]

        env_ids = environment_ids(self.robots)
        if sorted(env_ids) != list(range(n_env)):
            raise RuntimeError("Articulation view does not contain every environment exactly once")
        if any(environment_ids(view) != env_ids for view in self.calves):
            raise RuntimeError("Rigid body and articulation batch order differ")
        self.origins = self.origins[torch.tensor(env_ids, device="cuda:0")]
        joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                       for i in range(1, model.njnt)]
        self.joint_ids = torch.tensor([self.robots.get_dof_index(n) for n in joint_names],
                                      device="cuda:0", dtype=torch.long)
        if self.robots.num_dof != config.n_joints or len(set(self.joint_ids.tolist())) != config.n_joints:
            raise RuntimeError("Isaac and MPX joint layouts differ")
        self.robots.set_gains(kps=torch.zeros((n_env, config.n_joints), device="cuda:0"),
                             kds=torch.zeros((n_env, config.n_joints), device="cuda:0"))
        self.effort_limits = torch.tensor(model.actuator_ctrlrange, dtype=torch.float32, device="cuda:0")
        self.qpos0 = torch.as_tensor(np.array(jnp.concatenate([config.p0, config.quat0, config.q0])),
                                    device="cuda:0").repeat(n_env, 1)
        # Contact geom centers are measured in their calf frame, even when the
        # MJCF importer merges the fixed foot link into its parent.
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        offsets = []
        for name, contact in zip(config.body_name, config.contact_frame, strict=True):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, contact)
            offsets.append(data.xmat[body].reshape(3, 3).T @ (data.geom_xpos[geom] - data.xpos[body]))
        self.foot_offsets = torch.tensor(np.array(offsets), dtype=torch.float32, device="cuda:0")
        # PhysX reports root linear velocity at the root link's COM, whereas
        # MuJoCo's free-joint translation is located at the link origin.
        base_index = self.robots.body_names.index("base")
        self.base_com_offset = self.robots.get_body_coms(body_indices=[base_index])[0][:, 0].contiguous()
        print(f"PhysX DOFs: {self.robots.dof_names}; MPX mapping: {self.joint_ids.tolist()}", flush=True)
        self.reset()
        # Compare actual PhysX link measurements against MPX's kinematics once,
        # outside timing. Check all origins and feet, including clone ordering.
        qpos, _, feet = self.measurements()
        expected = []
        contact_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, contact)
                       for contact in config.contact_frame]
        for position in qpos.cpu().numpy():
            data.qpos[:] = position
            mujoco.mj_kinematics(model, data)
            expected.append(data.geom_xpos[contact_ids].ravel().copy())
        error = (feet - torch.tensor(np.array(expected), dtype=torch.float32,
                                     device="cuda:0")).abs().max().item()
        if error > 0.002:
            raise RuntimeError(f"Isaac / MPX foot kinematics differ by {error:.6f}m")
        print(f"All {n_env} environments: maximum initial foot kinematics error {error:.6f}m", flush=True)

    def reset(self):
        self.robots.set_world_poses(self.origins + self.qpos0[:, :3], self.qpos0[:, 3:7])
        self.robots.set_velocities(torch.zeros((self.n_env, 6), device="cuda:0"))
        self.robots.set_joint_positions(self.qpos0[:, 7:], joint_indices=self.joint_ids)
        self.robots.set_joint_velocities(torch.zeros((self.n_env, self.config.n_joints), device="cuda:0"))
        self.robots.set_joint_efforts(torch.zeros((self.n_env, self.config.n_joints), device="cuda:0"))
        # One step refreshes link transforms after teleportation, as in multi_env.py.
        self.world.step(render=False)
        self.synchronize()

    def measurements(self):
        position, quaternion = self.robots.get_world_poses()
        joints = self.robots.get_joint_positions(joint_indices=self.joint_ids)
        joint_velocity = self.robots.get_joint_velocities(joint_indices=self.joint_ids)
        velocity = self.robots.get_velocities()
        qpos = torch.cat((position - self.origins, quaternion, joints), dim=1)
        # MuJoCo free joint: translation velocity in world axes, angular
        # velocity in body axes. Isaac supplies both velocities in world axes.
        linear = link_origin_velocity(quaternion, velocity[:, :3], velocity[:, 3:], self.base_com_offset)
        qvel = torch.cat((linear, rotate_inverse(quaternion, velocity[:, 3:]),
                           joint_velocity), dim=1)
        feet = []
        for i, view in enumerate(self.calves):
            pos, quat = view.get_world_poses()
            conjugate = torch.cat((quat[:, :1], -quat[:, 1:]), dim=1)
            offset = self.foot_offsets[i].expand(self.n_env, 3)
            feet.append(pos - self.origins + rotate_inverse(conjugate, offset))
        return qpos.contiguous(), qvel.contiguous(), torch.cat(feet, dim=1).contiguous()

    def step(self, torque):
        dq = self.robots.get_joint_velocities(joint_indices=self.joint_ids)
        # Same explicit damping law as multi_env.py, updated at physics rate.
        effort = torque - 3.0 * dq
        effort = torch.clamp(effort, self.effort_limits[:, 0], self.effort_limits[:, 1])
        self.robots.set_joint_efforts(effort, joint_indices=self.joint_ids)
        self.world.step(render=False)

    @staticmethod
    def synchronize():
        torch.cuda.synchronize(0)


class IsaacMPCBridge:
    """Batched measured-state API with GPU tensor exchange, no NumPy transfers."""

    def __init__(self, config, simulation, dynamics_model="srbd"):
        from mpx.utils.mpc_wrapper import MPCWrapper
        from mpx.utils.mpc_wrapper_srbd import SRBDMPCWrapper
        from mpx.utils.mpc_wrapper_cen import CentroidalMPCWrapper

        self.simulation = simulation
        self.config = config
        wrappers = {
            "srbd": SRBDMPCWrapper,
            "wb": MPCWrapper,
            "cen": CentroidalMPCWrapper,
        }
        if dynamics_model not in wrappers:
            raise ValueError(f"Unsupported dynamics model: {dynamics_model}")
        wrapper = wrappers[dynamics_model]
        self.mpc = wrapper(config, limited_memory=True)
        self.data = jax.vmap(lambda _: self.mpc.make_data())(jnp.arange(simulation.n_env))
        self._reset = jax.jit(jax.vmap(self.mpc.reset))

        def solve(data, qpos, qvel, foot, command):
            x0 = (self.mpc.initial_state.at[self.mpc.qpos_slice].set(qpos)
                  .at[self.mpc.qvel_slice].set(qvel).at[self.mpc.foot_slice].set(foot))
            inp = jnp.array([command[0], command[1], 0., 0., 0., command[2], config.robot_height])
            return self.mpc.run(data, x0, inp)

        self._solve = jax.jit(jax.vmap(solve))

    def reset(self):
        state = [jax.dlpack.from_dlpack(x) for x in self.simulation.measurements()]
        self.data = self._reset(self.data, *state)
        jax.block_until_ready(self.data)

    def solve(self, command):
        # Hold torch tensors alive until the asynchronous JAX calculation ends.
        measured = self.simulation.measurements()
        state = [jax.dlpack.from_dlpack(x) for x in measured]
        self.data, tau = self._solve(self.data, *state, jax.dlpack.from_dlpack(command.contiguous()))
        tau.block_until_ready()
        return torch.utils.dlpack.from_dlpack(tau)
