"""Independent physics environments for the batched MPC example."""

import mujoco
import numpy as np

JOINT_VELOCITY_GAIN = 3.0


class MujocoBatchSimulation:
    """Use the same native collision detection and stepping as mjx_talos.py."""

    def __init__(self, model, qpos, contact_ids, n_joints):
        self.model = model
        self.contact_ids = np.asarray(contact_ids)
        self.n_joints = n_joints
        # Keep physics data separate from the viewer, which offsets robot poses.
        self.data = [mujoco.MjData(model) for _ in range(len(qpos))]
        self.reset(qpos)

    def reset(self, qpos):
        for data, position in zip(self.data, np.asarray(qpos), strict=True):
            mujoco.mj_resetData(self.model, data)
            data.qpos[:] = position
            mujoco.mj_forward(self.model, data)

    def step(self, action, joint_vel_ref=None):
        targets = [None] * len(self.data) if joint_vel_ref is None else np.asarray(joint_vel_ref)
        for data, torque, target in zip(self.data, np.asarray(action), targets, strict=True):
            if target is not None:
                joint_vel = data.qvel[6 : 6 + self.n_joints]
                torque = torque + JOINT_VELOCITY_GAIN * (target - joint_vel)
            data.ctrl[:] = torque
            mujoco.mj_step(self.model, data)

    @property
    def qpos(self):
        return np.stack([data.qpos for data in self.data])

    @property
    def qvel(self):
        return np.stack([data.qvel for data in self.data])

    def measurements(self):
        foot = np.stack([data.geom_xpos[self.contact_ids].ravel() for data in self.data])
        return self.qpos, self.qvel, foot

    def synchronize(self):
        # Native MuJoCo stepping is synchronous.
        pass


class MJXBatchSimulation:
    """Keep device-batched MJX physics available for large environment batches."""

    def __init__(self, model, qpos, contact_ids, n_joints):
        import jax
        import jax.numpy as jnp
        from mujoco import mjx

        self.contact_ids = np.asarray(contact_ids)
        self.model = mjx.put_model(model)
        data = mujoco.MjData(model)
        data.qpos[:] = np.asarray(qpos)[0]
        mujoco.mj_forward(model, data)
        self.template = mjx.put_data(model, data)

        def step(model, data, action, joint_vel_ref):
            if joint_vel_ref is not None:
                joint_vel = data.qvel[6 : 6 + n_joints]
                action = action + JOINT_VELOCITY_GAIN * (joint_vel_ref - joint_vel)
            return mjx.step(model, data.replace(ctrl=action))

        self._step = jax.jit(jax.vmap(step, in_axes=(None, 0, 0, 0)))
        self._reset = jax.jit(jax.vmap(lambda position: self.template.replace(
            qpos=position, qvel=jnp.zeros(model.nv), ctrl=jnp.zeros(model.nu),
        )))
        self.reset(qpos)

    def compile(self, action):
        # Warm up the initial raw-torque step without advancing the simulation.
        self._step(self.model, self.data, action, None).qpos.block_until_ready()

    def reset(self, qpos):
        import jax.numpy as jnp

        self.data = self._reset(jnp.asarray(qpos))

    def step(self, action, joint_vel_ref=None):
        self.data = self._step(self.model, self.data, action, joint_vel_ref)

    @property
    def qpos(self):
        return self.data.qpos

    @property
    def qvel(self):
        return self.data.qvel

    def measurements(self):
        foot = self.data.geom_xpos[:, self.contact_ids].reshape((len(self.qpos), -1))
        return self.qpos, self.qvel, foot

    def synchronize(self):
        self.qpos.block_until_ready()
