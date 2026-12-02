import jax
import jax.numpy as jnp
from functools import partial
import mpx.utils.mpc_utils as mpc_utils
import mpx.utils.models as mpc_dyn_model
import mpx.utils.objectives as mpc_objectives
import mujoco 
from mujoco import mjx
from mpx.jax_ocp_solvers.jax_ocp_solvers import optimizers
from mpx.utils.mpc_wrapper import MPCWrapper, build_solver_step
from jax import dlpack as jax_dlpack
from timeit import default_timer as timer


class SRBDMPCWrapper(MPCWrapper):
    """Functional SRBD controller with the same measured-state API as MPCWrapper.

    Inputs retain qpos, qvel and feet for reference generation and whole-body
    control. Only the solver trajectories use [p, quat, dp, omega] (13 states);
    solver controls are world-frame foot forces, converted to joint torques.
    """

    def __init__(self, config, limited_memory=False):
        super().__init__(config, limited_memory)
        if config.n_contact != 4 or config.n_joints != 12:
            raise ValueError("SRBDMPCWrapper requires a quadruped with 12 joints")

        self.data.qpos = jnp.concatenate([config.p0, config.quat0, config.q0])
        mujoco.mj_forward(self.model, self.data)
        nominal_data = mjx.put_data(self.model, self.data)
        # Freeze the articulated robot's rotational inertia at the nominal pose,
        # expressed in the base frame, as assumed by the SRBD equations.
        inertia = mjx.full_m(self.mjx_model, nominal_data)[3:6, 3:6]
        mass = float(mujoco.mj_getTotalmass(self.model))
        self.dynamics = partial(
            mpc_dyn_model.quadruped_srbd_dynamics,
            mass, inertia, jnp.linalg.inv(inertia), config.dt,
        )
        self.cost = partial(mpc_objectives.quadruped_srbd_obj, config.n_contact, config.N)
        self.hessian_approx = None
        self.solver_mode, solve = build_solver_step(
            config, self.cost, self.dynamics, self.hessian_approx, limited_memory,
        )
        self._solve = jax.jit(solve)
        self.initial_X0 = jnp.tile(self.solver_state(self.initial_state), (config.N + 1, 1))
        self.initial_U0 = jnp.zeros((config.N, 3 * config.n_contact))
        self.initial_V0 = jnp.zeros_like(self.initial_X0)
        self._whole_body_interface = partial(
            mpc_utils.whole_body_interface,
            self.model, self.mjx_model, self.contact_id, self.body_id,
            config.mpc_frequency,
            jnp.eye(3 * config.n_contact) * getattr(config, "srbd_foot_kp", 500.0),
            jnp.eye(3 * config.n_contact) * getattr(config, "srbd_foot_kd", 20.0),
        )

    def solver_state(self, measured_state):
        """Extract base pose and velocity from the whole-body measurement."""
        return jnp.concatenate([measured_state[:7], measured_state[self.qvel_slice][:6]])

    def reset(self, data, qpos, qvel, foot):
        state = jnp.concatenate([jnp.ravel(qpos)[:7], jnp.ravel(qvel)[:6]])
        return data.replace(
            X0=jnp.tile(state, (self.config.N + 1, 1)),
            U0=self.initial_U0,
            V0=self.initial_V0,
            time=jnp.asarray(0.0, dtype=data.time.dtype),
            contact_time=self.config.timer_t,
            liftoff=jnp.ravel(foot),
        )

    def run(self, data, x0, input, contact=None):
        contact = self.default_contact if contact is None else jnp.asarray(contact)
        current_time = data.time + 1 / self.mpc_frequency
        _, contact_time = self._timer_run(
            data.duty_factor, data.step_freq, data.contact_time, 1 / self.mpc_frequency,
        )
        reference, contact_sequence, liftoff = self._ref_gen(
            duty_factor=data.duty_factor, step_freq=data.step_freq,
            step_height=data.step_height, t_timer=data.contact_time,
            x=x0, foot=x0[self.foot_slice], input=input, liftoff=data.liftoff,
            contact=contact, current_time=current_time,
        )
        parameter = jnp.concatenate([contact_sequence, reference["foot"]], axis=1)
        state = self.solver_state(x0)
        X, U, V = self._solve(
            reference, parameter, data.W, state, data.X0, data.U0, data.V0,
        )
        valid = jnp.all(jnp.isfinite(X)) & jnp.all(jnp.isfinite(U)) & jnp.all(jnp.isfinite(V))
        X, U, V = jax.lax.cond(
            valid, lambda: (X, U, V),
            lambda: (jnp.tile(state, (self.config.N + 1, 1)),
                     self.initial_U0, self.initial_V0),
        )
        # The force vector has the same size as Go2's torque vector, but different
        # units. Always apply the whole-body interface before returning an action.
        contact_now = contact_sequence[0]
        grf = U[0] * jnp.repeat(contact_now, 3)
        foot_velocity = (reference["foot"][1] - reference["foot"][0]) / self.config.dt
        tau, _ = self._whole_body_interface(
            x0[self.qpos_slice], x0[self.qvel_slice], grf,
            reference["foot"][0], foot_velocity, contact_now,
        )
        tau = jnp.clip(tau, self.config.min_torque, self.config.max_torque)

        def shift(trajectory):
            return jnp.concatenate([
                trajectory[self.shift:],
                jnp.repeat(trajectory[-1:], self.shift, axis=0),
            ], axis=0)

        return data.replace(
            time=current_time, contact_time=contact_time, liftoff=liftoff,
            X0=shift(X), U0=shift(U), V0=shift(V),
        ), tau


class BatchedMPCControllerWrapper:
    def __init__(self, config, n_env):
        """
        Initializes the MPC controller wrapper.
        
        Args:
            config: Configuration object containing MPC and gait parameters.
            mpc_frequency: Frequency (Hz) at which MPC updates occur.
        """
        jax.config.update("jax_compilation_cache_dir", "./jax_cache")
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

        self.n_env = n_env
        model = mujoco.MjModel.from_xml_path(config.model_path)
        mjx_model = mjx.put_model(model)
        self.config = config
        self.mpc_frequency = config.mpc_frequency
        self.shift = int(1 / (config.dt * config.mpc_frequency))
        
        # Timer and liftoff states for the reference generator.
        self.foot0 = config.p_legs0.copy()  # Initial foot positions (could be adjusted if needed)
        self.q0 = config.q0.copy()          # Initial joint configuration
        
        self.initial_state = jnp.concatenate([config.p0, config.quat0,jnp.zeros(6)])
        # Get contact and body IDs from configuration
        contact_id = []
        for name in config.contact_frame:
            contact_id.append(mjx.name2id(mjx_model,mujoco.mjtObj.mjOBJ_GEOM,name))
        body_id = []
        for name in config.body_name:
            body_id.append(mjx.name2id(mjx_model,mujoco.mjtObj.mjOBJ_BODY,name))
        # Trajectory warm-start variables (used between MPC calls)
        U0 = jnp.tile(config.u_ref, (config.N, 1))
        X0 = jnp.tile(self.initial_state, (config.N + 1, 1))
        V0 = jnp.zeros((config.N + 1, config.n))
        
        self.batch_U0 = jnp.tile(U0, (n_env, 1, 1))
        self.batch_X0 = jnp.tile(X0, (n_env, 1, 1))
        self.batch_V0 = jnp.tile(V0, (n_env, 1, 1))
        
        # Define cost, hessian approximation, and dynamics functions for MPC.
        cost = partial(mpc_objectives.quadruped_srbd_obj,
                            config.n_contact, config.N)
        hessian_approx = partial(mpc_objectives.quadruped_srbd_hessian_gn,
                                    config.n_contact)
        dynamics = partial(mpc_dyn_model.quadruped_srbd_dynamics,
                                config.mass, config.inertia, jnp.linalg.inv(config.inertia), config.dt)

        work = partial(optimizers.mpc, cost, dynamics, hessian_approx, False)
        
        reference_generator = partial(mpc_utils.reference_generator_srbd,
            config.use_terrain_estimator ,config.N, config.dt, config.n_contact , mass = config.mass, clearence_speed = config.clearence_speed, duty_factor = config.duty_factor,  step_freq= config.step_freq ,step_height=config.step_height,foot0 = config.p_legs0)
        
        whole_body_control = partial(mpc_utils.whole_body_interface, model, mjx_model, contact_id, body_id,config.whole_body_frequency,config.Kp,config.Kd)

        timer_t = partial(mpc_utils.timer_run, duty_factor=config.duty_factor, step_freq=config.step_freq)

        self._solve = jax.jit(jax.vmap(work))
        self._ref_gen = jax.jit(jax.vmap(reference_generator))
        self._timer_run = jax.jit(jax.vmap(mpc_utils.timer_run, in_axes=(None,None,0, None)))
        self._whole_body_interface = jax.jit(jax.vmap(whole_body_control))

        self.contact_time = jnp.tile(config.timer_t, (n_env, 1))
        self.liftoff = jnp.zeros((n_env, 3*config.n_contact))

        self.foot_ref = jnp.zeros((n_env, 3*config.n_contact))
        self.foot_ref_dot = jnp.zeros((n_env, 3*config.n_contact))

        self.grf = jnp.zeros((n_env, 3*config.n_contact))
        
        
    def run(self, x0, input, foot_op,contact):
        """
        Runs one MPC update using the current state, input, and foot positions.
        
        Args:
            x0: Current system state vector.
            input: Input 
            foot_op: Flattened current foot positions vector.
        
        Returns:
            A tuple (X, U, V) representing the computed state trajectory, control sequence,
            and auxiliary variable trajectory.
        """
        # Update the timer state for the gait reference.
        
        self.contact , self.contact_time = self._timer_run(self.config.duty_factor,self.config.step_freq,self.contact_time,1/self.mpc_frequency)
       
        # Generate reference trajectory and additional MPC parameters.
        
        reference, parameter, self.liftoff, foot_ref_dot = self._ref_gen(
            t_timer = self.contact_time.copy(),
            x = x0,
            foot = foot_op,
            input = input,
            contact = contact,
            liftoff = self.liftoff
        )
        
        self.foot_ref = parameter[:,0,4:]
        self.foot_ref_dot = foot_ref_dot[:,0,:]
        
        # Execute the MPC optimization (work function).
       
        X, U, V = self._solve(
            reference,
            parameter,
            jax.tree_util.tree_map(lambda w: jnp.tile(w, (self.n_env, 1, 1)), self.config.W),
            x0,
            self.batch_X0,
            self.batch_U0,
            self.batch_V0
            )
        
        # Warm-start for the next call: shift trajectories forward.
        self.batch_X0 = jnp.concatenate([X[:,self.shift:,:], jnp.tile(X[:,-1:,:], (self.shift, 1))],axis = 1)
        self.batch_U0 = jnp.concatenate([U[:,self.shift:,:], jnp.tile(U[:,-1:,:], (self.shift, 1))],axis = 1)
        self.batch_V0 = jnp.concatenate([V[:,self.shift:,:], jnp.tile(V[:,-1:,:], (self.shift, 1))],axis = 1)
        
        self.grf = U[:,0,:]
        
        return 0

    
    def whole_body_run(self,qpos,qvel):
        return self._whole_body_interface(qpos,qvel,self.grf,self.foot_ref,self.foot_ref_dot,self.contact)
    
    
    def reset(self):
        """
        Resets the MPC controller state."
        """
        self.contact_time = jnp.tile(self.config.timer_t, (self.n_env, 1))
        self.liftoff = jnp.zeros((self.n_env, 3*self.config.n_contact))
        U0 = jnp.tile(self.config.u_ref, (self.config.N, 1))
        X0 = jnp.tile(self.initial_state, (self.config.N + 1, 1))
        V0 = jnp.zeros((self.config.N + 1, self.config.n))
        self.batch_U0 = jnp.tile(U0, (self.n_env, 1, 1))
        self.batch_X0 = jnp.tile(X0, (self.n_env, 1, 1))
        self.batch_V0 = jnp.tile(V0, (self.n_env, 1, 1))
        print("MPC Controller Reset")
        return
