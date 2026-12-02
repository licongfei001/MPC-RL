"""Joint parameters shared by Isaac Lab training and native MuJoCo deployment."""

import mujoco


GO2_JOINT_NAMES = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                   for joint in ("hip", "thigh", "calf")]


def go2_joint_armature(model_path):
    """Use the MPC's Go2 MJCF as the source of the 12 rotor inertias."""
    model = mujoco.MjModel.from_xml_path(str(model_path))
    return {name: float(model.dof_armature[model.joint(name).dofadr[0]]) for name in GO2_JOINT_NAMES}


def joint_velocity_effort(torque, joint_vel_ref, joint_vel):
    """Add joint velocity tracking before the DC motor clips the effort."""
    return torque + 3.0 * (joint_vel_ref - joint_vel)
