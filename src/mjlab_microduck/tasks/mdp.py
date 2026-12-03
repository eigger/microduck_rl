"""MDP functions for microduck tasks"""

import math
import os
from dataclasses import dataclass as _dataclass

import numpy as np
import torch
from typing import TYPE_CHECKING, Optional
import mujoco

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.reward_manager import RewardManager as _RewardManager
from mjlab.entity import Entity
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp import observations as _velocity_obs
from mjlab.managers.command_manager import CommandTerm
from mjlab.managers import CommandTermCfg, RewardTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import matrix_from_quat, wrap_to_pi, quat_apply, quat_apply_inverse, quat_from_angle_axis
from rsl_rl.algorithms.ppo import PPO as _PPO

# ---------------------------------------------------------------------------
# Patch 1: RewardManager.compute — sanitize NaN rewards before they enter the
# PPO buffer.  mjlab computes rewards BEFORE resetting environments, so any
# reward term operating on a NaN physics state returns NaN.  That NaN
# propagates: NaN reward → NaN advantage → NaN loss → NaN gradient →
# NaN/negative std → crash in torch.normal on the next mini-batch.
# ---------------------------------------------------------------------------
_orig_reward_compute = _RewardManager.compute

def _nan_safe_reward_compute(self, dt: float) -> torch.Tensor:
    result = _orig_reward_compute(self, dt)
    # _episode_sums is updated inside compute() before nan_to_num can act.
    # Sanitize in-place so per-term metrics don't show NaN.
    for key in self._episode_sums:
        torch.nan_to_num_(self._episode_sums[key], nan=0.0)
    return torch.nan_to_num(result, nan=0.0)

_RewardManager.compute = _nan_safe_reward_compute

# ---------------------------------------------------------------------------
# Patch 2: PPO.compute_returns — sanitize advantages before normalization.
# At a sudden curriculum step (e.g. reward weight ×2.5) the value function is
# badly wrong: all TD errors shift by the same amount, std(advantages) → tiny,
# and (A − mean) / (std + 1e-8) → huge.  That blows up the gradient for std,
# which the optimizer then pushes below zero.  Zeroing NaN/Inf advantages
# before normalization keeps them in a safe range.
# ---------------------------------------------------------------------------
_orig_compute_returns = _PPO.compute_returns

def _safe_compute_returns(self, obs) -> None:
    _orig_compute_returns(self, obs)
    st = self.storage
    torch.nan_to_num_(st.advantages, nan=0.0, posinf=0.0, neginf=0.0)
    torch.nan_to_num_(st.returns,    nan=0.0, posinf=0.0, neginf=0.0)

_PPO.compute_returns = _safe_compute_returns

# Patch 3 (ActorCritic._update_distribution std-clamp) was REMOVED in the mjlab
# 1.3.0 migration: rsl_rl 5.0.1 refactored the policy (no ActorCritic class; the
# distribution now lives in rsl_rl.modules.distribution). It was a defensive
# band-aid against std going negative/NaN (microban runs fine without it). If
# std-blowup recurs under 1.3.0, reinstate it against the new GaussianDistribution.

print("[mdp] Patches 1-2 active: NaN-safe reward/advantage")

# ---------------------------------------------------------------------------
# Patch 4: exporter_utils.get_base_metadata — the new microduck model has
# passive joints (jaw linkage closed via equality constraints) that are part
# of the articulation but have no XML actuator.  The upstream exporter
# iterates robot.joint_names (16) and indexes joint_name_to_ctrl_id (14),
# crashing with KeyError on passive_*.  Filter passive joints out of the
# exported metadata so policies stay consistent with the 14-dim action space.
# ---------------------------------------------------------------------------
from mjlab.rl import exporter_utils as _exporter_utils  # noqa: E402
from mjlab.envs.mdp.actions import JointPositionAction as _JointAction  # noqa: E402

def _get_base_metadata_no_passive(env, run_path):
    robot = env.scene["robot"]
    joint_action = env.action_manager.get_term("joint_pos")
    assert isinstance(joint_action, _JointAction)
    full_names = list(robot.joint_names)
    keep_idx = [i for i, n in enumerate(full_names) if not n.startswith("passive_")]
    joint_names = [full_names[i] for i in keep_idx]
    joint_name_to_ctrl_id = {a.target.split("/")[-1]: a.id for a in robot.spec.actuators}
    ctrl_ids = [joint_name_to_ctrl_id[n] for n in joint_names]
    stiffness = env.sim.mj_model.actuator_gainprm[ctrl_ids, 0]
    damping = -env.sim.mj_model.actuator_biasprm[ctrl_ids, 2]
    default_jp = robot.data.default_joint_pos[0].cpu().tolist()
    return {
        "run_path": run_path,
        "joint_names": joint_names,
        "joint_stiffness": stiffness.tolist(),
        "joint_damping": damping.tolist(),
        "default_joint_pos": [default_jp[i] for i in keep_idx],
        "command_names": list(env.command_manager.active_terms),
        "observation_names": env.observation_manager.active_terms["actor"],
        "action_scale": joint_action._scale[0].cpu().tolist()
        if isinstance(joint_action._scale, torch.Tensor)
        else joint_action._scale,
    }

_exporter_utils.get_base_metadata = _get_base_metadata_no_passive
# Also patch the already-imported reference in the velocity task exporter.
try:
    from mjlab.tasks.velocity.rl import exporter as _vel_exporter  # noqa: E402
    if hasattr(_vel_exporter, "get_base_metadata"):
        _vel_exporter.get_base_metadata = _get_base_metadata_no_passive
except Exception:
    pass

print("[mdp] Patch 4 active: ONNX export filters passive_* joints")

# Patch 5: warm start. MjlabOnPolicyRunner.load restores env.common_step_counter
# (and rsl_rl restores the iteration) from the checkpoint so a RESUMED run keeps
# its curricula. A WARM START loads another task's weights into a new task —
# there the restored counter (e.g. 90 000 from a 3750-iter walk) would jump
# every step-based curriculum straight to its final stage (seen 2026-09-09:
# fell_over disabled and all protection costs at full weight in iteration 1).
# With MICRODUCK_WARM_START=1 the counters restart at 0 after loading (weights,
# normalizers and optimizer are kept). Forwarded into HF Jobs by hf_jobs.py.
WARM_START_ENV = "MICRODUCK_WARM_START"

try:
    from mjlab.rl.runner import MjlabOnPolicyRunner as _MjlabRunner  # noqa: E402

    _orig_runner_load = _MjlabRunner.load

    def _load_with_warm_start(self, path, *args, **kwargs):
        infos = _orig_runner_load(self, path, *args, **kwargs)
        if os.environ.get(WARM_START_ENV, "") not in ("", "0"):
            restored = self.env.unwrapped.common_step_counter
            self.env.unwrapped.common_step_counter = 0
            self.current_learning_iteration = 0
            print(
                f"[mdp] Patch 5: WARM START from {path} -- common_step_counter "
                f"{restored} -> 0, iteration -> 0 (curricula restart; weights/normalizer/optimizer kept)"
            )
        return infos

    _MjlabRunner.load = _load_with_warm_start
    print("[mdp] Patch 5 active: MICRODUCK_WARM_START=1 restarts curricula after checkpoint load")
except Exception as _e:  # pragma: no cover
    print(f"[mdp] Patch 5 NOT applied ({_e!r})")

if TYPE_CHECKING:
    from mjlab.viewer.debug_visualizer import DebugVisualizer


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# Name patterns matching the 4 neck/head actuated joints. Used by head_pose
# tracking reward and by UniformPoseCommand asset hookups.
_NECK_JOINT_PATTERNS = [r".*neck_pitch.*", r".*head_pitch.*", r".*head_yaw.*", r".*head_roll.*"]


def _servo_joint_ids(env: "ManagerBasedRlEnv", asset: Entity) -> list:
    """Entity-local indices of the servo (non-``passive_``) joints, cached.

    All joint-index-based reward/event params in this module (``joint_indices``,
    ``target_overrides``, qpos-column math) are written against the canonical
    14-servo layout. On models with extra unactuated joints — backlash hinges,
    roller wheels, the jaw linkage, all named ``passive_*`` — the entity joint
    array is wider and interleaved, so raw indices would select the wrong
    joints. Index through this list to recover the servo-only view; on plain
    models it is the identity.
    """
    cache = env.__dict__.setdefault("_servo_joint_ids_cache", {})
    key = id(asset)
    ids = cache.get(key)
    if ids is None:
        ids, _ = asset.find_joints(r"^(?!passive_).*")
        cache[key] = ids
    return ids


def _env_origin_z(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> torch.Tensor:
    """Terrain height of each env's origin. Every spawn function that writes an
    ABSOLUTE trunk z must add this: on rough terrain (slope pyramids put the
    platform well above z=0) an absolute z of 0.05-0.09 m puts the robot inside
    the terrain → contact explosion → returns/value/std blow up. This is what
    killed the first rough+backlash velstand run (wy8gcaus, 2026-09-10): stable
    until prone spawns switched on at iter 700, then value loss 0.6 → 42 and
    entropy 5 → 33, in lockstep with prone_prob. Flat runs never noticed
    (origin z = 0)."""
    return env.scene.env_origins[env_ids.long(), 2]


def _servo_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_pos[:, _servo_joint_ids(env, asset)]


def _servo_joint_vel(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_vel[:, _servo_joint_ids(env, asset)]


def _servo_default_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.default_joint_pos[:, _servo_joint_ids(env, asset)]


def reset_with_forward_velocity(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    velocity_range: tuple[float, float] = (0.3, 0.8),
    fraction_stages: list[dict] | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Warm-start a fraction of reset environments with a random forward velocity.

    The robot spawns already moving in its body-forward direction, so it first
    discovers what coasting at speed feels like. The fraction decreases over
    training, forcing it to progressively earn that speed from rest.

    Args:
        velocity_range: (min, max) forward speed in m/s.
        fraction_stages: list of {"step": int, "fraction": float} dicts, sorted by step.
            The fraction active at the current training step is used.
            Example: [{"step":0,"fraction":0.8}, {"step":2000*24,"fraction":0.0}]
        asset_cfg: robot entity config.
    """
    if fraction_stages is None:
        fraction_stages = [{"step": 0, "fraction": 0.8}]

    # Determine current fraction from training step
    step = env.common_step_counter
    fraction = fraction_stages[0]["fraction"]
    for stage in fraction_stages:
        if step >= stage["step"]:
            fraction = stage["fraction"]

    if len(env_ids) == 0 or fraction <= 0.0:
        return

    n_warmstart = max(1, int(len(env_ids) * fraction))
    perm = torch.randperm(len(env_ids), device=env.device)[:n_warmstart]
    warmstart_ids = env_ids[perm]

    lo, hi = velocity_range
    vx = lo + torch.rand(n_warmstart, device=env.device) * (hi - lo)

    # Build horizontal forward direction from yaw only — ignoring pitch/roll.
    # IMPORTANT: read quaternion from qpos, NOT from root_link_quat_w.
    # root_link_quat_w reads xquat which requires sim.forward() to be current.
    # After reset_base writes a new yaw to qpos, xquat is still stale (old episode).
    # qpos is updated immediately by write_root_pose, so it's always fresh.
    asset: Entity = env.scene[asset_cfg.name]
    qpos_q_adr = asset.data.indexing.free_joint_q_adr[3:7]  # quat indices in qpos
    q = asset.data.data.qpos[warmstart_ids][:, qpos_q_adr]  # (n, 4) [w, x, y, z]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    forward_world = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], dim=-1)

    velocities = torch.zeros(n_warmstart, 6, device=env.device)
    velocities[:, :3] = vx.unsqueeze(-1) * forward_world

    asset.write_root_link_velocity_to_sim(velocities, env_ids=warmstart_ids)

    # Spin wheels to match forward velocity — prevents instantaneous no-slip braking.
    # Wheel radius = 0.0175 m (measured).
    # All 4 wheels spin at +ω for forward motion (verified by test_wheel_direction.py).
    _WHEEL_RADIUS = 0.0175
    all_wheel_ids, _ = asset.find_joints(r"^passive_.*")

    if all_wheel_ids:
        joint_pos = asset.data.joint_pos[warmstart_ids].clone()
        joint_vel = asset.data.joint_vel[warmstart_ids].clone()
        omega = vx / _WHEEL_RADIUS  # (n,) rad/s, positive = forward
        joint_vel[:, all_wheel_ids] = omega.unsqueeze(-1).expand(-1, len(all_wheel_ids))
        asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=warmstart_ids)


def reset_action_history(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """
    Reset cached action history for environments that are being reset.
    This is critical for action rate and acceleration penalty terms.

    This function should be called in the post_reset callback or at episode termination.

    Args:
        env: The environment
        env_ids: Indices of environments being reset
        asset_cfg: Asset configuration
    """
    if len(env_ids) == 0:
        return

    asset: Entity = env.scene[asset_cfg.name]

    # Reset leg action rate cache
    if hasattr(env, '_prev_leg_actions'):
        # Set to current action (or zero if no action yet)
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            leg_joint_indices = list(range(0, 5)) + list(range(9, 14))
            env._prev_leg_actions[env_ids] = env.action_manager.action[env_ids][:, leg_joint_indices]
        else:
            env._prev_leg_actions[env_ids] = 0.0

    # Reset neck action rate cache
    if hasattr(env, '_prev_neck_actions'):
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            neck_joint_indices = list(range(5, 9))
            env._prev_neck_actions[env_ids] = env.action_manager.action[env_ids][:, neck_joint_indices]
        else:
            env._prev_neck_actions[env_ids] = 0.0

    # Reset leg action acceleration cache
    if hasattr(env, '_prev_leg_actions_for_acc'):
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            leg_joint_indices = list(range(0, 5)) + list(range(9, 14))
            current_action = env.action_manager.action[env_ids][:, leg_joint_indices]
            env._prev_leg_actions_for_acc[env_ids] = current_action
            env._prev_prev_leg_actions_for_acc[env_ids] = current_action
        else:
            env._prev_leg_actions_for_acc[env_ids] = 0.0
            env._prev_prev_leg_actions_for_acc[env_ids] = 0.0

    # Reset neck action acceleration cache
    if hasattr(env, '_prev_neck_actions_for_acc'):
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            neck_joint_indices = list(range(5, 9))
            current_action = env.action_manager.action[env_ids][:, neck_joint_indices]
            env._prev_neck_actions_for_acc[env_ids] = current_action
            env._prev_prev_neck_actions_for_acc[env_ids] = current_action
        else:
            env._prev_neck_actions_for_acc[env_ids] = 0.0
            env._prev_prev_neck_actions_for_acc[env_ids] = 0.0

    # Reset joint velocity cache for joint accelerations
    if hasattr(asset.data, '_prev_joint_vel'):
        # Get current joint velocities for reset environments
        joint_vel = asset.data.joint_vel[env_ids, :][:, asset_cfg.joint_ids]
        asset.data._prev_joint_vel[env_ids] = joint_vel

    # Reset contact frequency tracking
    if hasattr(env, '_contact_change_count'):
        env._contact_change_count[env_ids] = 0.0
    if hasattr(env, '_contact_change_timer'):
        env._contact_change_timer[env_ids] = 0.0
    if hasattr(env, '_prev_contacts_for_freq'):
        if "feet_ground_contact" in env.scene.sensors:
            contacts = env.scene.sensors["feet_ground_contact"].data.found[env_ids, :2]
            env._prev_contacts_for_freq[env_ids] = contacts

    # Reset foot force smoothness tracking
    if hasattr(env, '_prev_foot_forces'):
        if "feet_ground_contact" in env.scene.sensors:
            forces = env.scene.sensors["feet_ground_contact"].data.found[env_ids, :2].squeeze(-1)
            env._prev_foot_forces[env_ids] = forces

    # Reset actuator torque rate tracking
    if hasattr(env, '_prev_actuator_forces'):
        env._prev_actuator_forces[env_ids] = asset.data.actuator_force[env_ids].clone()


def joint_accelerations_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize joint accelerations using L2 squared norm.
    Joint accelerations are computed using finite differences of joint velocities.

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,) - sum of squared joint accelerations
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get current joint velocities
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]

    # Get previous joint velocities (stored in asset data)
    # Note: This assumes the environment stores previous joint velocities
    if not hasattr(asset.data, '_prev_joint_vel'):
        # Initialize on first call
        asset.data._prev_joint_vel = joint_vel.clone()
        return torch.zeros(env.num_envs, device=env.device)

    # Compute joint accelerations using finite differences
    dt = env.step_dt
    joint_acc = (joint_vel - asset.data._prev_joint_vel) / dt

    # Store current velocities for next step
    asset.data._prev_joint_vel = joint_vel.clone()

    # Return L2 squared norm
    return torch.sum(torch.square(joint_acc), dim=1)


def leg_action_rate_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize the rate of change of leg actions (action_t - action_{t-1}).
    Leg joints are indices 0-4 and 9-13 (10 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Get leg joint indices
    leg_joint_indices = list(range(0, 5)) + list(range(9, 14))

    # Get current and previous actions for leg joints only
    # Actions are stored in env (assuming the action is available)
    if not hasattr(env, 'action_manager'):
        return torch.zeros(env.num_envs, device=env.device)

    # Get the joint position action
    actions = env.action_manager.action
    if actions.shape[1] < 14:
        return torch.zeros(env.num_envs, device=env.device)

    leg_actions = actions[:, leg_joint_indices]

    if not hasattr(env, '_prev_leg_actions'):
        env._prev_leg_actions = leg_actions.clone()
        return torch.zeros(env.num_envs, device=env.device)

    action_rate = leg_actions - env._prev_leg_actions
    env._prev_leg_actions = leg_actions.clone()

    return torch.sum(torch.square(action_rate), dim=1)


def neck_action_rate_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize the rate of change of neck actions (action_t - action_{t-1}).
    Neck joints are indices 5-8 (4 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Get neck joint indices
    neck_joint_indices = list(range(5, 9))

    # Get current and previous actions for neck joints only
    if not hasattr(env, 'action_manager'):
        return torch.zeros(env.num_envs, device=env.device)

    actions = env.action_manager.action
    if actions.shape[1] < 14:
        return torch.zeros(env.num_envs, device=env.device)

    neck_actions = actions[:, neck_joint_indices]

    if not hasattr(env, '_prev_neck_actions'):
        env._prev_neck_actions = neck_actions.clone()
        return torch.zeros(env.num_envs, device=env.device)

    action_rate = neck_actions - env._prev_neck_actions
    env._prev_neck_actions = neck_actions.clone()

    return torch.sum(torch.square(action_rate), dim=1)


def leg_action_acceleration_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize leg action accelerations (action_t - 2*action_{t-1} + action_{t-2}).
    Leg joints are indices 0-4 and 9-13 (10 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Get leg joint indices
    leg_joint_indices = list(range(0, 5)) + list(range(9, 14))

    if not hasattr(env, 'action_manager'):
        return torch.zeros(env.num_envs, device=env.device)

    actions = env.action_manager.action
    if actions.shape[1] < 14:
        return torch.zeros(env.num_envs, device=env.device)

    leg_actions = actions[:, leg_joint_indices]

    if not hasattr(env, '_prev_leg_actions_for_acc'):
        env._prev_leg_actions_for_acc = leg_actions.clone()
        env._prev_prev_leg_actions_for_acc = leg_actions.clone()
        return torch.zeros(env.num_envs, device=env.device)

    action_acc = leg_actions - 2 * env._prev_leg_actions_for_acc + env._prev_prev_leg_actions_for_acc

    env._prev_prev_leg_actions_for_acc = env._prev_leg_actions_for_acc.clone()
    env._prev_leg_actions_for_acc = leg_actions.clone()

    return torch.sum(torch.square(action_acc), dim=1)


def neck_action_acceleration_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize neck action accelerations (action_t - 2*action_{t-1} + action_{t-2}).
    Neck joints are indices 5-8 (4 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Get neck joint indices
    neck_joint_indices = list(range(5, 9))

    if not hasattr(env, 'action_manager'):
        return torch.zeros(env.num_envs, device=env.device)

    actions = env.action_manager.action
    if actions.shape[1] < 14:
        return torch.zeros(env.num_envs, device=env.device)

    neck_actions = actions[:, neck_joint_indices]

    if not hasattr(env, '_prev_neck_actions_for_acc'):
        env._prev_neck_actions_for_acc = neck_actions.clone()
        env._prev_prev_neck_actions_for_acc = neck_actions.clone()
        return torch.zeros(env.num_envs, device=env.device)

    action_acc = neck_actions - 2 * env._prev_neck_actions_for_acc + env._prev_prev_neck_actions_for_acc

    env._prev_prev_neck_actions_for_acc = env._prev_neck_actions_for_acc.clone()
    env._prev_neck_actions_for_acc = neck_actions.clone()

    return torch.sum(torch.square(action_acc), dim=1)


def _fallen_mask(
    env: ManagerBasedRlEnv,
    asset,
    gate_z_below: float,
    gate_tilt_above_deg: float,
) -> torch.Tensor:
    """Per-env float mask: 1.0 where the robot counts as FALLEN — trunk height
    below `gate_z_below` OR tilt beyond `gate_tilt_above_deg`. Used to gate the
    recovery rewards so they only steer while actually fallen and contribute
    exactly zero during clean walking (no walk tax / bounce farming)."""
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    # cos(tilt) = R22 = 1 - 2(qx² + qy²)
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    fallen = (z < gate_z_below) | (cos_tilt < math.cos(math.radians(gate_tilt_above_deg)))
    return fallen.float()


def feet_air_time_upright(
    env: ManagerBasedRlEnv,
    gate_tilt_above_deg: float = 40.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    **air_time_kwargs,
) -> torch.Tensor:
    """velocity template feet_air_time, zeroed while FALLEN (tilt > gate).

    velstand: a robot lying on its trunk can still tap its feet rhythmically
    through the air-time window — the observed "lies there shaking a leg"
    exploit. Air time is only meaningful upright.
    """
    from mjlab.tasks.velocity.mdp import feet_air_time as _template_air_time
    reward = _template_air_time(env, **air_time_kwargs)
    asset: Entity = env.scene[asset_cfg.name]
    upright = 1.0 - _fallen_mask(env, asset, 0.0, gate_tilt_above_deg)
    return reward * upright


def upright_progress(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Potential-based upright shaping: Δcos(tilt) per step.

    Pays for PROGRESS toward upright, charges for progress toward fallen, and
    pays exactly ZERO for holding any pose — so no state can farm it (the gated
    state-reward it replaces was farmed from sitting, lying flat, and a
    head-tripod lean across three velstand runs). Potential-based shaping is
    policy-invariant (Ng et al.): it accelerates learning of recovery without
    creating new optima. A full prone→stand recovery collects Δ≈+1 total
    (× weight); a fall costs the same on the way down.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    cos_tilt = torch.nan_to_num(
        1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), nan=1.0
    )
    if not hasattr(env, "_upright_potential_prev"):
        env._upright_potential_prev = cos_tilt.clone()
    # Freshly reset envs: no spurious delta from the previous episode's pose.
    fresh = env.episode_length_buf <= 1
    env._upright_potential_prev[fresh] = cos_tilt[fresh]
    delta = cos_tilt - env._upright_potential_prev
    env._upright_potential_prev = cos_tilt.clone()
    return delta


def height_progress(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ceiling: float = 0.115,
) -> torch.Tensor:
    """Potential-based height shaping: Δ min(trunk z, ceiling) per step.

    The z-axis companion to ``upright_progress`` (velstand crouch-endpoint
    lesson): the last mile of a recovery — extending the knees out of a deep
    crouch — is mostly a HEIGHT change at modest tilt, exactly where the
    Gaussian upright/pose rewards are flat and Δcos(tilt) is tiny. Rising pays,
    falling charges, holding pays zero, so gait bobbing nets zero and nothing
    can farm it. Capped at ``ceiling`` (just below full-stand trunk z ≈ 0.117)
    so hopping above stance height pays nothing extra.
    """
    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    pot = torch.clamp(z, max=ceiling)
    if not hasattr(env, "_height_potential_prev"):
        env._height_potential_prev = pot.clone()
    fresh = env.episode_length_buf <= 1
    env._height_potential_prev[fresh] = pot[fresh]
    delta = pot - env._height_potential_prev
    env._height_potential_prev = pot.clone()
    return delta


def fallen_state_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_tilt_above_deg: float = 40.0,
    release_tilt_below_deg: float | None = None,
    release_z_above: float | None = None,
) -> torch.Tensor:
    """1.0 while FALLEN (weight it negative): a flat per-step tax on staying
    down. Without it, lying still is ~0/step while attempting recovery costs
    action-rate/torque penalties — waiting for the fallen_too_long recycle was
    the rational policy. (Penalties on bad states are safe; it's POSITIVE
    rewards gated on bad states that get farmed.)

    With ``release_*`` set, the tax has HYSTERESIS (velstand crouch-endpoint
    lesson): a fall arms it and it keeps paying until the robot is genuinely
    up (tilt < release_tilt AND z > release_z), not merely under the arming
    gate. Without it, a crouch just below the 40° gate is a zero-cost rest
    state — recoveries learned to park there instead of finishing the stand.
    Arms only on a genuine fall, so gait-cycle tilt wobble is never taxed."""
    asset: Entity = env.scene[asset_cfg.name]
    fallen = _fallen_mask(env, asset, 0.0, gate_tilt_above_deg).bool()
    if release_tilt_below_deg is None:
        return fallen.float()
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    up = cos_tilt > math.cos(math.radians(release_tilt_below_deg))
    if release_z_above is not None:
        up &= z > release_z_above
    if not hasattr(env, "_fallen_tax_armed"):
        env._fallen_tax_armed = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    fresh = env.episode_length_buf <= 1
    env._fallen_tax_armed[fresh] = False
    env._fallen_tax_armed |= fallen
    env._fallen_tax_armed &= ~up
    return env._fallen_tax_armed.float()


def recovery_success(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    fallen_tilt_deg: float = 40.0,
    min_fallen_s: float = 0.5,
    up_tilt_deg: float = 25.0,
    up_z: float = 0.105,
) -> torch.Tensor:
    """One-shot bounty on a COMPLETED recovery: fires on the frame where an env
    that has been fallen (tilt > fallen_tilt for ≥ min_fallen_s) becomes
    genuinely upright (tilt < up_tilt AND trunk z > up_z). Hysteresis: re-arms
    only by being fallen again, so oscillating around the gate pays nothing.
    Gives the sparse-but-strong endpoint gradient the dense gated terms lack.
    """
    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    fallen = cos_tilt < math.cos(math.radians(fallen_tilt_deg))
    up = (cos_tilt > math.cos(math.radians(up_tilt_deg))) & (z > up_z)
    if not hasattr(env, "_recovery_fallen_s"):
        env._recovery_fallen_s = torch.zeros(env.num_envs, device=env.device)
        env._recovery_armed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    fresh = env.episode_length_buf <= 1
    env._recovery_fallen_s[fresh] = 0.0
    env._recovery_armed[fresh] = False
    env._recovery_fallen_s = torch.where(
        fallen, env._recovery_fallen_s + env.step_dt, torch.zeros_like(env._recovery_fallen_s)
    )
    env._recovery_armed |= env._recovery_fallen_s >= min_fallen_s
    fired = env._recovery_armed & up
    env._recovery_armed &= ~fired
    return fired.float()


# ── VelStand / protective fall: servo-protection costs ────────────────────────
# What breaks an XL330 (plastic gear train, ~288:1): (1) a limb back-driven
# fast by an impact — even torque-off, the rotor inertia reflected through
# 288² makes the gears see the spike, so joint ACCELERATION at contact is the
# damage proxy; (2) stall — a limb pinned under the body while the servo pushes
# at max torque strips teeth / overheats; (3) the housing itself striking the
# floor. All three costs below return >= 0 (mjlab-style) → NEGATIVE weight, and
# are ~0 during clean walking, so they price only falls and bad recoveries.


def servo_stall_penalty(
    env: ManagerBasedRlEnv,
    torque_thresh: float = 0.4,
    vel_thresh: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Number of servos pushing hard against something that does not move.

    A servo is "stalled" when |actuator torque| > ``torque_thresh`` (N·m) AND
    |joint velocity| < ``vel_thresh`` (rad/s). BAM's voltage-bounded torque
    saturates at vin·kt/R ≈ 0.85–1.07 N·m over the trained vin range; a
    quasi-static stand loads the knees at a few 1e-2 N·m, so 0.4 fires only
    when the servo is genuinely fighting a pin/jam. Returns the per-step count
    (>= 0) — weight it negatively.
    """
    asset: Entity = env.scene[asset_cfg.name]
    torque = torch.nan_to_num(asset.data.actuator_force, nan=0.0)
    vel = torch.nan_to_num(_servo_joint_vel(env, asset), nan=0.0)
    stalled = (torque.abs() > torque_thresh) & (vel.abs() < vel_thresh)
    return stalled.float().sum(dim=1)


def servo_acc_spike_penalty(
    env: ManagerBasedRlEnv,
    acc_thresh: float = 300.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Sum over servos of ReLU(|joint accel| - acc_thresh), accel by finite
    difference of joint velocity at the control rate.

    Impact back-driving is what loads the gear train (reflected rotor inertia);
    a CPU baseline of pushed falls peaks at 450–550 rad/s² on the servo joints
    in EVERY strategy (hold / partial limp / torque-off), so the policy's lever
    is how and where it lands. State lives on the env; the reset step is zeroed
    so a new episode's first frame cannot bill the previous episode's velocity.
    Returns >= 0 (rad/s² above threshold) — weight it negatively.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vel = torch.nan_to_num(_servo_joint_vel(env, asset), nan=0.0)
    prev = getattr(env, "_servo_acc_prev_vel", None)
    if prev is None or prev.shape != vel.shape:
        prev = vel.detach().clone()
    acc = (vel - prev) / env.step_dt
    if hasattr(env, "episode_length_buf"):
        reset_mask = (env.episode_length_buf <= 1).unsqueeze(1)
        acc = torch.where(reset_mask, torch.zeros_like(acc), acc)
    env._servo_acc_prev_vel = vel.detach().clone()
    return torch.clamp(acc.abs() - acc_thresh, min=0.0).sum(dim=1)


def _fallen_scale(env: ManagerBasedRlEnv, asset: Entity, fallen_scale: float, gate_tilt_above_deg: float) -> torch.Tensor:
    fallen = _fallen_mask(env, asset, 0.0, gate_tilt_above_deg).bool()
    return torch.where(fallen, torch.full_like(fallen, fallen_scale, dtype=torch.float), torch.ones(fallen.shape, device=env.device))


def action_rate_l2_fallen_scaled(
    env: ManagerBasedRlEnv,
    fallen_scale: float = 0.1,
    gate_tilt_above_deg: float = 40.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """mjlab action_rate_l2, multiplied by ``fallen_scale`` while tilt > gate.

    Protective-fall velstand run 1 (2026-09-09) lesson: warm-starting from the
    deployed walk pins action_rate at its final weight (-1.0, the largest cost in
    the stack, -1.5..-2/step) from step 0. Against a flat -0.5 fallen tax, any
    get-up attempt then costs more than lying still — the attempt-tax freeze:
    0 recoveries in 800 iters, fallen action rate 1/5 of upright. The walk needs
    its full smoothness tax; the fallen robot needs to be allowed to try. Returns
    >= 0 → negative weight, same as action_rate_l2.
    """
    asset: Entity = env.scene[asset_cfg.name]
    base = torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)
    return base * _fallen_scale(env, asset, fallen_scale, gate_tilt_above_deg)


def joint_torque_rate_l2_fallen_scaled(
    env: ManagerBasedRlEnv,
    fallen_scale: float = 0.1,
    gate_tilt_above_deg: float = 40.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """joint_torque_rate_l2 × ``fallen_scale`` while fallen (see action_rate_l2_fallen_scaled)."""
    asset: Entity = env.scene[asset_cfg.name]
    return joint_torque_rate_l2(env, asset_cfg) * _fallen_scale(env, asset, fallen_scale, gate_tilt_above_deg)


def body_upright_linear(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_z_below: float | None = None,
    gate_tilt_above_deg: float = 40.0,
) -> torch.Tensor:
    """Linear reward for body uprightness — provides gradient at every tilt angle.

    Returns +1 when fully upright, 0 when horizontal (prone/supine), -1 when inverted.
    Unlike flat_orientation (Gaussian), this has non-zero gradient everywhere, so the
    robot always has a signal to rotate toward upright even when starting from prone.

    Computed as the z-component of the body's local Z-axis expressed in world frame,
    which equals R[2,2] = 1 - 2*(qx² + qy²) for quaternion [w, x, y, z].
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w  # (N, 4): [w, x, y, z]
    qx = quat[:, 1]
    qy = quat[:, 2]
    reward = 1.0 - 2.0 * (qx * qx + qy * qy)
    if gate_z_below is not None:
        # Recovery-gated variant (velstand): active only while fallen, exactly
        # zero during clean walking so it can't dilute the tracking rewards.
        reward = reward * _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg)
    return reward


def body_upright_gaussian(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.1,
) -> torch.Tensor:
    """Gaussian reward on tilt magnitude — sharp pull toward fully vertical.

    Complements ``body_upright_linear`` (which is ``cos(tilt)`` and whose
    gradient ``sin(tilt)`` *vanishes* at the target). This Gaussian's
    gradient is non-zero near vertical and tapers as you move away, so it
    creates a strong differential pull in the regime where the linear
    version is weakest.

    Uses ``2*(qx² + qy²) = 1 - cos(tilt) ≈ tilt²/2`` as a tilt-squared
    proxy and applies ``exp(-tilt²/std²)``. Default std=0.1 rad ≈ 5.7°.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    tilt_sq = 2.0 * (qx * qx + qy * qy)  # ≈ 1 − cos(tilt); small-angle: tilt²/2
    return torch.exp(-tilt_sq / (std * std))


def upright_gaussian_at_height(
    env: ManagerBasedRlEnv,
    std: float,
    height_low: float,
    height_high: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``body_upright_gaussian`` weighted by smoothstep on trunk z.

    Full Gaussian-upright reward when ``z >= height_high``, zero when
    ``z <= height_low``, smoothstep in between. Use this when the upright
    incentive should only apply at the target standing height — otherwise
    the policy can find a "crouch low and vertical" local optimum that
    collects upright reward without ever rising.
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    tilt_sq = 2.0 * (qx * qx + qy * qy)
    upright_g = torch.exp(-tilt_sq / (std * std))
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return upright_g * smooth


def body_ang_vel_at_height(
    env: ManagerBasedRlEnv,
    height_low: float,
    height_high: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    tilt_full_deg: float | None = None,
    tilt_zero_deg: float = 45.0,
) -> torch.Tensor:
    """Trunk ``sum(ω_xy²)`` penalty gated by trunk z (and optionally tilt).

    Height-gated arrival damper: zero below ``height_low`` (ground recovery —
    flips/rolls need large trunk rotation and must stay free), full above
    ``height_high``. Same formula as mjlab's body_angular_velocity_penalty
    (world-frame ω_xy, z-rotation free) but returns the gated POSITIVE cost;
    use a negative weight.

    ``tilt_full_deg`` (optional but STRONGLY recommended): additionally gate
    by tilt — full cost only when tilt ≤ tilt_full_deg, zero when
    ≥ tilt_zero_deg, smoothstep between. LESSON (2026-07 run that broke
    front-recovery): with a height gate alone, the final straighten of a
    bent-over rise (tilt 60°→0 happening INSIDE the z gate) is itself a
    large trunk rotation — taxing it builds a reward wall right before the
    finish, and the policy parks bent-over below the gate instead. With the
    tilt gate, the approach TO vertical is free; only residual wobble
    AROUND vertical (the overshoot→tip→retry oscillation) is damped.
    """
    asset = env.scene[asset_cfg.name]
    ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :].squeeze(1)
    cost = torch.sum(torch.square(ang_vel[:, :2]), dim=1)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    if tilt_full_deg is not None:
        quat = asset.data.root_link_quat_w
        cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
        s = torch.clamp(
            (tilt_zero_deg - tilt_deg) / max(tilt_zero_deg - tilt_full_deg, 1e-6),
            0.0,
            1.0,
        )
        gate = gate * (s * s * (3.0 - 2.0 * s))
    return cost * gate


def standing_composite_score(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_std: float,
    upright_std: float,
    pose_std: float,
    joint_indices: list,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Smooth multiplicative goal-state score (product of three Gaussians).

    Returns ``height_score * upright_score * pose_score``, each ∈ [0, 1].
    Because the factors *multiply*, a deficiency in any one term collapses
    the whole reward — the policy can't claim 80% of this by being perfect
    on 2-of-3. Gradient is non-zero everywhere, so the score works during
    the rise (not just at the goal like a binary bonus would).

    Use to break Nash-equilibrium compromises (e.g., a "lean trunk at the
    right height" basin that satisfies the additive rewards' partial sums).
    """
    asset = env.scene[asset_cfg.name]

    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    height_score = torch.exp(-((z - target_height) / height_std) ** 2)

    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    tilt_sq = 2.0 * (qx * qx + qy * qy)
    upright_score = torch.exp(-tilt_sq / (upright_std * upright_std))

    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    pose_err_sq = ((joint_pos - target) ** 2).mean(dim=-1)
    pose_score = torch.exp(-pose_err_sq / (pose_std * pose_std))

    return height_score * upright_score * pose_score


def standing_success_bonus(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_tol: float,
    upright_threshold: float,
    pose_tol: float,
    joint_indices: list,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Binary bonus: 1.0 iff height, uprightness AND pose are all within tol.

    Creates a discrete goal-state attractor that gradient-based pose/upright/
    height rewards can't fully match by themselves. Surrounding compromises
    (lean trunk to balance head-forward CoM, park 1cm short of target z,
    etc.) collect partial gradient credit but ZERO bonus — the bonus is
    available only at the true goal state, so it changes the policy's
    relative preference once the rest of the rewards have brought it close.
    """
    asset = env.scene[asset_cfg.name]

    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    height_ok = (z - target_height).abs() <= height_tol

    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    upright = 1.0 - 2.0 * (qx * qx + qy * qy)
    upright_ok = upright >= upright_threshold

    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    pose_err = (joint_pos - target).abs().max(dim=-1).values  # tightest joint
    pose_ok = pose_err <= pose_tol

    return (height_ok & upright_ok & pose_ok).float()


def com_upward_velocity(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_height: float = 0.08,
    gate_z_below: float | None = None,
    gate_tilt_above_deg: float = 40.0,
    max_vz: float | None = None,
) -> torch.Tensor:
    """Reward upward CoM velocity to incentivize dynamic standup motion.

    Gated by height: only active while the CoM is below `max_height` (the
    standing target). Once standing, the reward is zero so the robot has no
    incentive to keep squatting to farm upward-velocity reward.

    ``max_vz`` (optional): cap the rewarded velocity. Uncapped, the reward is
    proportional to vz, which pays MORE per step for an explosive launch —
    a violent-rise incentive. With a cap, any rise ≥ max_vz earns the same,
    so the gentlest rise that reaches the cap is optimal (the |a_z| penalty
    then picks the smooth one). The bootstrap property is preserved: any
    upward motion still pays immediately.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # nan_to_num: MuJoCo can produce NaN on contact instability; treat as z=0
    com_z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    below_target = (com_z < max_height).float()
    reward = torch.clamp(vz, min=0.0, max=max_vz) * below_target
    if gate_z_below is not None:
        # Recovery-gated (velstand): without the gate this pays for dip-and-rise
        # during gait whenever the trunk crosses max_height → bounce incentive.
        reward = reward * _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg)
    return reward


def fallen_too_long(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_z_below: float = 0.10,
    gate_tilt_above_deg: float = 40.0,
    max_duration_s: float = 5.0,
) -> torch.Tensor:
    """Terminate envs that have been continuously FALLEN for `max_duration_s`.

    For envs that mix walking with fall recovery (velstand): the fell_over
    termination gets disabled by curriculum so the policy can attempt recovery,
    but without a backstop a failed recovery farms recovery-reward for the whole
    20 s episode, starving the walk of data (audit: ~25% walking share). This
    gives every fall a fair recovery window, then recycles the env.
    """
    asset: Entity = env.scene[asset_cfg.name]
    fallen = _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg).bool()
    if not hasattr(env, "_fallen_timer_s"):
        env._fallen_timer_s = torch.zeros(env.num_envs, device=env.device)
    # Freshly reset envs start with a clean timer.
    env._fallen_timer_s[env.episode_length_buf <= 1] = 0.0
    env._fallen_timer_s = torch.where(
        fallen, env._fallen_timer_s + env.step_dt, torch.zeros_like(env._fallen_timer_s)
    )
    return env._fallen_timer_s >= max_duration_s


def robot_state_is_nan(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    sensor_names: tuple[str, ...] = (),
) -> torch.Tensor:
    """Terminate environments where MuJoCo produced NaN joint positions.

    MuJoCo's contact solver can overflow to NaN under extreme penetration or
    impulse (e.g. robot landing at high velocity). A NaN simulation state
    propagates into observations, corrupting the policy network weights.

    Terminating immediately resets the environment before the cascade spreads:
    - The observation returned to the runner is from the valid reset state.
    - NaN rewards are avoided on subsequent steps.

    Note: the reward at THIS terminal step may still be NaN from the simulation;
    mjlab computes rewards before resetting (see manager_based_rl_env.py step()).
    Our custom reward functions guard against NaN internally with nan_to_num,
    but standard mjlab rewards can still be NaN here. One NaN reward is
    tolerable because done=True prevents it propagating backward through GAE.

    Couvre TOUT l'état physique, pas seulement joint_pos : la divergence du
    contact fait souvent exploser le FREE-JOINT de base (position/orientation/
    vitesse) ou les ROUES passives, pas les joints actionnés. Ces quantités
    alimentent des termes d'obs critic (base_lin_vel, base_ang_vel,
    projected_gravity, wheel_vel) ; si on ne les surveille pas, l'env ne se
    reset pas et le NaN atteint l'obs → le check_nan de rsl_rl tue tout
    l'entraînement. On teste la non-finitude (NaN ET inf, l'inf devenant NaN en
    aval lors de la normalisation de projected_gravity).
    """
    asset: Entity = env.scene[asset_cfg.name]
    d = asset.data
    bad = ~torch.isfinite(d.joint_pos).all(dim=1)
    bad |= ~torch.isfinite(d.joint_vel).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_pos_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_quat_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_lin_vel_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_ang_vel_w).all(dim=1)

    # Contact FORCES can blow up a step before qpos/qvel do: MuJoCo resolves a
    # degenerate contact into an inf/NaN impulse while the integrated state is
    # still finite. That force feeds the critic-only `foot_contact_forces` obs
    # (sign(F)*log1p(|F|)), which the state checks above do NOT cover — so the
    # env was not reset and the NaN reached the runner's check_nan, killing the
    # whole run (crash 2026-08-21, Velocity2-Rough-Backlash with hfield slopes).
    for name in sensor_names:
        if name not in env.scene.sensors:
            continue
        force = getattr(env.scene.sensors[name].data, "force", None)
        if force is not None:
            bad |= ~torch.isfinite(force).flatten(start_dim=1).all(dim=1)
    return bad


def root_height_below(
    env: ManagerBasedRlEnv,
    min_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terminate when the trunk drops below ``min_height`` in world z.

    Utilisé par roller_slope comme « tombé dans le vide » : le terrain a un
    plat de sortie au bas de la rampe, donc une descente normale ne passe
    jamais sous le niveau du plat de sortie le plus bas. Choisir min_height
    en dessous de ce niveau => la terminaison ne se déclenche que si le robot
    quitte le solide et chute dans le vide. Indépendant de la géométrie exacte
    de la rampe (longueur/pente).
    """
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.root_link_pos_w[:, 2] < min_height


def descent_speed_reward(
    env: ManagerBasedRlEnv,
    cap: float = 0.8,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Récompense la vitesse d'avance vers le BAS de la pente (monde +x).

    La rampe descend en +x, donc la vitesse linéaire monde en x mesure la
    progression de descente. Plafonnée à ``cap`` m/s : encourage à se laisser
    glisser sans pousser à dévaler de plus en plus vite. Nulle si le robot
    recule/remonte (vx < 0). Sans cette récompense, l'optimum est de rester
    immobile et droit (le robot « freine » au lieu de glisser). NaN-safe.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vx = torch.nan_to_num(
        asset.data.root_link_lin_vel_w[:, 0], nan=0.0, posinf=0.0, neginf=0.0
    )
    return torch.clamp(vx, min=0.0, max=cap)


def reset_rolling_entry(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    speed_range: tuple = (0.25, 0.45),
    wheel_radius: float = 0.0175,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Départ en ROULEMENT sans glissement (élan aux roues).

    Tire une vitesse d'avance v par env ; met la vitesse LINÉAIRE de base (x
    monde) = v ET la vitesse de ROTATION des 4 roues passives = v / r, donc
    ω·r = v => zéro glissement au contact. Évite l'à-coup de l'ancienne poussée
    base-seule (base qui bouge, roues immobiles = patinage brutal au 1er pas).
    À exécuter APRÈS reset_base (qui pose la base ; ne plus lui donner de
    velocity_range).
    """
    asset: Entity = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = int(env_ids.shape[0])
    lo, hi = speed_range
    v = torch.rand(n, device=env.device) * (hi - lo) + lo  # (n,) vitesse avant

    # Vitesse de base (monde) : uniquement +x.
    root_vel = torch.zeros(n, 6, device=env.device)
    root_vel[:, 0] = v
    asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

    # Rotation des 4 roues passives = v / r (positif = avant, cf. wheel_speed).
    wheel_ids = []
    for name in ("passive_LF_?wheel", "passive_LR_?wheel", "passive_RF_?wheel", "passive_RR_?wheel"):
        ids, _ = asset.find_joints(name)
        wheel_ids.append(ids[0])
    wheel_ids_t = torch.tensor(wheel_ids, device=env.device)
    omega = (v / wheel_radius).unsqueeze(1).repeat(1, len(wheel_ids))  # (n, 4)
    asset.write_joint_velocity_to_sim(omega, joint_ids=wheel_ids_t, env_ids=env_ids)


def wheel_glide_reward(
    env: ManagerBasedRlEnv,
    cap_speed: float = 0.35,
    wheel_radius: float = 0.0175,
) -> torch.Tensor:
    """Récompense le ROULEMENT des roues vers l'avant (glisse), plafonné.

    Contrairement à descent_speed (vitesse de la BASE, qu'on peut atteindre en
    "courant"/poussant), on récompense la rotation des ROUES passives = vraie
    glisse par roulement. Indépendant de toute commande (la tâche pente a une
    commande nulle : la glisse vient de la gravité). Plafonné à ``cap_speed``
    (m/s de vitesse de roulement) -> AUCUNE incitation à accélérer au-delà ; nul
    si les roues reculent (remontée). NaN-safe.
    """
    asset: Entity = env.scene["robot"]
    lf, _ = asset.find_joints("passive_LF_?wheel")
    lr, _ = asset.find_joints("passive_LR_?wheel")
    rf, _ = asset.find_joints("passive_RF_?wheel")
    rr, _ = asset.find_joints("passive_RR_?wheel")
    vel = asset.data.joint_vel
    # Les 4 roues tournent en positif pour l'avant (cf. wheel_speed_reward).
    omega = (vel[:, lf[0]] + vel[:, lr[0]] + vel[:, rf[0]] + vel[:, rr[0]]) / 4.0
    speed = torch.nan_to_num(omega * wheel_radius, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.clamp(speed, min=0.0, max=cap_speed)


def is_alive(env: ManagerBasedRlEnv) -> torch.Tensor:
    """
    Reward for staying alive (not terminated)

    Args:
        env: The environment

    Returns:
        Reward tensor of shape (num_envs,) - ones for all envs
    """
    return torch.ones(env.num_envs, device=env.device)


def com_height_target(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    target_height_min: float = 0.1,
    target_height_max: float = 0.15,
) -> torch.Tensor:
    """
    Reward for keeping the center of mass within a target height range.
    Returns positive reward when in range, negative penalty when outside.

    Args:
        env: The environment
        asset_cfg: Asset configuration
        target_height_min: Minimum target height for CoM (meters)
        target_height_max: Maximum target height for CoM (meters)

    Returns:
        Reward tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Height above terrain spawn origin (world z minus terrain z).
    # env_origins[:, 2] is 0 for flat ground, so this is safe unconditionally.
    # nan_to_num: MuJoCo can produce NaN on contact instability; treat as z=0
    # so the penalty is finite (small, since 0 is near the target range).
    com_height = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )

    # Reward when in range, penalty when outside
    # Use smooth penalty that increases quadratically with distance from range
    below_min = com_height < target_height_min
    above_max = com_height > target_height_max
    in_range = ~(below_min | above_max)

    # Compute penalties for being outside range
    penalty_below = torch.square(com_height - target_height_min) * below_min.float()
    penalty_above = torch.square(com_height - target_height_max) * above_max.float()

    # Reward: +1 when in range, -squared_distance when outside
    reward = in_range.float() - (penalty_below + penalty_above)

    return reward


def crouch_height_target(
    phase: torch.Tensor,
    height_low: float,
    height_high: float,
    hold_lo: float = 0.375,
    hold_hi: float = 0.625,
) -> torch.Tensor:
    """Cible de hauteur du tronc « en trapèze » le long de la phase [0,1).

    phase ∈ [0, hold_lo)      : descente   height_high -> height_low
    phase ∈ [hold_lo, hold_hi): palier      height_low   (la glisse accroupie)
    phase ∈ [hold_hi, 1.0)    : remontée    height_low  -> height_high

    Args:
        phase: (B,) phase par env, dans [0, 1).
        height_low: hauteur du tronc accroupi (m).
        height_high: hauteur du tronc debout (m).
        hold_lo, hold_hi: bornes du palier bas en fraction de phase.
    Returns:
        (B,) hauteur-cible en mètres.
    """
    descend = phase < hold_lo
    hold = (phase >= hold_lo) & (phase < hold_hi)

    frac_d = phase / hold_lo
    t_descend = height_high + (height_low - height_high) * frac_d

    t_hold = torch.full_like(phase, height_low)

    frac_r = (phase - hold_hi) / (1.0 - hold_hi)
    t_rise = height_low + (height_high - height_low) * frac_r

    return torch.where(descend, t_descend, torch.where(hold, t_hold, t_rise))


def crouch_glide_reward_from_values(
    com_height: torch.Tensor,
    cmd_cos: torch.Tensor,
    cmd_sin: torch.Tensor,
    height_low: float,
    height_high: float,
    hold_lo: float = 0.375,
    hold_hi: float = 0.625,
    std: float = 0.02,
) -> torch.Tensor:
    """Récompense gaussienne du suivi de la cible de hauteur (fonction pure).

    Décode la phase depuis [cos, sin] puis compare la hauteur mesurée à la
    cible-trapèze. Retourne exp(-((h - cible)/std)^2) ∈ (0, 1].
    """
    phase = (torch.atan2(cmd_sin, cmd_cos) / (2 * torch.pi)) % 1.0
    target = crouch_height_target(phase, height_low, height_high, hold_lo, hold_hi)
    return torch.exp(-((com_height - target) / std) ** 2)


def crouch_glide_height_by_phase(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    height_low: float = 0.075,
    height_high: float = 0.11,
    hold_lo: float = 0.375,
    hold_hi: float = 0.625,
    std: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward principale : suit la cible de hauteur du tronc le long de la phase.

    La hauteur du CoM est calculée comme dans `com_height_target` (world z moins
    l'origine du terrain, nan->0). La phase provient de la commande GroundPick.
    """
    asset: Entity = env.scene[asset_cfg.name]
    com_height = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    cmd = env.command_manager.get_command(command_name)
    return crouch_glide_reward_from_values(
        com_height, cmd[:, 0], cmd[:, 1],
        height_low, height_high, hold_lo, hold_hi, std,
    )


def forward_speed_reward(
    env: ManagerBasedRlEnv,
    vel_ref: float = 0.2,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Récompense la vitesse avant du tronc (conserver l'élan / ne pas freiner).

    Indépendante de la commande (la commande porte la phase, pas la vitesse).
    tanh(clamp(vx, 0)/vel_ref) → sature à ~1, ne récompense jamais reculer.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    return torch.tanh(torch.clamp(vx, min=0.0) / vel_ref)


def crouch_pose_blend(
    phase: torch.Tensor,
    descent_end: float,
    hold_end: float,
    rise_end: float,
) -> torch.Tensor:
    """Blend 0..1 le long de la phase [0,1) — 0 = pose debout, 1 = pose accroupie.

    [0, descent_end)      : 0 -> 1  (se baisser)
    [descent_end, hold_end): 1      (bas / accroupi)
    [hold_end, rise_end)  : 1 -> 0  (se lever)
    [rise_end, 1.0)       : 0       (haut / debout, repos)
    """
    b = torch.zeros_like(phase)
    descend = phase < descent_end
    b = torch.where(descend, phase / descent_end, b)
    low = (phase >= descent_end) & (phase < hold_end)
    b = torch.where(low, torch.ones_like(phase), b)
    rise = (phase >= hold_end) & (phase < rise_end)
    b = torch.where(rise, 1.0 - (phase - hold_end) / (rise_end - hold_end), b)
    return b


def _crouch_pose_error(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    crouch_pose: dict,
    descent_end: float,
    hold_end: float,
    rise_end: float,
    stand_pose: Optional[dict] = None,
):
    """(cur, target) joint tensors for the phase-interpolated crouch pose.

    Target interpolates per joint STAND <-> crouch_pose by the 4-segment blend
    b(phase) in [0,1] (0 = standing, 1 = crouch). STAND is `stand_pose` where
    given, else the model DEFAULT (HOME). Joints are resolved BY NAME so the
    passive-wheel interspersing on the roller robot never shifts an index.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0  # (B,)
    blend = crouch_pose_blend(phase, descent_end, hold_end, rise_end)   # (B,) 0..1

    names = list(crouch_pose.keys())
    ids = [int(asset.find_joints([n])[0][0]) for n in names]
    default = asset.data.default_joint_pos[:, ids]                     # (B,k)

    stand = default.clone()                                            # source pose
    if stand_pose:
        for j, n in enumerate(names):
            if n in stand_pose:
                stand[:, j] = stand_pose[n]
    crouch = torch.tensor(
        [crouch_pose[n] for n in names], device=env.device, dtype=default.dtype
    ).unsqueeze(0)                                                     # (1,k)

    target = stand + blend.unsqueeze(-1) * (crouch - stand)           # (B,k)
    cur = asset.data.joint_pos[:, ids]                                # (B,k)
    return cur, target


def crouch_glide_pose_by_phase(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    crouch_pose: Optional[dict] = None,
    stand_pose: Optional[dict] = None,
    std: float = 0.4,
    descent_end: float = 0.10,
    hold_end: float = 0.50,
    rise_end: float = 0.60,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian match to a phase-interpolated joint pose (stand <-> crouch).

    Directive reward: tells the robot the exact joint configuration to be in at
    each phase. Standing back up (target = stand_pose) is rewarded exactly like
    crouching (target = crouch_pose) — symmetric by construction.
    """
    cur, target = _crouch_pose_error(
        env, asset_cfg, command_name, crouch_pose or {},
        descent_end, hold_end, rise_end, stand_pose,
    )
    return torch.exp(-((cur - target) / std) ** 2).mean(dim=-1)


def crouch_glide_pose_l1(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    crouch_pose: Optional[dict] = None,
    stand_pose: Optional[dict] = None,
    descent_end: float = 0.10,
    hold_end: float = 0.50,
    rise_end: float = 0.60,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 bootstrap toward the phase-interpolated crouch pose (negative penalty).

    Constant gradient everywhere — gives the policy a direction to the target
    pose even when the Gaussian above has saturated to ~0 far from it.
    """
    cur, target = _crouch_pose_error(
        env, asset_cfg, command_name, crouch_pose or {},
        descent_end, hold_end, rise_end, stand_pose,
    )
    return -(cur - target).abs().mean(dim=-1)


def crouch_forward_lean(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    target_pitch: float = 0.08,
    std: float = 0.1,
    descent_end: float = 0.10,
    hold_end: float = 0.50,
    rise_end: float = 0.60,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk_base",)),
) -> torch.Tensor:
    """Léger penché AVANT du tronc pendant l'accroupi (gaté par le blend crouch).

    Contre la bascule arrière induite par la flexion rapide des hanches. Proxy de
    pitch = projected_gravity_b[:,0] (positif = vers l'avant, vérifié). La porte
    (blend) vaut 1 pendant descente+bas, 0 debout → ne biaise QUE l'accroupi.
    target_pitch petit = "de très peu".
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0
    gate = crouch_pose_blend(phase, descent_end, hold_end, rise_end)
    lean = asset.data.projected_gravity_b[:, 0]
    return gate * torch.exp(-((lean - target_pitch) ** 2) / std ** 2)


def neck_joint_vel_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize neck joint velocities to keep head stable.
    Neck joints are indices 5-8 (4 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get neck joint indices (neck_pitch, head_pitch, head_yaw, head_roll).
    # Servo view: passive_* joints (backlash, wheels) don't shift the indices.
    neck_joint_indices = list(range(5, 9))
    joint_vel = _servo_joint_vel(env, asset)
    neck_joint_vel = joint_vel[:, neck_joint_indices]

    # Return L2 squared norm of neck joint velocities
    return torch.sum(torch.square(neck_joint_vel), dim=1)


def leg_joint_vel_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize leg joint velocities to encourage smoother, less dynamic motion.
    Leg joints are indices 0-4 and 9-13 (10 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get leg joint indices (left hip-ankle: 0-4, right hip-ankle: 9-13).
    # Servo view: passive_* joints (backlash, wheels) don't shift the indices.
    leg_joint_indices = list(range(0, 5)) + list(range(9, 14))
    joint_vel = _servo_joint_vel(env, asset)
    leg_joint_vel = joint_vel[:, leg_joint_indices]

    # Return L2 squared norm of leg joint velocities
    return torch.sum(torch.square(leg_joint_vel), dim=1)

_NECK_JOINT_CFG = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*(neck|head).*",))
_HIP_PITCH_KNEE_CFG = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*(hip_pitch|knee).*",))
_ROLLER_FEET_SITE_CFG = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))


def feet_flat_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROLLER_FEET_SITE_CFG,
    sensor_name: str | None = None,
) -> torch.Tensor:
    """Penalize foot sites not being parallel to the ground.

    The foot site frame has Z+ pointing up when flat. We project a unit gravity
    vector (pointing down) into each foot site's local frame. When flat, gravity
    maps to [0,0,-1] in site frame (xy=0, penalty=0). Any tilt rotates Z away
    from world-up, giving nonzero xy components.

    Max value ≈ 2.0 per foot (foot fully sideways), total ≈ 4.0.

    When ``sensor_name`` is given, each foot's penalty is GATED by that foot's own
    ground contact: the airborne (swing) foot is free to tilt, only the stance
    blade is asked to stay flat (so its wheels keep gripping). Without this gate
    the penalty punishes the recovery-foot lift a stride needs — it is minimised
    by keeping BOTH blades flat on the ground, i.e. the swizzle. Assumes the site
    order (left, right) matches the sensor slot order (ankle_l_v1,
    ankle_r_v1) — both left-first in this model.

    Bug note: must normalize gravity PER ENV with dim=-1. Using torch.norm()
    without dim computes a scalar over all envs × 3 dims, making the vector
    ~1/sqrt(num_envs) in magnitude → penalty ~num_envs times too small.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse
    import torch.nn.functional as F

    asset: Entity = env.scene[asset_cfg.name]
    gravity_w_n = F.normalize(asset.data.gravity_vec_w, dim=-1)  # (B, 3), unit vector per env

    foot_quats = asset.data.site_quat_w[:, asset_cfg.site_ids, :]  # (B, N_feet, 4)
    per_foot = torch.zeros(env.num_envs, foot_quats.shape[1], device=env.device)
    for i in range(foot_quats.shape[1]):
        proj = quat_apply_inverse(foot_quats[:, i, :], gravity_w_n)  # (B, 3)
        per_foot[:, i] = torch.sum(torch.square(proj[:, :2]), dim=1)  # xy² only

    if sensor_name is not None:
        from mjlab.sensor import ContactSensor
        sensor: ContactSensor = env.scene[sensor_name]
        contact_time = sensor.data.current_contact_time  # (B, N_feet)
        assert contact_time is not None
        per_foot = per_foot * (contact_time > 0.0).float()

    return per_foot.sum(dim=1)


def feet_tiptoe_alignment(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROLLER_FEET_SITE_CFG,
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Reward each foot site's local x-axis pointing downward — tiptoe stance.

    When flat, foot site x points roughly forward (horizontal). Pitching the
    foot forward (heel up, toe down) rotates x toward world -Z. We reward the
    z-component of the foot x-axis being -1 (perfectly downward).

    Per foot: alignment ∈ [-1, 1], summed over both feet ∈ [-2, 2].

    Gated on |vel_cmd_xy| > command_threshold so the policy isn't required to
    stand on tiptoes at rest — only while walking. The companion
    feet_flat_penalty is NOT used in this task; the two would fight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    site_ids = asset_cfg.site_ids
    if site_ids == slice(None) or isinstance(site_ids, slice) or (isinstance(site_ids, (list, tuple)) and len(site_ids) != 2):
        site_ids, _ = asset.find_sites("^(left_foot|right_foot)$")
    quats = asset.data.site_quat_w[:, site_ids, :]  # (B, 2, 4) [w, x, y, z]
    w, qx, qy, qz = quats[:, :, 0], quats[:, :, 1], quats[:, :, 2], quats[:, :, 3]
    x_axis_z = 2.0 * (qx * qz - w * qy)  # (B, N) — z-component of local x-axis in world
    alignment = (-x_axis_z).sum(dim=-1)  # +1 per foot when pointing straight down

    cmd = env.command_manager.get_command(command_name)
    cmd_mag = torch.linalg.norm(cmd[:, :2], dim=1)
    active = (cmd_mag > command_threshold).float()
    return alignment * active


def hip_pitch_knee_vel_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _HIP_PITCH_KNEE_CFG,
) -> torch.Tensor:
    """Penalize hip_pitch and knee joint velocities (L2 squared).

    Walking requires rapid oscillation of these sagittal-plane joints.
    Skating uses hip_roll laterally and glides with minimal sagittal movement.
    This penalizes the oscillation without preventing static balance adjustments.
    """
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def neck_joint_pos_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _NECK_JOINT_CFG,
    pattern: str = r".*(neck|head).*",
) -> torch.Tensor:
    """Penalize neck/head joint position deviation from default (L2 squared).

    Uses find_joints() every call to avoid stale cached indices when the same
    SceneEntityCfg singleton is reused across robots with different joint layouts
    (e.g. walk robot vs rollers robot where passive wheels shift neck indices).

    ``pattern`` sélectionne les joints comptés (défaut : toute la nuque + la tête).
    La tâche spin passe un motif qui EXCLUT `head_yaw`, pour laisser la tête servir
    de volant d'inertie au lancement de la rotation.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # Exclude passive_* joints (backlash hinges also contain "neck"/"head").
    if not pattern.startswith(r"^(?!passive_)"):
        pattern = r"^(?!passive_)" + pattern.lstrip("^")
    joint_ids, _ = asset.find_joints(pattern)
    error = asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]
    return torch.sum(torch.square(error), dim=1)


def joint_torques_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize actuator forces (torques) to encourage energy-efficient motion.

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,) - sum of squared actuator forces
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get actuator forces (scalar actuation in actuation space)
    actuator_forces = asset.data.actuator_force

    # Return L2 squared norm
    return torch.sum(torch.square(actuator_forces), dim=1)


def joint_torque_rate_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize rate of change in actuator torques (proxy for gearbox shock).

    Sudden torque spikes occur when the robot impacts the ground and actuators
    resist the impulse. Penalising this rate encourages soft landings and smooth
    force transitions that protect gearboxes.

    Returns the sum of squared torque differences from the previous step.
    """
    asset: Entity = env.scene[asset_cfg.name]
    current = asset.data.actuator_force  # (num_envs, num_actuators)

    if not hasattr(env, '_prev_actuator_forces'):
        env._prev_actuator_forces = current.clone()
        return torch.zeros(env.num_envs, device=env.device)

    rate = current - env._prev_actuator_forces
    env._prev_actuator_forces = current.clone()
    return torch.sum(torch.square(rate), dim=1)


def feet_grounded_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Positive reward for feet contacting the ground (0, +0.5, or +1.0).

    Uses the contact sensor's `found` field. For the feet_ground_contact sensor
    which has 2 primary foot geoms, `found` has shape (num_envs, 2) with per-foot
    binary contact. We sum and normalize to [0, 1].
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    sensor = env.scene.sensors[sensor_name]
    found = sensor.data.found  # (num_envs, num_feet) or (num_envs, 1)
    if found.dim() > 1:
        found = found.sum(dim=-1)  # collapse foot dimension
    return torch.clamp(found, 0.0, 2.0) / 2.0


def body_impact_cost(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize terrain contact forces above a threshold on protected body parts.

    Used to discourage slamming the trunk shell or head into the ground during
    falls. The sensor should cover the relevant body or subtree with
    reduce='netforce'. Forces below threshold are free; above that the penalty
    grows linearly.

    Args:
        sensor_name: Name of a ContactSensorCfg with fields=("force",),
            reduce="netforce".
        threshold: Contact force (N) below which no penalty is applied.

    Returns:
        Penalty tensor (num_envs,) — N above threshold per step.
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)

    sensor = env.scene.sensors[sensor_name]
    forces = sensor.data.force  # (num_envs, N_bodies, 3)
    total_force = forces.sum(dim=1)  # sum over bodies in the subtree
    force_mag = torch.norm(total_force, dim=1)
    return torch.clamp(force_mag - threshold, min=0.0)


def wheel_speed_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    wheel_radius: float = 0.0175,
    vel_scale: float = 0.5,
    bidirectional: bool = False,
) -> torch.Tensor:
    """Reward wheel spin proportional to commanded push.

    All 4 wheels spin positive for forward motion (verified visually).
    tanh saturation at vel_scale m/s equivalent prevents runaway.

    - ``bidirectional=False`` (default): forward only — reward forward spin for
      cmd_x > 0, silent otherwise (cmd_x < 0 handled by the braking reward).
    - ``bidirectional=True``: reward wheel spin in the COMMANDED direction —
      forward for cmd_x > 0, backward for cmd_x < 0 — with magnitude |cmd_x|.
      Lets cmd_x < 0 mean "go backward" instead of "brake".
    """
    cmd_x = env.command_manager.get_command(command_name)[:, 0]  # (B,)

    asset: Entity = env.scene["robot"]
    lf_ids, _ = asset.find_joints("passive_LF_?wheel")
    lr_ids, _ = asset.find_joints("passive_LR_?wheel")
    rf_ids, _ = asset.find_joints("passive_RF_?wheel")
    rr_ids, _ = asset.find_joints("passive_RR_?wheel")

    vel = asset.data.joint_vel
    # All 4 wheels spin positive for forward motion (verified by test_wheel_direction.py)
    forward_omega = (vel[:, lf_ids[0]] + vel[:, lr_ids[0]] + vel[:, rf_ids[0]] + vel[:, rr_ids[0]]) / 4.0

    omega_scale = vel_scale / wheel_radius
    if bidirectional:
        # spin aligned with the command sign (fwd for +, back for -)
        aligned = torch.sign(cmd_x) * forward_omega
        return torch.abs(cmd_x) * torch.tanh(torch.clamp(aligned, min=0.0) / omega_scale)
    return torch.clamp(cmd_x, min=0.0) * torch.tanh(torch.clamp(forward_omega, min=0.0) / omega_scale)


def coasting_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    vel_std: float = 0.3,
    stillness_std: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(r".*(hip|knee|ankle).*",)),
) -> torch.Tensor:
    """Reward coasting: low leg-joint velocity while at target speed.

    Returns exp(-vel_error / vel_std²) × exp(-sum(joint_vel²) / stillness_std²).
    Both factors must be high simultaneously — robot is rewarded for being at
    target speed AND keeping its legs still (gliding), not for either alone.

    Typical values when coasting well: ~0.7–1.0.  When actively stomping at
    speed the joint_vel term suppresses the reward toward 0.
    """
    cmd = env.command_manager.get_command(command_name)
    vel_b = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
    vel_error = torch.sum(torch.square(cmd[:, :2] - vel_b), dim=1)
    at_speed = torch.exp(-vel_error / vel_std ** 2)

    asset: Entity = env.scene[asset_cfg.name]
    joint_vel_sq = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    stillness = torch.exp(-joint_vel_sq / stillness_std ** 2)

    return at_speed * stillness


def braking_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    vel_std: float = 0.3,
) -> torch.Tensor:
    """Reward coming to a stop when cmd_x < 0 (brake commanded).

    Returns clamp(-cmd_x, 0) * exp(-fwd_vel² / vel_std²).
    - Silent when cmd_x ≥ 0 (coast or push).
    - At cmd_x = -1 and vel = 0: reward = 1.0 (full stop achieved).
    - At cmd_x = -1 and vel = vel_std: reward ≈ 0.37 (strong gradient).
    vel_std=0.3 m/s gives meaningful gradient down to walking-pace speeds.
    """
    cmd = env.command_manager.get_command(command_name)
    cmd_x = cmd[:, 0]
    braking_strength = torch.clamp(-cmd_x, min=0.0)
    fwd_vel = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    stopped = torch.exp(-(fwd_vel.clamp(min=0.0) ** 2) / (vel_std ** 2))
    return braking_strength * stopped


def contact_frequency_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    max_contact_changes_per_sec: float = 4.0,
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """
    Penalize high frequency of contact changes to encourage slower stepping.
    Tracks the number of contact state changes per second and penalizes when above threshold.

    Args:
        env: The environment
        sensor_name: Name of the contact sensor
        max_contact_changes_per_sec: Maximum allowed contact changes per second
        command_threshold: Minimum command magnitude to apply penalty

    Returns:
        Penalty tensor of shape (num_envs,) - negative when exceeding threshold
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)

    # Check if command is above threshold
    if "twist" in env.command_manager._terms:
        cmd = env.command_manager.get_command("twist")
        cmd_vel = cmd[:, :3]
        cmd_norm = torch.linalg.norm(cmd_vel, dim=1)
        active_mask = cmd_norm > command_threshold
    else:
        active_mask = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)

    sensor = env.scene.sensors[sensor_name]
    contacts = sensor.data.found[:, :2]  # (num_envs, 2)

    # Initialize tracking if needed
    if not hasattr(env, '_contact_change_count'):
        env._contact_change_count = torch.zeros(env.num_envs, device=env.device)
        env._contact_change_timer = torch.zeros(env.num_envs, device=env.device)
        env._prev_contacts_for_freq = contacts.clone()
        return torch.zeros(env.num_envs, device=env.device)

    # Detect any contact changes (either foot)
    contact_changed = torch.any(contacts != env._prev_contacts_for_freq, dim=1)

    # Increment change counter
    env._contact_change_count += contact_changed.float()

    # Update timer
    env._contact_change_timer += env.step_dt

    # Calculate current frequency (changes per second)
    # Avoid division by zero
    freq = env._contact_change_count / torch.clamp(env._contact_change_timer, min=0.01)

    # Reset counter and timer every 1 second
    reset_mask = env._contact_change_timer >= 1.0
    env._contact_change_count[reset_mask] = 0.0
    env._contact_change_timer[reset_mask] = 0.0

    # Penalize when frequency exceeds maximum
    # Use quadratic penalty for frequencies above threshold
    excess_freq = torch.clamp(freq - max_contact_changes_per_sec, min=0.0)
    penalty = -torch.square(excess_freq)

    # Update previous contacts
    env._prev_contacts_for_freq = contacts.clone()

    # Apply command threshold mask
    penalty = penalty * active_mask.float()

    return penalty


# ==============================================================================
# Ground Pick Rewards
# ==============================================================================

def mouth_ground_proximity(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    std: float = 0.03,
    target_height: float = 0.0,
    command_name: str = "twist",
) -> torch.Tensor:
    """Reward for mouth tip approaching the ground, weighted by the approach phase.

    The command for the ground pick task is [cos(2π*phase), sin(2π*phase), 0].
    The approach phase is the first half-cycle (sin > 0, phase ∈ [0, 0.5]),
    smoothly weighted by max(0, sin(2π*phase)).

    Args:
        std: Gaussian std on mouth_tip height (m). 0.03 m gives strong gradient.
        target_height: Target z-height for the mouth tip (m). 0 = ground level.
    """
    asset = env.scene[asset_cfg.name]
    mouth_z = asset.data.site_pos_w[:, asset_cfg.site_ids[0], 2]  # (num_envs,)
    proximity = torch.exp(-((mouth_z - target_height) / std) ** 2)

    # Approach weight: max(0, sin(2π*phase)) — peaks at 1 at phase=0.25, zero at 0 and 0.5
    cmd = env.command_manager.get_command(command_name)
    approach_weight = torch.clamp(cmd[:, 1], min=0.0)

    return approach_weight * proximity


def mouth_perpendicular_to_ground(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    command_name: str = "twist",
) -> torch.Tensor:
    """Reward the mouth tip x-axis being vertical (pointing down) during the approach phase.

    A perfectly perpendicular contact gives alignment=1; horizontal gives 0; pointing up gives -1.
    Weighted by max(0, sin(2π*phase)) so it only applies during the descent.
    """
    asset = env.scene[asset_cfg.name]
    # site_quat_w: (num_envs, num_sites, 4) as [w, x, y, z]
    q = asset.data.site_quat_w[:, asset_cfg.site_ids[0], :]  # (num_envs, 4)
    w, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # z-component of the site x-axis in world frame (first column of rotation matrix)
    x_axis_z = 2.0 * (qx * qz - w * qy)
    # dot with [0, 0, -1]: 1 = perfectly downward, -1 = upward
    alignment = -x_axis_z

    cmd = env.command_manager.get_command(command_name)
    approach_weight = torch.clamp(cmd[:, 1], min=0.0)

    return approach_weight * alignment


def sit_grounded(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: Optional[str] = None,
    sin_threshold: float = 0.7,
    min_progress_frac: float = 0.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    upright_cos_threshold: float = 0.5,
) -> torch.Tensor:
    """Positive reward for trunk-ground contact WHILE upright.

    Gated additionally on the trunk's body-frame +Z axis pointing in roughly the
    world-up direction (cosine >= ``upright_cos_threshold``, default 0.5 → up to
    60° tilt accepted). Without this gate, the policy can earn the contact
    bonus by tipping sideways or face-forward — the trunk hits the ground in
    those weird poses, sit_grounded fires, and the policy converges to a
    "fallen" mode that competes with the actual sit pose.

    When ``command_name`` is provided, the reward is gated to the sit window of
    a phase command. Otherwise it's always-on, optionally gated to the late
    part of the episode via ``min_progress_frac``.
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    sensor = env.scene.sensors[sensor_name]
    found = sensor.data.found
    if found.dim() > 1:
        found = found.sum(dim=-1)
    has_contact = (found > 0).float()

    # Upright check: trunk body's +Z (world frame, third column of rotation matrix
    # derived from the trunk quaternion) dot world-up = trunk's body-up · world-up.
    # Equivalently: 1 - 2*(qx² + qy²) for a unit quaternion (w, x, y, z).
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w  # (N, 4) = (w, x, y, z)
    qx, qy = quat[:, 1], quat[:, 2]
    upright_cos = 1.0 - 2.0 * (qx * qx + qy * qy)
    is_upright = (upright_cos >= upright_cos_threshold).float()

    contact_upright = has_contact * is_upright

    if command_name is None:
        if min_progress_frac > 0.0:
            progress = env.episode_length_buf.float() / float(env.max_episode_length)
            late_enough = (progress >= min_progress_frac).float()
            return late_enough * contact_upright
        return contact_upright
    cmd = env.command_manager.get_command(command_name)
    in_sit_window = (cmd[:, 1] > sin_threshold).float()
    return in_sit_window * contact_upright


def sit_stability(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: Optional[str] = None,
    ang_vel_std: float = 0.5,
    sin_threshold: float = 0.7,
    min_progress_frac: float = 0.0,
) -> torch.Tensor:
    """Bonus for low body angular velocity.

    Phase-gated when ``command_name`` is set (sit window of a phase command).
    Always-on otherwise, optionally restricted to the late part of the episode
    via ``min_progress_frac``. Encourages a stable rest pose.
    """
    asset = env.scene[asset_cfg.name]
    ang_vel_norm = asset.data.root_link_ang_vel_w.norm(dim=-1)
    stillness = torch.exp(-((ang_vel_norm / ang_vel_std) ** 2))
    if command_name is None:
        if min_progress_frac > 0.0:
            progress = env.episode_length_buf.float() / float(env.max_episode_length)
            late_enough = (progress >= min_progress_frac).float()
            return late_enough * stillness
        return stillness
    cmd = env.command_manager.get_command(command_name)
    in_sit_window = (cmd[:, 1] > sin_threshold).float()
    return in_sit_window * stillness


def joint_deviation_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 penalty for joint positions deviating from their default (HOME).

    Returns sum of |joint_pos - default| over the selected joints. Unlike the
    Gaussian `pose` reward (which saturates near 1.0 for any small deviation),
    this gives a *linear* gradient at all deviation magnitudes — useful as a
    focused penalty on a subset of joints (e.g. hip_yaw / hip_roll) to prevent
    them drifting to wide-base stances even when other joints are near HOME.
    """
    asset = env.scene[asset_cfg.name]
    jnt_ids = asset_cfg.joint_ids
    err = asset.data.joint_pos[:, jnt_ids] - asset.data.default_joint_pos[:, jnt_ids]
    return torch.sum(torch.abs(err), dim=-1)


def joint_pos_limit_proximity(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    margin: float = 0.15,
) -> torch.Tensor:
    """L1 penalty for joint positions entering a ``margin`` (rad) band next to
    their *hard* range limits.

    The base ``joint_pos_limits`` reward only fires past the *soft* limit
    (global ``soft_joint_pos_limit_factor`` = 0.9 → roughly the last 7.5% of
    range) and only by the radians-overshoot magnitude, so it's near-useless
    against a joint parked on its stop. This term instead reads the *hard*
    limits directly and lets each reward set its own wide margin, scoped to
    specific joints.

    Motivating case: with a low-kp position servo and wide ctrlrange the policy
    can command far past a joint's limit "for free" (no command-side cost) and
    park the joint on its hard stop — e.g. hip_yaw slammed to ±limit so the foot
    slides/pivots. The overshoot is *intended* (it's how a low-kp servo reaches
    its target), so the deterrent must live on the qpos side and bite well
    before the stop.

    For each selected joint with hard limits ``[lo, hi]``::

        soft_lo = lo + margin,  soft_hi = hi - margin
        penalty = relu(soft_lo - q) + relu(q - soft_hi)

    summed over joints: zero in the interior, ramping linearly toward each stop.
    """
    asset = env.scene[asset_cfg.name]
    jnt_ids = asset_cfg.joint_ids
    q = asset.data.joint_pos[:, jnt_ids]
    hard = asset.data.joint_pos_limits[:, jnt_ids]  # (num_envs, num_sel_joints, 2)
    soft_lo = hard[..., 0] + margin
    soft_hi = hard[..., 1] - margin
    below = (soft_lo - q).clip(min=0.0)
    above = (q - soft_hi).clip(min=0.0)
    return torch.sum(below + above, dim=-1)


def phase_height_track(
    env: ManagerBasedRlEnv,
    command_name: str,
    stand_z: float,
    sit_z: float,
    std: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward trunk_z tracking a sin-interpolated target between stand and sit heights.

    Used for the sitstand task instead of joint-angle matching for the sit pose —
    rewards the END STATE (low trunk) without prescribing HOW the robot gets there.
    The policy is free to find any motion strategy (deep squat, head-supported
    descent, etc.).

    Command (from GroundPickPhaseCommand): cmd[:, 1] = sin(2π·phase).
    sin = +1 at phase 0.25 (sit peak) → target = sit_z.
    sin = -1 at phase 0.75 (stand peak) → target = stand_z.
    sin = 0 at transitions → target = midpoint.
    """
    cmd = env.command_manager.get_command(command_name)
    sin_phase = cmd[:, 1]
    target_z = (stand_z + sit_z) * 0.5 - (stand_z - sit_z) * 0.5 * sin_phase
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return torch.exp(-((z - target_z) / std) ** 2)


def pose_target_match(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    joint_indices: Optional[list] = None,
    target_overrides: Optional[dict] = None,
) -> torch.Tensor:
    """Always-on Gaussian on joint positions vs a target pose.

    Non-phase analog of ``phase_pose_match``: useful for episodic tasks (e.g.
    the sit env) where there's no cyclic command to weight the reward by, and
    the target pose is constant for the whole episode.

    Args:
        std: Gaussian std per joint (rad).
        joint_indices: Optional subset of joints to evaluate.
        target_overrides: ``{joint_index: angle_rad}``. Joints not listed default
            to ``asset.data.default_joint_pos`` (the home/standing pose).
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


def interpolated_pose_target_match(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    joint_indices: Optional[list] = None,
    source_overrides: Optional[dict] = None,
    target_overrides: Optional[dict] = None,
    ramp_start_frac: float = 0.0,
    ramp_end_frac: float = 1.0,
) -> torch.Tensor:
    """Gaussian on joint positions vs a time-interpolated target pose.

    Tracks a target that linearly interpolates from a source pose to a target
    pose over the episode, between progress fractions ``ramp_start_frac`` and
    ``ramp_end_frac``. Before/after the ramp the target is clamped to source /
    final target respectively.

    The point is to enforce smooth descent: snapping to the final target early
    leaves the robot *off-target* relative to where the interpolated target
    currently is, costing pose reward for the duration of the mismatch.

    Args:
        std: Gaussian std per joint (rad).
        joint_indices: Optional subset of joints to evaluate.
        source_overrides: ``{joint_index: angle_rad}`` defining the source pose
            (start of the ramp). ``None`` = default/HOME pose.
        target_overrides: same, for the target pose (end of the ramp).
        ramp_start_frac, ramp_end_frac: episode-progress window in [0, 1] over
            which the target moves from source to target.
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    source = _servo_default_joint_pos(env, asset).clone()
    target = _servo_default_joint_pos(env, asset).clone()
    if source_overrides:
        for idx, val in source_overrides.items():
            source[:, idx] = val
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val

    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    span = max(ramp_end_frac - ramp_start_frac, 1e-6)
    tau = ((progress - ramp_start_frac) / span).clamp(0.0, 1.0).unsqueeze(-1)
    interp = source * (1.0 - tau) + target * tau

    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        interp = interp[:, joint_indices]
    return torch.exp(-((joint_pos - interp) / std) ** 2).mean(dim=-1)


def interpolated_pose_l1_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_indices: Optional[list] = None,
    source_overrides: Optional[dict] = None,
    target_overrides: Optional[dict] = None,
    ramp_start_frac: float = 0.0,
    ramp_end_frac: float = 1.0,
) -> torch.Tensor:
    """L1 distance from a time-interpolated target pose (negative — used as penalty).

    Same interpolation schedule as ``interpolated_pose_target_match`` but
    returns ``-mean(|joint_pos - interp|)`` instead of a Gaussian. The L1
    gradient is constant everywhere — useful as a bootstrap signal when the
    Gaussian variant saturates to zero far from target and leaves the policy
    no gradient to discover the target direction.
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    source = _servo_default_joint_pos(env, asset).clone()
    target = _servo_default_joint_pos(env, asset).clone()
    if source_overrides:
        for idx, val in source_overrides.items():
            source[:, idx] = val
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val

    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    span = max(ramp_end_frac - ramp_start_frac, 1e-6)
    tau = ((progress - ramp_start_frac) / span).clamp(0.0, 1.0).unsqueeze(-1)
    interp = source * (1.0 - tau) + target * tau

    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        interp = interp[:, joint_indices]
    return -torch.abs(joint_pos - interp).mean(dim=-1)


def interpolated_height_l1_penalty(
    env: ManagerBasedRlEnv,
    start_height: float,
    end_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ramp_start_frac: float = 0.0,
    ramp_end_frac: float = 1.0,
) -> torch.Tensor:
    """L1 distance from a time-interpolated target height (negative — penalty).

    Same role as ``interpolated_pose_l1_penalty`` but on trunk z. Provides a
    constant gradient toward the target height regardless of how far off the
    current z is, complementing the Gaussian ``interpolated_height_target``.
    """
    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    span = max(ramp_end_frac - ramp_start_frac, 1e-6)
    tau = ((progress - ramp_start_frac) / span).clamp(0.0, 1.0)
    target_z = start_height * (1.0 - tau) + end_height * tau

    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return -torch.abs(z - target_z)


def interpolated_height_target(
    env: ManagerBasedRlEnv,
    start_height: float,
    end_height: float,
    std: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ramp_start_frac: float = 0.0,
    ramp_end_frac: float = 1.0,
) -> torch.Tensor:
    """Gaussian on trunk z vs a time-interpolated target height.

    Companion to ``interpolated_pose_target_match`` — same time-interpolation
    logic applied to the trunk height.
    """
    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    span = max(ramp_end_frac - ramp_start_frac, 1e-6)
    tau = ((progress - ramp_start_frac) / span).clamp(0.0, 1.0)
    target_z = start_height * (1.0 - tau) + end_height * tau

    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return torch.exp(-((z - target_z) / std) ** 2)


def bilateral_symmetry_penalty(
    env: ManagerBasedRlEnv,
    left_indices: list,
    right_indices: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 penalty on left/right leg asymmetry.

    For a bilaterally-symmetric robot the leg HOME and any symmetric target
    (FOLD, SIT) satisfy ``q_left + q_right == 0`` on each matched joint pair
    (because the left/right joints use mirrored sign conventions). This term
    penalises departures from that constraint.

    Useful when ``mean()`` of pose-target rewards lets the policy get away
    with one-leg-correct solutions (you collect ~half the reward for free
    and the gradient toward fixing the second leg is too weak to escape that
    local minimum). The penalty here has constant L1 gradient regardless of
    magnitude, so any asymmetry pays a cost and the unique zero is the
    fully-symmetric configuration.

    Returns ``-sum_i |q[left_i] + q[right_i]|`` averaged over the N pairs.
    """
    asset: Entity = env.scene[asset_cfg.name]
    pos = asset.data.joint_pos
    left = pos[:, left_indices]
    right = pos[:, right_indices]
    return -torch.abs(left + right).mean(dim=-1)


def _multistage_target_pose(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    waypoints,
) -> torch.Tensor:
    """Compute the time-interpolated joint target across N waypoints.

    waypoints: ordered list of dicts {"frac": float in [0,1],
                                       "overrides": dict[int,float] | None}.
    First waypoint should have frac=0.0 (typically HOME, overrides=None).
    Subsequent waypoints define milestones. Between two waypoints the target
    linearly interpolates. Before the first / after the last it clamps.

    Returns a (num_envs, num_joints) tensor of target joint angles.
    """
    asset = env.scene[asset_cfg.name]
    default = _servo_default_joint_pos(env, asset)

    def build_pose(overrides):
        pose = default.clone()
        if overrides:
            for idx, val in overrides.items():
                pose[:, idx] = val
        return pose

    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    # Find which segment we're in (broadcast over envs).
    out = build_pose(waypoints[0]["overrides"])
    for i in range(1, len(waypoints)):
        f0 = waypoints[i - 1]["frac"]
        f1 = waypoints[i]["frac"]
        span = max(f1 - f0, 1e-6)
        tau = ((progress - f0) / span).clamp(0.0, 1.0).unsqueeze(-1)
        prev_pose = build_pose(waypoints[i - 1]["overrides"])
        next_pose = build_pose(waypoints[i]["overrides"])
        seg = prev_pose * (1.0 - tau) + next_pose * tau
        # Take this segment's value when progress is in [f0, f1] or past it.
        mask = (progress >= f0).float().unsqueeze(-1)
        out = torch.where(mask > 0, seg, out)
    return out


def _multistage_target_height(
    env: ManagerBasedRlEnv,
    waypoints,
) -> torch.Tensor:
    """Same logic as _multistage_target_pose but for trunk z height.

    waypoints: [{"frac": float, "height": float}, ...].
    """
    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    out = torch.full_like(progress, waypoints[0]["height"])
    for i in range(1, len(waypoints)):
        f0 = waypoints[i - 1]["frac"]
        f1 = waypoints[i]["frac"]
        span = max(f1 - f0, 1e-6)
        tau = ((progress - f0) / span).clamp(0.0, 1.0)
        seg = waypoints[i - 1]["height"] * (1.0 - tau) + waypoints[i]["height"] * tau
        mask = (progress >= f0).float()
        out = torch.where(mask > 0, seg, out)
    return out


def multistage_pose_target_match(
    env: ManagerBasedRlEnv,
    waypoints: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """Multi-waypoint variant of interpolated_pose_target_match.

    waypoints: [{"frac": 0.0, "overrides": None},
                {"frac": 0.4, "overrides": FOLD_OVERRIDES},
                {"frac": 0.7, "overrides": SIT_OVERRIDES}]

    Use this to enforce a curriculum-style trajectory through one or more
    intermediate poses (e.g. stand → fold → sit). Same per-joint Gaussian
    semantics as the single-stage version.
    """
    asset = env.scene[asset_cfg.name]
    target = _multistage_target_pose(env, asset_cfg, waypoints)
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


def multistage_pose_l1_penalty(
    env: ManagerBasedRlEnv,
    waypoints: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """L1 companion to multistage_pose_target_match."""
    asset = env.scene[asset_cfg.name]
    target = _multistage_target_pose(env, asset_cfg, waypoints)
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


def multistage_height_target(
    env: ManagerBasedRlEnv,
    waypoints: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.03,
) -> torch.Tensor:
    """Multi-waypoint Gaussian on trunk z."""
    target_z = _multistage_target_height(env, waypoints)
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return torch.exp(-((z - target_z) / std) ** 2)


def multistage_height_l1_penalty(
    env: ManagerBasedRlEnv,
    waypoints: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to multistage_height_target."""
    target_z = _multistage_target_height(env, waypoints)
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return -torch.abs(z - target_z)


def pose_target_match(
    env: ManagerBasedRlEnv,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """Gaussian pose-match against a single fixed target.

    target = ``default_joint_pos`` with the per-index overrides applied. No
    waypoints, no episode-progress interpolation — the same target is rewarded
    from t=0 to the end of the episode.
    """
    asset = env.scene[asset_cfg.name]
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


def pose_l1_penalty(
    env: ManagerBasedRlEnv,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """L1 companion to ``pose_target_match`` (constant gradient toward target)."""
    asset = env.scene[asset_cfg.name]
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


def height_target_gaussian(
    env: ManagerBasedRlEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.02,
) -> torch.Tensor:
    """Gaussian on trunk z against a single fixed target."""
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return torch.exp(-((z - target_height) / std) ** 2)


def height_l1_penalty(
    env: ManagerBasedRlEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to ``height_target_gaussian``."""
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return -torch.abs(z - target_height)


def trunk_vertical_accel_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty proportional to ``|a_z|`` of the trunk (finite-diff of v_z).

    Captures hard impacts (large deceleration spike on landing) AND incentivises
    a smooth quasi-static descent (constant velocity → a_z ≈ 0). At rest a_z is
    zero so the seated robot pays no cost.

    State is kept on the env in ``_prev_trunk_vz``; at episode reset the
    accel is zeroed to avoid a transient from the previous episode's final
    state leaking into the new one.
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    prev = getattr(env, "_prev_trunk_vz", None)
    if prev is None or prev.shape[0] != vz.shape[0]:
        prev = vz.detach().clone()
    a_z = (vz - prev) / env.step_dt
    # Zero out a_z at reset steps to suppress the cross-episode transient.
    if hasattr(env, "episode_length_buf"):
        reset_mask = env.episode_length_buf <= 1
        a_z = torch.where(reset_mask, torch.zeros_like(a_z), a_z)
    env._prev_trunk_vz = vz.detach().clone()
    return -torch.abs(a_z)


def trunk_downward_velocity_penalty(
    env: ManagerBasedRlEnv,
    max_down_vel: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty on downward trunk velocity beyond ``max_down_vel``.

    Caps descent SPEED, which ``trunk_vertical_accel_penalty`` alone cannot:
    a fast constant-velocity drop has a_z ≈ 0 the whole way down and pays only
    one impact spike at the bottom — cheap relative to arriving at the target
    pose sooner. This term makes every step of a too-fast descent cost reward,
    so the gentlest descent that stays under the cap is optimal. Zero at rest
    and for any motion slower than the cap (including all upward motion).
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return -torch.clamp(-vz - max_down_vel, min=0.0)


def foot_xy_drift_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    max_drift: float = 0.02,
) -> torch.Tensor:
    """Penalty for feet drifting from their initial XY position at episode reset.

    Stores left/right foot site XY positions at episode reset (episode_length_buf <= 1)
    and penalises any horizontal drift beyond ``max_drift`` (m). This enforces
    proper squat mechanics: feet remain planted on the ground while the body
    descends, rather than sliding forward to cheaply lower trunk height.

    Self-negating (returns <= 0) → use a POSITIVE weight.

    Penalty shape: -sum_over_feet( max(|drift_xy| - max_drift, 0) )
    Zero when both feet are within the allowed drift radius; linear beyond it.
    """
    asset: Entity = env.scene[asset_cfg.name]

    # site_pos_w: (B, N_sites, 3)
    foot_xy = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # (B, N_feet, 2)

    if not hasattr(env, "_squat_foot_xy_init") or env._squat_foot_xy_init.shape[0] != foot_xy.shape[0]:
        env._squat_foot_xy_init = foot_xy.detach().clone()

    fresh = env.episode_length_buf <= 1  # (B,)
    env._squat_foot_xy_init[fresh] = foot_xy[fresh].detach().clone()

    drift = torch.norm(foot_xy - env._squat_foot_xy_init, dim=-1)  # (B, N_feet)
    excess = torch.clamp(drift - max_drift, min=0.0)
    return -excess.sum(dim=-1)  # (B,)


def seated_stillness(
    env: ManagerBasedRlEnv,
    height_full: float = 0.06,
    height_zero: float = 0.08,
    vel_std: float = 0.05,
    tilt_full_deg: float = 25.0,
    tilt_zero_deg: float = 60.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward trunk stillness while seated UPRIGHT: |v| Gaussian, z- and tilt-gated.

    exp(-(|v|/vel_std)²) · smoothstep(z) · smoothstep(tilt). The z gate is full
    below ``height_full`` and zero above ``height_zero`` (inactive during the
    descent). The tilt gate is full below ``tilt_full_deg`` and zero above
    ``tilt_zero_deg`` — WITHOUT it, "lie still on your back" scores as well as
    "sit still upright" (the trunk on its back is inside the seated z band and
    perfectly motionless), which is exactly the exploit run 2 converged to.
    Makes "rest quietly, upright, at the seated height" the only rewarded rest.
    """
    asset = env.scene[asset_cfg.name]
    v = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((height_zero - z) / max(height_zero - height_full, 1e-6), 0.0, 1.0)
    z_gate = t * t * (3.0 - 2.0 * t)
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    cos_full = math.cos(math.radians(tilt_full_deg))
    cos_zero = math.cos(math.radians(tilt_zero_deg))
    u = torch.clamp((cos_tilt - cos_zero) / max(cos_full - cos_zero, 1e-6), 0.0, 1.0)
    tilt_gate = u * u * (3.0 - 2.0 * u)
    return torch.exp(-((v / vel_std) ** 2)) * z_gate * tilt_gate


def upright_while_tall(
    env: ManagerBasedRlEnv,
    height_low: float,
    height_high: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Linear upright reward weighted by a smoothstep on trunk z.

    Returns ``body_upright_linear * smoothstep((z - low)/(high - low))`` so the
    upright incentive is full while the robot is still standing tall, and
    fades to zero once it has committed to the lower sit configuration (where
    butt-on-ground orientation is fine). Prevents the policy from learning to
    tip backward while still high (which would otherwise farm the descent
    reward via a controlled fall).
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    upright = 1.0 - 2.0 * (qx * qx + qy * qy)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return upright * smooth


def phase_pose_blend(
    phase: torch.Tensor,
    descent_end: float,
    hold_end: float,
    rise_end: float,
) -> torch.Tensor:
    """Blend 0..1 le long de la phase [0,1) — 0 = pose STAND, 1 = pose DOWN.

    [0, descent_end)       : 0 -> 1  (se baisser)
    [descent_end, hold_end): 1       (bas)
    [hold_end, rise_end)   : 1 -> 0  (se lever)
    [rise_end, 1.0)        : 0       (haut / repos)
    """
    b = torch.zeros_like(phase)
    descend = phase < descent_end
    b = torch.where(descend, phase / descent_end, b)
    low = (phase >= descent_end) & (phase < hold_end)
    b = torch.where(low, torch.ones_like(phase), b)
    rise = (phase >= hold_end) & (phase < rise_end)
    b = torch.where(rise, 1.0 - (phase - hold_end) / (rise_end - hold_end), b)
    return b


def kick_pose_target(
    phase: torch.Tensor,
    stand: torch.Tensor,
    back: torch.Tensor,
    forward: torch.Tensor,
    windup_end: float,
    kick_end: float,
    return_end: float,
) -> torch.Tensor:
    """Cible articulaire interpolée d'un geste de shoot à 4 keyframes.

    phase (B,) ∈ [0,1). stand/back/forward (k,) ou (1,k). Retour (B,k).

    [0, windup_end)        STAND   -> BACK     (armement)
    [windup_end, kick_end) BACK    -> FORWARD  (frappe sèche)
    [kick_end, return_end) FORWARD -> STAND    (retour)
    [return_end, 1.0)      STAND             (repos)
    """
    p = phase.unsqueeze(-1)  # (B,1)

    def interp(a, b, s):
        return a + s * (b - a)

    s1 = (p / windup_end).clamp(0.0, 1.0)
    s2 = ((p - windup_end) / (kick_end - windup_end)).clamp(0.0, 1.0)
    s3 = ((p - kick_end) / (return_end - kick_end)).clamp(0.0, 1.0)

    seg1 = interp(stand, back, s1)
    seg2 = interp(back, forward, s2)
    seg3 = interp(forward, stand, s3)  # à s3=1 (phase>=return_end) => STAND

    out = seg1
    out = torch.where(p >= windup_end, seg2, out)
    out = torch.where(p >= kick_end, seg3, out)
    return out


def _kick_pose_error(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    stand_pose: dict,
    back_pose: dict,
    forward_pose: dict,
    windup_end: float,
    kick_end: float,
    return_end: float,
    joint_names: Optional[list] = None,
):
    """(cur, target) pour le geste de shoot, joints résolus PAR NOM.

    Les 3 poses partagent les mêmes clés (14 joints). L'ordre des noms est
    donné par `stand_pose` (ou par `joint_names` si fourni — un sous-ensemble
    des clés, ex. jambe droite + cou d'un côté, jambe gauche de l'autre, pour
    appliquer des std différents au geste vs à la jambe d'appui).
    """
    if not stand_pose:
        raise ValueError("_kick_pose_error requires a non-empty stand_pose dict")
    asset: Entity = env.scene[asset_cfg.name]
    names = list(joint_names) if joint_names is not None else list(stand_pose.keys())
    ids = [int(asset.find_joints([n])[0][0]) for n in names]

    def vec(d):
        return torch.tensor([d[n] for n in names], device=env.device,
                            dtype=asset.data.joint_pos.dtype)

    stand_v, back_v, fwd_v = vec(stand_pose), vec(back_pose), vec(forward_pose)

    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0  # (B,)
    target = kick_pose_target(phase, stand_v, back_v, fwd_v,
                              windup_end, kick_end, return_end)          # (B,k)
    cur = asset.data.joint_pos[:, ids]                                   # (B,k)
    return cur, target


def kick_pose_track(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    stand_pose: Optional[dict] = None,
    back_pose: Optional[dict] = None,
    forward_pose: Optional[dict] = None,
    std: float = 0.4,
    windup_end: float = 0.35,
    kick_end: float = 0.45,
    return_end: float = 0.75,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_names: Optional[list] = None,
) -> torch.Tensor:
    """Gaussienne sur la pose articulaire vs cible interpolée du shoot.

    Reward directif et symétrique : chaque phase impose la config articulaire
    exacte. Résolution PAR NOM. `joint_names` restreint l'évaluation à un
    sous-ensemble (ex. jambe droite + cou tracés serré, jambe gauche d'appui
    tracée lâche pour la laisser équilibrer).
    """
    cur, target = _kick_pose_error(
        env, asset_cfg, command_name, stand_pose or {}, back_pose or {},
        forward_pose or {}, windup_end, kick_end, return_end, joint_names,
    )
    return torch.exp(-((cur - target) / std) ** 2).mean(dim=-1)


def kick_pose_track_l1(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    stand_pose: Optional[dict] = None,
    back_pose: Optional[dict] = None,
    forward_pose: Optional[dict] = None,
    windup_end: float = 0.35,
    kick_end: float = 0.45,
    return_end: float = 0.75,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_names: Optional[list] = None,
) -> torch.Tensor:
    """Bootstrap L1 vers la cible interpolée (gradient constant, pénalité<=0)."""
    cur, target = _kick_pose_error(
        env, asset_cfg, command_name, stand_pose or {}, back_pose or {},
        forward_pose or {}, windup_end, kick_end, return_end, joint_names,
    )
    return -(cur - target).abs().mean(dim=-1)


def kick_engagement(
    phase: torch.Tensor,
    windup_end: float,
    return_end: float,
) -> torch.Tensor:
    """Gate d'engagement du geste ∈ [0,1] (pur) — pour pondérer les rewards
    d'équilibre unipède qui ne doivent s'appliquer que hors du repos STAND.

    [0, windup_end)        : 0 -> 1  (montée pendant l'armement)
    [windup_end, return_end): 1       (phase de frappe = appui unipède attendu)
    [return_end, 1.0)      : 0        (repos STAND, appui bipède, CoM centré OK)
    """
    g = torch.zeros_like(phase)
    ramp = phase < windup_end
    g = torch.where(ramp, phase / windup_end, g)
    hold = (phase >= windup_end) & (phase < return_end)
    g = torch.where(hold, torch.ones_like(phase), g)
    return g


def com_over_support_foot(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "twist",
    std: float = 0.04,
    windup_end: float = 0.35,
    return_end: float = 0.75,
) -> torch.Tensor:
    """Reward gaussien : projection horizontale du CoM proche du pied d'appui,
    gaté sur la phase de frappe (kick_engagement).

    Apprend le transfert latéral du poids sur le pied d'appui (support). Sans
    ça, un geste à un pied issu de poses relevées en appui bipède garde le CoM
    centré entre les deux pieds → bascule et chute dès que l'autre pied se lève.
    Au repos STAND le gate est 0 (appui bipède, CoM centré autorisé).

    `asset_cfg` doit cibler le site du pied d'appui (ex. site_names=["left_foot"]).
    `std` en mètres (rayon de tolérance CoM↔pied, ~taille du pied).
    """
    asset: Entity = env.scene[asset_cfg.name]
    com_xy = asset.data.root_com_pos_w[:, :2]
    foot_id = asset_cfg.site_ids[0]
    foot_xy = asset.data.site_pos_w[:, foot_id, :2]
    dist2 = ((com_xy - foot_xy) ** 2).sum(dim=-1)
    reward = torch.exp(-dist2 / (std ** 2))

    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0
    gate = kick_engagement(phase, windup_end, return_end)
    return gate * reward


def _phase_pose_error(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    target_pose: dict,
    descent_end: float,
    hold_end: float,
    rise_end: float,
    source_pose: Optional[dict] = None,
):
    """(cur, target) pour la pose interpolée par la phase, résolue PAR NOM.

    Cible = source + blend(phase)·(target_pose - source), source = STAND
    (`source_pose` si fourni, sinon le DEFAULT/HOME du modèle). blend ∈ [0,1]
    (0 = STAND, 1 = target_pose) via `phase_pose_blend`.
    """
    if not target_pose:
        raise ValueError("_phase_pose_error requires a non-empty target_pose dict")

    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0  # (B,)
    blend = phase_pose_blend(phase, descent_end, hold_end, rise_end)     # (B,)

    names = list(target_pose.keys())
    ids = [int(asset.find_joints([n])[0][0]) for n in names]
    default = asset.data.default_joint_pos[:, ids]                       # (B,k)

    source = default.clone()
    if source_pose:
        for j, n in enumerate(names):
            if n in source_pose:
                source[:, j] = source_pose[n]
    target_vec = torch.tensor(
        [target_pose[n] for n in names], device=env.device, dtype=default.dtype
    ).unsqueeze(0)                                                       # (1,k)

    target = source + blend.unsqueeze(-1) * (target_vec - source)        # (B,k)
    cur = asset.data.joint_pos[:, ids]                                   # (B,k)
    return cur, target


def phase_pose_track(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    target_pose: Optional[dict] = None,
    source_pose: Optional[dict] = None,
    std: float = 0.3,
    descent_end: float = 0.15,
    hold_end: float = 0.50,
    rise_end: float = 0.65,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussienne sur la pose articulaire vs cible interpolée STAND<->DOWN.

    Reward directif : indique la config articulaire exacte à chaque phase. Se
    relever (cible → STAND) est récompensé exactement comme se baisser (cible →
    DOWN) — symétrique par construction. Résolution PAR NOM.
    """
    cur, target = _phase_pose_error(
        env, asset_cfg, command_name, target_pose or {},
        descent_end, hold_end, rise_end, source_pose,
    )
    return torch.exp(-((cur - target) / std) ** 2).mean(dim=-1)


def phase_pose_track_l1(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    target_pose: Optional[dict] = None,
    source_pose: Optional[dict] = None,
    descent_end: float = 0.15,
    hold_end: float = 0.50,
    rise_end: float = 0.65,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Bootstrap L1 vers la cible interpolée (pénalité négative).

    Gradient constant partout — donne une direction vers la cible même quand la
    gaussienne ci-dessus a saturé à ~0 loin de la cible.
    """
    cur, target = _phase_pose_error(
        env, asset_cfg, command_name, target_pose or {},
        descent_end, hold_end, rise_end, source_pose,
    )
    return -(cur - target).abs().mean(dim=-1)


def phase_pose_match(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
    target_overrides: Optional[dict] = None,
    phase: str = "approach",
) -> torch.Tensor:
    """Reward matching a target pose, weighted by phase-cycle command.

    Generic helper for phase-conditioned tasks (e.g. sit/stand). The command
    encodes phase as [cos(2π·phase), sin(2π·phase), 0]:
      - "approach" weight = max(0, sin(2π·phase)) — peaks at phase 0.25.
      - "return"   weight = max(0,-sin(2π·phase)) — peaks at phase 0.75.

    Args:
        std: Gaussian std per joint (rad).
        joint_indices: Optional subset of joints to evaluate (rest ignored).
        target_overrides: {joint_index: angle_rad}. Joints not listed default
            to asset.data.default_joint_pos (the home/standing pose).
        phase: "approach" or "return".
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    pose_reward = torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)

    cmd = env.command_manager.get_command(command_name)
    if phase == "approach":
        weight = torch.clamp(cmd[:, 1], min=0.0)
    else:
        weight = torch.clamp(-cmd[:, 1], min=0.0)
    return weight * pose_reward


def ground_pick_return_pose(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """Reward for returning to the standing pose after ground pick, weighted by the return phase.

    The return phase is the second half-cycle (sin < 0, phase ∈ [0.5, 1.0]),
    smoothly weighted by max(0, -sin(2π*phase)).

    Args:
        std: Gaussian std per joint (rad).
        joint_indices: Subset of joints to evaluate. Use to apply different stds
            to leg joints vs neck/head joints (call this reward twice).
    """
    asset = env.scene[asset_cfg.name]
    joint_pos  = _servo_joint_pos(env, asset)        # (num_envs, n_servo_joints)
    default_pos = _servo_default_joint_pos(env, asset)

    if joint_indices is not None:
        joint_pos   = joint_pos[:, joint_indices]
        default_pos = default_pos[:, joint_indices]

    pose_reward = torch.exp(-((joint_pos - default_pos) / std) ** 2).mean(dim=-1)

    # Return weight: max(0, -sin(2π*phase)) — peaks at 1 at phase=0.75, zero at 0.5 and 1
    cmd = env.command_manager.get_command(command_name)
    return_weight = torch.clamp(-cmd[:, 1], min=0.0)

    return return_weight * pose_reward


def ground_pick_return_upright(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.4,
    command_name: str = "twist",
) -> torch.Tensor:
    """Reward trunk verticality, weighted by the RETURN phase (stand-up aid).

    Same return weighting as ``ground_pick_return_pose`` (``max(0, -sin(2π·phase))``)
    so it only rewards being upright during the stand-up, never fighting the
    forward lean of the approach. Verticality = ``exp(-tilt²/std²)`` with the same
    tilt proxy as ``body_upright_gaussian`` (``2*(qx²+qy²) ≈ 1-cos(tilt)``). A broad
    std (0.4 rad ≈ 23°) gives gradient even from a fairly tilted crouch.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)  # qx² + qy²
    upright = torch.exp(-tilt_sq / (std * std))
    cmd = env.command_manager.get_command(command_name)
    return_weight = torch.clamp(-cmd[:, 1], min=0.0)
    return return_weight * upright


# --------------------------------------------------------------------------- #
# Ground-pick : gating de phase SEGMENTÉ (durées descente/palier/remontée/repos #
# indépendantes, au lieu de la pondération sinusoïdale max(0,±sin)).            #
#   down-gate  = phase_pose_blend(phase, descent_end, hold_end, rise_end)       #
#               0 (haut) -> 1 (descente) -> 1 (palier bas) -> 0 (remontée/repos) #
#   up-gate    = phase_rise_gate(phase, hold_end, rise_end)                      #
#               0 avant la remontée -> 0..1 (remontée) -> 1 (repos debout)       #
# --------------------------------------------------------------------------- #
def phase_rise_gate(
    phase: torch.Tensor, hold_end: float, rise_end: float
) -> torch.Tensor:
    """Gate montante pour le RETOUR : 0 avant hold_end, 0->1 sur [hold_end,
    rise_end), 1 après (repos debout)."""
    g = torch.zeros_like(phase)
    rising = (phase >= hold_end) & (phase < rise_end)
    g = torch.where(rising, (phase - hold_end) / (rise_end - hold_end), g)
    g = torch.where(phase >= rise_end, torch.ones_like(phase), g)
    return g


def _gp_phase(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0


def mouth_ground_proximity_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    std: float = 0.10,
    target_height: float = 0.0,
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """mouth_ground_proximity gaté par la down-gate segmentée (descente+palier)."""
    asset = env.scene[asset_cfg.name]
    mouth_z = asset.data.site_pos_w[:, asset_cfg.site_ids[0], 2]
    proximity = torch.exp(-((mouth_z - target_height) / std) ** 2)
    gate = phase_pose_blend(_gp_phase(env, command_name), descent_end, hold_end, rise_end)
    return gate * proximity


def mouth_perpendicular_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """mouth_perpendicular_to_ground gaté par la down-gate segmentée."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.site_quat_w[:, asset_cfg.site_ids[0], :]
    w, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    x_axis_z = 2.0 * (qx * qz - w * qy)
    alignment = -x_axis_z  # 1 = bouche pointe droit vers le bas
    gate = phase_pose_blend(_gp_phase(env, command_name), descent_end, hold_end, rise_end)
    return gate * alignment


def ground_pick_return_pose_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """ground_pick_return_pose gaté par la up-gate segmentée (remontée+repos)."""
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    default_pos = _servo_default_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        default_pos = default_pos[:, joint_indices]
    pose_reward = torch.exp(-((joint_pos - default_pos) / std) ** 2).mean(dim=-1)
    gate = phase_rise_gate(_gp_phase(env, command_name), hold_end, rise_end)
    return gate * pose_reward


def ground_pick_return_upright_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.4,
    command_name: str = "twist",
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """ground_pick_return_upright gaté par la up-gate segmentée."""
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.exp(-tilt_sq / (std * std))
    gate = phase_rise_gate(_gp_phase(env, command_name), hold_end, rise_end)
    return gate * upright


def neck_vel_descent_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
    hold_end: float = 0.35,
) -> torch.Tensor:
    """Pénalise la vitesse des joints du cou pendant la DESCENTE+palier (freine le
    piqué de la tête).

    Coût = mean(joint_vel²) sur les joints donnés, gaté à 1 pour phase < hold_end
    (descente + palier bas) et 0 ensuite (remontée + repos) -> ne gêne PAS le
    relever du cou. Retourne un coût positif ; à utiliser avec un poids négatif.
    """
    asset = env.scene[asset_cfg.name]
    vel = _servo_joint_vel(env, asset)
    if joint_indices is not None:
        vel = vel[:, joint_indices]
    cost = (vel ** 2).mean(dim=-1)
    phase = _gp_phase(env, command_name)
    gate = (phase < hold_end).to(vel.dtype)  # descente + palier bas uniquement
    return gate * cost


def sample_mouth_payload(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    min_kg: float = 0.01,
    max_kg: float = 0.04,
) -> None:
    """Event de reset : tire une masse d'objet 'tenu dans la bouche' par env (kg),
    stockée sur env._mouth_payload_kg. Utilisée par apply_mouth_payload_force."""
    buf = getattr(env, "_mouth_payload_kg", None)
    if buf is None:
        buf = torch.zeros(env.num_envs, device=env.device)
        env._mouth_payload_kg = buf
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    buf[env_ids] = torch.rand(len(env_ids), device=env.device) * (max_kg - min_kg) + min_kg


def apply_mouth_payload_force(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["jaw_soft"], site_names=["mouth_tip"]
    ),
    command_name: str = "twist",
    hold_end: float = 0.35,
    ramp: float = 0.05,
    gravity: float = 9.81,
) -> torch.Tensor:
    """Hook par-step (utilisé comme reward de poids 0) : applique le POIDS de
    l'objet tenu dans la bouche comme force externe verticale au mouth_tip, gaté
    sur la remontée (phase >= hold_end, rampe rapide au moment du 'grab').

    Émule une masse ponctuelle au bout de la bouche pendant le relever : la force
    m·g est appliquée au CoM du corps + le couple (p_mouth - p_com) × F, ce qui
    équivaut à l'appliquer au mouth_tip (bon bras de levier pour le cou). Retourne
    0 (ce n'est pas une vraie récompense — juste le hook d'application)."""
    asset: Entity = env.scene[asset_cfg.name]
    payload = getattr(env, "_mouth_payload_kg", None)
    if payload is None:
        return torch.zeros(env.num_envs, device=env.device)
    phase = _gp_phase(env, command_name)
    gate = ((phase - hold_end) / ramp).clamp(0.0, 1.0)  # 0 avant grab -> 1 après
    fz = -(gate * payload) * gravity                     # (N,) force verticale (bas)

    bid = int(asset_cfg.body_ids[0])
    sid = int(asset_cfg.site_ids[0])
    p_mouth = asset.data.site_pos_w[:, sid, :]           # (N,3)
    p_com = asset.data.body_com_pos_w[:, bid, :]         # (N,3)
    F = torch.zeros((env.num_envs, 3), device=env.device, dtype=p_mouth.dtype)
    F[:, 2] = fz
    tau = torch.cross(p_mouth - p_com, F, dim=-1)        # applique F au mouth_tip
    asset.write_external_wrench_to_sim(
        forces=F.unsqueeze(1), torques=tau.unsqueeze(1), body_ids=[bid],
    )
    return torch.zeros(env.num_envs, device=env.device)


# ==============================================================================
# Domain Randomization Events
# ==============================================================================


def randomize_delayed_actuator_gains(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    kp_range: tuple[float, float],
    kd_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    operation: str = "scale",
):
    """Randomize firmware PD gains per episode (NON-accumulating).

    Under the canonical BAM actuator (``bam.mjlab.BamActuator``) gains are scaled
    per-env via ``set_gains``/``reset_gains`` (the actuator owns ``kp_scale``/
    ``kd_scale``), so we never touch the MuJoCo model — no accumulation risk. The
    sampled per-joint factors are averaged into a single scalar per env (the
    actuator applies one scale across its joints), matching the previous behavior.
    Non-BAM actuators are skipped (e.g. the roller XmlActuator, which doesn't
    expose set_gains).

    Args:
        env: The environment
        env_ids: Environment IDs to randomize (None = all envs)
        kp_range: (min, max) for kp randomization
        kd_range: (min, max) for kd randomization
        asset_cfg: Asset configuration
        operation: unused (kept for cfg compatibility; scaling is always applied)
    """
    del operation
    from bam.mjlab import BamActuator

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]

    for actuator in asset.actuators:
        if not isinstance(actuator, BamActuator):
            continue
        n_joints = len(actuator.ctrl_ids)
        kp_samples = torch.rand(len(env_ids), n_joints, device=env.device) * (kp_range[1] - kp_range[0]) + kp_range[0]
        kd_samples = torch.rand(len(env_ids), n_joints, device=env.device) * (kd_range[1] - kd_range[0]) + kd_range[0]
        # Restore nominal first (prevents accumulation), then apply fresh scale.
        actuator.reset_gains(env_ids)
        actuator.set_gains(
            env_ids,
            kp_scale=kp_samples.mean(dim=1, keepdim=True),
            kd_scale=kd_samples.mean(dim=1, keepdim=True),
        )


@requires_model_fields("dof_frictionloss", "dof_damping")
def expand_bam_friction_fields(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
):
    """No-op startup event whose only purpose is the decorator above.

    bam's BamActuator (mjlab_frictionloss branch) writes a per-env friction
    budget into MuJoCo's dof_frictionloss/dof_damping every step, which
    requires those model fields to be expanded per world. mjlab expands
    exactly the fields declared by event functions via requires_model_fields,
    so every env using the BAM actuator must register this event.
    """


def randomize_bam_friction(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Per-episode joint-friction randomization for the BAM actuator (NON-accumulating).

    Under BAM, MuJoCo's dof_frictionloss is zeroed (BAM computes friction in
    compute()), so stock dr.dof_frictionloss is a no-op. Instead this samples a
    per-env scalar in ``scale_range`` and applies it to the FrictionDRBamActuator's
    ``friction_scale``, which multiplies BAM's velocity-independent friction budget
    (Coulomb + Stribeck + load). Restores nominal (1.0) first to avoid accumulation.
    No-op on actuators without a friction_scale hook.
    """
    from mjlab_microduck.actuator.friction_dr_bam import FrictionDRBamActuator

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]
    lo, hi = scale_range
    for actuator in asset.actuators:
        if isinstance(actuator, FrictionDRBamActuator):
            actuator.reset_friction_scale(env_ids)
            samples = torch.rand(len(env_ids), 1, device=env.device) * (hi - lo) + lo
            actuator.set_friction_scale(env_ids, samples)


def randomize_mass_and_inertia(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Randomize body mass and inertia together with the same scaling factor.

    This maintains physical consistency - mass and inertia must scale together
    to avoid creating invalid inertia tensors that cause simulation instability.

    Args:
        env: The environment
        env_ids: Environment IDs to randomize
        scale_range: (min, max) scaling factor applied to both mass and inertia
        asset_cfg: Asset configuration specifying which bodies to randomize
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]

    # Get body indices
    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = list(range(asset.num_bodies))[body_ids]
    body_indices = asset.indexing.body_ids[body_ids]

    # Sample ONE random scale per environment (applied to both mass and inertia)
    num_envs = len(env_ids)
    num_bodies = len(body_indices)
    scales = torch.rand(num_envs, num_bodies, device=env.device) * (scale_range[1] - scale_range[0]) + scale_range[0]

    # Store original values on first call
    if not hasattr(env, '_original_mass_inertia'):
        env._original_mass_inertia = {
            'mass': env.sim.model.body_mass[0, body_indices].clone(),
            'inertia': env.sim.model.body_inertia[0, body_indices].clone(),
        }

    # Reset to original first (to prevent accumulation)
    original = env._original_mass_inertia
    env.sim.model.body_mass[env_ids[:, None], body_indices] = original['mass'].unsqueeze(0).expand(num_envs, -1)
    env.sim.model.body_inertia[env_ids[:, None], body_indices] = original['inertia'].unsqueeze(0).expand(num_envs, -1, -1)

    # Apply same scale to both mass and inertia
    env.sim.model.body_mass[env_ids[:, None], body_indices] *= scales
    env.sim.model.body_inertia[env_ids[:, None], body_indices] *= scales.unsqueeze(-1)  # Scale all 3 inertia components


def standing_envs_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    standing_stages: list[dict],
) -> torch.Tensor:
    """Update the relative number of standing environments based on training progress.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused, but required by curriculum interface)
        command_name: Name of the velocity command term
        standing_stages: List of dicts with 'step' and 'rel_standing_envs' keys
            Example: [
                {"step": 0, "rel_standing_envs": 0.02},
                {"step": 1000, "rel_standing_envs": 0.1},
                {"step": 2000, "rel_standing_envs": 0.2},
            ]

    Returns:
        Current rel_standing_envs value as a tensor
    """
    del env_ids  # Unused

    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
    from typing import cast

    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None, f"Command term '{command_name}' not found"

    cfg = cast(UniformVelocityCommandCfg, command_term.cfg)

    # Update rel_standing_envs based on current step
    for stage in standing_stages:
        if env.common_step_counter > stage["step"]:
            cfg.rel_standing_envs = stage["rel_standing_envs"]

    return torch.tensor([cfg.rel_standing_envs])


def velocity_tracking_std_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    std_stages: list[dict],
) -> torch.Tensor:
    """Update velocity tracking std parameter based on training progress.

    Starts with loose std (easy rewards) to learn basic walking, then gradually
    tightens to improve velocity tracking accuracy.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused, but required by curriculum interface)
        reward_name: Name of the reward term (e.g., "track_linear_velocity")
        std_stages: List of dicts with 'step' and 'std' keys
            Example: [
                {"step": 0, "std": 0.5},      # Start loose - learn to walk
                {"step": 250, "std": 0.3},     # Moderate - refine gait
                {"step": 500, "std": 0.2},     # Strict - accurate tracking
            ]

    Returns:
        Current std value as a tensor
    """
    del env_ids  # Unused

    # Get reward term configuration
    reward_term_cfg = env.reward_manager.get_term_cfg(reward_name)

    # Update std based on current step
    current_std = std_stages[0]["std"]  # Default to first stage

    for stage in std_stages:
        if env.common_step_counter > stage["step"]:
            current_std = stage["std"]

    # Update the reward term's std parameter
    reward_term_cfg.params["std"] = current_std

    return torch.tensor([current_std])


def push_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    push_stages: list[dict],
) -> torch.Tensor:
    """Update push velocity range based on training progress.

    Starts with no/small pushes to learn clean walking, then gradually increases
    to build robustness without disrupting early learning.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused, but required by curriculum interface)
        event_name: Name of the push event term (e.g., "push_robot")
        push_stages: List of dicts with 'step' and 'velocity_range' keys
            Example: [
                {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}},
                {"step": 250, "velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}},
                {"step": 500, "velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
            ]

    Returns:
        Current max push magnitude as a tensor
    """
    del env_ids  # Unused

    # NOTE: must update the live EventManager term_cfg, not env.cfg.events —
    # EventManager.__init__ does deepcopy(cfg), so mutating env.cfg.events is a no-op.
    event_cfg = env.event_manager.get_term_cfg(event_name)

    # Update velocity_range based on current step
    current_range = push_stages[0]["velocity_range"]  # Default to first stage

    for stage in push_stages:
        if env.common_step_counter > stage["step"]:
            current_range = stage["velocity_range"]

    # Update the event configuration's velocity_range parameter
    event_cfg.params["velocity_range"] = current_range

    # Return max magnitude for logging
    max_push = max(abs(current_range["x"][0]), abs(current_range["x"][1]))
    return torch.tensor([max_push])


def wheel_friction_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    ranges_stages: list[dict],
) -> torch.Tensor:
    """Update wheel friction based on training step stages."""
    del env_ids  # Unused

    current_ranges = ranges_stages[0]["ranges"]
    for stage in ranges_stages:
        if env.common_step_counter > stage["step"]:
            current_ranges = stage["ranges"]

    env.event_manager.get_term_cfg(event_name).params["ranges"] = current_ranges
    return torch.tensor([current_ranges[0]])


def reward_weight(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    weight_stages: list[dict],
) -> torch.Tensor:
    """Step-staged reward weight curriculum.

    mjlab 1.3.0 dropped the built-in ``mdp.reward_weight`` helper, so microduck
    provides its own. ``weight_stages`` is a list of ``{"step": int, "weight":
    float}`` dicts; the weight of the latest stage whose step has elapsed is
    applied. Mutates the live RewardManager term cfg (not env.cfg, which is a
    deepcopy at manager init).
    """
    del env_ids
    term_cfg = env.reward_manager.get_term_cfg(reward_name)
    for stage in weight_stages:
        if env.common_step_counter > stage["step"]:
            term_cfg.weight = stage["weight"]
    return torch.tensor([term_cfg.weight])


def com_range_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    range_stages: list[dict],
) -> torch.Tensor:
    """Update CoM randomization range based on training progress.

    Gradually increases the CoM offset range so the robot first learns to walk
    with a small CoM uncertainty, then progressively larger.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused)
        event_name: Name of the CoM randomization event (e.g., "randomize_com")
        range_stages: List of dicts with 'step' and 'range' keys (range in meters)
            Example: [
                {"step": 0,          "range": 0.003},
                {"step": 1000 * 24,  "range": 0.005},
                {"step": 2000 * 24,  "range": 0.008},
            ]

    Returns:
        Current range value as a tensor (for logging)
    """
    del env_ids

    # NOTE: must update the live EventManager term_cfg, not env.cfg.events —
    # EventManager.__init__ does deepcopy(cfg), so mutating env.cfg.events is a no-op.
    event_cfg = env.event_manager.get_term_cfg(event_name)

    current_range = range_stages[0]["range"]
    for stage in range_stages:
        if env.common_step_counter > stage["step"]:
            current_range = stage["range"]

    event_cfg.params["ranges"] = (-current_range, current_range)
    return torch.tensor([current_range])


def slope_move_masks(distance: "torch.Tensor", size_x: float):
    """Masques de promotion/rétrogradation du curriculum de pente.

    move_up   : a parcouru plus de 40% de la tuile → il a dévalé la rampe,
                on la rend plus raide. Aligné sur la termination
                terrain_edge_reached (~3.8 m, threshold_fraction=0.95 par
                défaut sur size_x=8.0), qui termine l'épisode avant le seuil
                de moitié (4.0 m) — sans cet alignement un traverseur réussi
                n'est jamais promu.
    move_down : a à peine avancé (< 20% de la tuile) → chute/blocage précoce,
                on adoucit la rampe.
    """
    move_up = distance > size_x * 0.4
    move_down = (distance < size_x * 0.2) & (~move_up)
    return move_up, move_down


def terrain_levels_slope(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Curriculum de raideur pour roller_slope (pas de vitesse commandée).

    Progression basée sur la distance en x parcourue depuis l'origine de spawn.
    """
    asset = env.scene["robot"]
    terrain = env.scene.terrain
    assert terrain is not None
    terrain_generator = terrain.cfg.terrain_generator
    assert terrain_generator is not None

    distance = (
        asset.data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
    )
    move_up, move_down = slope_move_masks(distance, terrain_generator.size[0])
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def velocity_command_ranges_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    velocity_stages: list[dict],
    update_lin_vel_y: bool = True,
    update_ang_vel_z: bool = True,
    forward_only: bool = False,
) -> torch.Tensor:
    """Update velocity command ranges based on training progress.

    Gradually increases the commanded velocity ranges to allow the robot to learn
    higher speeds progressively. Starts with smaller ranges for stable learning,
    then expands to more challenging velocities.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused, but required by curriculum interface)
        command_name: Name of the velocity command term (e.g., "twist")
        velocity_stages: List of dicts with 'step', 'lin_vel_range', and 'ang_vel_range' keys
            Example: [
                {"step": 0, "lin_vel_range": 0.3, "ang_vel_range": 1.5},
                {"step": 500 * 24, "lin_vel_range": 0.4, "ang_vel_range": 1.75},
                {"step": 1000 * 24, "lin_vel_range": 0.5, "ang_vel_range": 2.0},
            ]

    Returns:
        Current max linear velocity as a tensor
    """
    del env_ids  # Unused

    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
    from typing import cast

    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None, f"Command term '{command_name}' not found"

    cfg = cast(UniformVelocityCommandCfg, command_term.cfg)

    # Update velocity ranges based on current step
    current_lin_vel = velocity_stages[0]["lin_vel_range"]
    current_ang_vel = velocity_stages[0]["ang_vel_range"]

    for stage in velocity_stages:
        if env.common_step_counter > stage["step"]:
            current_lin_vel = stage["lin_vel_range"]
            current_ang_vel = stage["ang_vel_range"]

    # Update command ranges
    if forward_only:
        cfg.ranges.lin_vel_x = (0.0, current_lin_vel)
    else:
        cfg.ranges.lin_vel_x = (-current_lin_vel, current_lin_vel)
    if update_lin_vel_y:
        cfg.ranges.lin_vel_y = (-current_lin_vel, current_lin_vel)
    if update_ang_vel_z:
        cfg.ranges.ang_vel_z = (-current_ang_vel, current_ang_vel)

    return torch.tensor([current_lin_vel])


def projected_gravity(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Projected gravity vector in body frame.

    Returns the gravity vector projected into the robot's body frame,
    representing pure orientation without linear acceleration.
    This is simpler than raw accelerometer and only depends on orientation.

    Returns:
        torch.Tensor: Projected gravity in body frame (num_envs, 3)
    """
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.projected_gravity_b


def _imu_misalignment_quat(env: ManagerBasedRlEnv, max_angle_rad: float) -> torch.Tensor:
    """Per-env constant IMU mounting-misalignment rotation (sampled once).

    Models a fixed small mounting/calibration error of the IMU on each robot.
    Sampled lazily on first use and cached — constant per env for the whole run
    (like a startup randomization), so it's a *systematic per-robot bias*, not
    per-step noise. Replaces the old randomize_imu_orientation event, which wrote
    site_quat (not per-env expanded under mjlab 1.3.0, and not read by the
    projected_gravity / base_ang_vel observations anyway).

    Returns a (num_envs, 4) unit quaternion (w, x, y, z).
    """
    q = getattr(env, "_imu_misalign_quat", None)
    if q is None:
        n = env.num_envs
        axis = torch.randn(n, 3, device=env.device)
        axis = axis / (torch.norm(axis, dim=-1, keepdim=True) + 1e-8)
        angle = torch.rand(n, device=env.device) * max_angle_rad  # [0, max]
        q = quat_from_angle_axis(angle, axis)
        env._imu_misalign_quat = q
    return q


def projected_gravity_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """projected_gravity with a per-env constant IMU mounting misalignment."""
    asset: Entity = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.projected_gravity_b)


def base_ang_vel_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """base angular velocity with the SAME per-env IMU misalignment as gravity."""
    asset: Entity = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.root_link_ang_vel_b)


def raw_accelerometer(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Raw accelerometer reading (includes gravity + linear acceleration).

    Returns normalized raw accelerometer which mimics what a real IMU measures.
    This is different from pure projected_gravity which only reflects orientation.
    Reads from the MuJoCo accelerometer sensor "imu_accel".

    Returns:
        torch.Tensor: Normalized raw accelerometer reading (num_envs, 3)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Access the model to find the sensor address
    # The accelerometer sensor is the 5th sensor (index 4) in robot.xml
    # Sensors: framequat, gyro, gyro, velocimeter, accelerometer, subtreeangmom
    mj_model = asset.data.model

    # Get sensor address from model arrays (sensor_adr is torch tensor)
    sensor_adr_array = mj_model.sensor_adr  # This is a TorchArray/tensor
    sensor_id = 4  # imu_accel is the 5th sensor (0-indexed)
    sensor_adr = int(sensor_adr_array[sensor_id].item())  # Convert to Python int

    # Read accelerometer data (specific force measured by sensor)
    # Shape: (num_envs, 3)
    accel_raw = asset.data.data.sensordata[:, sensor_adr:sensor_adr+3]

    # MuJoCo accelerometer measures specific force (like real sensor)
    # Negate to match convention: when at rest upright, should point down
    accel_negated = -accel_raw

    # Normalize to unit vector
    accel_norm = torch.norm(accel_negated, dim=-1, keepdim=True)
    accel_normalized = torch.where(
        accel_norm > 0.1,
        accel_negated / accel_norm,
        asset.data.projected_gravity_b  # Fallback to projected gravity
    )

    return accel_normalized

def randomize_imu_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    max_angle_deg: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Randomize IMU sensor mounting orientation by small angles.
    
    Simulates slight mounting errors or calibration offsets in the real robot.
    The IMU orientation is randomized by rotating around random axes by up to max_angle_deg.
    
    Args:
        env: The environment
        env_ids: Environment IDs to randomize
        max_angle_deg: Maximum rotation angle in degrees (default 2.0°)
        asset_cfg: Asset configuration
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)
    
    asset: Entity = env.scene[asset_cfg.name]

    # IMU site is the first site (index 0) in robot.xml
    # Sites: imu (0), left_foot (1), right_foot (2)
    site_id = 0
    
    # Store original orientation on first call
    if not hasattr(env, '_original_imu_quat'):
        env._original_imu_quat = env.sim.model.site_quat[0, site_id].clone()
    
    # Generate random rotations for each environment
    num_envs = len(env_ids)
    max_angle_rad = max_angle_deg * torch.pi / 180.0
    
    # Random rotation angles [-max_angle, +max_angle] for each axis
    angles = (torch.rand(num_envs, 3, device=env.device) * 2 - 1) * max_angle_rad
    
    # Convert Euler angles to quaternions (small angle approximation for efficiency)
    # For small angles: quat ≈ [1, θx/2, θy/2, θz/2]
    half_angles = angles / 2.0
    quats_delta = torch.zeros(num_envs, 4, device=env.device)
    quats_delta[:, 0] = 1.0  # w component
    quats_delta[:, 1:] = half_angles  # x, y, z components
    
    # Normalize the quaternion
    quats_delta = quats_delta / torch.norm(quats_delta, dim=1, keepdim=True)
    
    # Get original quaternion and apply delta rotation
    original_quat = env._original_imu_quat.unsqueeze(0).expand(num_envs, -1)
    
    # Quaternion multiplication: q_new = q_delta * q_original
    # q1 * q2 = [w1*w2 - dot(v1,v2), w1*v2 + w2*v1 + cross(v1,v2)]
    w1, x1, y1, z1 = quats_delta[:, 0], quats_delta[:, 1], quats_delta[:, 2], quats_delta[:, 3]
    w2, x2, y2, z2 = original_quat[:, 0], original_quat[:, 1], original_quat[:, 2], original_quat[:, 3]
    
    new_quat = torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,  # w
        w1*x2 + x1*w2 + y1*z2 - z1*y2,  # x
        w1*y2 - x1*z2 + y1*w2 + z1*x2,  # y
        w1*z2 + x1*y2 - y1*x2 + z1*w2,  # z
    ], dim=1)
    
    # Apply to the selected environments
    env.sim.model.site_quat[env_ids, site_id] = new_quat


def standing_phase(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Simple time-based phase for standing task.

    Returns a scalar phase value that cycles from 0 to 1 based on time.
    This allows the policy to have a sense of time progression even when standing.

    Args:
        env: The RL environment
        asset_cfg: Not used, but kept for API consistency

    Returns:
        Phase value [0, 1] as tensor of shape (num_envs, 1)
    """
    # Simple time-based phase that cycles every 2 seconds
    # This gives the policy a time-varying signal
    phase_period = 2.0  # seconds
    time = env.episode_length_buf * env.step_dt
    phase = (time % phase_period) / phase_period

    return phase.unsqueeze(-1)  # Shape: (num_envs, 1)


def air_time_adaptive(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.01,    # below this: no reward (standing)
    running_threshold: float = 0.5,     # above this: use running air-time window
    walk_threshold_min: float = 0.10,
    walk_threshold_max: float = 0.25,
    run_threshold_min: float = 0.05,
    run_threshold_max: float = 0.25,
) -> torch.Tensor:
    """Air-time reward with separate swing-time windows for walking vs running.

    - command < command_threshold  → 0 (standing, no reward)
    - command_threshold–running_threshold → walk window [walk_min, walk_max]
    - command > running_threshold  → run  window [run_min,  run_max]

    This lets the walking gait keep its deliberate 100–250 ms swing while
    running can use a faster 50–250 ms cadence.
    """
    sensor = env.scene.sensors[sensor_name]
    current_air_time = sensor.data.current_air_time  # (num_envs, num_feet)
    assert current_air_time is not None

    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])

    is_walking = ((total_speed >= command_threshold) & (total_speed < running_threshold)).float()  # (num_envs,)
    is_running = (total_speed >= running_threshold).float()

    # Per-env thresholds broadcast over feet
    tmin = (is_walking * walk_threshold_min + is_running * run_threshold_min).unsqueeze(1)
    tmax = (is_walking * walk_threshold_max + is_running * run_threshold_max).unsqueeze(1)

    in_range = (current_air_time > tmin) & (current_air_time < tmax)
    reward = torch.sum(in_range.float(), dim=1)  # sum over feet

    # Zero reward when standing
    active = (total_speed >= command_threshold).float()
    return reward * active


def stillness_at_zero_command(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    vel_std: float = 0.1,
) -> torch.Tensor:
    """Reward staying still when command is near zero.

    Returns exp(-body_vel² / vel_std²) when command < threshold, else 0.
    This is monotonically decreasing with body speed — moving faster is always
    less rewarding. There is no threshold the robot can cross to 'escape' it,
    unlike gate-based stepping penalties.
    """
    asset: Entity = env.scene[asset_cfg.name]

    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    is_standing_cmd = (total_speed < command_threshold).float()

    body_vel = torch.norm(asset.data.root_link_vel_w[:, :2], dim=1)
    stillness = torch.exp(-body_vel ** 2 / vel_std ** 2)

    return is_standing_cmd * stillness


def joint_vel_l2_when_standing(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Penalise leg joint velocities only when command is near zero.

    Targets the standing-shake problem: the policy makes rapid oscillating
    corrections around the home pose when standing. Gated on command so it
    does not affect the walking gait at all.
    """
    asset: Entity = env.scene[asset_cfg.name]

    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    is_standing_cmd = (total_speed < command_threshold).float()

    leg_indices = list(range(0, 5)) + list(range(9, 14))
    joint_vel = asset.data.joint_vel[:, leg_indices]
    vel_sq = torch.sum(joint_vel ** 2, dim=-1)

    return is_standing_cmd * vel_sq


def foot_step_penalty_when_standing(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    body_vel_threshold: float = 0.2,
    air_time_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalise stepping when at zero command and the body is not being pushed.

    Symmetric counterpart to the air_time reward:
    - air_time gives  +reward for stepping when command > threshold  (walk)
    - this gives      -reward for stepping when command < threshold  (stand)

    The body-velocity gate prevents penalising recovery steps after a push:
    if the robot is already moving fast (pushed), no penalty is applied so it
    can still take steps to catch itself.

    Returns a value in [0, 1] (use a negative weight in the config).
    """
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors["feet_ground_contact"]

    # Was either foot recently lifted? (last completed air phase > threshold)
    air_time = contact_sensor.data.last_air_time[:, :2]  # (num_envs, 2)
    any_foot_stepped = (air_time > air_time_threshold).any(dim=1).float()

    # Are we in standing mode? (command near zero)
    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    is_standing = (total_speed < command_threshold).float()

    # Is the body still? (not being pushed)
    body_vel = torch.norm(asset.data.root_link_vel_w[:, :2], dim=1)
    is_still = (body_vel < body_vel_threshold).float()

    return any_foot_stepped * is_standing * is_still


def recovery_stepping_reward(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    velocity_threshold: float = 0.3,
    air_time_threshold: float = 0.05,
) -> torch.Tensor:
    """Reward foot air time only when at zero command AND robot has high velocity (recovering from push).

    This encourages the robot to take steps to recover balance when pushed,
    but does NOT fire during normal walking (command > threshold).

    Args:
        env: The RL environment
        asset_cfg: Asset configuration (unused but kept for API consistency)
        command_name: Name of the velocity command in the command manager
        command_threshold: Speed below which the robot is considered to be in standing mode
        velocity_threshold: Linear velocity threshold to activate stepping reward (m/s)
        air_time_threshold: Minimum air time to count as a step (seconds)

    Returns:
        Reward tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Only fire for standing envs (command near zero)
    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    is_standing_cmd = (total_speed < command_threshold).float()

    # Get base linear velocity magnitude
    base_lin_vel = asset.data.root_link_vel_w[:, :3]  # (num_envs, 3)
    vel_magnitude = torch.norm(base_lin_vel[:, :2], dim=1)  # Only XY plane

    # Only reward stepping when velocity is high (being pushed)
    should_step = vel_magnitude > velocity_threshold

    # Get foot air time from contact sensor
    contact_sensor = env.scene.sensors["feet_ground_contact"]
    air_time = contact_sensor.data.last_air_time[:, :2]  # (num_envs, 2) - left and right foot

    # Reward if either foot has been in air recently
    foot_in_air = (air_time > air_time_threshold).any(dim=1)  # (num_envs,)

    # Only give reward when: standing command AND high body velocity AND foot stepped
    reward = is_standing_cmd * should_step.float() * foot_in_air.float()

    return reward


def adaptive_pose_weight(
    env: ManagerBasedRlEnv,
    base_pose_reward: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    velocity_threshold: float = 0.3,
    min_weight: float = 0.3,
) -> torch.Tensor:
    """Reduce pose tracking weight when robot has high velocity (recovering from push).

    This gives the robot freedom to deviate from the standing pose when taking
    recovery steps, while maintaining strict pose tracking when standing still.

    Args:
        env: The RL environment
        base_pose_reward: The original pose reward (before weighting)
        asset_cfg: Asset configuration (unused but kept for API consistency)
        velocity_threshold: Linear velocity threshold to start reducing weight (m/s)
        min_weight: Minimum weight multiplier (0-1) at high velocities

    Returns:
        Weighted reward tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get base linear velocity magnitude
    base_lin_vel = asset.data.root_link_vel_w[:, :3]  # (num_envs, 3)
    vel_magnitude = torch.norm(base_lin_vel[:, :2], dim=1)  # Only XY plane

    # Compute weight: 1.0 when stationary, min_weight at high velocity
    # Use smooth transition via sigmoid-like function
    weight = min_weight + (1.0 - min_weight) * torch.exp(
        -((vel_magnitude - velocity_threshold) / velocity_threshold).clamp(min=0.0) ** 2
    )

    return base_pose_reward * weight


def randomize_base_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    max_pitch_deg: float = 10.0,
    max_roll_deg: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Randomize base orientation at episode start to force reactive behavior.

    Adds random pitch and roll to the robot's base orientation at the start of
    each episode. This prevents the policy from memorizing a single initial state
    and forces it to use feedback to adapt to different orientations.

    Args:
        env: The environment
        env_ids: Environment IDs to randomize
        max_pitch_deg: Maximum pitch angle in degrees (forward/backward tilt)
        max_roll_deg: Maximum roll angle in degrees (side-to-side tilt)
        asset_cfg: Asset configuration
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]
    num_envs = len(env_ids)

    # Generate random pitch and roll angles
    max_pitch_rad = max_pitch_deg * torch.pi / 180.0
    max_roll_rad = max_roll_deg * torch.pi / 180.0

    pitch = (torch.rand(num_envs, device=env.device) * 2 - 1) * max_pitch_rad
    roll = (torch.rand(num_envs, device=env.device) * 2 - 1) * max_roll_rad
    yaw = torch.zeros(num_envs, device=env.device)  # Keep yaw at 0

    # Convert Euler angles (roll, pitch, yaw) to quaternion
    # Using the standard aerospace sequence (ZYX)
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)

    quat_w = cr * cp * cy + sr * sp * sy
    quat_x = sr * cp * cy - cr * sp * sy
    quat_y = cr * sp * cy + sr * cp * sy
    quat_z = cr * cp * sy - sr * sp * cy

    new_quat = torch.stack([quat_w, quat_x, quat_y, quat_z], dim=1)

    # Normalize quaternion
    new_quat = new_quat / torch.norm(new_quat, dim=1, keepdim=True)

    # Get root position index (freejoint starts at qpos index 0)
    # Freejoint: [x, y, z, qw, qx, qy, qz]
    root_quat_idx = 3  # Quaternion starts at index 3

    # Apply the randomized orientation to selected environments
    env.sim.data.qpos[env_ids, root_quat_idx:root_quat_idx+4] = new_quat


def set_face_down_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Set the robot to a prone (belly-down) orientation for stand-up training.

    Rotates the robot 90° forward around the pitch axis (Y) so the front/belly
    faces the ground and legs point upward. Combined with a random yaw.

    Quaternion derivation:
        quat_pitch90 = [s, 0, s, 0]   where s = sqrt(2)/2  (90° around Y)
        quat_yaw     = [cy, 0, 0, sy]
        combined     = quat_yaw * quat_pitch90 = [s*cy, -s*sy, s*cy, s*sy]
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    num = len(env_ids)

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    s = 2.0 ** -0.5  # sqrt(2)/2

    new_quat = torch.stack(
        [
            s * cy,   # w
            -s * sy,  # x
            s * cy,   # y
            s * sy,   # z
        ],
        dim=1,
    )

    # Freejoint qpos: [x, y, z, qw, qx, qy, qz, ...]
    env.sim.data.qpos[env_ids, 3:7] = new_quat
    env.sim.data.qvel[env_ids, :6] = 0.0


def set_random_prone_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    face_down_prob: float = 0.5,
    side_prob: float = 0.0,
):
    """Randomly initialize each env lying down, with random yaw.

    First ``side_prob`` of the envs lie on a SIDE (±90° roll, left/right 50/50);
    the rest split face-down / face-up by ``face_down_prob``.

    Face-down:  +90° pitch → quat = [s*cy, -s*sy,  s*cy,  s*sy]
    Face-up:    -90° pitch → quat = [s*cy,  s*sy, -s*cy,  s*sy]
    On side:    ±90° roll  → quat = yaw ⊗ roll = [s*cy, ±s*cy, ±s*sy, s*sy]

    Side spawns were added 2026-09 (protective-fall velstand run 1): a headless
    eval showed 79% of pushed falls end ON THE SIDE, 20% face-up, 0% face-down —
    the dominant fallen state had no reverse-curriculum data at all.

    Args:
        face_down_prob: probability of face-down (vs face-up) among the non-side envs.
        side_prob: fraction of envs placed on a side.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    num = len(env_ids)

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    s = 2.0 ** -0.5  # sqrt(2)/2

    face_down = torch.stack([ s * cy, -s * sy,  s * cy,  s * sy], dim=1)
    face_up   = torch.stack([ s * cy,  s * sy, -s * cy,  s * sy], dim=1)
    sign = torch.where(torch.rand(num, device=env.device) < 0.5, 1.0, -1.0)
    on_side  = torch.stack([ s * cy, sign * s * cy, sign * s * sy, s * sy], dim=1)

    u = torch.rand(num, device=env.device)
    side_mask = u < side_prob
    mask = torch.rand(num, device=env.device) < face_down_prob  # True → face-down
    new_quat = torch.where(mask.unsqueeze(1), face_down, face_up)
    new_quat = torch.where(side_mask.unsqueeze(1), on_side, new_quat)

    env.sim.data.qpos[env_ids, 3:7] = new_quat
    env.sim.data.qvel[env_ids, :6] = 0.0


def set_random_ground_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    face_down_prob: float = 0.4,
    face_up_prob: float = 0.4,
    sitting_prob: float = 0.2,
    standing_prob: float = 0.0,
    prone_z_min: float = 0.20,
    prone_z_max: float = 0.25,
    sitting_z_min: float = 0.07,
    sitting_z_max: float = 0.09,
    standing_z_min: float = 0.11,
    standing_z_max: float = 0.12,
    sitting_joint_overrides: Optional[dict] = None,
    sitting_joint_noise_std: float = 0.0,
    sitting_tilt_max: float = 0.0,
    face_up_roll_max: float = 0.0,
):
    """Reset to a random ground state: face-down, face-up, sitting, or standing.

    Broader than ``set_random_prone_orientation`` — used by the stand-up env so
    the policy learns to recover from any plausible pose, including the sitting
    keyframe (rest state of the sit policy) and an already-standing pose (so it
    also learns to *hold* a stand, not only to rise).

    Modes (probabilities are normalized; they need not sum to 1.0):
      - face-down (belly to floor): +90° pitch, random yaw, z in [prone_z_min, prone_z_max].
      - face-up   (back to floor):  -90° pitch, random yaw, z in [prone_z_min, prone_z_max].
      - sitting:                    upright (±sitting_tilt_max), random yaw, z low,
                                    joints set to ``sitting_joint_overrides``.
      - standing:                   upright (±sitting_tilt_max), random yaw, z in
                                    [standing_z_min, standing_z_max], joints left at
                                    HOME (whatever ``reset_robot_joints`` set).

    Args:
        sitting_joint_overrides: ``{qpos_joint_index: angle_rad}`` to write into
            ``qpos[7+idx]`` for envs sampled into the sitting bucket. ``None``
            keeps joints at whatever ``reset_robot_joints`` already set.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    num = len(env_ids)

    total = face_down_prob + face_up_prob + sitting_prob + standing_prob
    p_fd  = face_down_prob / total
    p_fu  = (face_down_prob + face_up_prob) / total
    p_sit = (face_down_prob + face_up_prob + sitting_prob) / total

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    s = 2.0 ** -0.5  # sqrt(2)/2

    face_down = torch.stack([ s * cy, -s * sy,  s * cy,  s * sy], dim=1)
    face_up   = torch.stack([ s * cy,  s * sy, -s * cy,  s * sy], dim=1)
    # Upright sitting: yaw-only by default, with optional ±sitting_tilt_max
    # pitch/roll noise so the policy doesn't overfit to perfectly-upright starts.
    if sitting_tilt_max > 0.0:
        pitch = (torch.rand(num, device=env.device) * 2 - 1) * sitting_tilt_max
        roll  = (torch.rand(num, device=env.device) * 2 - 1) * sitting_tilt_max
        cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
        cr = torch.cos(roll  * 0.5); sr = torch.sin(roll  * 0.5)
        # ZYX intrinsic Euler → quaternion (yaw * pitch * roll).
        sit_w = cr * cp * cy + sr * sp * sy
        sit_x = sr * cp * cy - cr * sp * sy
        sit_y = cr * sp * cy + sr * cp * sy
        sit_z = cr * cp * sy - sr * sp * cy
        sitting = torch.stack([sit_w, sit_x, sit_y, sit_z], dim=1)
    else:
        sitting = torch.stack([cy, torch.zeros_like(cy), torch.zeros_like(cy), sy], dim=1)

    u = torch.rand(num, device=env.device)
    is_fd    = u < p_fd
    is_fu    = (u >= p_fd) & (u < p_fu)
    is_sit   = (u >= p_fu) & (u < p_sit)
    is_stand = u >= p_sit

    # Face-up partial-roll noise: rotate the supine pose about the body's long
    # axis by uniform ±face_up_roll_max. WHY (2026-07, back-recovery was
    # seed-lucky): the reward landscape between supine and prone is FLAT —
    # upright_linear (cos tilt) is ≈0 through the whole roll, height doesn't
    # change — so rolling off the back only pays via the front-rise path that
    # follows, a long-horizon dependency that noisy exploration rarely finds
    # from a perfectly flat supine start. With roll noise, a fraction of
    # face-up spawns start near-on-side (partway along the roll): the policy
    # learns roll-completion from easy starts and generalizes back to flat
    # supine — a built-in reverse curriculum. Uniform sampling keeps every
    # difficulty represented (flat back |roll|<15° ≈ 17% at ±90°), so no
    # annealing schedule is needed, and varied post-fall poses are realistic
    # DR for deployment anyway.
    if face_up_roll_max > 0.0:
        theta = (torch.rand(num, device=env.device) * 2 - 1) * face_up_roll_max
        ct = torch.cos(theta * 0.5)
        st = torch.sin(theta * 0.5)
        # Log-roll = rotation about the body's LONG axis, which is body z (the
        # spine: trunk z is up when standing → horizontal when lying). NOT body
        # x — supine leaves body x pointing skyward, so an x-roll would only
        # spin the robot in place like the yaw noise already does.
        # Body-frame rotation → right-multiply: q_fu ⊗ [ct, 0, 0, st].
        w, x, y, z = face_up[:, 0], face_up[:, 1], face_up[:, 2], face_up[:, 3]
        face_up = torch.stack(
            [
                w * ct - z * st,
                x * ct + y * st,
                y * ct - x * st,
                w * st + z * ct,
            ],
            dim=1,
        )

    # Sitting and standing share the same upright orientation (identity + optional
    # ±sitting_tilt_max); they differ only in trunk height and joint pose.
    new_quat = face_down.clone()
    new_quat[is_fu]    = face_up[is_fu]
    new_quat[is_sit]   = sitting[is_sit]
    new_quat[is_stand] = sitting[is_stand]

    # Random z per env: prone heights for face-down/up, low for sit, ~standing for stand.
    z_prone = torch.rand(num, device=env.device) * (prone_z_max - prone_z_min) + prone_z_min
    z_sit   = torch.rand(num, device=env.device) * (sitting_z_max - sitting_z_min) + sitting_z_min
    z_stand = torch.rand(num, device=env.device) * (standing_z_max - standing_z_min) + standing_z_min
    new_z = z_prone.clone()
    new_z = torch.where(is_sit, z_sit, new_z)
    new_z = torch.where(is_stand, z_stand, new_z)

    env.sim.data.qpos[env_ids, 2]   = new_z + _env_origin_z(env, env_ids)
    env.sim.data.qpos[env_ids, 3:7] = new_quat
    env.sim.data.qvel[env_ids, :6]  = 0.0

    # Sitting-bucket joint overrides (e.g. knee/ankle bent to keyframe).
    # Override keys are SERVO indices (14-joint layout); translate to entity
    # joint indices so models with interleaved passive_* joints (backlash)
    # write the intended joints. qpos column = 7 + entity joint index
    # (robot free joint first, all hinges 1-dof).
    asset: Entity = env.scene[asset_cfg.name]
    servo_ids = _servo_joint_ids(env, asset)
    if sitting_joint_overrides:
        sit_env_ids = env_ids[is_sit]
        if len(sit_env_ids) > 0:
            for jnt_idx, angle in sitting_joint_overrides.items():
                env.sim.data.qpos[sit_env_ids, 7 + servo_ids[jnt_idx]] = angle

    # Joint noise for sitting envs: Gaussian noise on every actuated joint
    # so the policy sees a distribution of plausible "sit" starts rather than
    # a single canonical pose. Captures real-world transfer where the robot's
    # joint angles won't match the SIT keyframe exactly when the standup
    # policy takes over from the sit policy.
    if sitting_joint_noise_std > 0.0:
        sit_env_ids = env_ids[is_sit]
        if len(sit_env_ids) > 0:
            # Servo joints only: passive_* joints (backlash hinges) have tiny
            # ranges and must stay at 0 on reset.
            n_sit = len(sit_env_ids)
            cols = torch.tensor([7 + j for j in servo_ids], device=env.device, dtype=torch.long)
            noise = torch.randn(n_sit, len(cols), device=env.device) * sitting_joint_noise_std
            env.sim.data.qpos[sit_env_ids.unsqueeze(1).long(), cols.unsqueeze(0)] += noise


# Deep-crouch anchor pose (velstand run-5): the "stuck" mid-recovery basin —
# knees folded under the body, trunk pitched forward, feet flat. Values chosen
# by extending the HOME zig-zag (hip fwd / knee back / ankle fwd, sign
# conventions per the SIT keyframe fold directions) to deep flexion, inside
# the ±1.57 joint limits. hip_yaw/hip_roll/neck stay at HOME.
_CROUCH_ANCHOR_BY_NAME = {
    "left_hip_pitch": -1.15,
    "left_knee": 1.25,
    "left_ankle": 1.05,
    "right_hip_pitch": 1.15,
    "right_knee": -1.25,
    "right_ankle": -1.05,
}


def set_random_crouch_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    depth_min: float = 0.35,
    depth_max: float = 1.0,
    pitch_max_deg: float = 55.0,
    joint_noise: float = 0.12,
    z_stand: float = 0.115,
    z_deep: float = 0.06,
):
    """Reset selected envs into a random mid-recovery crouch.

    Reverse curriculum for the recovery last mile (velstand run-5 lesson):
    prone-init episodes spend most of their fallen budget getting TO the deep
    crouch and are recycled shortly after reaching it, so the crouch→stand
    mile gets almost no on-policy data — the policy converged to parking
    there. Seeding resets ACROSS that mile (depth λ ∈ [depth_min, depth_max]
    between standing and the deep-crouch anchor, trunk pitch and z scaled
    with λ) makes the frontier dense from step 0 of the episode.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    num = len(env_ids)
    asset: Entity = env.scene[asset_cfg.name]

    lam = torch.rand(num, device=env.device) * (depth_max - depth_min) + depth_min

    # Joints: lerp HOME → anchor on the leg pitch chain, uniform noise on the
    # servo joints only (passive_* backlash hinges have ±1° ranges — noise
    # there would spawn them pinned outside their limits).
    joints = asset.data.default_joint_pos[env_ids].clone()
    for name, anchor in _CROUCH_ANCHOR_BY_NAME.items():
        ids, _ = asset.find_joints(f"^{name}$")
        j = ids[0]
        joints[:, j] = joints[:, j] + lam * (anchor - joints[:, j])
    noise_mask = torch.zeros(joints.shape[1], device=joints.device)
    noise_mask[_servo_joint_ids(env, asset)] = 1.0
    joints += (torch.rand_like(joints) * 2 - 1) * joint_noise * noise_mask

    # Base orientation: forward pitch scaled with depth (the stuck basin is a
    # forward crouch from both fall directions), random yaw, small roll noise.
    pitch = lam * math.radians(pitch_max_deg) \
        + (torch.rand(num, device=env.device) * 2 - 1) * math.radians(10.0)
    pitch = torch.clamp(pitch, min=math.radians(5.0))
    roll = (torch.rand(num, device=env.device) * 2 - 1) * math.radians(8.0)
    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5); sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5); sr = torch.sin(roll * 0.5)
    # ZYX intrinsic Euler → quaternion (yaw * pitch * roll), as in
    # set_random_ground_state's sitting branch.
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quat = torch.stack([qw, qx, qy, qz], dim=1)

    # Trunk height scaled with depth, small upward margin to settle cleanly.
    z = z_stand + lam * (z_deep - z_stand) \
        + torch.rand(num, device=env.device) * 0.01

    env.sim.data.qpos[env_ids, 2] = z + _env_origin_z(env, env_ids)
    env.sim.data.qpos[env_ids, 3:7] = quat
    env.sim.data.qpos[env_ids, 7:] = joints
    env.sim.data.qvel[env_ids, :] = 0.0


def randomize_servo_joints_uniform(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    range_frac: float = 0.8,
):
    """Sample every servo joint uniformly over the central ``range_frac`` of its
    limits for ``env_ids``; zero joint velocities. Uses the entity write API, so it
    is correct on backlash/roller models where passive joints interleave."""
    asset: Entity = env.scene[asset_cfg.name]
    ids = torch.as_tensor(_servo_joint_ids(env, asset), device=env.device, dtype=torch.long)
    lim = asset.data.joint_pos_limits[env_ids][:, ids]  # (n, S, 2)
    lo, hi = lim[..., 0], lim[..., 1]
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * range_frac
    sample = mid + (torch.rand(len(env_ids), len(ids), device=env.device) * 2.0 - 1.0) * half
    pos = asset.data.joint_pos[env_ids].clone()
    pos[:, ids] = sample
    asset.write_joint_position_to_sim(pos, env_ids=env_ids)
    asset.write_joint_velocity_to_sim(torch.zeros_like(pos), env_ids=env_ids)


def maybe_set_random_prone_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    prone_prob: float = 0.0,
    face_down_prob: float = 0.5,
    prone_z_min: float = 0.20,
    prone_z_max: float = 0.25,
    crouch_prob: float = 0.0,
    side_prob: float = 0.0,
    joint_random_prob: float = 0.0,
    joint_range_frac: float = 0.8,
    joint_random_extra_z: float = 0.06,
    so3_prob: float = 0.0,
    so3_extra_z: float = 0.04,
    sit_prob: float = 0.0,
    sit_params: Optional[dict] = None,
):
    """Reset event that overrides orientation to prone with probability `prone_prob`.

    ``so3_prob`` (2026-10, velstand stand-up coverage): fraction of the prone
    slice that gets a UNIFORMLY random orientation instead of an exact ±90°
    one, always with randomized servo joints (head included) and
    ``joint_random_extra_z + so3_extra_z`` of extra clearance — the robot drops
    a few cm and lands in whatever rest state that pose gives. Covers the
    "put down / fell somewhere odd" starts the ±90° HOME-joint spawns never show.

    ``sit_prob``: an exclusive slice (after prone and crouch) reset into the
    sitting bucket of ``set_random_ground_state`` with ``sit_params`` (joint
    overrides, noise, tilt, z band).

    ``joint_random_extra_z``: extra spawn clearance for the joint-randomized
    envs. Randomly folded legs reach ~10 cm below the trunk; on rough terrain
    they interpenetrate a step/slope at spawn (measured 800-1200 N spikes vs
    ~110 N for HOME joints). The short extra drop costs ~70 N.

    ``side_prob`` (fraction of the prone slice lying on a side) is passed through
    to set_random_prone_orientation.

    ``joint_random_prob``: fraction of the prone slice whose SERVO joints are
    re-sampled uniformly over the central ``joint_range_frac`` of each joint's
    limits (velocities zeroed). Post-fall-like spawns (2026-09-10, protective
    fall run 4): a real fall leaves the legs wherever the gait had them — hip
    roll pinned at its limit, head yaw 1.7 rad off, knees anywhere — and the
    policy recovered only 58-77% of face-up landings after a push vs 100% from
    HOME-pose face-up spawns. The remaining fraction keeps the HOME pose (the
    daemon's stand-from-init case).

    With prob `prone_prob`, replaces the upright orientation (already set by
    reset_base) with a prone orientation; otherwise leaves it upright. Among the
    overridden envs, `face_down_prob` picks face-down (belly) vs face-up (back).

    Also lifts z to [prone_z_min, prone_z_max] for the overridden envs so the
    head/neck clearance is sufficient — the vel-env reset z (~0.125) would
    clip the head through the ground at 90° pitch.

    At prone_prob=2/3 and face_down_prob=0.5 you get a balanced 33/33/33 split
    of upright/face-down/face-up resets, which is the standard mixture for
    learning fall recovery alongside normal upright start.

    With ``crouch_prob`` > 0, an additional exclusive slice of envs is reset
    into a random mid-recovery crouch via ``set_random_crouch_state`` (reverse
    curriculum for the recovery last mile — see its docstring).
    """
    if prone_prob <= 0.0 and crouch_prob <= 0.0 and sit_prob <= 0.0:
        return
    # env_ids=None means "all envs" (the initial global reset passes None —
    # the old early-return silently skipped prone init there).
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    env_ids_t = env_ids.to(env.device, dtype=torch.long) if isinstance(env_ids, torch.Tensor) else torch.tensor(env_ids, device=env.device, dtype=torch.long)
    # One draw partitions envs into exclusive prone / crouch / untouched slices.
    u = torch.rand(len(env_ids_t), device=env.device)
    selected = env_ids_t[u < prone_prob]
    crouch_selected = env_ids_t[(u >= prone_prob) & (u < prone_prob + crouch_prob)]
    sit_selected = env_ids_t[(u >= prone_prob + crouch_prob) & (u < prone_prob + crouch_prob + sit_prob)]
    if len(selected) > 0:
        set_random_prone_orientation(
            env, selected, asset_cfg=asset_cfg, face_down_prob=face_down_prob, side_prob=side_prob
        )
        # Override z so the prone body has head/neck clearance when settling.
        z = torch.rand(len(selected), device=env.device) * (prone_z_max - prone_z_min) + prone_z_min
        env.sim.data.qpos[selected, 2] = z + _env_origin_z(env, selected)
        so3 = torch.rand(len(selected), device=env.device) < so3_prob
        if so3.any():
            ids = selected[so3]
            env.sim.data.qpos[ids, 3:7] = _uniform_random_quat(len(ids), env.device)
            env.sim.data.qpos[ids, 2] += so3_extra_z
        if joint_random_prob > 0.0 or so3.any():
            jr = selected[(torch.rand(len(selected), device=env.device) < joint_random_prob) | so3]
            if len(jr) > 0:
                randomize_servo_joints_uniform(env, jr, asset_cfg=asset_cfg, range_frac=joint_range_frac)
                env.sim.data.qpos[jr, 2] += joint_random_extra_z
    if len(crouch_selected) > 0:
        set_random_crouch_state(env, crouch_selected, asset_cfg=asset_cfg)
    if len(sit_selected) > 0:
        set_random_ground_state(
            env, sit_selected, asset_cfg=asset_cfg,
            face_down_prob=0.0, face_up_prob=0.0, sitting_prob=1.0, standing_prob=0.0, **(sit_params or {}),
        )


def _uniform_random_quat(n: int, device) -> torch.Tensor:
    """Uniform random unit quaternions (w, x, y, z) — Shoemake's method."""
    a, b, c = torch.rand(n, 3, device=device).unbind(1)
    return torch.stack([
        torch.sqrt(1 - a) * torch.sin(2 * math.pi * b), torch.sqrt(1 - a) * torch.cos(2 * math.pi * b),
        torch.sqrt(a) * torch.sin(2 * math.pi * c), torch.sqrt(a) * torch.cos(2 * math.pi * c),
    ], dim=1)


def event_param_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    param_stages: list[dict],
) -> torch.Tensor:
    """Mutate an event term's params at scheduled steps.

    Mirror of termination_param_curriculum but for events. Uses the live
    EventManager term cfg via get_term_cfg, since env.cfg.events is a deepcopy.
    param_stages: list of {step: int, params: dict}. Shallow-merged into the
    live event term's params at the latest matching stage.
    """
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    current = param_stages[0]["params"]
    for stage in param_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["params"]
    event_cfg.params.update(current)
    first_val = next(iter(current.values()))
    return torch.tensor(float(first_val) if isinstance(first_val, (int, float)) else 0.0)


def face_down_prob_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    prob_stages: list[dict],
) -> torch.Tensor:
    """Ramp face_down_prob on a reset event over training.

    Args:
        event_name: name of the event term using set_random_prone_orientation
        prob_stages: list of {step: int, prob: float}. Higher prob = more
            face-down resets (easier task); ramp toward 0.5 as training proceeds.
    """
    del env_ids

    # NOTE: must update the live EventManager term_cfg, not env.cfg.events —
    # EventManager.__init__ does deepcopy(cfg), so mutating env.cfg.events is a no-op.
    event_cfg = env.event_manager.get_term_cfg(event_name)

    current_prob = prob_stages[0]["prob"]
    for stage in prob_stages:
        if env.common_step_counter > stage["step"]:
            current_prob = stage["prob"]

    event_cfg.params["face_down_prob"] = current_prob
    return torch.tensor([current_prob])


class VelocityCommandCommandOnly(UniformVelocityCommand):
    """Like UniformVelocityCommand but only draws the command arrows (no actual velocity arrows)."""

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        # Turn-in-place practice: for a fraction of envs, zero the linear velocity
        # and force a meaningful (away-from-zero) yaw command. Independent uniform
        # sampling almost never produces "lin≈0, |ang| large" (~2% of samples), so
        # spinning on the spot was effectively untrained → slow/unstable real-robot
        # turning. Mirrors the base rel_forward_envs mechanism.
        p = getattr(self.cfg, "rel_turn_in_place_envs", 0.0)
        if p <= 0.0:
            return
        r = torch.empty(len(env_ids), device=self.device)
        turn_ids = env_ids[r.uniform_(0.0, 1.0) < p]
        if len(turn_ids) == 0:
            return
        self.vel_command_b[turn_ids, 0] = 0.0
        self.vel_command_b[turn_ids, 1] = 0.0
        lo, hi = self.cfg.ranges.ang_vel_z
        maxr = max(abs(lo), abs(hi))
        rr = torch.empty(len(turn_ids), device=self.device)
        sign = torch.where(rr.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
        lo_frac = getattr(self.cfg, "turn_in_place_min_frac", 0.4)
        mag = torch.empty(len(turn_ids), device=self.device).uniform_(lo_frac * maxr, maxr)
        self.vel_command_b[turn_ids, 2] = sign * mag
        # These envs must actually turn — un-mark them as standing (which would
        # zero the command) and refresh the world-frame reference copy.
        self.is_standing_env[turn_ids] = False
        self.vel_command_w[turn_ids] = self.vel_command_b[turn_ids]

    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
        batch = visualizer.env_idx
        if batch >= self.num_envs:
            return

        cmds = self.command.cpu().numpy()
        base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
        base_quat_w = self.robot.data.root_link_quat_w
        base_mat_ws = matrix_from_quat(base_quat_w).cpu().numpy()

        base_pos_w = base_pos_ws[batch]
        base_mat_w = base_mat_ws[batch]
        cmd = cmds[batch]

        if np.linalg.norm(base_pos_w) < 1e-6:
            return

        def local_to_world(vec: np.ndarray) -> np.ndarray:
            return base_pos_w + base_mat_w @ vec

        scale = self.cfg.viz.scale * 2.0
        z_offset = self.cfg.viz.z_offset

        # Command linear velocity arrow (blue).
        cmd_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
        cmd_lin_to = local_to_world(
            (np.array([0, 0, z_offset]) + np.array([cmd[0], cmd[1], 0])) * scale
        )
        visualizer.add_arrow(cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015)


@_dataclass(kw_only=True)
class VelocityCommandCommandOnlyCfg(UniformVelocityCommandCfg):
    # Fraction of envs commanded to turn in place (lin=0, |ang| forced to
    # [0.4·max, max]) each resample. 0 = disabled (base uniform sampling only).
    rel_turn_in_place_envs: float = 0.0
    # Lower bound of the forced turn-in-place |wz|, as a fraction of the range max.
    # 0.4 (historical) means in-place yaw below 0.4 rad/s is never trained (standing
    # envs zero the whole command; uniform sampling never gives lin == 0).
    turn_in_place_min_frac: float = 0.4

    def build(self, env: ManagerBasedRlEnv) -> "VelocityCommandCommandOnly":
        return VelocityCommandCommandOnly(self, env)


class RelativeHeadingVelocityCommand(VelocityCommandCommandOnly):
    """Velocity command where cmd[2] is the heading error in the robot's body frame.

    cmd[0] = lin_vel_x  (throttle: 0=coast, +push, -brake)
    cmd[1] = lin_vel_y  (unused, 0)
    cmd[2] = heading_error  (+ = target is to the right/CW, - = to the left/CCW)
             0 → go straight, ±max = target is max_angle rad to the right/left

    During training: a random world-frame heading is sampled at each episode reset.
    At every step, cmd[2] = clamp(wrap(current_yaw - target_yaw), ±max_angle).
    Positive when the robot is pointing CCW (left) of the target → needs to turn right.

    At inference: the user feeds cmd[2] directly.  Holding cmd[2] = constant gives
    a proportional heading correction = approximately constant turn rate.

    Set heading_command=False and rel_heading_envs=0.0 in the cfg (we handle
    heading internally).  ang_vel_z range in cfg is used as the clip limit for cmd[2].
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        # Sampled target heading per env, world frame (rad)
        self._target_heading_w = torch.zeros(self.num_envs, device=self.device)
        # Clip limit for cmd[2]: use ang_vel_z[1] from cfg (the positive bound)
        ang_rng = cfg.ranges.ang_vel_z
        self._heading_max = float(ang_rng[1]) if ang_rng else 1.0

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        n = len(env_ids)
        # Sample random world-frame target heading uniformly in [-π, π]
        self._target_heading_w[env_ids] = (
            torch.rand(n, device=self.device) * 2.0 * math.pi - math.pi
        )
        # Zero ang_vel slot; _update_command will fill it each step
        self.vel_command_b[env_ids, 2] = 0.0

    def _update_command(self) -> None:
        # Do NOT call super()._update_command() — it would run the heading
        # proportional controller and overwrite cmd[2] with a yaw rate.
        # Instead recompute heading error from scratch each step.
        quat = self.robot.data.root_link_quat_w  # (N, 4) [w, x, y, z]
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        current_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        # Positive = target is CCW (left) of robot → turn left. Standard convention.
        delta = self._target_heading_w - current_yaw
        heading_error = torch.atan2(torch.sin(delta), torch.cos(delta))
        self.vel_command_b[:, 2] = heading_error.clamp(-self._heading_max, self._heading_max)

    def _update_metrics(self) -> None:
        pass  # No velocity tracking metrics for heading command


class RelativeHeadingVelocityCommandCfg(UniformVelocityCommandCfg):
    def build(self, env: ManagerBasedRlEnv) -> "RelativeHeadingVelocityCommand":
        return RelativeHeadingVelocityCommand(self, env)


def heading_tracking_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float = 0.5,
) -> torch.Tensor:
    """Reward for reducing heading error when cmd[2] encodes heading error.

    Returns exp(-cmd[2]² / std²).
    - At error = 0 (on heading): reward = 1.0.
    - At error = std: reward ≈ 0.37 (strong gradient).
    - At error = 1.0 rad with std=0.5: reward ≈ 0.018 (nearly zero).

    std=0.5 rad (≈28°) gives a meaningful gradient across the expected range.
    """
    cmd = env.command_manager.get_command(command_name)
    heading_error = cmd[:, 2]
    return torch.exp(-(heading_error ** 2) / (std ** 2))


def skating_air_time_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    threshold_min: float = 0.05,
    threshold_max: float = 0.4,
    vel_gate_ref: float = 0.0,
) -> torch.Tensor:
    """Reward feet air time only when pushing (cmd_x > 0).

    Encourages the robot to lift each foot during the recovery phase of the
    skating stroke rather than dragging it on the ground.
    Scaled by cmd_x so the incentive grows with push intensity.

    When ``vel_gate_ref`` > 0 the reward is also multiplied by a forward-speed
    gate so lifting feet without propelling the body (tap-dancing on the spot)
    earns nothing. ``threshold_min`` sets the shortest swing that counts — raise
    it to forbid a frantic high-cadence flutter.
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    current_air_time = sensor.data.current_air_time
    assert current_air_time is not None

    in_range = (current_air_time > threshold_min) & (current_air_time < threshold_max)
    reward = torch.sum(in_range.float(), dim=1)

    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    reward = reward * torch.clamp(cmd_x, min=0.0)
    gate = _forward_progress_gate(env, vel_gate_ref)
    if gate is not None:
        reward = reward * gate
    return reward


def _forward_progress_gate(env: ManagerBasedRlEnv, v_ref: float) -> torch.Tensor | None:
    """0→1 ramp in body forward speed: 0 when standing still, 1 at/above v_ref.

    Used to gate stride-shaping rewards so that stepping which does NOT propel
    the body (e.g. tap-dancing on the spot) earns nothing — the reward for the
    FORM of a stride is only paid when the stride actually does its JOB (moving
    forward). Returns None when disabled (v_ref <= 0)."""
    if v_ref <= 0.0:
        return None
    v_fwd = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    return (v_fwd.clamp(min=0.0) / v_ref).clamp(max=1.0)


def single_support_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    vel_gate_ref: float = 0.0,
    double_penalty: float = 0.25,
) -> torch.Tensor:
    """Reward single-support (a skating stride), mildly discourage the swizzle.

    Real skating is a STRIDE: push off one blade while the other swings, i.e.
    single support that alternates left/right. A symmetric swizzle keeps BOTH
    blades grounded the whole time and still spins the wheels, so wheel_speed
    alone converges to it.

    Per step, counting blades in contact:
      - exactly 1 blade down (stride)  → + clamp(cmd_x,0) · gate
      - 2 blades down    (double supp) → − double_penalty · clamp(cmd_x,0)
      - 0 blades down    (flight/hop)  →  0

    The POSITIVE single-support reward is gated by forward speed (``vel_gate_ref``)
    so stepping in place (no propulsion) earns nothing — kills the tap-dance hack.
    The double-support penalty is small and UNGATED: brief double support during
    weight transfer / push-off is NORMAL skating, so we only lightly discourage
    PERMANENT double support (the swizzle) rather than forbid it. The real
    anti-swizzle signal is skating_air_time — the swizzle never lifts a foot.
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time  # (num_envs, num_feet)
    assert contact_time is not None

    n_contact = torch.sum((contact_time > 0.0).float(), dim=1)  # (num_envs,)
    single = (n_contact == 1).float()
    double = (n_contact >= 2).float()

    cmd_x = torch.clamp(env.command_manager.get_command(command_name)[:, 0], min=0.0)
    single_r = single * cmd_x
    gate = _forward_progress_gate(env, vel_gate_ref)
    if gate is not None:
        single_r = single_r * gate
    return single_r - double_penalty * double * cmd_x


def glide_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    vel_ref: float = 0.2,
    stillness_std: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=(r".*(hip|knee|ankle).*",)
    ),
) -> torch.Tensor:
    """Reward the GLIDE phase of a stride: coast on ONE blade with quiet legs.

    Nothing else rewards gliding — skating_air_time pays each swing, so the policy
    maximises swing FREQUENCY (frantic kicking). This term pays staying on one
    foot and coasting, giving the policy a reason to slow down and commit to each
    stroke:

        reward = single_support · forward_gate · stillness · (cmd_x >= 0)

    - single_support: exactly ONE blade in contact. REQUIRED — this is the fix vs
      the earlier broken glide, which omitted it and let a two-blade swizzle-coast
      farm the reward and regress the gait.
    - forward_gate = clamp(v_fwd,0,vel_ref)/vel_ref → 0 when not moving forward.
    - stillness = exp(-Σ leg_joint_vel² / stillness_std²) → high only when legs
      are quiet; a kick (fast joint motion) gets ~0, so only a real glide pays.
    - active on push/coast only (cmd_x >= 0); silent on brake.
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time  # (num_envs, num_feet)
    assert contact_time is not None
    single = (torch.sum((contact_time > 0.0).float(), dim=1) == 1).float()

    forward_gate = _forward_progress_gate(env, vel_ref)
    if forward_gate is None:
        forward_gate = torch.ones(env.num_envs, device=env.device)

    asset: Entity = env.scene[asset_cfg.name]
    joint_vel_sq = torch.sum(
        torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1
    )
    stillness = torch.exp(-joint_vel_sq / stillness_std ** 2)

    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    active = (cmd_x >= 0.0).float()
    return single * forward_gate * stillness * active


def leg_symmetry_reward(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_bases: tuple = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"),
) -> torch.Tensor:
    """Reward left/right legs mirroring — the swizzle's defining symmetry.

    The robot uses mirrored L/R sign conventions, so a bilaterally-symmetric config
    satisfies q_left + q_right ≈ 0 per matched joint pair. Returns
    ``-mean_pairs |q_left + q_right|`` (L1, constant gradient); use with a POSITIVE
    weight so asymmetry is penalised and the symmetric swizzle is favoured. L/R index
    pairs are resolved once by name and cached on env.
    """
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_leg_sym_ids"):
        left, right = [], []
        for base in joint_bases:
            li, _ = asset.find_joints([f"left_{base}"])
            ri, _ = asset.find_joints([f"right_{base}"])
            left.append(li[0])
            right.append(ri[0])
        env._leg_sym_ids = (
            torch.tensor(left, device=env.device),
            torch.tensor(right, device=env.device),
        )
    lids, rids = env._leg_sym_ids
    q = asset.data.joint_pos
    return -torch.abs(q[:, lids] + q[:, rids]).mean(dim=-1)


def grounded_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
) -> torch.Tensor:
    """Reward BOTH blades in contact — a classic swizzle stays grounded (no lifting).

    Mirror of single_support_reward but rewarding double support (n_contact >= 2),
    scaled by |cmd_x| so it shapes the push phase in EITHER direction (forward or
    backward — the swizzle env drives cmd_x < 0 as "go backward").
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time  # (num_envs, num_feet)
    assert contact_time is not None
    n_contact = torch.sum((contact_time > 0.0).float(), dim=1)
    grounded = (n_contact >= 2).float()
    cmd_x = torch.abs(env.command_manager.get_command(command_name)[:, 0])
    return grounded * cmd_x


def gait_symmetry_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Penalize lopsided left/right foot usage (one blade doing most of the work).

    With symmetry augmentation OFF, nothing stops the policy learning an asymmetric
    stride that pushes mostly with one leg — which veers and destabilises (esp. at
    launch). Accumulates per-foot swing time over the episode and penalises the
    normalised imbalance |L - R| / (L + R):
      - balanced alternating stride  -> ~0 (no penalty)
      - one foot swinging much more   -> ~1 (max penalty)
    Only the CUMULATIVE imbalance is penalised — the instantaneous single-support
    asymmetry of a real stride (one foot swinging now) is fine.
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time  # (N, num_feet)
    assert air is not None

    if not hasattr(env, "_swing_accum") or env._swing_accum.shape[0] != env.num_envs:
        env._swing_accum = torch.zeros(env.num_envs, air.shape[1], device=env.device)
    reset = env.episode_length_buf <= 1
    env._swing_accum[reset] = 0.0
    env._swing_accum += (air > 0.0).float() * env.step_dt

    L = env._swing_accum[:, 0]
    R = env._swing_accum[:, 1]
    return torch.abs(L - R) / (L + R + 1e-3)


def heading_hold_reward(
    env: ManagerBasedRlEnv,
    std: float = 0.4,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward holding the SPAWN heading (go straight) — corrective, angle-based.

    Rewards the yaw ANGLE staying near the heading captured at reset:
        reward = exp(-wrap(yaw - yaw_spawn)² / std²)

    This is the RIGHT way to go straight (vs penalising yaw-RATE, which just tells
    the policy 'never turn' → it can't steer back and drifts open-loop). Here a
    drift lowers the reward, and the policy is free to yaw back to recover it.

    The spawn heading is captured per-env on the first step(s) after reset
    (episode_length_buf <= 1), when the robot is still ~at its spawn pose. Reads
    root_link_quat_w, which is fresh at reward time (post physics step). Heading-
    invariant: the reference is each env's own random spawn yaw, so it works with
    the full-circle yaw randomisation at reset.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w  # (N, 4) [w, x, y, z]
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    if not hasattr(env, "_heading_ref") or env._heading_ref.shape[0] != env.num_envs:
        env._heading_ref = yaw.clone()
    just_reset = env.episode_length_buf <= 1
    env._heading_ref = torch.where(just_reset, yaw, env._heading_ref)

    err = yaw - env._heading_ref
    err = torch.atan2(torch.sin(err), torch.cos(err))  # wrap to [-π, π]
    return torch.exp(-(err ** 2) / std ** 2)


def action_over_limit_penalty(
    env: ManagerBasedRlEnv,
    action_name: str = "joint_pos",
    overshoot: float = 0.3,
) -> torch.Tensor:
    """Penalise commanding a joint target beyond its hard limit (+ overshoot).

    Policy-side deterrent against over-driving a joint onto its mechanical stop:
    e.g. hip_roll has a ±0.38 rad limit but a ±10 rad ctrlrange, so the low-kp
    servo can be commanded far past the stop to slam it with max torque — a
    fragile sim-only trick that will not transfer.

    Reads the commanded target (raw_action · scale + offset) and penalises only
    the part BEYOND (hard_limit + overshoot):

        penalty = Σ relu(target - (hi + overshoot)) + relu((lo - overshoot) - target)

    Unlike a qpos-limit penalty, this fires on the COMMAND, not the joint
    position — so the joint may still reach its full range (command ≈ limit) and
    no usable amplitude is stolen. Because it constrains the policy's OUTPUT, the
    learned behaviour is baked into the network and transfers to deployment
    WITHOUT any env-side action clip (which would only exist in sim → mismatch).
    ``overshoot`` gives the low-kp servo the headroom to reach near-limit targets
    under load; only the wild over-drive past that is penalised.
    """
    term = env.action_manager.get_term(action_name)
    target = term.raw_action * term.scale + term.offset  # (B, action_dim) abs targets
    jnt_ids = term.target_ids
    hard = env.scene["robot"].data.joint_pos_limits[:, jnt_ids]  # (B, action_dim, 2)
    lo = hard[..., 0] - overshoot
    hi = hard[..., 1] + overshoot
    over = (target - hi).clip(min=0.0) + (lo - target).clip(min=0.0)
    return torch.sum(over, dim=-1)


def forward_lean_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    target_pitch: float = 0.08,
    std: float = 0.08,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk_base",)),
) -> torch.Tensor:
    """Reward leaning slightly forward when pushing, to counteract the backward
    torque from skating strokes.

    Uses projected_gravity_b x-component as a pitch proxy:
      forward_lean = -gravity_b[:, 0]  (positive when leaning forward)

    Only fires when cmd_x > 0. Peaks at target_pitch radians of forward lean.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    forward_lean = asset.data.projected_gravity_b[:, 0]
    push = torch.clamp(cmd_x, min=0.0)
    return push * torch.exp(-((forward_lean - target_pitch) ** 2) / (std ** 2))


class GroundPickPhaseCommand(UniformVelocityCommand):
    """Phase-encoding command for the ground pick / sit-stand tasks.

    Replaces the velocity command with a cyclic phase signal:
        command = [cos(2π*phase), sin(2π*phase), 0]

    Phase ∈ [0, 0.5]: approach (go down).
    Phase ∈ [0.5, 1.0]: return (come back up).

    Phase is randomized per environment on episode reset to decorrelate envs.
    Period defaults to 4s; override via the cfg.period field (sitstand uses 8s
    for a slower, gentler sit-down).
    """

    PERIOD: float = 4.0  # default; cfg.period overrides

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gp_phase = torch.zeros(self.num_envs, device=self.device)
        self._period = float(getattr(cfg, "period", self.PERIOD))
        # When False, each episode starts at phase 0 (standing) instead of a
        # random phase. Matches the runtime, where the button starts the cycle
        # at phase 0 from standing. Default True keeps the historical ground_pick
        # behavior (random phase to decorrelate envs).
        self._randomize_phase = bool(getattr(cfg, "randomize_phase", True))

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def compute(self, dt: float) -> None:
        self._gp_phase = (self._gp_phase + dt / self._period) % 1.0
        self.vel_command_b[:, 0] = torch.cos(2 * torch.pi * self._gp_phase)
        self.vel_command_b[:, 1] = torch.sin(2 * torch.pi * self._gp_phase)
        self.vel_command_b[:, 2] = 0.0

    def reset(self, env_ids: torch.Tensor | None) -> dict:
        if env_ids is not None and len(env_ids) > 0:
            if self._randomize_phase:
                self._gp_phase[env_ids] = torch.rand(len(env_ids), device=self.device)
            else:
                self._gp_phase[env_ids] = 0.0
        return {}

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass  # Phase is continuous; no resampling needed

    def _update_command(self) -> None:
        pass  # Updated in compute()

    def _update_metrics(self) -> None:
        pass  # No velocity tracking metrics for ground pick


from dataclasses import dataclass as _dataclass

@_dataclass(kw_only=True)
class GroundPickPhaseCommandCfg(UniformVelocityCommandCfg):
    class_type: type = GroundPickPhaseCommand
    period: float = 4.0  # cycle length in seconds; sitstand uses 8.0
    randomize_phase: bool = True  # False -> each episode starts at phase 0 (standing)

    def build(self, env: ManagerBasedRlEnv) -> "GroundPickPhaseCommand":
        return GroundPickPhaseCommand(self, env)


class PivotPhaseCommand(GroundPickPhaseCommand):
    """Non-wrapping phase command with reverse-curriculum mid-turn spawns for alternating pivot turns."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._mid_spawn_fraction = float(getattr(cfg, "mid_spawn_fraction", 0.0))
        self._mid_spawn_phases = tuple(
            getattr(cfg, "mid_spawn_phases", (0.0655, 0.1405, 0.2155, 0.2905, 0.3655, 0.4405, 0.5155, 0.650))
        )

    def compute(self, dt: float) -> None:
        self._gp_phase = (self._gp_phase + dt / self._period).clamp(max=0.999)
        self.vel_command_b[:, 0] = torch.cos(2 * torch.pi * self._gp_phase)
        self.vel_command_b[:, 1] = torch.sin(2 * torch.pi * self._gp_phase)
        self.vel_command_b[:, 2] = 0.0

    def reset(self, env_ids: torch.Tensor | None) -> dict:
        if env_ids is None or len(env_ids) == 0:
            return {}
        env_ids = env_ids.to(self.device, dtype=torch.long)
        n = len(env_ids)
        B = self.num_envs
        env = self._env
        asset: Entity = env.scene["robot"]

        if self._mid_spawn_fraction > 0.0 and len(self._mid_spawn_phases) > 0:
            is_mid = torch.rand(n, device=self.device) < self._mid_spawn_fraction
            choices = torch.tensor(self._mid_spawn_phases, device=self.device, dtype=torch.float32)
            idx = torch.randint(0, len(self._mid_spawn_phases), (n,), device=self.device)
            phi0 = torch.where(is_mid, choices[idx], torch.zeros(n, device=self.device))
        else:
            is_mid = torch.zeros(n, dtype=torch.bool, device=self.device)
            phi0 = torch.zeros(n, device=self.device)

        self._gp_phase[env_ids] = phi0
        self.vel_command_b[env_ids, 0] = torch.cos(2 * torch.pi * phi0)
        self.vel_command_b[env_ids, 1] = torch.sin(2 * torch.pi * phi0)
        self.vel_command_b[env_ids, 2] = 0.0

        mid_ids = env_ids[is_mid]
        n_steps = int(getattr(self.cfg, "n_steps", 8))
        if len(mid_ids) > 0:
            mid_phi = phi0[is_mid]
            _, _, _, l_hy0, r_hy0, _ = pivot_phase_schedule(mid_phi, n_steps=n_steps)
            yaw_m = torch.rand(len(mid_ids), device=self.device) * (2.0 * math.pi) - math.pi
            cy, sy = torch.cos(0.5 * yaw_m), torch.sin(0.5 * yaw_m)
            z_base = torch.full((len(mid_ids),), 0.117, device=self.device) + _env_origin_z(env, mid_ids)
            env.sim.data.qpos[mid_ids, 2] = z_base
            env.sim.data.qpos[mid_ids, 3] = cy
            env.sim.data.qpos[mid_ids, 4] = 0.0
            env.sim.data.qpos[mid_ids, 5] = 0.0
            env.sim.data.qpos[mid_ids, 6] = sy
            env.sim.data.qvel[mid_ids, :6] = 0.0

            servo_ids = _servo_joint_ids(env, asset)
            cols = torch.tensor([7 + j for j in servo_ids], device=self.device, dtype=torch.long)
            vcols = torch.tensor([6 + j for j in _servo_joint_ids(env, asset)], device=self.device, dtype=torch.long)
            jp_def = _servo_default_joint_pos(env, asset)[mid_ids].clone()
            jp_def[:, 0] = l_hy0
            jp_def[:, 9] = r_hy0
            env.sim.data.qpos[mid_ids.unsqueeze(1), cols.unsqueeze(0)] = jp_def
            env.sim.data.qvel[mid_ids.unsqueeze(1), vcols.unsqueeze(0)] = 0.0

        _, _, tgt_dyaw0, _, _, _ = pivot_phase_schedule(phi0, n_steps=n_steps)
        quat = env.sim.data.qpos[env_ids, 3:7]
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        fx = 1.0 - 2.0 * (y * y + z * z)
        fy = 2.0 * (x * y + w * z)
        cur_yaw = torch.atan2(fy, fx)

        if not hasattr(env, "_pivot_spawn_xy") or env._pivot_spawn_xy.shape[0] != B:
            env._pivot_spawn_xy = torch.zeros((B, 2), device=self.device)
            env._pivot_spawn_yaw = torch.zeros(B, device=self.device)
            env._pivot_is_full_ep = torch.ones(B, dtype=torch.bool, device=self.device)
        env._pivot_spawn_xy[env_ids] = env.sim.data.qpos[env_ids, :2].detach().clone()
        spawn_yaw = cur_yaw - tgt_dyaw0
        env._pivot_spawn_yaw[env_ids] = torch.atan2(torch.sin(spawn_yaw), torch.cos(spawn_yaw))
        env._pivot_is_full_ep[env_ids] = ~is_mid
        env._pivot_cmd_sets_spawn = True
        return {}


@_dataclass(kw_only=True)
class PivotPhaseCommandCfg(GroundPickPhaseCommandCfg):
    class_type: type = PivotPhaseCommand
    period: float = 5.0
    n_steps: int = 8
    randomize_phase: bool = False
    mid_spawn_fraction: float = 0.0
    mid_spawn_phases: tuple[float, ...] = (0.0655, 0.1405, 0.2155, 0.2905, 0.3655, 0.4405, 0.5155, 0.650)

    def build(self, env: ManagerBasedRlEnv) -> "PivotPhaseCommand":
        return PivotPhaseCommand(self, env)


# --------------------------------------------------------------------------- #
# Unified pose command machinery                                               #
# --------------------------------------------------------------------------- #
#
# Background: we deprecated the old NeckOffsetJointPositionAction +
# disturbance-randomization approach (where head/body movement was an external
# perturbation the policy was supposed to be robust to). That trained a weak,
# indirect signal — see `project_neck_offset_decoupling.md` for the
# post-mortem.
#
# Replacement: head and body pose are now *commands* — direct, dense policy
# inputs with tracking rewards. At deployment, the runtime feeds those slots
# with whatever pose the user requests; at training, they're sampled uniformly
# from per-dim ranges (kept non-zero from step 0 so input neurons stay alive)
# and ramped via curriculum.
#
# Layout, unified across all microduck policies for runtime obs compatibility:
#   command vector (13D) = [vx, vy, vtheta,           ← "twist" (velocity)
#                           neck_pitch, head_pitch,   ← "head_pose" (deltas)
#                           head_yaw, head_roll,
#                           body_x, body_y, body_z,   ← "body_pose" (deltas)
#                           body_roll, body_pitch, body_yaw]
# Total policy obs becomes 61D (51 - 3 + 13).
# --------------------------------------------------------------------------- #


from dataclasses import dataclass, field


class UniformPoseCommand(CommandTerm):
    """Generic N-dim uniform pose command.

    Samples each dim independently uniform in cfg.ranges[i] = (lo, hi) and holds
    the value between resamples. No metrics, no debug viz — keep it lightweight
    since we have many of these.
    """

    cfg: "UniformPoseCommandCfg"

    def __init__(self, cfg: "UniformPoseCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.dim = len(cfg.ranges)
        self._command = torch.zeros(self.num_envs, self.dim, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self) -> None:
        pass

    def _update_command(self) -> None:
        pass

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        r = torch.empty(n, device=self.device)
        for i, (lo, hi) in enumerate(self.cfg.ranges):
            self._command[env_ids, i] = r.uniform_(lo, hi)
        # Explicit zero-command bucket. Uniform sampling essentially never
        # produces the all-zero command, so the deployment idle case ("hold the
        # nominal pose") would otherwise be absent from training (velocity
        # body-control run-1 lesson: the policy only stood still when a command
        # was present).
        if self.cfg.zero_command_prob > 0.0:
            zero_mask = torch.rand(n, device=self.device) < self.cfg.zero_command_prob
            self._command[env_ids[zero_mask]] = 0.0


@dataclass(kw_only=True)
class UniformPoseCommandCfg(CommandTermCfg):
    """Per-dim uniform ranges; builds a UniformPoseCommand."""
    # Tuple of (lo, hi) per dim. Length defines the command dim.
    ranges: tuple[tuple[float, float], ...] = ()
    # Probability that a resample yields the exact all-zero command.
    zero_command_prob: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> "UniformPoseCommand":
        return UniformPoseCommand(self, env)


class StandingGatedPoseCommand(UniformPoseCommand):
    """UniformPoseCommand that is only ACTIVE while the twist command is standing.

    Body control is a standing feature at deployment: while walking the runtime
    sends a zero body command. Sampled values live in ``_raw``; the exposed command
    is ``_raw × is_standing_env`` of the twist term, re-applied every step (the twist
    term can flip an env between standing and walking at its own resample). Requires
    the twist command to be registered BEFORE this one (CommandManager computes in
    insertion order; the base velocity cfg inserts twist first).

    ``axis_zero_prob[i]``: per-axis probability that a resample zeroes that axis —
    on top of ``zero_command_prob`` (all-zero). VelStand uses it so that a share of
    tilt commands carries z == 0 (those frames are taught by the stand expert, which
    cannot crouch; see distill.py body routing).
    """

    cfg: "StandingGatedPoseCommandCfg"

    def __init__(self, cfg: "StandingGatedPoseCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._raw = torch.zeros_like(self._command)

    def _gate(self) -> None:
        twist = self._env.command_manager.get_term(self.cfg.twist_command_name)
        standing = getattr(twist, "is_standing_env", None)
        if standing is None:
            self._command[:] = 0.0
        else:
            self._command[:] = self._raw * standing.float().unsqueeze(1)

    def _update_command(self) -> None:
        self._gate()

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        super()._resample_command(env_ids)  # writes self._command[env_ids] (incl. zero bucket)
        raw = self._command[env_ids].clone()
        for i, p in enumerate(self.cfg.axis_zero_prob):
            if p > 0.0:
                raw[torch.rand(n, device=self.device) < p, i] = 0.0
        self._raw[env_ids] = raw
        self._gate()  # resets don't run _update_command: keep the walking-zero invariant


@dataclass(kw_only=True)
class StandingGatedPoseCommandCfg(UniformPoseCommandCfg):
    twist_command_name: str = "twist"
    axis_zero_prob: tuple[float, ...] = ()

    def build(self, env: ManagerBasedRlEnv) -> "StandingGatedPoseCommand":
        return StandingGatedPoseCommand(self, env)


from mjlab.tasks.velocity.mdp.rewards import variable_posture as _variable_posture  # noqa: E402
from mjlab.utils.lab_api.string import resolve_matching_names_values as _resolve_names_values  # noqa: E402


class variable_posture_body_relaxed(_variable_posture):
    """mjlab ``variable_posture`` + a 4th regime: standing envs with an ACTIVE body
    command (any of ``body_active_axes`` non-zero) use ``std_body``.

    Why (velstand body control, measured 2026-10): the standing stds are tight on
    purpose (hip_roll 0.05 holds the 5° stance), but a commanded 10° trunk roll IS a
    hip_roll change — pose fell 0.92 → 0.07/step while alpha_stand tracked it, and a
    2 cm crouch costs about the whole z-tracking margin. Walking and zero-command
    standing see exactly the old term."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
        _, _, std_body = _resolve_names_values(data=cfg.params["std_body"], list_of_strings=joint_names)
        self.std_body = torch.tensor(std_body, device=env.device, dtype=torch.float32)

    def __call__(self, env, std_standing, std_walking, std_running, asset_cfg, command_name,
                 walking_threshold: float = 0.5, running_threshold: float = 1.5,
                 std_body=None, body_command_name: str = "body_pose",
                 body_active_axes: tuple[int, ...] = (2, 3, 4)) -> torch.Tensor:
        del std_standing, std_walking, std_running, std_body
        asset: Entity = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
        standing = speed < walking_threshold
        walking = (speed >= walking_threshold) & (speed < running_threshold)
        running = speed >= running_threshold
        body = env.command_manager.get_command(body_command_name)[:, list(body_active_axes)]
        body_active = standing & (body.abs().amax(dim=1) > 0.0)
        std = (self.std_standing * (standing & ~body_active).float().unsqueeze(1)
               + self.std_body * body_active.float().unsqueeze(1)
               + self.std_walking * walking.float().unsqueeze(1)
               + self.std_running * running.float().unsqueeze(1))
        err2 = torch.square(asset.data.joint_pos[:, asset_cfg.joint_ids] - self.default_joint_pos[:, asset_cfg.joint_ids])
        return torch.exp(-torch.mean(err2 / (std ** 2), dim=1))


def track_yaw_rate_fine(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Yaw-rate-only Gaussian, exp(-(wz_cmd - wz)²/std²), ADDED next to the stock
    track_angular_velocity (which stays as is).

    Why (velstand yaw dead zone, 2026-10-01): counterfactual scoring (policy fed a bigger
    yaw command so it really steps + turns, reward at the true command) showed turning in
    place barely beat standing still (+0.33/step at 0.6 rad/s) — the stock term's std
    0.71 is loose at small errors and it folds the roll/pitch rates that stepping creates
    into the yaw error. REPLACING it with a sharp yaw term (run sape62zb) made turning
    WORSE (1.0 rad/s: 0.42 → 0.16): a std-0.35 Gaussian has ~no gradient at the policy's
    0.6 rad/s error. Adding a fine term keeps the stock term's far-error gradient and
    prices small errors: margin at 0.6 rad/s +0.33 → +0.97, at 1.0 +0.62 → +1.05."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return torch.exp(-torch.square(cmd[:, 2] - asset.data.root_link_ang_vel_b[:, 2]) / std**2)


def upright_body_cmd_relative(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str = "body_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """mjlab's flat-ground ``upright`` (exp(-|g_b,xy|²/std²)), measured against the
    COMMANDED roll/pitch instead of level: target g_b = (sin θ, -sin φ·cos θ) for body
    command roll φ = cmd[3], pitch θ = cmd[4] (ZYX, same convention as
    body_pose_tracking_locomotion). Identical to ``upright`` at zero command, so the
    walk and plain standing see exactly the old term; a commanded tilt is no longer
    taxed by the strongest posture term in the stack (2.0, std²=0.05 → a 10° tilt
    would cost 0.9/step, about what tracking that tilt pays)."""
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1) if asset_cfg.body_ids else asset.data.root_link_quat_w
    g_b = quat_apply_inverse(quat, asset.data.gravity_vec_w)
    cmd = env.command_manager.get_command(command_name)
    roll, pitch = cmd[:, 3], cmd[:, 4]
    target = torch.stack([torch.sin(pitch), -torch.sin(roll) * torch.cos(pitch)], dim=1)
    err = torch.sum(torch.square(g_b[:, :2] - target), dim=1)
    return torch.exp(-err / std**2)


def zero_command_padding(
    env: ManagerBasedRlEnv,
    dim: int,
) -> torch.Tensor:
    """Constant-zero obs term of width `dim`.

    Used by envs that don't actively track head/body commands (e.g. sitstand,
    ground_pick) but still need the unified 61D obs shape so the runtime can
    feed all policies with the same buffer layout.
    """
    return torch.zeros(env.num_envs, dim, device=env.device)


def head_pose_tracking(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    std: float = 0.5,
    fine_std: float | None = None,
    fine_weight: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-joint Gaussian reward for matching commanded neck/head deltas.

    Mean over the 4 neck/head joints of exp(-(err/std)^2). Result is (N,) in
    [0, 1]. Mean form (vs sum-of-squares) keeps gradient alive when only one
    joint is off — vs SOS where a single big error kills the whole reward.

    `std` is the per-joint tolerance: at err=std the per-joint reward is 1/e
    (~0.37). Pick std on the order of the command range so the gradient
    doesn't die as the curriculum widens.

    `fine_std` (optional) blends in a second, narrow Gaussian:
    (1-fine_weight)·exp(-(err/std)²) + fine_weight·exp(-(err/fine_std)²).
    Rationale: a single wide std (0.5 rad ≈ 29°) makes small errors nearly
    free — a 10° gravity sag on the heavy head costs ~0.03 reward, so the
    policy lets it droop. The narrow component (~0.1 rad) prices those small
    errors while the wide one keeps gradient alive at far commands during
    curriculum widening.

    cmd has shape (N, 4) = deltas from default joint positions in the order
    [neck_pitch, head_pitch, head_yaw, head_roll].

    On backlash models the measured angle is qpos[servo] + qpos[backlash] —
    the OUTPUT link, which is also what the encoder obs
    (joint_pos_rel_backlash) reports. Measuring the servo alone would let the
    head droop the backlash play reward-free AND penalize the policy for
    compensating it (servo biased up = servo-side "error"). On models without
    passive_*_backlash joints the mask is 0 and this reduces to the servo.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 4)

    if not hasattr(env, "_head_pose_neck_ids"):
        ids, names = asset.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
        env._head_pose_neck_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
        name_to_id = {n: i for i, n in enumerate(asset.joint_names)}
        bl = [name_to_id.get(f"passive_{n}_backlash") for n in names]
        env._head_pose_bl_ids = torch.tensor(
            [0 if b is None else b for b in bl], device=env.device, dtype=torch.long
        )
        env._head_pose_bl_mask = torch.tensor(
            [0.0 if b is None else 1.0 for b in bl], device=env.device
        )

    neck_ids = env._head_pose_neck_ids
    joint_pos = asset.data.joint_pos
    measured = (
        joint_pos[:, neck_ids]
        + joint_pos[:, env._head_pose_bl_ids] * env._head_pose_bl_mask
    )
    actual = measured - asset.data.default_joint_pos[:, neck_ids]
    err = actual - cmd
    per_joint = torch.exp(-(err / std) ** 2)
    if fine_std is not None:
        per_joint = (1.0 - fine_weight) * per_joint + fine_weight * torch.exp(
            -(err / fine_std) ** 2
        )
    return per_joint.mean(dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# NaN-safe wrappers for the sensor-derived critic observations.
#
# `robot_state_is_nan` covers joint + root state, so every obs derived from
# those is protected by the reset it triggers. The three terms below are NOT:
# they read sensor data (raycast heights, contact air-time, contact forces),
# which MuJoCo can return non-finite for while the integrated robot state is
# still clean. They are critic-only, so a single sanitized step costs the
# policy nothing, whereas letting the value through kills the entire run via
# rsl_rl's check_nan. Sanitizing here does not hide real physics blowups —
# those still terminate through nan_state and show up as
# Episode_Termination/nan_state in wandb.
# ─────────────────────────────────────────────────────────────────────────────


def _finite(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def foot_contact_forces_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """NaN-safe `foot_contact_forces` (see note above)."""
    return _finite(_velocity_obs.foot_contact_forces(env, sensor_name))


def foot_height_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """NaN-safe `foot_height` (see note above)."""
    return _finite(_velocity_obs.foot_height(env, sensor_name))


def foot_air_time_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """NaN-safe `foot_air_time` (see note above)."""
    return _finite(_velocity_obs.foot_air_time(env, sensor_name))


def head_pose_bias_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    tau_s: float = 1.0,
    gate_height_low: float | None = None,
    gate_height_high: float = 0.11,
    gate_tilt_full_deg: float = 20.0,
    gate_tilt_zero_deg: float = 45.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize the time-averaged (DC) neck/head tracking error: -mean(|EMA(err)|).

    Companion to ``head_pose_tracking``, which scores the INSTANTANEOUS error.
    Why a separate DC term instead of just tightening that Gaussian's std:
    walking unavoidably shakes a head that is 38% of the robot's mass, so an
    instantaneous tight-tolerance term is a permanent tax on walking that no
    policy can escape — measured at ~0.77/step against an air_time reward of
    ~1.01/step, which is exactly what made velocity run 2026-08-20 abandon
    stepping altogether (wandb 5yay13u4). The steady-state droop IS escapable:
    the policy can bias its neck command up to cancel gravity sag. Averaging
    over ``tau_s`` lets the oscillation cancel and prices only the bias.

    L1 (not Gaussian) on purpose: the gradient stays constant at large bias,
    where a tight Gaussian would be flat and dead.

    On backlash models the measured angle reads through the play, matching
    head_pose_tracking and the encoder obs.

    ``gate_height_low`` (optional): upright gate for recovery envs (standup /
    velstand), same smoothstep shape and semantics as body_ang_vel_at_height —
    zero below gate_height_low or above gate_tilt_zero_deg tilt, full above
    gate_height_high and below gate_tilt_full_deg. The gate multiplies the
    ERROR feeding the EMA (not just the output): while fallen/rising the EMA
    sees zero and decays, so arriving upright starts the bias clock from ~0
    instead of charging the whole ground phase's accumulated error at the
    finish line — that would be a reward wall right before recovery completes,
    the exact failure mode of the retired head_impact_penalty. The output is
    gated too, so a fresh fall stops the charge immediately.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 4)

    if not hasattr(env, "_head_pose_neck_ids"):
        # Share the id cache with head_pose_tracking (either may run first).
        head_pose_tracking(env, command_name=command_name, asset_cfg=asset_cfg)

    neck_ids = env._head_pose_neck_ids
    joint_pos = asset.data.joint_pos
    measured = (
        joint_pos[:, neck_ids]
        + joint_pos[:, env._head_pose_bl_ids] * env._head_pose_bl_mask
    )
    err = (measured - asset.data.default_joint_pos[:, neck_ids]) - cmd

    if gate_height_low is not None:
        z = torch.nan_to_num(
            asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
            nan=0.0,
        )
        t = torch.clamp(
            (z - gate_height_low) / max(gate_height_high - gate_height_low, 1e-6),
            0.0, 1.0,
        )
        gate = t * t * (3.0 - 2.0 * t)
        quat = asset.data.root_link_quat_w
        cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
        st = torch.clamp(
            (gate_tilt_zero_deg - tilt_deg)
            / max(gate_tilt_zero_deg - gate_tilt_full_deg, 1e-6),
            0.0, 1.0,
        )
        gate = gate * (st * st * (3.0 - 2.0 * st))
        err = err * gate.unsqueeze(-1)
    else:
        gate = None

    if not hasattr(env, "_head_bias_ema"):
        env._head_bias_ema = torch.zeros_like(err)
    # Freshly reset envs: drop the previous episode's accumulated bias.
    fresh = env.episode_length_buf <= 1
    env._head_bias_ema[fresh] = 0.0

    alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
    env._head_bias_ema = (1.0 - alpha) * env._head_bias_ema + alpha * err
    out = -env._head_bias_ema.abs().mean(dim=-1)
    if gate is not None:
        out = out * gate
    return out


def body_pose_tracking_6d(
    env: ManagerBasedRlEnv,
    command_name: str = "body_pose",
    nominal_height: float = 0.095,
    xy_std: float = 0.02,
    z_std: float = 0.01,
    angle_std: float = math.radians(8),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Mean of 6 per-axis Gaussian rewards for tracking commanded body pose.

    cmd has shape (N, 6) = [x, y, z, roll, pitch, yaw] all as deltas from the
    nominal standing pose (xy delta from spawn origin, z delta from
    nominal_height, angles delta from upright = 0).
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 6)
    dx, dy, dz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    droll, dpitch, dyaw = cmd[:, 3], cmd[:, 4], cmd[:, 5]

    # Position relative to env spawn origin. nan_to_num because MuJoCo can
    # produce NaN on contact instability and we don't want to taint the reward.
    pos_w = asset.data.root_link_pos_w
    origin = env.scene.terrain.env_origins
    rel = torch.nan_to_num(pos_w - origin, nan=0.0)
    x_err = rel[:, 0] - dx
    y_err = rel[:, 1] - dy
    z_err = rel[:, 2] - (nominal_height + dz)

    # ZYX Euler from quat.
    quat = asset.data.root_link_quat_w
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    roll  = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    yaw   = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    roll_err  = roll  - droll
    pitch_err = pitch - dpitch
    yaw_err   = wrap_to_pi(yaw - dyaw)

    r_x = torch.exp(-(x_err / xy_std) ** 2)
    r_y = torch.exp(-(y_err / xy_std) ** 2)
    r_z = torch.exp(-(z_err / z_std) ** 2)
    r_r = torch.exp(-(roll_err  / angle_std) ** 2)
    r_p = torch.exp(-(pitch_err / angle_std) ** 2)
    r_w = torch.exp(-(yaw_err   / angle_std) ** 2)

    return (r_x + r_y + r_z + r_r + r_p + r_w) / 6.0


def termination_param_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    term_name: str,
    param_stages: list[dict],
) -> torch.Tensor:
    """Mutate a termination term's params at scheduled steps.

    TerminationManager keeps its own deepcopy of the cfg dict, so the live
    term_cfgs list must be edited directly — env.cfg.terminations is a no-op.
    Useful for disabling a termination later in training (e.g. set
    bad_orientation's limit_angle to pi at iter N so the robot can fall over
    without ending the episode and learn to recover).

    param_stages: list of {step: int, params: dict}. The dict is shallow-merged
    into the live term_cfg.params at the latest matching stage.
    """
    del env_ids
    tm = env.termination_manager
    if term_name not in tm._term_names:
        # Term was removed (e.g. play mode disables fell_over entirely).
        return torch.tensor(0.0)
    idx = tm._term_names.index(term_name)
    term_cfg = tm._term_cfgs[idx]

    current = param_stages[0]["params"]
    for stage in param_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["params"]
    term_cfg.params.update(current)

    first_val = next(iter(current.values()))
    return torch.tensor(float(first_val) if isinstance(first_val, (int, float)) else 0.0)


def body_pose_tracking_locomotion(
    env: ManagerBasedRlEnv,
    command_name: str = "body_pose",
    nominal_height: float = 0.105,
    xy_std: float = 0.02,
    z_std: float = 0.03,
    angle_std: float = math.radians(30),
    axis_weights: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    vel_gate_command_name: str | None = None,
    vel_gate_std: float = 0.1,
    standing_gate_command_name: str | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
) -> torch.Tensor:
    """Locomotion-aware 6D body pose tracking.

    Same shape as body_pose_tracking_6d (6D cmd, mean of 6 Gaussians), but
    x/y/yaw are measured *relative to the feet support polygon*, not the spawn
    origin. This makes the reward meaningful while the robot walks (or stands):

      x, y  : trunk position − feet-centroid, rotated into trunk body frame.
              dx = +0.02 means "lean trunk 2 cm forward of foot centroid."
      z     : trunk world height (− nominal_height) — locomotion-neutral.
      roll  : trunk world roll                     — locomotion-neutral.
      pitch : trunk world pitch                    — locomotion-neutral.
      yaw   : trunk world yaw − circular-mean(feet site yaws). dyaw = +0.3 rad
              means "twist the trunk 17° relative to where the feet point."

    The body_pose_tracking_6d reward measures x/y/yaw vs spawn origin / world
    yaw, which kills the gradient as soon as the robot translates or turns. This
    version stays meaningful regardless of where in the world the robot is.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 6)
    dx, dy, dz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    droll, dpitch, dyaw = cmd[:, 3], cmd[:, 4], cmd[:, 5]

    pos_w = asset.data.root_link_pos_w
    quat = asset.data.root_link_quat_w
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    trunk_yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    roll  = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qz * qx), -1.0, 1.0))

    # Feet centroid in world frame.
    foot_pos = asset.data.site_pos_w[:, feet_cfg.site_ids]   # (N, 2, 3)
    foot_quat = asset.data.site_quat_w[:, feet_cfg.site_ids] # (N, 2, 4)
    feet_centroid = foot_pos.mean(dim=1)                     # (N, 3)

    # Trunk xy in body frame relative to feet centroid (rotate world Δxy by −yaw).
    dx_w = pos_w[:, 0] - feet_centroid[:, 0]
    dy_w = pos_w[:, 1] - feet_centroid[:, 1]
    cos_y = torch.cos(trunk_yaw)
    sin_y = torch.sin(trunk_yaw)
    x_body =  cos_y * dx_w + sin_y * dy_w
    y_body = -sin_y * dx_w + cos_y * dy_w

    # Z relative to spawn-origin terrain height (still in world).
    origin = env.scene.terrain.env_origins
    z_world = torch.nan_to_num(pos_w[:, 2] - origin[:, 2], nan=0.0)

    # Feet yaws → circular mean. NOTE: this depends on the site orientation
    # matching the foot pointing direction; if the site frame is rotated, this
    # yaw reference may have an offset (constant per-env, so dyaw=0 still maps
    # to "feet-aligned").
    fqw, fqx, fqy, fqz = foot_quat[..., 0], foot_quat[..., 1], foot_quat[..., 2], foot_quat[..., 3]
    foot_yaws = torch.atan2(2.0 * (fqw * fqz + fqx * fqy), 1.0 - 2.0 * (fqy * fqy + fqz * fqz))  # (N, 2)
    mean_foot_yaw = torch.atan2(torch.sin(foot_yaws).mean(dim=1), torch.cos(foot_yaws).mean(dim=1))

    x_err     = x_body - dx
    y_err     = y_body - dy
    z_err     = z_world - (nominal_height + dz)
    roll_err  = roll  - droll
    pitch_err = pitch - dpitch
    yaw_err   = wrap_to_pi(trunk_yaw - mean_foot_yaw - dyaw)

    r_x = torch.exp(-(x_err / xy_std) ** 2)
    r_y = torch.exp(-(y_err / xy_std) ** 2)
    r_z = torch.exp(-(z_err / z_std) ** 2)
    r_r = torch.exp(-(roll_err  / angle_std) ** 2)
    r_p = torch.exp(-(pitch_err / angle_std) ** 2)
    r_w = torch.exp(-(yaw_err   / angle_std) ** 2)

    # Per-axis weighted mean. Pass axis_weights=(0,0,1,1,1,1) to disable xy
    # tracking — useful when xy lean is mechanically coupled to pitch/roll on
    # the robot, making independent xy commands a noise source rather than a
    # learnable objective.
    wx, wy, wz, wr, wp, wyaw = axis_weights
    total_w = wx + wy + wz + wr + wp + wyaw
    reward = (wx*r_x + wy*r_y + wz*r_z + wr*r_r + wp*r_p + wyaw*r_w) / max(total_w, 1e-6)

    # Optional gate: when vel_gate_command_name is set, scale the reward by a
    # Gaussian on the velocity command's magnitude. With vel_gate_std ≈ 0.1,
    # the gate is ~1 when commanded velocity is 0 and decays to ~exp(-9)≈0
    # by |vel_cmd|≥0.3 — body tracking only meaningfully contributes when the
    # robot is supposed to be standing still. Avoids the tracking vs walking
    # conflict that prevented the previous run from learning either well.
    if vel_gate_command_name is not None:
        # Gate on commanded LINEAR velocity only (xy) — turning in place still
        # leaves body pose meaningful, but walking forward/sideways doesn't.
        vel_cmd = env.command_manager.get_command(vel_gate_command_name)  # (N, 3)
        vel_mag = torch.linalg.vector_norm(vel_cmd[:, :2], dim=-1)
        gate = torch.exp(-(vel_mag / vel_gate_std) ** 2)
        reward = reward * gate
    # Hard standing gate (pairs with StandingGatedPoseCommand): pays only in envs whose
    # twist command is a standing env — walking and turn-in-place envs get exactly 0,
    # so body tracking never taxes the gait.
    if standing_gate_command_name is not None:
        standing = getattr(env.command_manager.get_term(standing_gate_command_name), "is_standing_env", None)
        reward = reward * (standing.float() if standing is not None else 0.0)

    return reward


def pose_command_range_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    range_stages: list[dict],
) -> torch.Tensor:
    """Ramp a UniformPoseCommand's per-dim ranges over training.

    range_stages: list of {step: int, ranges: tuple[(lo, hi), ...]}.
    The first stage applies before its step; latest passed stage wins.
    Always uses the live CommandManager term cfg (NOT env.cfg.commands) so
    updates take effect — CommandManager keeps its own term refs and reads
    `term.cfg.ranges` each resample.
    """
    del env_ids

    term = env.command_manager.get_term(command_name)
    assert term is not None, f"Command term '{command_name}' not found"
    cfg = term.cfg  # type: ignore[assignment]

    current = range_stages[0]["ranges"]
    for stage in range_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["ranges"]

    cfg.ranges = tuple(current)
    # Return the max abs range as a scalar for wandb visibility.
    max_abs = max((max(abs(lo), abs(hi)) for lo, hi in current), default=0.0)
    return torch.tensor(max_abs)


# ─────────────────────────────────────────────────────────────────────────────
# Gait-shaping penalties ported from mjlab_microban (microban velocity recipe).
# ─────────────────────────────────────────────────────────────────────────────
def no_stepping_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Penalize feet in the air when the commanded speed is below threshold.

    Discourages marching in place when the robot should stand still. Returns the
    count of airborne feet per environment (use with a negative weight).
    Ported from mjlab_microban.
    """
    command = env.command_manager.get_command(command_name)  # (N, 3)
    cmd_speed = torch.norm(command[:, :2], dim=-1) + torch.abs(command[:, 2])
    below_threshold = cmd_speed < command_threshold

    sensor = env.scene.sensors[sensor_name]
    found = sensor.data.found  # (N, num_feet) or (N, num_feet, num_slots)
    if found.dim() == 3:
        found = found.any(dim=-1)  # (N, num_feet)
    in_air = ~found.bool()

    return in_air.float().sum(dim=-1) * below_threshold.float()


def feet_distance_penalty(
    env: ManagerBasedRlEnv,
    min_dist: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize the feet getting too close to each other in the horizontal plane.

    Returns ``clamp(min_dist - d, min=0)`` per env (use with a negative weight),
    where ``d`` is the horizontal (xy) distance between the two foot sites.
    Ported from mjlab_microban. Not wired into velocity yet — pinned for later.
    """
    asset: Entity = env.scene[asset_cfg.name]
    foot_pos_xy = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # (N, 2, 2)
    dist = torch.norm(foot_pos_xy[:, 0] - foot_pos_xy[:, 1], dim=-1)  # (N,)
    return torch.clamp(min_dist - dist, min=0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Non-accumulating domain randomization (restore-nominal-then-apply).
#
# The stock mdp.randomize_field with operation="add"/"scale" + mode="reset"
# reads the CURRENT model value and applies the op to it, with no restore to
# nominal — so on every episode reset the perturbation STACKS on the previous
# one and the parameter random-walks away from nominal over training. For
# body_ipos (CoM) this was the long-standing microduck instability: the CoM
# drifted centimeters off-center over hundreds of resets → progressively
# unbalanced robot → falls more → reward/episode-length collapse after the early
# peak. These functions mirror randomize_mass_and_inertia: cache the nominal
# once, restore it before each draw, then apply a freshly-sampled perturbation —
# so it is re-sampled per episode but never accumulates.
# ─────────────────────────────────────────────────────────────────────────────
def randomize_com(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    ranges: tuple[float, float],
    field: str = "body_ipos",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Randomize body CoM (body_ipos) per episode WITHOUT accumulating.

    Drop-in replacement for the buggy mdp.randomize_field(add, body_ipos, reset).
    ``ranges`` is (lo, hi) applied to all 3 CoM axes; the com_range curriculum
    updates this same ``ranges`` param. ``field`` is declared so the event can run
    with ``domain_randomization=True`` (mjlab reads params["field"] to expand that
    model field per-env).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = list(range(asset.num_bodies))[body_ids]
    body_indices = asset.indexing.body_ids[body_ids]

    mf = getattr(env.sim.model, field)
    # Key the cache by (field, body set): multiple randomize_com events can share
    # the same field (e.g. trunk + head both randomize body_ipos) and must NOT
    # collide on a single _original_body_ipos attr — their body counts differ.
    _bidx = body_indices.tolist() if hasattr(body_indices, "tolist") else list(body_indices)
    cache_attr = f"_original_{field}_" + "_".join(str(int(i)) for i in _bidx)
    # Cache nominal on first call (model[0] is still nominal at that point).
    if not hasattr(env, cache_attr):
        setattr(env, cache_attr, mf[0, body_indices].clone())
    nominal = getattr(env, cache_attr)

    num_envs = len(env_ids)
    num_bodies = len(body_indices)

    # Restore nominal first (prevents accumulation), then add a fresh offset.
    mf[env_ids[:, None], body_indices] = nominal.unsqueeze(0).expand(num_envs, -1, -1)
    lo, hi = ranges
    offsets = torch.rand(num_envs, num_bodies, 3, device=env.device) * (hi - lo) + lo
    mf[env_ids[:, None], body_indices] += offsets
    return torch.tensor(float(hi))


def randomize_dof_field_scaled(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    field: str,
    scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Scale a per-dof model field (e.g. dof_frictionloss/dof_damping) per episode
    WITHOUT accumulating: restore nominal, then apply a fresh scale.

    ``field`` doubles as the domain_randomization field name. NOTE: under the BAM
    actuator, dof_frictionloss and dof_damping are zeroed in edit_spec (BAM models
    friction itself), so scaling them is a no-op — these only matter with the XML
    position actuator. Kept correct to avoid the accumulation footgun if re-enabled.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        joint_ids = list(range(len(asset.indexing.joint_ids)))[joint_ids]
    dof_indices = asset.indexing.joint_v_adr[joint_ids]

    mf = getattr(env.sim.model, field)
    cache_attr = f"_original_{field}"
    if not hasattr(env, cache_attr):
        setattr(env, cache_attr, mf[0, dof_indices].clone())
    nominal = getattr(env, cache_attr)

    num_envs = len(env_ids)
    num_dofs = len(dof_indices)

    mf[env_ids[:, None], dof_indices] = nominal.unsqueeze(0).expand(num_envs, -1)
    lo, hi = scale_range
    scales = torch.rand(num_envs, num_dofs, device=env.device) * (hi - lo) + lo
    mf[env_ids[:, None], dof_indices] *= scales
    return torch.tensor(float(hi))


# =============================================================================
# BallKick task — ball reset event, kick rewards, critic-only ball observations
# =============================================================================


def _ball_kick_dir(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Per-env world-frame kick direction (XY unit vector), lazily allocated.

    Set by ``reset_ball_in_front_of_foot`` to the robot's forward direction at
    episode reset. Frozen for the episode so the policy can't redefine "forward"
    by turning after the kick.
    """
    if not hasattr(env, "_ball_kick_dir_w"):
        env._ball_kick_dir_w = torch.zeros(env.num_envs, 2, device=env.device)
        env._ball_kick_dir_w[:, 0] = 1.0
    return env._ball_kick_dir_w


def reset_ball_in_front_of_foot(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    offset: tuple = (0.09, -0.042),
    noise_xy: float = 0.015,
    ball_radius: float = 0.035,
    asset_name: str = "ball",
):
    """Place the ball in front of the (right) foot; store the kick direction.

    ``offset`` is the nominal ball-center position in the robot's yaw frame:
    at HOME the right foot is centered at (0, -0.042) with the toe tip at
    x≈0.034, so (0.08, -0.042) puts a 35mm-radius ball ~1cm in front of the
    toe. ``noise_xy`` (uniform ± per axis) is the placement DR: the policy is
    BLIND to the ball, so this is what forces a swing that works across the
    real-world placement error.

    Reads the robot root from qpos directly (root_link_pos_w lags until the
    next forward()); must be registered AFTER reset_base / set_ground_state
    (events run in dict insertion order) so the robot pose is final.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device)
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]

    root = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
    qw, qx, qy, qz = root[:, 3], root[:, 4], root[:, 5], root[:, 6]
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)

    n = len(env_ids)
    off = torch.tensor(offset, device=env.device, dtype=torch.float).repeat(n, 1)
    off += (torch.rand(n, 2, device=env.device) * 2.0 - 1.0) * noise_xy

    pose = torch.zeros(n, 7, device=env.device)
    pose[:, 0] = root[:, 0] + cos_y * off[:, 0] - sin_y * off[:, 1]
    pose[:, 1] = root[:, 1] + sin_y * off[:, 0] + cos_y * off[:, 1]
    pose[:, 2] = env.scene.terrain.env_origins[env_ids, 2] + ball_radius
    pose[:, 3] = 1.0  # identity quat
    ball.write_root_link_pose_to_sim(pose, env_ids)
    ball.write_root_link_velocity_to_sim(
        torch.zeros(n, 6, device=env.device), env_ids
    )

    kick_dir = _ball_kick_dir(env)
    kick_dir[env_ids, 0] = cos_y
    kick_dir[env_ids, 1] = sin_y


def ball_forward_velocity(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
    max_speed: float = 5.0,
) -> torch.Tensor:
    """Ball XY velocity along the per-env kick direction, clamped to [0, max].

    Dense and linear-in-speed up to ``max_speed``: every extra bit of forward
    ball speed pays more every step the ball keeps rolling, so exploration
    nudges bootstrap the kick with no peak-detection machinery. Backward /
    lateral ball motion earns 0 rather than a penalty — a mis-hit shouldn't
    scare the policy away from contacting the ball at all.

    With ``max_speed`` set to a TARGET speed (rather than a large cap), pair
    with ``ball_speed_overshoot_penalty``: the reward saturating at the target
    alone does NOT remove "harder is better" — a harder kick keeps the ball
    at/above the cap for more steps, so the rolling-time integral still grows
    with strike speed. The overshoot penalty is what makes the target the
    actual optimum.
    """
    ball: Entity = env.scene[asset_name]
    vel_xy = ball.data.root_link_lin_vel_w[:, :2]
    fwd = (vel_xy * _ball_kick_dir(env)).sum(dim=1)
    return torch.nan_to_num(fwd, nan=0.0).clamp(0.0, max_speed)


def ball_speed_overshoot_penalty(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
    target_speed: float = 1.0,
    max_penalty: float = 5.0,
) -> torch.Tensor:
    """Ball forward speed in excess of ``target_speed`` (linear, ≥ 0).

    Companion to ``ball_forward_velocity`` for a target-speed kick: below the
    target this is 0 (the capped linear reward provides the upward gradient);
    above it, each m/s of overshoot costs linearly every step it persists.
    Keep this term's |weight| BELOW the capped reward's weight so the combined
    landscape peaks at the target with a gentler slope on the overshoot side —
    erring slightly hard must stay cheaper than not kicking at all.
    """
    ball: Entity = env.scene[asset_name]
    vel_xy = ball.data.root_link_lin_vel_w[:, :2]
    fwd = (vel_xy * _ball_kick_dir(env)).sum(dim=1)
    over = torch.nan_to_num(fwd, nan=0.0) - target_speed
    return over.clamp(0.0, max_penalty)


def single_foot_grounded_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Binary reward: 1 while the sensed foot touches the terrain.

    Single-foot variant of ``feet_grounded_reward`` — used to pin the SUPPORT
    foot during the kick (anti-hop): swinging the right leg is free, lifting
    the left foot costs this reward every step.
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene.sensors[sensor_name].data.found
    if found.dim() > 1:
        found = found.sum(dim=-1)
    return torch.clamp(found, 0.0, 1.0)


def ball_pos_in_base(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
) -> torch.Tensor:
    """Ball position relative to the robot root, in the robot's base frame.

    CRITIC-ONLY observation (asymmetric actor-critic): the deployed policy has
    no ball sensing, so the actor must stay blind to the ball — the critic can
    still use it to predict the kick payoff.
    """
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]
    rel = ball.data.root_link_pos_w - robot.data.root_link_pos_w
    rot = matrix_from_quat(robot.data.root_link_quat_w)
    return torch.bmm(rot.transpose(1, 2), rel.unsqueeze(-1)).squeeze(-1)


def ball_vel_in_base(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
) -> torch.Tensor:
    """Ball linear velocity in the robot's base frame. CRITIC-ONLY (see above)."""
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]
    rot = matrix_from_quat(robot.data.root_link_quat_w)
    vel = ball.data.root_link_lin_vel_w
    return torch.bmm(rot.transpose(1, 2), vel.unsqueeze(-1)).squeeze(-1)


# --------------------------------------------------------------------------- #
# Tâche SPIN — rotation rapide sur place sur rollers                            #
# --------------------------------------------------------------------------- #
# Enveloppe de phase : la commande du slot bouton porte une phase, qui pilote
# une VITESSE DE LACET cible en trapèze (et non une pose comme le crouch).
#   [0, accel_end)        0.5 s   0 -> rate_max    (lancement)
#   [accel_end, hold_end) 1.6 s   rate_max         (régime)
#   [hold_end, brake_end) 0.5 s   rate_max -> 0    (freinage)
#   [brake_end, 1.0)      1.4 s   0                (repos debout)
# Aire sous l'enveloppe sur un cycle = 2.1 * SPIN_RATE_MAX rad. À 3.0 rad/s :
# 2.1 * 3.0 = 6.3 rad ~ 1 tour (et non ~2, comme avec l'ancienne cible 6.0).
SPIN_PERIOD = 4.0
SPIN_RATE_MAX = 3.0
SPIN_ACCEL_END = 0.125
SPIN_HOLD_END = 0.525
SPIN_BRAKE_END = 0.650


def spin_rate_by_phase(
    phase: torch.Tensor,
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Vitesse de lacet cible (rad/s, positive = anti-horaire) le long de la phase."""
    w = torch.zeros_like(phase)
    accel = phase < accel_end
    w = torch.where(accel, rate_max * phase / accel_end, w)
    hold = (phase >= accel_end) & (phase < hold_end)
    w = torch.where(hold, torch.full_like(phase, rate_max), w)
    brake = (phase >= hold_end) & (phase < brake_end)
    w = torch.where(
        brake, rate_max * (1.0 - (phase - hold_end) / (brake_end - hold_end)), w
    )
    return w


def spin_gate_by_phase(
    phase: torch.Tensor,
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Porte de shaping dans [0,1] = enveloppe normalisée.

    Vaut 0 sur tout le segment de repos : les amorces (ciseau des jambes,
    différentiel des roues) ne s'appliquent que pendant lancement + régime, donc
    le robot revient en station neutre avant de rendre la main à la policy roller.
    """
    return spin_rate_by_phase(phase, rate_max, accel_end, hold_end, brake_end) / rate_max


def spin_phase_from_command(cmd: torch.Tensor) -> torch.Tensor:
    """Récupère la phase [0,1) depuis la commande [cos(2πφ), sin(2πφ), 0] du slot."""
    return (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0


def _spin_target_rate(
    env: ManagerBasedRlEnv,
    command_name: str,
    rate_max: float,
    accel_end: float,
    hold_end: float,
    brake_end: float,
) -> torch.Tensor:
    phase = spin_phase_from_command(env.command_manager.get_command(command_name))
    return spin_rate_by_phase(phase, rate_max, accel_end, hold_end, brake_end)


def _spin_gate(
    env: ManagerBasedRlEnv,
    command_name: str,
    rate_max: float,
    accel_end: float,
    hold_end: float,
    brake_end: float,
) -> torch.Tensor:
    phase = spin_phase_from_command(env.command_manager.get_command(command_name))
    return spin_gate_by_phase(phase, rate_max, accel_end, hold_end, brake_end)


def spin_rate_reward_from_values(
    omega_z: torch.Tensor, omega_target: torch.Tensor, std: float
) -> torch.Tensor:
    """Gaussienne sur l'erreur de vitesse de lacet (fonction pure, testable)."""
    return torch.exp(-(((omega_z - omega_target) / std) ** 2))


def spin_rate_track(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    std: float = 1.5,
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Objectif principal du spin : suivre la vitesse de lacet cible ω*(φ).

    ω_z est pris en repère corps (c'est ce que voit le gyro de l'IMU, donc ce que
    la policy observe). Une rotation dans le mauvais sens est plus punie que
    l'immobilité, la gaussienne étant centrée sur une cible positive.
    """
    asset: Entity = env.scene[asset_cfg.name]
    omega_z = asset.data.root_link_ang_vel_b[:, 2]
    target = _spin_target_rate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return spin_rate_reward_from_values(omega_z, target, std)


def spin_rate_l1(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Bootstrap L1 : gradient constant vers la cible même quand la gaussienne
    de `spin_rate_track` sature loin de la cible. À utiliser avec un poids
    POSITIF (la valeur retournée est déjà négative)."""
    asset: Entity = env.scene[asset_cfg.name]
    omega_z = asset.data.root_link_ang_vel_b[:, 2]
    target = _spin_target_rate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return -torch.abs(omega_z - target)


SPIN_LAUNCH_DRIFT_SCALE = 0.2  # atténuation du coût de dérive pendant le lancement


def spin_stay_in_place(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    launch_scale: float = SPIN_LAUNCH_DRIFT_SCALE,
    accel_end: float = SPIN_ACCEL_END,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Coût ‖v_xy‖² du tronc : tourner SUR PLACE, et tuer l'élan d'entrée.

    Pas d'état de référence (contrairement à une dérive mesurée depuis le reset),
    donc reste valide sur les 5 cycles d'un épisode. À utiliser avec un poids
    NÉGATIF.

    ATTÉNUÉ PENDANT LE LANCEMENT : sur `[0, accel_end)` le robot doit pousser au
    sol pour s'injecter du moment angulaire, et l'état d'entrée lui donne jusqu'à
    0.3 m/s qu'il est censé CONVERTIR en rotation. Facturer la translation à plein
    tarif à cet instant s'oppose donc directement à l'objectif. Le coût est
    multiplié par `launch_scale` sur ce seul segment, et vaut plein tarif ensuite
    (régime, freinage, repos) où « sur place » est le vrai critère.

    Contrairement aux autres amorces du spin, ce terme n'est PAS éteint par
    `spin_gate_by_phase` : pendant le repos on veut justement qu'il reste plein,
    puisque c'est là que le robot doit être immobile.
    """
    asset: Entity = env.scene[asset_cfg.name]
    v_xy = asset.data.root_link_lin_vel_b[:, :2]
    cost = torch.sum(torch.square(v_xy), dim=1)

    phase = spin_phase_from_command(env.command_manager.get_command(command_name))
    scale = torch.where(
        phase < accel_end,
        torch.full_like(cost, launch_scale),
        torch.ones_like(cost),
    )
    return cost * scale


# Demi-voie mesurée sur le modèle rollers (pose HOME, sites left_foot/right_foot) :
# 0.0499 m, contre 0.03 m estimé au spec. Conséquence mécanique de SPIN_RATE_MAX
# (A1) : différentiel attendu = 2*SPIN_RATE_MAX*demi_voie/r, r = 0.0175 m.
# À l'ancienne cible 6.0 rad/s : 2*6.0*0.0499/0.0175 = 34.2 rad/s (retenu comme
# 34.0, soit +71% par rapport aux 20.0 estimés au spec -> seuil de 30% dépassé).
# À la nouvelle cible 3.0 rad/s : 2*3.0*0.0499/0.0175 = 17.1 rad/s. Laisser 34.0
# ici plafonnerait le terme à tanh(17.1/34) = 0.47 de son propre maximum, ce qui
# affaiblirait exactement le shaping qu'on veut renforcer (cf. spin_stay_in_place).
SPIN_WHEEL_OMEGA_SCALE = 17.0  # rad/s ; recalibré sur la demi-voie mesurée et SPIN_RATE_MAX = 3.0


def spin_wheel_differential_from_values(
    diff: torch.Tensor, gate: torch.Tensor, omega_scale: float
) -> torch.Tensor:
    """Fonction pure : tanh du différentiel de roues, portée par gate, clampée ≥ 0."""
    return gate * torch.tanh(torch.clamp(diff, min=0.0) / omega_scale)


def spin_wheel_differential(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    omega_scale: float = SPIN_WHEEL_OMEGA_SCALE,
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Récompense la rotation EN ROULEMENT (et non en patinage).

    Pour un spin anti-horaire, le patin gauche recule et le droit avance ; les 4
    roues tournant positif en marche avant, cela donne ω_D − ω_G > 0. Le tanh
    sature à `omega_scale` pour éviter la course à la vitesse de roue.
    """
    asset: Entity = env.scene["robot"]
    lf_ids, _ = asset.find_joints("passive_LF_?wheel")
    lr_ids, _ = asset.find_joints("passive_LR_?wheel")
    rf_ids, _ = asset.find_joints("passive_RF_?wheel")
    rr_ids, _ = asset.find_joints("passive_RR_?wheel")

    vel = asset.data.joint_vel
    omega_left = (vel[:, lf_ids[0]] + vel[:, lr_ids[0]]) / 2.0
    omega_right = (vel[:, rf_ids[0]] + vel[:, rr_ids[0]]) / 2.0
    gate = _spin_gate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return spin_wheel_differential_from_values(
        omega_right - omega_left, gate, omega_scale
    )


def spin_grounded(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Les deux lames au sol pendant le spin — empêche « je saute et je vrille ».

    Variante de `grounded_reward` du swizzle, qui n'est pas réutilisable ici :
    elle se pondère par cmd_x, qui vaut cos(2πφ) sur la commande de phase.
    """
    from mjlab.sensor import ContactSensor

    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time  # (num_envs, num_feet)
    assert contact_time is not None
    n_contact = torch.sum((contact_time > 0.0).float(), dim=1)
    grounded = (n_contact >= 2).float()
    gate = _spin_gate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return grounded * gate


def leg_antisymmetry(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_bases: tuple = ("hip_pitch", "knee"),
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Amorce le CISEAU des jambes (une avant / une arrière) pendant le spin.

    Le robot a des conventions de signe MIROIR gauche/droite : une pose
    symétrique satisfait q_G + q_D ≈ 0 (cf. `leg_symmetry_reward`), donc le
    ciseau satisfait q_G ≈ q_D. On retourne `gate(φ) · (−mean|q_G − q_D|)` — à
    utiliser avec un poids POSITIF, décroissant par curriculum : l'amorce
    s'efface pour laisser la policy affiner son propre geste.
    """
    asset: Entity = env.scene[asset_cfg.name]
    left, right = [], []
    for base in joint_bases:
        li, _ = asset.find_joints([f"left_{base}"])
        ri, _ = asset.find_joints([f"right_{base}"])
        left.append(li[0])
        right.append(ri[0])
    lids = torch.tensor(left, device=env.device)
    rids = torch.tensor(right, device=env.device)

    q = asset.data.joint_pos
    scissor = -torch.abs(q[:, lids] - q[:, rids]).mean(dim=-1)
    gate = _spin_gate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return gate * scissor


# =============================================================================
# Backlash model — encoder-through-backlash joint observations
# =============================================================================
# The backlash model (robot_groundcontact_backlash.xml) puts an unactuated
# ``passive_<joint>_backlash`` hinge in series with each servo joint. The link
# angle is qpos[servo] + qpos[backlash], and the real encoder sits on the
# OUTPUT side of the play — it reads the sum. These obs replace joint_pos_rel /
# joint_vel_rel in backlash tasks (see tasks/backlash.py) so the policy sees
# exactly what the runtime will feed it. The asset_cfg regex is expected to
# select only the servo joints (the usual ``^(?!passive_).*``).


def _backlash_encoder_ids(
    env: "ManagerBasedRlEnv",
    asset: Entity,
    asset_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(main_ids, backlash_ids, mask) — cached per (entity, joint selection).

    mask is 1.0 where a matching passive_<name>_backlash joint exists, so the
    same obs functions run unchanged on models without backlash joints.
    """
    key = (asset_cfg.name, str(asset_cfg.joint_ids))
    cache = env.__dict__.setdefault("_backlash_encoder_cache", {})
    hit = cache.get(key)
    if hit is not None:
        return hit

    names = asset.joint_names
    jnt_ids = asset_cfg.joint_ids
    if isinstance(jnt_ids, slice):
        main_ids = list(range(len(names)))[jnt_ids]
    else:
        main_ids = [int(i) for i in jnt_ids]
    name_to_id = {n: i for i, n in enumerate(names)}
    bl_ids, mask = [], []
    for i in main_ids:
        bl = name_to_id.get(f"passive_{names[i]}_backlash")
        bl_ids.append(0 if bl is None else bl)
        mask.append(0.0 if bl is None else 1.0)

    device = asset.data.joint_pos.device
    out = (
        torch.tensor(main_ids, dtype=torch.long, device=device),
        torch.tensor(bl_ids, dtype=torch.long, device=device),
        torch.tensor(mask, dtype=torch.float32, device=device),
    )
    cache[key] = out
    return out


def joint_pos_rel_backlash(
    env: "ManagerBasedRlEnv",
    biased: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """joint_pos_rel where the encoder reads through the backlash hinge.

    Returns (qpos[servo] + qpos[backlash]) - default[servo]. With biased=True
    the per-env encoder-calibration bias is applied to the servo reading (one
    encoder per servo → one bias per joint; the backlash summand stays raw).
    """
    asset: Entity = env.scene[asset_cfg.name]
    main_ids, bl_ids, mask = _backlash_encoder_ids(env, asset, asset_cfg)
    joint_pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
    pos = joint_pos[:, main_ids] + asset.data.joint_pos[:, bl_ids] * mask
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    return pos - default_joint_pos[:, main_ids]


def joint_vel_rel_backlash(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """joint_vel_rel where the encoder reads through the backlash hinge.

    The firmware derives present_velocity from encoder positions, so it also
    sees the backlash motion: qvel[servo] + qvel[backlash].
    """
    asset: Entity = env.scene[asset_cfg.name]
    main_ids, bl_ids, mask = _backlash_encoder_ids(env, asset, asset_cfg)
    vel = asset.data.joint_vel[:, main_ids] + asset.data.joint_vel[:, bl_ids] * mask
    default_joint_vel = asset.data.default_joint_vel
    assert default_joint_vel is not None
    return vel - default_joint_vel[:, main_ids]


# ─────────────────────────────────────────────────────────────────────────────
# Sit↔Stand posture command + posture-conditioned rewards (sitstand env).
#
# One policy, both directions: the command is a single sit/stand flag carried
# in the twist slot (cmd = [sit_flag, 0, 0], so "stand" is the all-zero
# command — same deployment idle as every other policy). All task rewards
# below select their target (SIT keyframe + SIT_Z vs HOME + STAND_Z) from the
# live command, per env, so the same reward stack drives the descent, the
# seated rest, the rise and the standing rest. Uses the _servo_* helpers →
# backlash-model compatible.
# ─────────────────────────────────────────────────────────────────────────────


class SitStandCommand(UniformVelocityCommand):
    """Posture command: cmd = [sit_flag, 0, 0] with dwell-time resampling and a
    SLEWED internal target blend.

    sit_flag ∈ {0.0, 1.0}. Resampled by the command manager on the cfg's
    resampling_time_range (the dwell time in each posture) and on episode
    reset. cfg.sit_prob is the probability a resample commands SIT; with the
    reset-state mix this trains all four (start-state × command) combinations,
    including "hold what you're already doing".

    ``alpha`` (0 = STAND target, 1 = SIT target) slews toward the flag at a
    constant rate (full transition in cfg.ramp_s seconds) and is what the
    posture_* rewards track. THE anti-crash mechanism: with a binary target,
    arriving early pays the full goal-state jackpot for every step saved,
    while the linear speed-cap penalties integrate to a bounded excess-
    distance cost — an instant drop beat a 1 s descent by ~7×. With the
    slewed target, being AHEAD of the ramp scores ~0 on the height/composite
    stack (z far from the commanded height), so tracking the slow setpoint IS
    the argmax; the caps remain as backstops for overshoot/bounce. The OBS
    stays the raw binary flag (deployment: runtime writes 0/1; the trained
    response to a flip is the ~ramp_s glide).

    On episode reset, alpha is initialised from the robot's ACTUAL trunk
    height, not the flag — a seated spawn must not be dragged upward by a
    stand-initialised ramp (and vice versa).
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._sit_prob = float(getattr(cfg, "sit_prob", 0.5))
        self._ramp_s = float(getattr(cfg, "ramp_s", 2.0))
        self._sit_z = float(getattr(cfg, "sit_z", 0.060))
        self._stand_z = float(getattr(cfg, "stand_z", 0.115))
        self._env_ref = env
        self._alpha = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    @property
    def alpha(self) -> torch.Tensor:
        """Slewed target blend: 0 = STAND target, 1 = SIT target."""
        return self._alpha

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        sit = (torch.rand(n, device=self.device) < self._sit_prob).float()
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_b[env_ids, 0] = sit

    def _alpha_from_height(self) -> torch.Tensor:
        z = torch.nan_to_num(
            self.robot.data.root_link_pos_w[:, 2]
            - self._env_ref.scene.terrain.env_origins[:, 2],
            nan=self._stand_z,
        )
        return torch.clamp(
            (self._stand_z - z) / max(self._stand_z - self._sit_z, 1e-6), 0.0, 1.0
        )

    def compute(self, dt: float) -> None:
        super().compute(dt)
        # Episode-start re-init of the blend from the ACTUAL trunk height.
        # Done here (not in reset()) because the command manager resets BEFORE
        # the set_ground_state event teleports the robot, so reset() would read
        # the pre-teleport height. On the first compute of an episode the spawn
        # state is in place.
        fresh = self._env_ref.episode_length_buf <= 1
        if fresh.any():
            self._alpha = torch.where(fresh, self._alpha_from_height(), self._alpha)
        # Constant-rate slew of the target blend toward the commanded flag.
        step = dt / max(self._ramp_s, 1e-6)
        delta = self.vel_command_b[:, 0] - self._alpha
        self._alpha += torch.clamp(delta, -step, step)

    def _update_command(self) -> None:
        pass  # No heading controller / standing-env machinery.

    def _update_metrics(self) -> None:
        pass  # No velocity-tracking metrics for a posture flag.


@_dataclass(kw_only=True)
class SitStandCommandCfg(UniformVelocityCommandCfg):
    class_type: type = SitStandCommand
    # Probability that a resample commands SIT (vs STAND).
    sit_prob: float = 0.5
    # Seconds for the internal target blend to traverse STAND↔SIT in full.
    ramp_s: float = 2.0
    # Rest heights, used to initialise the blend from the spawn state.
    sit_z: float = 0.060
    stand_z: float = 0.115

    def build(self, env: ManagerBasedRlEnv) -> "SitStandCommand":
        return SitStandCommand(self, env)


def _posture_blend(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Target blend ∈ [0, 1] (0 = STAND, 1 = SIT) for the posture rewards.

    Uses the SitStandCommand's slewed ``alpha`` (the moving setpoint) when the
    term exposes it; falls back to the raw binary flag otherwise.
    """
    term = env.command_manager.get_term(command_name)
    alpha = getattr(term, "alpha", None)
    if alpha is not None:
        return alpha
    return env.command_manager.get_command(command_name)[:, 0]


def _posture_targets(
    env: ManagerBasedRlEnv,
    asset: Entity,
    command_name: str,
    sit_overrides: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(target blend, per-env joint target) for the commanded posture.

    STAND target = default_joint_pos (HOME); SIT target = HOME with the
    keyframe overrides applied; the SLEWED blend interpolates between them,
    so mid-ramp the rewarded pose folds in sync with the descending height.
    """
    blend = _posture_blend(env, command_name)
    stand_target = _servo_default_joint_pos(env, asset)
    sit_target = stand_target.clone()
    for idx, val in sit_overrides.items():
        sit_target[:, idx] = val
    target = stand_target + blend.unsqueeze(-1) * (sit_target - stand_target)
    return blend, target


def _posture_height(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(slewed target trunk z, actual trunk z) per env."""
    blend = _posture_blend(env, command_name)
    target_z = stand_z + blend * (sit_z - stand_z)
    asset = env.scene["robot"]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return target_z, z


def posture_pose_match(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian pose-match against the commanded posture's target pose."""
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


def posture_pose_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to ``posture_pose_match`` (constant gradient to target)."""
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


def posture_height_gaussian(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    std: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian on trunk z against the commanded posture's target height."""
    del asset_cfg  # trunk z read via _posture_height
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)
    return torch.exp(-((z - target_z) / std) ** 2)


def posture_height_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to ``posture_height_gaussian`` — the transition driver.

    While the robot rests in the *wrong* posture this charges a constant
    per-step cost (~|Δz| = 55 mm), which is what makes "ignore the command"
    a net-negative strategy in both directions.
    """
    del asset_cfg
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)
    return -torch.abs(z - target_z)


def posture_composite(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    sit_z: float,
    stand_z: float,
    height_std: float = 0.03,
    upright_std: float = 0.40,
    pose_std: float = 0.40,
    head_std: float | None = None,
    head_command_name: str = "head_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Multiplicative goal score vs the commanded posture (height·upright·pose
    [·head]).

    The posture-conditioned version of ``standing_composite_score``: a
    deficiency in any factor collapses the whole term, so partial-sum
    compromises (plank, flop, lean) never pay. Both rest states demand an
    upright trunk, so the upright factor is posture-independent.

    ``head_std`` (optional): adds a fourth factor on the neck/head joints vs
    the ``head_pose`` command (same error convention as head_pose_tracking).
    Without it the goal state is head-blind: the trained policy rested with
    the head dangling to the floor — trunk upright, legs in pose, z on target
    all held while the head hung, costing only the light tracking term. With
    the factor, "arrived" REQUIRES the head at its commanded pose, so head
    assist stays free mid-transition (composite is ≈0 there anyway) but must
    be retracted to collect the goal reward.
    """
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)

    height_score = torch.exp(-((z - target_z) / height_std) ** 2)

    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright_score = torch.exp(-tilt_sq / (upright_std * upright_std))

    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    pose_err_sq = ((joint_pos - target[:, joint_indices]) ** 2).mean(dim=-1)
    pose_score = torch.exp(-pose_err_sq / (pose_std * pose_std))

    score = height_score * upright_score * pose_score

    if head_std is not None:
        if not hasattr(env, "_head_pose_neck_ids"):
            ids, _ = asset.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
            env._head_pose_neck_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
        neck_ids = env._head_pose_neck_ids
        head_cmd = env.command_manager.get_command(head_command_name)
        actual = asset.data.joint_pos[:, neck_ids] - asset.data.default_joint_pos[:, neck_ids]
        head_err_sq = ((actual - head_cmd) ** 2).mean(dim=-1)
        score = score * torch.exp(-head_err_sq / (head_std * head_std))

    return score


def posture_stillness(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    band_full: float = 0.012,
    band_zero: float = 0.03,
    vel_std: float = 0.05,
    tilt_full_deg: float = 25.0,
    tilt_zero_deg: float = 60.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward trunk stillness while AT the commanded posture, upright.

    Generalizes ``seated_stillness`` to both rest states: exp(-(|v|/std)²)
    gated by a smoothstep on |z − commanded z| (full inside ``band_full``,
    zero beyond ``band_zero`` → inactive during transitions) and by trunk
    tilt (a tilted rest — back/face/side — earns nothing). Additionally gated
    on the target ramp being COMPLETE (|flag − alpha| small), so stillness
    never pays mid-transition. Makes "rest quietly, upright, at the commanded
    height" the peak of the stack.
    """
    asset = env.scene[asset_cfg.name]
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)
    v = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)

    flag = env.command_manager.get_command(command_name)[:, 0]
    blend = _posture_blend(env, command_name)
    ramp_done = ((flag - blend).abs() < 0.02).float()

    err = torch.abs(z - target_z)
    t = torch.clamp((band_zero - err) / max(band_zero - band_full, 1e-6), 0.0, 1.0)
    z_gate = t * t * (3.0 - 2.0 * t)

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    cos_full = math.cos(math.radians(tilt_full_deg))
    cos_zero = math.cos(math.radians(tilt_zero_deg))
    u = torch.clamp((cos_tilt - cos_zero) / max(cos_full - cos_zero, 1e-6), 0.0, 1.0)
    tilt_gate = u * u * (3.0 - 2.0 * u)

    return torch.exp(-((v / vel_std) ** 2)) * z_gate * tilt_gate * ramp_done


def posture_rise_bootstrap(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_height: float,
    max_vz: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Upward-vz reward, active only when STAND is commanded and z < max_height.

    The standup-env lesson: destination-only rewards have zero gradient at
    zero motion, so "stay seated and eat the L1" is a local optimum — paying
    for the rise *motion* itself makes any attempt immediately positive.
    Gated off above ``max_height`` (set just ABOVE the stand target so the
    final cm still pays; gating at exactly STAND_Z parks the policy short).
    Zero whenever SIT is commanded, so it can never fight the descent.
    ``max_vz`` caps the rewarded speed (any rise ≥ the cap earns the same, so
    an explosive launch can't out-earn a gentle one).
    """
    asset = env.scene[asset_cfg.name]
    sit = env.command_manager.get_command(command_name)[:, 0]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return torch.clamp(vz, min=0.0, max=max_vz) * (z < max_height).float() * (1.0 - sit)


def trunk_upward_velocity_penalty(
    env: ManagerBasedRlEnv,
    max_up_vel: float = 0.08,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty on upward trunk velocity beyond ``max_up_vel``.

    Mirror of ``trunk_downward_velocity_penalty`` for the rise: charges every
    step of a too-fast (violent) stand-up, so the explosive rise can't be
    amortised against arriving-standing reward. Zero at rest, for any rise
    slower than the cap, and for all downward motion. Introduce via
    curriculum AFTER the rise is discovered (attempt-tax lesson).
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return -torch.clamp(vz - max_up_vel, min=0.0)


# ── Seated fall-back hardening (sitstand, 2026-10) ────────────────────────────
# Real-robot report: an abrupt head move while seated tips the robot BACKWARD;
# it stays leaned (~30°) in the sit pose and the neck servo overloads. Sim
# battery (claude_experiments/sitstand_head_bench.py) reproduced it: fast head
# wiggles / pitch-down+yaw jumps tip 30-45% of seated robots, none recover,
# neck |τ| 5-8× the calm value. Training never had (a) fast head commands —
# the head command only resamples every few seconds — nor (b) any leaned-back
# seated state to recover from. The three terms below supply both + price the
# overload directly.


def _seated_mask(env: ManagerBasedRlEnv, command_name: str, min_alpha: float) -> torch.Tensor:
    """Envs whose posture target is (nearly) fully SIT: flag on and slew done."""
    sit = env.command_manager.get_command(command_name)[:, 0] > 0.5
    return sit & (_posture_blend(env, command_name) >= min_alpha)


def seated_head_command_jerk(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    prob: float,
    flip_frac: float = 0.5,
    posture_command_name: str = "twist",
    head_command_name: str = "head_pose",
    min_alpha: float = 0.98,
) -> None:
    """Interval event: abrupt head-command changes for SEATED envs.

    Each fire, each selected env (seated, with probability ``prob``) gets
    either a sign flip of its current head command (``flip_frac`` of them —
    the fast stick wiggle, a full-range swing in one step) or a fresh
    uniform sample in the command's live ranges (an abrupt jump). With a
    short interval this produces the sub-second head motion the real robot
    gets from a gamepad, which the dwell-resampled command never trains.
    ``prob`` is ramped by event_param_curriculum (0 until the sit exists).
    Mutates the UniformPoseCommand's held value; its own resample timer is
    untouched.
    """
    if prob <= 0.0 or env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    seated = _seated_mask(env, posture_command_name, min_alpha)[env_ids]
    pick = seated & (torch.rand(len(env_ids), device=env.device) < prob)
    ids = env_ids[pick]
    if len(ids) == 0:
        return
    term = env.command_manager.get_term(head_command_name)
    flip = torch.rand(len(ids), device=env.device) < flip_frac
    fresh = torch.empty(len(ids), term.dim, device=env.device)
    for i, (lo, hi) in enumerate(term.cfg.ranges):
        fresh[:, i].uniform_(lo, hi)
    cur = term._command[ids]
    term._command[ids] = torch.where(flip.unsqueeze(1), -cur, fresh)


def seated_backward_tip(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    ang_vel_range: tuple[float, float],
    prob: float = 1.0,
    lateral_frac: float = 0.3,
    posture_command_name: str = "twist",
    min_alpha: float = 0.98,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Interval event: backward pitch kick for SEATED envs.

    Adds |ω| ∈ ang_vel_range about the trunk's lateral axis in the nose-up
    (backward) direction — trunk_base +x is forward, +ω_y pitches nose-down,
    so the kick is −ω along body y (in world frame). ``lateral_frac`` mixes a
    random ± roll component (backward-diagonal falls). Generates physically
    consistent leaned-back seated states — the recovery frontier that no
    spawn covers (teleporting into a lean at sit height penetrates the floor).
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    seated = _seated_mask(env, posture_command_name, min_alpha)[env_ids]
    pick = seated & (torch.rand(len(env_ids), device=env.device) < prob)
    ids = env_ids[pick]
    if len(ids) == 0 or ang_vel_range[1] <= 0.0:
        return
    asset: Entity = env.scene[asset_cfg.name]
    n = len(ids)
    mag = torch.empty(n, device=env.device).uniform_(*ang_vel_range)
    roll = (torch.rand(n, device=env.device) * 2 - 1) * lateral_frac
    omega_b = torch.stack([roll * mag, -mag, torch.zeros_like(mag)], dim=1)
    omega_w = quat_apply(asset.data.root_link_quat_w[ids], omega_b)
    vel = asset.data.root_link_vel_w[ids].clone()
    vel[:, 3:6] += omega_w
    asset.write_root_link_velocity_to_sim(vel, env_ids=ids)


def neck_torque_when_tilted(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    tilt_start_deg: float = 12.0,
    tilt_full_deg: float = 25.0,
    torque_scale: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (≥ 0 → NEGATIVE weight): mean (|τ_neck| / torque_scale)² × gate.

    The overload symptom: leaned back in the sit pose, the neck holds the
    heavy head cantilevered against gravity at near-stall torque. Gate =
    posture blend (SIT target) × BACKWARD lean (projected gravity x < 0;
    trunk +x is forward) × tilt ramp (0 below ``tilt_start_deg``, full above
    ``tilt_full_deg``). Upright head control (seated ~3-5°), standing, the
    rise (blend → 0) and forward head-assisted descents pay nothing; once
    leaned back, straining the neck costs and either recovering upright or
    relaxing the head wins. ``torque_scale`` ≈ the calm-vs-overload boundary
    (seated calm |τ| ≈ 0.02 Nm, leaned overload ≈ 0.15 Nm).
    """
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_neck_actuator_ids"):
        ids, _ = asset.find_actuators(_NECK_JOINT_PATTERNS, preserve_order=True)
        env._neck_actuator_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
    tau = torch.nan_to_num(asset.data.actuator_force[:, env._neck_actuator_ids], nan=0.0)
    cost = torch.square(tau / torque_scale).mean(dim=1)
    g = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    tilt = torch.rad2deg(torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0)))
    gate = torch.clamp((tilt - tilt_start_deg) / max(tilt_full_deg - tilt_start_deg, 1e-6), 0.0, 1.0)
    gate = gate * (g[:, 0] < 0.0).float() * _posture_blend(env, command_name)
    return cost * gate
# ==============================================================================
# Roulade (forward roll) task — episodic dynamic maneuver
# ==============================================================================
#
# Third attempt at the roulade. What the first two taught us:
#   • origin/roulade (phase-clock + time-windowed reward stages): plateaued
#     face-down at ~90° — time windows are keyframes-in-time, campable local
#     optima (the sit/standup lesson exactly). Also integrated -ω_y as forward
#     progress, which by this codebase's own convention (face-down = +90° pitch
#     = rotation about +y, see set_random_ground_state) is the WRONG SIGN — the
#     progress reward paid for backward rotation.
#   • origin/roulade later commits (keyframe imitation): same waypoint-camping
#     family, dropped per feedback-episodic-pose-landing.
#
# This design uses the proven episodic recipe instead:
#   • ONE dense progress signal: paid INCREMENTS of the max-so-far cumulative
#     forward rotation (potential-based — a camping policy earns zero/step, a
#     full roll earns exactly 2π worth no matter the path or speed).
#   • Landing rewards (composite product, upright, height, rise velocity) are
#     gated on ROLL COMPLETION (max rotation ≥ threshold) — state-based gates,
#     not clock-based. "Do nothing" earns nothing; standing at spawn earns
#     nothing; only rolling opens the standing-attractor annuity.
#   • Reverse curriculum via mid-roll spawns (the face-up partial-roll trick
#     that fixed back-recovery): a slice of episodes starts pitched 50°–185°
#     into the roll, tucked, optionally with forward angular momentum, and the
#     rotation accumulator is initialized to the spawn angle so the progress
#     accounting stays consistent.
#
# RUN-1 LESSON (2026-08): with unsupported rotation counting and uncapped
# paid rate, the optimal policy is a violent ballistic whip ("breakdance") —
# same 2π, finishes sooner, more discounted annuity. Doesn't transfer. Fixes:
#   • SUPPORT GATE: the accumulator only integrates while some robot geom
#     touches the terrain (robot_ground_contact sensor) — a real roulade never
#     leaves the ground; airborne rotation now earns nothing and cannot open
#     the completion gate.
#   • HEAD LATCH: the landing annuity additionally requires head-ground
#     contact to have occurred while accum was in the first-quadrant window —
#     "went over the head" is a requirement, not a 0.5-weight suggestion.
#   • PAID-RATE CAP: progress increments are capped at max_paid_rate; rotation
#     faster than the cap FORFEITS the excess (not deferred), so speed no
#     longer pays. An explicit overspeed penalty backs this up.
#
# Per-env state on the env object (created lazily, reset by
# reset_roulade_state):
#   env._roulade_accum      — supported-only integral of forward pitch rate (rad)
#   env._roulade_max        — max(accum) so far this episode (progress frontier)
#   env._roulade_paid       — frontier already paid out by roulade_progress
#   env._roulade_head_latch — True once the head touched ground mid-first-quadrant

# Forward-roll sign: face-down is +90° pitch = rotation about body +y
# (set_random_ground_state convention), so forward roll = POSITIVE body-frame
# ω_y. Verified empirically (see claude_experiments smoke test): a positive
# qvel about +y pitches the robot nose-down/forward and drives accum upward.
_ROULADE_FWD_SIGN = 1.0

# Sensor names read by the accumulator update (must match the env cfg).
_ROULADE_SUPPORT_SENSOR = "robot_ground_contact"
_ROULADE_HEAD_SENSOR = "head_ground_contact"

# Head-latch window: head-ground contact while accum is inside this window
# marks the episode as a genuine over-the-head roll. In a real roulade the
# head plants at ~60–120° of body rotation; the window is generous around it.
_HEAD_LATCH_LO = math.radians(20.0)
_HEAD_LATCH_HI = math.radians(170.0)

# Head-top axis in jaw_soft's LOCAL frame (measured empirically 2026-08-13:
# world-up expressed in jaw_soft's frame with the robot settled at HOME).
# The latch requires this axis to point DOWN at contact — "the flat top of
# the head on the floor", not the face or the side of the shell (run-5 fix:
# the run-4 policy rolled over the shoulder, which still touched jaw_soft).
_HEAD_TOP_AXIS = (0.882, 0.0, 0.471)
# dot(top_axis_world, -z) threshold. Measured landmarks (trunk pitched 110°):
# passive face-plant (neck at HOME) reads +0.6, full chin-tuck (neck_pitch −1,
# head_pitch +1) reads −0.99 — 0.3 accepts partial tucks while staying far
# from any face/side contact.
_HEAD_TOP_DOWN_MIN = 0.3

# Sagittal flatness gate on the accumulator (run-5): in a clean forward roll
# the body's LATERAL axis stays horizontal the whole way — its world-z
# component is 2(q_y·q_z + q_w·q_x) ≈ 0 for ANY amount of pure pitch, and
# grows toward ±1 as the roll goes over the shoulder instead. Full rotation
# credit while the lateral axis is within ~30° of horizontal, zero beyond
# ~60°: a side roll does not count as rotation, earns no progress, and never
# opens the landing gate.
_FLAT_FULL = 0.5    # |lateral_axis_z| = sin(30°): full credit below
_FLAT_ZERO = 0.866  # sin(60°): zero credit above


def _lateral_axis_z(quat: torch.Tensor) -> torch.Tensor:
    """World-z component of the body's lateral (y) axis. 0 = flat/sagittal."""
    return 2.0 * (quat[:, 2] * quat[:, 3] + quat[:, 0] * quat[:, 1])


def _head_top_down(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
    """True where the head-top axis points at the floor (dot with -z > min)."""
    if not hasattr(env, "_roulade_head_body_id"):
        ids, _ = asset.find_bodies("jaw_soft")
        env._roulade_head_body_id = ids[0]
    q = asset.data.body_link_quat_w[:, env._roulade_head_body_id]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    a, b, c = _HEAD_TOP_AXIS
    # z-component of R(q) @ axis_local
    axis_world_z = (
        2.0 * (x * z - w * y) * a + 2.0 * (y * z + w * x) * b + (1.0 - 2.0 * (x * x + y * y)) * c
    )
    return axis_world_z < -_HEAD_TOP_DOWN_MIN


def _sensor_any_contact(env: ManagerBasedRlEnv, name: str) -> torch.Tensor | None:
    if name not in env.scene.sensors:
        return None
    found = env.scene.sensors[name].data.found
    return (found.view(found.shape[0], -1) > 0).any(dim=-1)


def _roulade_state(env: ManagerBasedRlEnv) -> tuple:
    if not hasattr(env, "_roulade_accum"):
        z = torch.zeros(env.num_envs, device=env.device)
        env._roulade_accum = z.clone()
        env._roulade_max = z.clone()
        env._roulade_paid = z.clone()
        env._roulade_head_latch = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._roulade_last_update_step = -1
    return env._roulade_accum, env._roulade_max, env._roulade_paid


def _update_roulade_accum(env: ManagerBasedRlEnv, asset: Entity) -> None:
    """Integrate forward pitch rate into the per-env rotation accumulator.

    Step-guarded so that multiple reward terms reading the accumulator in the
    same control step don't double-integrate. The frontier (max) only moves
    forward; backward rocking (wind-up) neither pays nor un-pays.

    SUPPORT GATE (run-1 fix): rotation is integrated only while the robot
    touches the terrain — a roulade is a supported motion; ballistic flips
    accumulate nothing, so they neither get paid nor open the completion gate.

    Also latches env._roulade_head_latch when the head touches the ground
    while accum is inside the first-quadrant window — the landing annuity
    requires this, making "over the head" a hard requirement of the task.
    """
    _roulade_state(env)
    step = int(env.common_step_counter)
    if step != env._roulade_last_update_step:
        omega_fwd = _ROULADE_FWD_SIGN * asset.data.root_link_ang_vel_b[:, 1]
        delta = torch.nan_to_num(omega_fwd, nan=0.0) * env.step_dt
        supported = _sensor_any_contact(env, _ROULADE_SUPPORT_SENSOR)
        if supported is not None:
            delta = delta * supported.float()
        # Sagittal flatness gate (run-5): side/shoulder rolls don't count.
        y_z = torch.nan_to_num(_lateral_axis_z(asset.data.root_link_quat_w), nan=1.0).abs()
        t = torch.clamp((_FLAT_ZERO - y_z) / (_FLAT_ZERO - _FLAT_FULL), 0.0, 1.0)
        delta = delta * (t * t * (3.0 - 2.0 * t))
        env._roulade_accum = env._roulade_accum + delta
        env._roulade_max = torch.maximum(env._roulade_max, env._roulade_accum)

        head_contact = _sensor_any_contact(env, _ROULADE_HEAD_SENSOR)
        if head_contact is not None:
            in_window = (env._roulade_accum > _HEAD_LATCH_LO) & (
                env._roulade_accum < _HEAD_LATCH_HI
            )
            # Run-5: contact must be with the FLAT TOP of the head (top axis
            # pointing at the floor) — face/side shell contacts don't latch.
            env._roulade_head_latch = env._roulade_head_latch | (
                head_contact & in_window & _head_top_down(env, asset)
            )
        env._roulade_last_update_step = step


def _roulade_completion_gate(
    env: ManagerBasedRlEnv,
    gate_lo: float,
    gate_hi: float,
    require_head: bool = False,
) -> torch.Tensor:
    """Smoothstep on the progress frontier: 0 below gate_lo rad, 1 above gate_hi.

    State-based replacement for the old phase-clock landing window — it can
    only be opened by actually rotating (while SUPPORTED — the accumulator is
    contact-gated), so neither pre-roll standing nor a ballistic flip collects.
    With require_head=True the gate additionally requires the head latch —
    the episode must have rolled over the head to unlock the landing annuity.
    """
    _, max_accum, _ = _roulade_state(env)
    t = torch.clamp((max_accum - gate_lo) / max(gate_hi - gate_lo, 1e-6), 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    if require_head:
        gate = gate * env._roulade_head_latch.float()
    return gate


def reset_roulade_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    standing_prob: float = 0.5,
    midroll_prob: float = 0.5,
    standing_z_min: float = 0.11,
    standing_z_max: float = 0.12,
    standing_tilt_max: float = 0.0,
    forward_vel_range: tuple = (0.0, 0.0),
    midroll_pitch_min: float = math.radians(50.0),
    midroll_pitch_max: float = math.radians(185.0),
    midroll_z_min: float = 0.05,
    midroll_z_max: float = 0.10,
    midroll_omega_range: tuple = (0.0, 0.0),
    tuck_overrides: Optional[dict] = None,
    tuck_factor_range: tuple = (0.3, 1.0),
    joint_noise_std: float = 0.0,
):
    """Reset to a standing start or a mid-roll state (reverse curriculum).

    Standing bucket: upright (±standing_tilt_max pitch/roll noise), random yaw,
    HOME joints (left from reset_robot_joints), z in [standing_z_min, _max].
    ``forward_vel_range`` is the élan hook: a per-env forward base velocity
    (body x, mapped to world through the spawn yaw) sampled uniformly — 0 for
    a standstill roll, widen it later to train rolls out of a walk.

    Mid-roll bucket: pitched ``midroll_pitch_min..max`` into the roll (90° =
    on the head, 180° = on the back), random yaw, legs lerped HOME→tuck by a
    per-env factor in ``tuck_factor_range``, z in [midroll_z_min, _max],
    optional forward angular momentum from ``midroll_omega_range``. The
    rotation accumulator is initialized to the spawn pitch so progress
    accounting (and the completion gates) stay consistent: a 170° spawn only
    gets paid for the remaining ~190°.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    num = len(env_ids)
    asset: Entity = env.scene[asset_cfg.name]
    accum, max_accum, paid = _roulade_state(env)

    total = standing_prob + midroll_prob
    is_mid = torch.rand(num, device=env.device) < (midroll_prob / max(total, 1e-6))

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)

    # Pitch per bucket: small noise for standing, mid-roll angle otherwise.
    pitch = (torch.rand(num, device=env.device) * 2 - 1) * standing_tilt_max
    mid_pitch = (
        torch.rand(num, device=env.device) * (midroll_pitch_max - midroll_pitch_min)
        + midroll_pitch_min
    )
    pitch = torch.where(is_mid, mid_pitch, pitch)
    roll = (torch.rand(num, device=env.device) * 2 - 1) * max(standing_tilt_max, math.radians(5.0))

    cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5); sr = torch.sin(roll * 0.5)
    # ZYX intrinsic Euler → quaternion (yaw * pitch * roll), as in
    # set_random_ground_state.
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quat = torch.stack([qw, qx, qy, qz], dim=1)

    z_stand = torch.rand(num, device=env.device) * (standing_z_max - standing_z_min) + standing_z_min
    z_mid = torch.rand(num, device=env.device) * (midroll_z_max - midroll_z_min) + midroll_z_min
    new_z = torch.where(is_mid, z_mid, z_stand)

    env.sim.data.qpos[env_ids, 2] = new_z + _env_origin_z(env, env_ids)
    env.sim.data.qpos[env_ids, 3:7] = quat
    env.sim.data.qvel[env_ids, :6] = 0.0

    servo_ids = _servo_joint_ids(env, asset)

    # Mid-roll joints: lerp HOME → tuck on the overridden joints, noise on all
    # servo joints (passive_* backlash hinges must stay at 0).
    mid_env_ids = env_ids[is_mid]
    if len(mid_env_ids) > 0 and tuck_overrides:
        u = (
            torch.rand(len(mid_env_ids), device=env.device)
            * (tuck_factor_range[1] - tuck_factor_range[0])
            + tuck_factor_range[0]
        )
        for jnt_idx, angle in tuck_overrides.items():
            col = 7 + servo_ids[jnt_idx]
            home = env.sim.data.qpos[mid_env_ids, col]
            env.sim.data.qpos[mid_env_ids, col] = home + u * (angle - home)
    if len(mid_env_ids) > 0 and joint_noise_std > 0.0:
        cols = torch.tensor([7 + j for j in servo_ids], device=env.device, dtype=torch.long)
        noise = torch.randn(len(mid_env_ids), len(cols), device=env.device) * joint_noise_std
        env.sim.data.qpos[mid_env_ids.unsqueeze(1), cols.unsqueeze(0)] += noise

    # Mid-roll forward angular momentum: rotation about body +y. MuJoCo free
    # joint qvel[3:6] is the angular velocity in the BODY frame, so [0, ω, 0]
    # is the forward-roll axis regardless of spawn yaw (verified in the smoke
    # test — a yawed spawn still rolls straight ahead in its own frame).
    if len(mid_env_ids) > 0 and midroll_omega_range[1] > 0.0:
        omega = (
            torch.rand(len(mid_env_ids), device=env.device)
            * (midroll_omega_range[1] - midroll_omega_range[0])
            + midroll_omega_range[0]
        )
        env.sim.data.qvel[mid_env_ids, 4] = _ROULADE_FWD_SIGN * omega

    # Élan hook: forward base velocity for STANDING spawns, body x → world xy
    # through the spawn yaw. (0, 0) = standstill start, disabled.
    stand_env_ids = env_ids[~is_mid]
    if len(stand_env_ids) > 0 and forward_vel_range[1] > 0.0:
        vx = (
            torch.rand(len(stand_env_ids), device=env.device)
            * (forward_vel_range[1] - forward_vel_range[0])
            + forward_vel_range[0]
        )
        yaw_s = yaw[~is_mid]
        env.sim.data.qvel[stand_env_ids, 0] = vx * torch.cos(yaw_s)
        env.sim.data.qvel[stand_env_ids, 1] = vx * torch.sin(yaw_s)

    # Progress accounting: standing starts at 0, mid-roll at the spawn pitch.
    spawn_angle = torch.where(is_mid, mid_pitch, torch.zeros_like(mid_pitch))
    accum[env_ids] = spawn_angle
    max_accum[env_ids] = spawn_angle
    paid[env_ids] = spawn_angle
    # Head latch: mid-roll spawns are considered already past the head phase
    # (the reverse curriculum teaches roll COMPLETION; requiring a latch they
    # never had the chance to earn would keep their landing gate shut forever).
    # Standing spawns must earn it by actually rolling over the head.
    env._roulade_head_latch[env_ids] = is_mid


def roulade_progress(
    env: ManagerBasedRlEnv,
    target_angle: float = 2 * math.pi,
    max_paid_rate: float = 3.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pay increments of the progress frontier, up to one full roll.

    reward = Δ(min(max_accum, target)) / (step_dt · target), CAPPED at
    max_paid_rate rad/s of paid rotation. Nothing to farm by camping
    face-down (0/step), rocking below the frontier (0/step), or spinning past
    2π (clamped). The accumulator is support-gated, so airborne rotation pays
    nothing either.

    max_paid_rate (run-1 fix): rotation faster than the cap FORFEITS the
    excess — the paid pointer still jumps to the frontier, it just pays the
    capped amount. A violent whip therefore collects LESS total progress
    reward than a controlled ≤cap roll, instead of the same total sooner.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    _, max_accum, paid = _roulade_state(env)
    new_paid = torch.clamp(max_accum, max=target_angle)
    delta = torch.clamp(new_paid - torch.clamp(paid, max=target_angle), min=0.0)
    delta = torch.clamp(delta, max=max_paid_rate * env.step_dt)
    env._roulade_paid = torch.maximum(paid, new_paid)
    return delta / (env.step_dt * target_angle)


def roulade_head_pivot(
    env: ManagerBasedRlEnv,
    sensor_name: str = "head_ground_contact",
    angle_lo: float = math.radians(30.0),
    angle_hi: float = math.radians(240.0),
    rate_norm: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward head-ground contact while rotating forward mid-roll.

    contact × window(accum ∈ [angle_lo, angle_hi]) × clamp(ω_fwd/rate_norm, 0, 1)
    × (0.3 + 0.7·top_down).
    The rate factor is the anti-camping guard: a face-planted robot resting its
    head on the floor has ω_fwd ≈ 0 and earns nothing — the term only pays for
    pivoting OVER the head. The top_down factor (run-5) aligns this dense
    shaping with the latch: any head contact mid-roll pays 30%, contact on the
    FLAT TOP (chin tucked) pays full — the gradient that teaches the tuck.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    accum, _, _ = _roulade_state(env)

    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene.sensors[sensor_name].data.found
    contact = (found.view(found.shape[0], -1) > 0).any(dim=-1).float()

    in_window = ((accum > angle_lo) & (accum < angle_hi)).float()
    omega_fwd = _ROULADE_FWD_SIGN * asset.data.root_link_ang_vel_b[:, 1]
    rate = torch.clamp(torch.nan_to_num(omega_fwd, nan=0.0) / rate_norm, 0.0, 1.0)
    top = 0.3 + 0.7 * _head_top_down(env, asset).float()
    return contact * in_window * rate * top


def roulade_landing_composite(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_std: float,
    upright_std: float,
    pose_std: float,
    joint_indices: list,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """standing_composite_score × completion gate.

    The big annuity: once the roll is (nearly) complete, every step spent
    standing at HOME pose pays — finishing on the feet and staying there
    dominates every partial outcome. Zero before gate_lo of rotation, so the
    standing spawn cannot farm it by doing nothing.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    score = standing_composite_score(
        env,
        target_height=target_height,
        height_std=height_std,
        upright_std=upright_std,
        pose_std=pose_std,
        joint_indices=joint_indices,
        target_overrides=target_overrides,
        asset_cfg=asset_cfg,
    )
    return score * _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)


def roulade_upright_after_roll(
    env: ManagerBasedRlEnv,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Linear cos(tilt) × completion gate — bootstrap pull toward vertical.

    Gradient from ANY orientation (the composite is near-zero far from the
    goal), but only after the roll: before gate_lo it is exactly zero, so it
    cannot oppose the flip the way the old always-on upright term did.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    quat = asset.data.root_link_quat_w
    upright = 1.0 - 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))
    return torch.clamp(upright, min=0.0) * _roulade_completion_gate(
        env, gate_lo, gate_hi, require_head=True
    )


def roulade_height_after_roll(
    env: ManagerBasedRlEnv,
    target_height: float,
    std: float = 0.04,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Broad height Gaussian × completion gate — pull up to standing height."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    g = torch.exp(-((z - target_height) / std) ** 2)
    return g * _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)


def roulade_landing_sharp(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_std: float = 0.015,
    upright_std: float = 0.3,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Tight-std upright × height Gaussians × completion gate — the last mile.

    Run-4 fix for the 27°-lean / 1-cm-crouch end basin: the broad landing
    composite (upright_std 0.40) scores ~0.5 at that pose, so the policy
    parks there. This is standup's two-layer lesson — the broad layers reach,
    the sharp layers finish. At 27° tilt this term scores ~0.1 (real
    gradient); at vertical it pays ~1.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))
    upright_g = torch.exp(-tilt_sq / (upright_std * upright_std))
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    height_g = torch.exp(-((z - target_height) / height_std) ** 2)
    gate = _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)
    return upright_g * height_g * gate


def roulade_stand_tax(
    env: ManagerBasedRlEnv,
    target_height: float,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """SELF-NEGATING height L1 below target, active only after roll completion.

    Returns −max(0, target − z) × completion_gate — use a POSITIVE weight
    (penalty sign convention). The run-3 fix for post-roll crumple-camping:
    the gated landing rewards made standing better than lying in a heap, but
    the heap itself was FREE — with only positive gated terms, "stay crumpled"
    collects ≈0/step, a comfortable basin (the standup static-sit lesson:
    the basin must be net NEGATIVE to force the rise). The gate keeps the
    roll itself untaxed, and requires the head latch so a no-roll episode
    can't be punished into weird avoidance behaviors.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    shortfall = torch.clamp(target_height - z, min=0.0)
    return -shortfall * _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)


def roulade_rise_velocity(
    env: ManagerBasedRlEnv,
    max_height: float = 0.125,
    gate_lo: float = math.radians(180.0),
    gate_hi: float = math.radians(260.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """com_upward_velocity × late-roll gate — bootstrap the exit rise.

    The second half of a roulade (supine → sitting-up → standing) is the
    face-up recovery problem, and the standup env proved end-state rewards
    alone have zero gradient at zero motion there: pay for rising vz directly.
    Gated to open from ~180° (on the back) so pre-roll bobbing earns nothing,
    and gated off above max_height so it can't be farmed by hopping.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    reward = torch.clamp(vz, min=0.0) * (z < max_height).float()
    return reward * _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)


def roulade_overspeed_penalty(
    env: ManagerBasedRlEnv,
    omega_max: float = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """max(0, |ω_y| − omega_max)² — quadratic tax on whip-speed rotation.

    Positive quantity; use a negative weight. Complements the paid-rate cap
    in roulade_progress: the cap removes the INCENTIVE to rotate faster than
    ~3 rad/s, this adds an explicit COST above omega_max, so "violent" is
    strictly worse than "controlled" rather than merely not-better. A
    controlled full roll (~2–3 rad/s average) never touches it.
    """
    asset: Entity = env.scene[asset_cfg.name]
    omega_y = torch.nan_to_num(asset.data.root_link_ang_vel_b[:, 1], nan=0.0)
    excess = torch.clamp(omega_y.abs() - omega_max, min=0.0)
    return excess.pow(2)


def roulade_flatness_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """(lateral-axis world-z)² — dense gradient toward a sagittal roll.

    Positive quantity; use a negative weight. Zero when standing, zero
    through an arbitrarily deep CLEAN forward roll (pure pitch keeps the
    lateral axis horizontal), up to 1 when tipped fully onto a shoulder.
    The accumulator's flatness gate makes side rolls unprofitable; this term
    adds the per-step gradient that steers back toward the plane.
    """
    asset: Entity = env.scene[asset_cfg.name]
    return torch.nan_to_num(_lateral_axis_z(asset.data.root_link_quat_w), nan=0.0).pow(2)


def roulade_sagittal_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Rotation out of the sagittal plane: body-frame ω_x² + ω_z² (positive;
    use a negative weight). ω_y is the roll axis and stays free."""
    asset: Entity = env.scene[asset_cfg.name]
    omega_b = asset.data.root_link_ang_vel_b
    return torch.nan_to_num(omega_b[:, 0].pow(2) + omega_b[:, 2].pow(2), nan=0.0)


def roulade_lateral_velocity_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Body-frame lateral (y) linear velocity² — keeps the roll straight."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.nan_to_num(asset.data.root_link_lin_vel_b[:, 1].pow(2), nan=0.0)


# ---------------------------------------------------------------------------
# Jump task functions
# ---------------------------------------------------------------------------

def _update_jump_crouch_metrics(env: ManagerBasedRlEnv, asset: Entity) -> tuple[torch.Tensor, torch.Tensor]:
    """Track running maximum knee flexion and maximum pitch during the squat phase (steps <= 18)."""
    joint_pos = _servo_joint_pos(env, asset)
    lk = torch.clamp(joint_pos[:, 3], min=0.0)
    rk = torch.clamp(-joint_pos[:, 12], min=0.0)
    knee_flex = 0.5 * (lk + rk)

    gx = asset.data.projected_gravity_b[:, 0]
    pitch_tilt = torch.abs(gx)

    if not hasattr(env, "_max_knee_flex") or env._max_knee_flex.shape[0] != knee_flex.shape[0]:
        env._max_knee_flex = torch.zeros_like(knee_flex)
        env._max_pitch_crouch = torch.zeros_like(pitch_tilt)

    resets = (env.episode_length_buf == 0)
    env._max_knee_flex[resets] = 0.0
    env._max_pitch_crouch[resets] = 0.0

    # Only track during squat phase (steps <= 18)
    in_squat = (env.episode_length_buf <= 18)
    env._max_knee_flex = torch.where(in_squat, torch.maximum(env._max_knee_flex, knee_flex), env._max_knee_flex)
    env._max_pitch_crouch = torch.where(in_squat, torch.maximum(env._max_pitch_crouch, pitch_tilt), env._max_pitch_crouch)

    return env._max_knee_flex, env._max_pitch_crouch


def _compute_crouch_gate(max_knee: torch.Tensor, max_pitch: torch.Tensor) -> torch.Tensor:
    """Activation gate that requires a genuine, upright knee squat to unlock jump rewards.

    - knee_gate: 0.0 below 0.35 rad (20° bend), ramps smoothly to 1.0 at 0.90 rad (52° deep squat).
    - pitch_gate: 1.0 when pitch <= 15° (0.26), fades to 0.0 at 30° (0.50).
    Allows healthy initial PPO exploration noise without prematurely locking the gate!
    """
    knee_gate = torch.clamp((max_knee - 0.35) / 0.55, min=0.0, max=1.0)
    pitch_gate = torch.clamp((0.50 - max_pitch) / 0.24, min=0.0, max=1.0)
    return knee_gate * pitch_gate


def jump_slewed_crouch_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    ramp_steps: int = 15,
    max_step: int = 18,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 1: Slow, smooth, controlled deep squat down (t in 0.00s - 0.36s, steps 0-18).

    Tracks the Run 82 mathematically exact zero-pitch static equilibrium squat trajectory:
    - Knee: ramps from 0 to +1.4294 rad (+81.9° flex)
    - Hip pitch: ramps from HOME (-0.4579 rad) to +0.3670 rad (+21.0° to maintain 0° pitch)
    - Ankle: ramps from +0.4530 rad to +1.0624 rad (+60.9° to compensate knee 1:1 and keep foot flat!)
    Uses MULTIPLICATIVE composite so all 3 joints must track together without compromise basins!
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]

    step_count = env.episode_length_buf
    active = (step_count <= max_step).float()

    max_knee, max_pitch = _update_jump_crouch_metrics(env, asset)

    alpha = torch.clamp(step_count.float() / float(ramp_steps), min=0.0, max=1.0)
    tgt_knee = alpha * 1.4294
    tgt_hip = -0.4579 + alpha * 0.8249
    tgt_ankle = 0.4530 + alpha * 0.6094

    joint_pos = _servo_joint_pos(env, asset)
    cur_knee = 0.5 * (joint_pos[:, 3] - joint_pos[:, 12])
    cur_hip = 0.5 * (joint_pos[:, 2] - joint_pos[:, 11])
    cur_ankle = 0.5 * (joint_pos[:, 4] - joint_pos[:, 13])

    err_k = torch.square(cur_knee - tgt_knee)
    err_h = torch.square(cur_hip - tgt_hip)
    err_a = torch.square(cur_ankle - tgt_ankle)

    # Multiplicative product prevents cheating on any single joint!
    pose_match = (
        torch.exp(-err_k / (0.32 ** 2))
        * torch.exp(-err_h / (0.32 ** 2))
        * torch.exp(-err_a / (0.28 ** 2))
    )

    contacts = sensor.data.found
    feet_down_gate = torch.clamp(torch.sum(contacts, dim=-1).float() / 2.0, min=0.0, max=1.0)

    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    no_early_launch = torch.exp(-torch.square(torch.clamp(vz, min=0.0)) / (0.05 ** 2))

    gx = asset.data.projected_gravity_b[:, 0]
    gy = asset.data.projected_gravity_b[:, 1]
    pitch_gate = torch.exp(-torch.square(gx) / (0.20 ** 2))
    roll_gate = torch.exp(-torch.square(gy) / (0.15 ** 2))

    dx = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    dy = asset.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
    inplace_gate = torch.exp(-torch.square(dx) / (0.040 ** 2)) * torch.exp(-torch.square(dy) / (0.030 ** 2))

    env.extras["log"]["Metrics/crouch_max_knee_deg"] = torch.mean(torch.rad2deg(max_knee))
    env.extras["log"]["Metrics/crouch_max_pitch_deg"] = torch.mean(torch.rad2deg(torch.asin(torch.clamp(max_pitch, -1.0, 1.0))))

    score = active * feet_down_gate * no_early_launch * pitch_gate * roll_gate * inplace_gate * pose_match
    return torch.nan_to_num(score, nan=0.0)


def jump_slewed_crouch_l1_reward(
    env: ManagerBasedRlEnv,
    ramp_steps: int = 15,
    max_step: int = 18,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 bootstrap penalty for Phase 1 squat: provides constant gradient toward the target squat pose."""
    asset: Entity = env.scene[asset_cfg.name]
    step_count = env.episode_length_buf
    active = (step_count <= max_step).float()

    alpha = torch.clamp(step_count.float() / float(ramp_steps), min=0.0, max=1.0)
    tgt_knee = alpha * 1.4294
    tgt_hip = -0.4579 + alpha * 0.8249
    tgt_ankle = 0.4530 + alpha * 0.6094

    joint_pos = _servo_joint_pos(env, asset)
    cur_knee = 0.5 * (joint_pos[:, 3] - joint_pos[:, 12])
    cur_hip = 0.5 * (joint_pos[:, 2] - joint_pos[:, 11])
    cur_ankle = 0.5 * (joint_pos[:, 4] - joint_pos[:, 13])

    l1_err = torch.abs(cur_knee - tgt_knee) + torch.abs(cur_hip - tgt_hip) + 0.8 * torch.abs(cur_ankle - tgt_ankle)
    return -active * l1_err


def jump_early_launch_penalty(
    env: ManagerBasedRlEnv,
    max_step: int = 15,
    threshold_vz: float = 0.03,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty for launching early before completing the deep squat (steps 0-15)."""
    asset: Entity = env.scene[asset_cfg.name]
    step_count = env.episode_length_buf
    active = (step_count <= max_step).float()

    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    excess_vz = torch.clamp(vz - threshold_vz, min=0.0)
    return -torch.square(excess_vz) * active


def jump_vertical_thrust_reward(
    env: ManagerBasedRlEnv,
    target_vz: float = 0.65,
    min_step: int = 0,
    max_step: int = 14,
    bypass_crouch_gate: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 2: Symmetrical explosive upward thrust and Triple Extension (t in 0.00s - 0.28s).

    Requires having completed a genuine deep squat (crouch_gate), or bypasses if spawned in squat.
    Rewards upward launch velocity Vz coupled with linear normalized triple extension!
    """
    asset: Entity = env.scene[asset_cfg.name]
    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()

    if bypass_crouch_gate:
        crouch_gate = 1.0
    else:
        max_knee, max_pitch = _update_jump_crouch_metrics(env, asset)
        crouch_gate = _compute_crouch_gate(max_knee, max_pitch)

    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    vz_score = torch.clamp(vz / target_vz, min=0.0, max=1.5)

    joint_pos = _servo_joint_pos(env, asset)
    cur_knee = 0.5 * (joint_pos[:, 3] - joint_pos[:, 12])
    cur_hip = 0.5 * (joint_pos[:, 2] - joint_pos[:, 11])
    cur_ankle = 0.5 * (joint_pos[:, 4] - joint_pos[:, 13])

    # Triple Extension Progress: linear normalized progress with smooth gradients from t=0!
    # Knee: 1.4294 rad (squat) -> 0.0 rad (standing extension)
    knee_prog = torch.clamp((1.4294 - cur_knee) / 1.4294, min=0.0, max=1.2)
    # Hip: +0.3670 rad (squat forward pitch) -> -0.4579 rad (standing back-extension)
    hip_prog = torch.clamp((0.3670 - cur_hip) / (0.3670 - (-0.4579)), min=0.0, max=1.2)
    # Ankle: +1.0624 rad (squat) -> +0.4530 rad (standing push)
    ankle_prog = torch.clamp((1.0624 - cur_ankle) / (1.0624 - 0.4530), min=0.0, max=1.2)

    # Bottleneck triple extension: all three joints MUST extend together!
    # If ankle or hip stays behind, the min_prog collapses the reward.
    min_prog = torch.minimum(torch.minimum(knee_prog, hip_prog), ankle_prog)
    mean_prog = (knee_prog + hip_prog + ankle_prog) / 3.0
    triple_extension = 0.70 * min_prog + 0.30 * mean_prog

    gx = asset.data.projected_gravity_b[:, 0]
    gy = asset.data.projected_gravity_b[:, 1]
    # Strict pitch gate (std 6.9° / 0.12 rad) collapses reward if robot tips forward or backward
    pitch_gate = torch.exp(-torch.square(gx) / (0.12 ** 2))
    roll_gate = torch.exp(-torch.square(gy) / (0.12 ** 2))

    dx = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    dy = asset.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
    drift_gate = torch.exp(-torch.square(dx) / (0.050 ** 2)) * torch.exp(-torch.square(dy) / (0.040 ** 2))

    # Multiplicatively linked: Vz only pays if legs are extending in unison and body is upright!
    thrust_core = vz_score * triple_extension
    score = active * crouch_gate * thrust_core * pitch_gate * roll_gate * drift_gate
    return torch.nan_to_num(score, nan=0.0)


def hip_bow_penalty(
    env: ManagerBasedRlEnv,
    max_hip_pitch: float = 0.38,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Self-negating penalty (<= 0): strictly forbids hip flexion beyond squat posture (+0.38 rad / 21.8°).

    Prevents folding/bowing torso forward (head-dive / push-up flop cheat).
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    cur_hip = 0.5 * (joint_pos[:, 2] - joint_pos[:, 11])
    excess = torch.clamp(cur_hip - max_hip_pitch, min=0.0)
    return -torch.square(excess * 10.0)


def ankle_dorsiflex_penalty(
    env: ManagerBasedRlEnv,
    max_ankle_pitch: float = 1.07,  # squat ankle angle ~ 1.0624 rad (60.9°)
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Self-negating penalty (<= 0): strictly forbids ankle dorsiflexion beyond squat posture (+1.07 rad / 61.3°).

    Prevents lifting toes during launch (pushing through heels and causing back-flip).
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    cur_ankle = 0.5 * (joint_pos[:, 4] - joint_pos[:, 13])
    excess = torch.clamp(cur_ankle - max_ankle_pitch, min=0.0)
    return -torch.square(excess * 10.0)


def body_pitch_penalty(
    env: ManagerBasedRlEnv,
    max_pitch_rad: float = 0.14,  # ~8.0 degrees
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Self-negating penalty (<= 0): strictly forbids torso pitch deviation (> 8.0° forward or backward).

    Penalizes both forward bowing (gx > +0.14) and backward flip (gx < -0.14).
    """
    asset: Entity = env.scene[asset_cfg.name]
    gx = asset.data.projected_gravity_b[:, 0]
    tilt = torch.clamp(torch.abs(gx) - max_pitch_rad, min=0.0)
    return -torch.square(tilt * 10.0)


# Keep forward_pitch_penalty as alias pointing to body_pitch_penalty for backwards compatibility
forward_pitch_penalty = body_pitch_penalty


# Backward compatibility alias
jump_vertical_extension_reward = jump_vertical_thrust_reward



def jump_straight_flight_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = 0.1175,
    target_height: float = 0.140,
    min_step: int = 22,
    max_step: int = 38,
    bypass_crouch_gate: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 3: Straight-leg airborne flight (t in 0.44s - 0.76s, steps 22-38).

    Requires having completed a genuine deep squat (crouch_gate), or bypasses if spawned in squat.
    Requires TRUE FOOT LIFT-OFF (both feet physically elevated off ground).
    Rewards parallel straight legs, level feet, and upright posture!
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]

    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()

    if bypass_crouch_gate:
        crouch_gate = 1.0
    else:
        max_knee, max_pitch = _update_jump_crouch_metrics(env, asset)
        crouch_gate = _compute_crouch_gate(max_knee, max_pitch)

    contacts = sensor.data.found
    contact_count = torch.sum(contacts, dim=-1).float()
    in_air_gate = (contact_count == 0).float()

    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    feet_pos = asset.data.site_pos_w[:, env._foot_site_ids, :]
    min_foot_z = torch.min(feet_pos[:, 0, 2], feet_pos[:, 1, 2])
    # Foot lift gate: 0.0 below 8mm ground contact, ramps to 1.0 at 22mm
    foot_lift_gate = torch.clamp((min_foot_z - 0.008) / 0.014, min=0.0, max=1.5)

    z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2], nan=0.0)
    max_z = _update_jump_max_trunk_z(env, asset)
    height_score = torch.clamp((z - stand_z) / max(1e-4, target_height - stand_z), min=0.0, max=2.0)

    joint_pos = _servo_joint_pos(env, asset)
    cur_knee = 0.5 * (torch.abs(joint_pos[:, 3]) + torch.abs(joint_pos[:, 12]))
    straight_legs_gate = torch.exp(-torch.square(cur_knee) / (0.20 ** 2))

    feet_z_diff = torch.abs(feet_pos[:, 0, 2] - feet_pos[:, 1, 2])
    feet_level_gate = torch.exp(-torch.square(feet_z_diff) / (0.020 ** 2))

    gx = asset.data.projected_gravity_b[:, 0]
    gy = asset.data.projected_gravity_b[:, 1]
    pitch_gate = torch.exp(-torch.square(gx) / (0.20 ** 2))
    roll_gate = torch.exp(-torch.square(gy) / (0.15 ** 2))

    dx = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    fwd_gate = torch.exp(-torch.square(dx) / (0.070 ** 2))

    env.extras["log"]["Metrics/jump_peak_z"] = torch.mean(max_z)

    flight_core = 0.5 * height_score + 0.5 * straight_legs_gate
    score = (
        active
        * crouch_gate
        * in_air_gate
        * foot_lift_gate
        * flight_core
        * feet_level_gate
        * pitch_gate
        * roll_gate
        * fwd_gate
    )
    return torch.nan_to_num(score, nan=0.0)


def _update_jump_min_trunk_z(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
    """Track running minimum trunk Z (relative to terrain origin) within each episode for hard crouch gating."""
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.116,
    )
    if not hasattr(env, "_min_trunk_z") or env._min_trunk_z.shape[0] != z.shape[0]:
        env._min_trunk_z = z.clone()
    resets = env.episode_length_buf <= 1
    env._min_trunk_z[resets] = z[resets]
    env._min_trunk_z = torch.minimum(env._min_trunk_z, z)
    return env._min_trunk_z


def jump_crouch_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    target_z: float = 0.063,
    std_z: float = 0.012,
    min_knee_flexion: float = 0.85,
    max_step: int = 10,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 1: Deep crouch/squat preparation (t in 0.00s - 0.20s, steps 0-10).
    
    Rewards deep downward dip to target_z (~6.3cm) WITH BENT KNEES,
    keeping BOTH feet firmly planted on the ground.
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]
    
    step_count = env.episode_length_buf
    active = (step_count <= max_step).float()
    
    min_z = _update_jump_min_trunk_z(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=target_z,
    )
    z_err = torch.square(z - target_z)
    reward_z = torch.exp(-z_err / (std_z ** 2))
    
    contacts = sensor.data.found
    both_feet_down = (torch.sum(contacts, dim=-1) >= 2).float()
    
    quat = asset.data.root_link_quat_w
    roll = quat[:, 1]
    roll_ok = torch.clamp(1.0 - 5.0 * (roll ** 2), min=0.0)
    
    joint_pos = _servo_joint_pos(env, asset)
    knee_flex = 0.5 * (torch.abs(joint_pos[:, 3]) + torch.abs(joint_pos[:, 12]))
    knee_gate = torch.clamp(knee_flex / min_knee_flexion, min=0.0, max=1.0)

    # In-place crouch: trunk stays over feet (std 45mm allows natural sagittal pelvis shift)
    start_xy, start_yaw, xy, _ = _jump_spawn_frame(env, asset)
    dx, _ = spawn_frame_offset(start_xy, start_yaw, xy)
    x_gate = torch.exp(-torch.square(dx) / (0.045 ** 2))
    
    env.extras["log"]["Metrics/crouch_min_z_mm"] = torch.mean(min_z * 1000.0)
    
    return active * both_feet_down * roll_ok * reward_z * knee_gate * x_gate


def jump_takeoff_velocity_reward(
    env: ManagerBasedRlEnv,
    target_vz: float = 1.25,
    min_step: int = 8,
    max_step: int = 16,
    min_crouch_z: float = 0.088,
    full_crouch_z: float = 0.065,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 2: Explosive takeoff upward thrust (t in 0.16s - 0.32s, steps 8-16).
    
    Pure quadratic reward on vertical speed to aggressively drive motors to maximum launch power.
    Requires only that the robot has squatted (crouch_gate) and remains roughly upright.
    No symmetry gates, no extension restrictions — 100% pure launch explosion!
    """
    asset: Entity = env.scene[asset_cfg.name]
    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()
    
    min_z = _update_jump_min_trunk_z(env, asset)
    crouch_gate = torch.clamp((min_crouch_z - min_z) / (min_crouch_z - full_crouch_z), min=0.0, max=1.0)
    
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    vz_norm = torch.clamp(vz / target_vz, min=0.0, max=2.0)
    vz_score = torch.square(vz_norm)
    
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.clamp(cos_tilt, min=0.0)
    
    gy = asset.data.projected_gravity_b[:, 1]
    roll_gate = torch.exp(-torch.square(gy) / (0.139 ** 2))

    # Vertical takeoff purity: enforce zero sagittal pitching, zero forward velocity, and heading lock during thrust!
    gx = asset.data.projected_gravity_b[:, 0]
    pitch_gate = torch.exp(-torch.square(gx) / (0.174 ** 2))  # std 10 deg

    start_xy, start_yaw, xy, yaw = _jump_spawn_frame(env, asset)
    dx, _ = spawn_frame_offset(start_xy, start_yaw, xy)
    vx, _ = spawn_frame_offset(
        torch.zeros_like(xy), start_yaw, asset.data.root_link_lin_vel_w[:, :2]
    )
    vx_gate = torch.exp(-torch.square(vx) / (0.25 ** 2))  # std 0.25 m/s
    dx_gate = torch.exp(-torch.square(dx) / (0.030 ** 2))  # std 30mm

    yaw_err = torch.atan2(torch.sin(yaw - start_yaw), torch.cos(yaw - start_yaw))
    takeoff_yaw_gate = torch.exp(-torch.square(yaw_err) / (0.35 ** 2))  # std 20.0 deg (alive gradient)
    
    return active * upright * roll_gate * pitch_gate * vx_gate * dx_gate * takeoff_yaw_gate * vz_score * crouch_gate


STAND_Z = 0.117  # trunk height at nominal standing pose (measured from sim)


def _update_jump_max_trunk_z(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
    """Track running MAXIMUM trunk Z within each episode for absolute jump height reward."""
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=STAND_Z,
    )
    if not hasattr(env, "_max_trunk_z") or env._max_trunk_z.shape[0] != z.shape[0]:
        env._max_trunk_z = z.clone()
    resets = env.episode_length_buf <= 1
    env._max_trunk_z[resets] = z[resets]
    env._max_trunk_z = torch.maximum(env._max_trunk_z, z)
    return env._max_trunk_z


def jump_flight_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = STAND_Z,
    target_height: float = 0.190,
    min_clearance: float = 0.010,
    target_clearance: float = 0.080,
    min_step: int = 10,
    max_step: int = 26,
    min_crouch_z: float = 0.088,
    full_crouch_z: float = 0.070,
    max_clearance_score: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 3: Absolute jump height and apex clearance (Gen 10 — Anti-Cheat Design).

    Key Anti-Cheating Invariants:
    1. height_score strictly requires trunk Z > stand_z (zero when trunk <= stand_z).
    2. clearance_score is MULTIPLICATIVELY LINKED: height_score * (1.0 + 0.5 * clearance_score).
       If the trunk is not elevated above standing height, reward is ZERO.
       No cheating by kicking feet forward or doing scissor kicks near the ground!
    3. Bilateral clearance rewards pulling feet away from ground at the apex.
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]

    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()

    min_z = _update_jump_min_trunk_z(env, asset)
    crouch_gate = torch.clamp((min_crouch_z - min_z) / (min_crouch_z - full_crouch_z), min=0.0, max=1.0)

    contacts = sensor.data.found
    both_in_air = (torch.sum(contacts, dim=-1) == 0).float()

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.clamp(cos_tilt, min=0.0)

    gy = asset.data.projected_gravity_b[:, 1]
    roll_gate = torch.exp(-torch.square(gy) / (0.139 ** 2))

    start_xy, start_yaw, xy, yaw = _jump_spawn_frame(env, asset)
    yaw_err = torch.atan2(torch.sin(yaw - start_yaw), torch.cos(yaw - start_yaw))
    flight_yaw_gate = torch.exp(-torch.square(yaw_err) / (0.35 ** 2))  # std 20.0 deg (alive gradient)

    # Trunk height score above standing (instantaneous at airborne steps)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    max_z = _update_jump_max_trunk_z(env, asset)
    height_score = torch.clamp(
        (z - stand_z) / max(1e-4, target_height - stand_z),
        min=0.0,
        max=2.0,
    )

    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    feet_z = (
        asset.data.site_pos_w[:, env._foot_site_ids, 2]
        - env.scene.terrain.env_origins[:, 2:3]
    )
    min_foot_z = torch.min(feet_z, dim=-1).values
    clearance = torch.clamp(min_foot_z - 0.0147, min=0.0)
    clearance_score = torch.clamp(
        (clearance - min_clearance) / max(1e-4, target_clearance - min_clearance),
        min=0.0,
        max=max_clearance_score,
    )

    # Forward displacement gate: must stay in-place near spawn origin (std 8cm)
    dx, _ = spawn_frame_offset(start_xy, start_yaw, xy)
    fwd_gate = torch.exp(-torch.square(dx) / (0.08 ** 2))

    # Zero yaw lock: airborne body must face forward to earn flight reward
    gates = active * both_in_air * upright * roll_gate * flight_yaw_gate * crouch_gate * fwd_gate

    env.extras["log"]["Metrics/jump_peak_z"] = torch.mean(max_z)  # running max (true apex)
    env.extras["log"]["Metrics/min_foot_clearance_mm"] = torch.mean(clearance * 1000.0)

    # Multiplicative linkage: clearance bonus only amplifies real trunk elevation
    return gates * height_score * (1.0 + 0.5 * clearance_score)


def jump_aerial_tuck_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = STAND_Z,
    target_knee_flex: float = 1.10,
    min_step: int = 10,
    max_step: int = 26,
    min_crouch_z: float = 0.088,
    full_crouch_z: float = 0.070,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Dedicated aerial knee tuck reward: rewards bilateral knee flexion while airborne.

    Requires trunk to be ACTUALLY above standing height (z > stand_z) so the robot cannot
    earn tuck reward while sitting, hovering, or falling near the ground.
    Enforces forward knee flexion convention (left knee >= 0, right knee <= 0).
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]

    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()

    min_z = _update_jump_min_trunk_z(env, asset)
    crouch_gate = torch.clamp(
        (min_crouch_z - min_z) / (min_crouch_z - full_crouch_z), min=0.0, max=1.0
    )

    contacts = sensor.data.found
    both_in_air = (torch.sum(contacts, dim=-1) == 0).float()

    # Must be above standing height to earn aerial tuck!
    z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2], nan=0.0)
    in_air_gate = torch.clamp((z - stand_z) / 0.015, min=0.0, max=1.0)

    joint_pos = _servo_joint_pos(env, asset)
    # Forward knee flexion: left is positive, right is negative
    lk_flex = torch.clamp(joint_pos[:, 3], min=0.0)
    rk_flex = torch.clamp(-joint_pos[:, 12], min=0.0)
    knee_flex = 0.5 * (lk_flex + rk_flex)
    tuck_score = torch.clamp(knee_flex / target_knee_flex, min=0.0, max=1.0)

    return active * both_in_air * crouch_gate * in_air_gate * tuck_score


def jump_scissor_split_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    target_front: float = 0.050,
    target_rear: float = 0.065,
    min_step: int = 12,
    max_step: int = 24,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward genuine bilateral scissor split (grand jeté) in mid-air.

    Strictly active during flight (step 12 to 24).
    Enforces bilateral product reach:
      - Left foot actively reaches forward (s0 > +0.050m)
      - Right foot actively reaches backward (s1 < -0.065m)
      - If either foot remains near trunk center (standing), bilateral_split is ZERO!
    Also penalizes ankle spear (pointing straight down into dirt).
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]
    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()

    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]

    quat = asset.data.root_link_quat_w
    w, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    fwd_x = 1.0 - 2.0 * (qy**2 + qz**2)
    fwd_y = 2.0 * (qx * qy + w * qz)
    fwd_norm = torch.clamp(torch.sqrt(fwd_x**2 + fwd_y**2), min=1e-6)
    fwd_x = fwd_x / fwd_norm
    fwd_y = fwd_y / fwd_norm

    feet_pos_xy = asset.data.site_pos_w[:, env._foot_site_ids, :2]  # (B, 2, 2)
    trunk_pos_xy = asset.data.root_link_pos_w[:, :2].unsqueeze(1)    # (B, 1, 2)
    dpos_xy = feet_pos_xy - trunk_pos_xy                             # (B, 2, 2)

    # Sagittal coordinate along trunk forward heading (positive = forward, negative = backward)
    s0 = dpos_xy[:, 0, 0] * fwd_x + dpos_xy[:, 0, 1] * fwd_y  # Left foot sagittal
    s1 = dpos_xy[:, 1, 0] * fwd_x + dpos_xy[:, 1, 1] * fwd_y  # Right foot sagittal

    # 1. Bilateral reach: Both legs must actively diverge from trunk center!
    front_reach = torch.clamp(s0 / target_front, min=0.0, max=1.2)
    rear_reach = torch.clamp((-s1) / target_rear, min=0.0, max=1.2)
    bilateral_split = front_reach * rear_reach

    # Total separation distance
    split_dist = torch.clamp(s0 - s1, min=0.0)
    total_split = torch.clamp(split_dist / (target_front + target_rear), min=0.0, max=1.2)

    # Weighted split score: dominated by bilateral reach so one-legged cheat earns zero
    split_score = 0.65 * bilateral_split + 0.35 * total_split

    # Center of support: feet should straddle trunk evenly (relaxed std so
    # natural takeoff tuck does not zero the gradient)
    center = 0.5 * (s0 + s1)
    center_score = torch.exp(-torch.square(center) / (0.070**2))

    cos_tilt = 1.0 - 2.0 * (qx**2 + qy**2)
    upright = torch.clamp(cos_tilt, min=0.0)

    gy = asset.data.projected_gravity_b[:, 1]
    roll_gate = torch.exp(-torch.square(gy) / (0.139 ** 2))

    _, start_yaw, _, yaw = _jump_spawn_frame(env, asset)
    yaw_err = torch.atan2(torch.sin(yaw - start_yaw), torch.cos(yaw - start_yaw))
    yaw_gate = torch.exp(-torch.square(yaw_err) / (0.35 ** 2))

    # Flight gate: MUST be airborne
    contacts = sensor.data.found
    both_in_air = (torch.sum(contacts, dim=-1) == 0).float()
    has_jumped = (torch.min(sensor.data.last_air_time, dim=-1).values > 0.01).float()
    flight_gate = torch.clamp(both_in_air + has_jumped, min=0.0, max=1.0)

    # Elevation gate: BOTH feet must be elevated off the ground
    feet_z = asset.data.site_pos_w[:, env._foot_site_ids, 2]
    min_foot_z = torch.min(feet_z, dim=-1).values
    elevation_gate = torch.clamp((min_foot_z - 0.012) / 0.018, min=0.0, max=1.0)

    env.extras["log"]["Metrics/scissor_split_mm"] = torch.mean(split_dist * 1000.0)
    env.extras["log"]["Metrics/front_reach_mm"] = torch.mean(s0 * 1000.0)
    env.extras["log"]["Metrics/rear_reach_mm"] = torch.mean((-s1) * 1000.0)

    return active * upright * roll_gate * yaw_gate * flight_gate * elevation_gate * split_score * center_score


def _ensure_foot_site_ids(env: ManagerBasedRlEnv, asset: Entity) -> list[int]:
    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    return env._foot_site_ids


def _foot_sagittal_coords(
    env: ManagerBasedRlEnv,
    asset: Entity,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (s_left, s_right, feet_pos_w) sagittal foot coords in trunk heading."""
    foot_ids = _ensure_foot_site_ids(env, asset)
    quat = asset.data.root_link_quat_w
    w, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    fwd_x = 1.0 - 2.0 * (qy**2 + qz**2)
    fwd_y = 2.0 * (qx * qy + w * qz)
    fwd_norm = torch.clamp(torch.sqrt(fwd_x**2 + fwd_y**2), min=1e-6)
    fwd_x = fwd_x / fwd_norm
    fwd_y = fwd_y / fwd_norm

    feet_pos_w = asset.data.site_pos_w[:, foot_ids, :]
    dpos_xy = feet_pos_w[:, :, :2] - asset.data.root_link_pos_w[:, :2].unsqueeze(1)
    s0 = dpos_xy[:, 0, 0] * fwd_x + dpos_xy[:, 0, 1] * fwd_y
    s1 = dpos_xy[:, 1, 0] * fwd_x + dpos_xy[:, 1, 1] * fwd_y
    return s0, s1, feet_pos_w


def _foot_sole_x_axis_z(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
    """Return world Z component of each foot site's local forward X-axis (+ = heel-rock, - = pointe)."""
    foot_ids = _ensure_foot_site_ids(env, asset)
    quats = asset.data.site_quat_w[:, foot_ids, :]
    w, qx, qy, qz = quats[:, :, 0], quats[:, :, 1], quats[:, :, 2], quats[:, :, 3]
    return 2.0 * (qx * qz - w * qy)


def jump_ballet_grand_jete_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_step: int = 11,
    max_step: int = 20,
    min_crouch_z: float = 0.096,
    full_crouch_z: float = 0.078,
    target_l_hip: float = -1.43,
    target_r_hip: float = 0.14,
    target_l_knee: float = -0.73,
    target_r_knee: float = 0.73,
    target_l_ankle: float = 1.40,
    target_r_ankle: float = -1.40,
    std_hip: float = 0.55,
    std_knee: float = 0.70,
    std_ankle: float = 0.75,
    target_split: float = 0.105,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward true straight-leg, pointed-toe aerial Grand Jete split in mid-air."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]
    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()

    min_z = _update_jump_min_trunk_z(env, asset)
    crouch_gate = torch.clamp(
        (min_crouch_z - min_z) / (min_crouch_z - full_crouch_z), min=0.0, max=1.0
    )

    contacts = sensor.data.found
    both_in_air = (torch.sum(contacts, dim=-1) == 0).float()

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.clamp(cos_tilt, min=0.0)

    gy = asset.data.projected_gravity_b[:, 1]
    roll_gate = torch.exp(-torch.square(gy) / (0.139 ** 2))

    _, start_yaw, _, yaw = _jump_spawn_frame(env, asset)
    yaw_err = torch.atan2(torch.sin(yaw - start_yaw), torch.cos(yaw - start_yaw))
    yaw_gate = torch.exp(-torch.square(yaw_err) / (0.35 ** 2))

    s0, s1, feet_pos_w = _foot_sagittal_coords(env, asset)
    feet_z = feet_pos_w[:, :, 2] - env.scene.terrain.env_origins[:, 2:3]
    min_foot_z = torch.min(feet_z, dim=-1).values
    elevation_gate = torch.clamp((min_foot_z - 0.014) / 0.018, min=0.0, max=1.0)

    joint_pos = _servo_joint_pos(env, asset)
    hip_sq = 0.5 * (
        torch.square(joint_pos[:, 2] - target_l_hip)
        + torch.square(joint_pos[:, 11] - target_r_hip)
    )
    knee_sq = 0.5 * (
        torch.square(joint_pos[:, 3] - target_l_knee)
        + torch.square(joint_pos[:, 12] - target_r_knee)
    )
    ankle_sq = 0.5 * (
        torch.square(joint_pos[:, 4] - target_l_ankle)
        + torch.square(joint_pos[:, 13] - target_r_ankle)
    )
    pose_score = (
        torch.exp(-hip_sq / (std_hip ** 2))
        * torch.exp(-knee_sq / (std_knee ** 2))
        * torch.exp(-ankle_sq / (std_ankle ** 2))
    )

    split_dist = torch.clamp(s0 - s1, min=0.0)
    split_norm = torch.clamp(split_dist / target_split, min=0.0, max=1.2)
    score = pose_score * (0.70 + 0.30 * split_norm)

    fpitch_deg = torch.rad2deg(torch.asin(torch.clamp(_foot_sole_x_axis_z(env, asset), -1.0, 1.0)))
    air_mask = (active > 0.5) & (both_in_air > 0.5)
    m = air_mask if bool(torch.any(air_mask)) else slice(None)
    env.extras["log"]["Metrics/scissor_split_mm"] = torch.mean(split_dist[m] * 1000.0)
    env.extras["log"]["Metrics/ballet_pose_score"] = torch.mean(pose_score[m])
    env.extras["log"]["Metrics/ballet_l_knee_deg"] = torch.mean(torch.rad2deg(joint_pos[m, 3]))
    env.extras["log"]["Metrics/ballet_r_knee_deg"] = torch.mean(torch.rad2deg(joint_pos[m, 12]))
    env.extras["log"]["Metrics/ballet_l_ankle_deg"] = torch.mean(torch.rad2deg(joint_pos[m, 4]))
    env.extras["log"]["Metrics/ballet_r_ankle_deg"] = torch.mean(torch.rad2deg(joint_pos[m, 13]))
    env.extras["log"]["Metrics/ballet_l_fpitch_deg"] = torch.mean(fpitch_deg[m, 0])
    env.extras["log"]["Metrics/ballet_r_fpitch_deg"] = torch.mean(fpitch_deg[m, 1])

    return torch.nan_to_num(
        active * crouch_gate * both_in_air * upright * roll_gate * yaw_gate * elevation_gate * score,
        nan=0.0,
    )


def jump_grounded_sole_level_penalty(
    env: ManagerBasedRlEnv,
    crouch_max_step: int = 9,
    land_min_step: int = 26,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize heel-rocking during plie crouch and uneven sole tilt during landing rest.

    Returns >= 0 (standard cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    step_count = env.episode_length_buf
    x_axis_z = _foot_sole_x_axis_z(env, asset)

    crouch_active = (step_count <= crouch_max_step).float()
    heel_cost = torch.sum(torch.square(torch.clamp(x_axis_z - 0.08, min=0.0)), dim=-1)

    land_active = (step_count >= land_min_step).float()
    level_cost = torch.sum(torch.square(x_axis_z), dim=-1)

    return torch.nan_to_num(crouch_active * heel_cost + land_active * level_cost, nan=0.0)


def jump_post_landing_feet_align_penalty(
    env: ManagerBasedRlEnv,
    min_step: int = 24,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize staggered sagittal foot separation after landing so both feet close neatly.

    Returns >= 0 (standard cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    active = (env.episode_length_buf >= min_step).float()
    s0, s1, _ = _foot_sagittal_coords(env, asset)
    diff = torch.abs(s0 - s1)
    return torch.nan_to_num(active * (torch.square(diff) + 0.08 * diff), nan=0.0)


def jump_cmj_landing_cushion_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_air_time: float = 0.04,
    min_knee_flexion: float = 0.25,
    min_step: int = 24,
    max_step: int = 34,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 4 (CMJ): Spring-like compliant touchdown & cushioning (t in 0.48s - 0.68s).

    CRITICAL ANTI-CAMPING GATE:
    Requires BOTH crouching below 88 mm AND airborne flight before landing!
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]

    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()

    min_z = _update_jump_min_trunk_z(env, asset)
    crouched = min_z < 0.096
    has_jumped = (
        (torch.max(sensor.data.last_air_time, dim=-1).values > min_air_time) & crouched
    ).float()
    contacts = sensor.data.found
    both_feet_down = (torch.sum(contacts, dim=-1) >= 2).float()

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.clamp(cos_tilt, min=0.0)

    joint_pos = _servo_joint_pos(env, asset)
    knee_flex = 0.5 * (torch.abs(joint_pos[:, 3]) + torch.abs(joint_pos[:, 12]))
    cushion_gate = torch.clamp(knee_flex / min_knee_flexion, min=0.0, max=1.0)

    return active * has_jumped * both_feet_down * upright * cushion_gate


def jump_landing_rest_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_air_time: float = 0.04,
    target_z: float = 0.117,
    std_z: float = 0.018,
    std_pose: float = 0.25,
    min_step: int = 32,
    leg_only: bool = False,
    std_foot_align: float | None = None,
    std_sole_level: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 5: Smooth rise and return to stable standing pose (t in 0.64s - 1.00s).

    CRITICAL ANTI-CAMPING GATE:
    Requires BOTH crouching below 88 mm AND airborne flight before landing!
    Standing still or dropping straight from a tiptoe spawn gets 0.0!
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]

    step_count = env.episode_length_buf
    active = (step_count >= min_step).float()

    min_z = _update_jump_min_trunk_z(env, asset)
    crouched = min_z < 0.096
    has_jumped = (
        (torch.max(sensor.data.last_air_time, dim=-1).values > min_air_time) & crouched
    ).float()

    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=target_z,
    )
    z_err = torch.square(z - target_z)
    reward_z = torch.exp(-z_err / (std_z ** 2))

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.clamp(cos_tilt, min=0.0)

    # Robot MUST hold spawn heading (yaw_err ~ 0) when settling into standing pose!
    start_xy, start_yaw, xy, yaw = _jump_spawn_frame(env, asset)
    yaw_err = torch.atan2(torch.sin(yaw - start_yaw), torch.cos(yaw - start_yaw))
    yaw_gate = torch.exp(-torch.square(yaw_err) / (0.35 ** 2))

    # Robot MUST come to a complete stop (zero horizontal velocity) after touchdown!
    v_xy = asset.data.root_link_lin_vel_w[:, :2]
    vel_err = torch.sum(torch.square(v_xy), dim=-1)
    vel_gate = torch.exp(-vel_err / (0.30 ** 2))

    # Robot MUST land and rest near spawn origin, not leaping forward!
    dpos_xy = xy - start_xy
    pos_err_xy = torch.sum(torch.square(dpos_xy), dim=-1)
    pos_gate = torch.exp(-pos_err_xy / (0.08 ** 2))

    # Anti-treading gate: BOTH feet must remain firmly grounded! Treading/stepping gets 0.0!
    contacts = sensor.data.found
    both_feet_down = (torch.sum(contacts, dim=-1) >= 2).float()

    # Quiet gate: joints must come to a calm, motionless stop without high-frequency chatter!
    joint_vel = _servo_joint_vel(env, asset)
    jvel_sq = torch.mean(torch.square(joint_vel), dim=-1)
    quiet_gate = torch.exp(-jvel_sq / (1.2 ** 2))

    joint_pos = _servo_joint_pos(env, asset)
    home = torch.tensor(
        [0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491, 0.0, 0.0, 0.0, 0.0873, 0.4579, 0.0049, -0.4530],
        device=joint_pos.device,
        dtype=joint_pos.dtype,
    )
    if leg_only:
        leg_idx = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
        pose_err = torch.mean(torch.square(joint_pos[:, leg_idx] - home[list(leg_idx)]), dim=-1)
    else:
        pose_err = torch.mean(torch.square(joint_pos - home), dim=-1)
    reward_pose = torch.exp(-pose_err / (std_pose ** 2))

    extra_gate = torch.ones_like(reward_pose)
    if std_foot_align is not None:
        s0, s1, _ = _foot_sagittal_coords(env, asset)
        extra_gate = extra_gate * torch.exp(-torch.square(s0 - s1) / (std_foot_align ** 2))
    if std_sole_level is not None:
        x_axis_z = _foot_sole_x_axis_z(env, asset)
        extra_gate = extra_gate * torch.exp(-torch.sum(torch.square(x_axis_z), dim=-1) / (std_sole_level ** 2))

    return (
        active * has_jumped * both_feet_down * reward_z * upright * reward_pose
        * yaw_gate * vel_gate * pos_gate * quiet_gate * extra_gate
    )


def jump_drift_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize horizontal base linear velocity (vx² + vy²) to keep the jump strictly vertical."""
    asset: Entity = env.scene[asset_cfg.name]
    v_xy = asset.data.root_link_lin_vel_w[:, :2]
    return torch.nan_to_num(torch.sum(torch.square(v_xy), dim=-1), nan=0.0)


def hip_lateral_abduction_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize hip_roll spreading (lateral splits) and hip_yaw twisting.
    
    Keeps legs strictly parallel in the sagittal plane so squat and jump
    are driven by knee and hip flexion/extension, NOT by spreading legs sideways.
    Returns sum of squared deviations from standing default.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    # 0: left_hip_yaw, 1: left_hip_roll, 9: right_hip_yaw, 10: right_hip_roll
    yaw_err = joint_pos[:, 0] ** 2 + joint_pos[:, 9] ** 2
    left_roll_err = (joint_pos[:, 1] - (-0.0873)) ** 2
    right_roll_err = (joint_pos[:, 10] - 0.0873) ** 2
    roll_err = left_roll_err + right_roll_err
    return torch.nan_to_num(roll_err * 3.0 + yaw_err, nan=0.0)


def hip_yaw_neutral_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize left and right hip_yaw joint twisting away from zero forward alignment.
    
    Joint 0 (left_hip_yaw) and Joint 9 (right_hip_yaw) rotate around the Z axis.
    Twisting hip_yaw during takeoff imparts yaw torque directly to the body, causing
    rotation in the air. This penalty strictly enforces parallel sagittal leg extension.
    Returns >= 0 (standard cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    l_yaw = joint_pos[:, 0]
    r_yaw = joint_pos[:, 9]
    cost = torch.abs(l_yaw) + torch.abs(r_yaw) + 5.0 * (torch.square(l_yaw) + torch.square(r_yaw))
    return torch.nan_to_num(cost, nan=0.0)


def head_neutral_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize head/neck deviation from upright neutral posture.
    
    The head is 280g (38% of total robot mass). Drooping or whipping the head
    whips angular momentum and causes catastrophic face-planting.
    Returns L1 + L2 penalty against HOME posture (neck_pitch=0.3491, head_pitch=0.3491).
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    # 5: neck_pitch, 6: head_pitch, 7: head_yaw, 8: head_roll
    neck_err = torch.abs(joint_pos[:, 5] - 0.3491)
    head_err = torch.abs(joint_pos[:, 6] - 0.3491)
    yaw_roll_err = torch.abs(joint_pos[:, 7]) + torch.abs(joint_pos[:, 8])
    l1 = neck_err * 2.0 + head_err * 2.0 + yaw_roll_err
    l2 = (joint_pos[:, 5] - 0.3491) ** 2 * 4.0 + (joint_pos[:, 6] - 0.3491) ** 2 * 4.0
    return torch.nan_to_num(l1 + l2, nan=0.0)


def head_action_l2(
    env: ManagerBasedRlEnv,
) -> torch.Tensor:
    """Penalize any non-zero action output on head/neck joints [5:9].
    Forces the policy to freeze the head completely during jump."""
    actions = env.action_manager.action
    head_actions = actions[:, 5:9]
    return torch.nan_to_num(torch.sum(torch.square(head_actions), dim=-1), nan=0.0)


def head_orientation_exceeded(
    env: ManagerBasedRlEnv,
    max_pitch_deg: float = 35.0,
    min_pitch_deg: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terminate immediately if neck_pitch or head_pitch leaves the [5°, 35°] band (HOME=20°).
    Completely eliminates any possibility of head-whipping or face-planting reward hacking."""
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    max_rad = math.radians(max_pitch_deg)
    min_rad = math.radians(min_pitch_deg)
    bad_neck = (joint_pos[:, 5] > max_rad) | (joint_pos[:, 5] < min_rad)
    bad_head = (joint_pos[:, 6] > max_rad) | (joint_pos[:, 6] < min_rad)
    return bad_neck | bad_head



def knee_hyperextension_penalty(
    env: ManagerBasedRlEnv,
    limit_rad: float = 0.04,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize knees hyperextending backwards (left < -limit_rad or right > limit_rad).
    
    In Microduck coordinate convention, normal forward knee flexion is >= 0 for left
    knee and <= 0 for right knee. Because CAD zero (0 rad) has ~57.5 deg digitigrade
    flexion, straight-leg ballet poses require limit_rad ~ 1.02 rad.
    Returns <= 0 (self-negating penalty); use with positive weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    left_bad = torch.clamp(-joint_pos[:, 3] - limit_rad, min=0.0)
    right_bad = torch.clamp(joint_pos[:, 12] - limit_rad, min=0.0)
    return -(left_bad + right_bad)


def foot_height_symmetry_penalty(
    env: ManagerBasedRlEnv,
    max_step: int = 14,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize vertical height asymmetry between left and right feet during takeoff.
    
    Forces strictly simultaneous push-off and synchronous aerial clearance.
    Prevents unilateral early takeoff where one foot leaves the floor 2 steps before the other.
    Returns <= 0 (self-negating penalty); use with positive weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    step_count = env.episode_length_buf
    active = (step_count <= max_step).float()
    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    feet_z = asset.data.site_pos_w[:, env._foot_site_ids, 2]
    diff = torch.abs(feet_z[:, 0] - feet_z[:, 1])
    return -active * diff


def foot_sagittal_symmetry_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize sagittal (forward/backward) scissor splitting between left and right feet.

    Forces both feet to stay parallel and aligned in the sagittal plane throughout the jump.
    Returns >= 0 (standard cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    quat = asset.data.root_link_quat_w
    w, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    fwd_x = 1.0 - 2.0 * (qy**2 + qz**2)
    fwd_y = 2.0 * (qx * qy + w * qz)

    feet_pos_xy = asset.data.site_pos_w[:, env._foot_site_ids, :2]
    trunk_pos_xy = asset.data.root_link_pos_w[:, :2].unsqueeze(1)
    dpos_xy = feet_pos_xy - trunk_pos_xy

    s0 = dpos_xy[:, 0, 0] * fwd_x + dpos_xy[:, 0, 1] * fwd_y
    s1 = dpos_xy[:, 1, 0] * fwd_x + dpos_xy[:, 1, 1] * fwd_y
    diff = torch.abs(s0 - s1)
    cost = diff * 5.0 + torch.square(diff) * 50.0
    return torch.nan_to_num(cost, nan=0.0)


def jump_roll_tilt_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize trunk roll tilt (leaning sideways) across the entire jump.

    Returns |gy| + 2.0 * gy^2 where gy is the coronal component of projected gravity.
    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    gy = asset.data.projected_gravity_b[:, 1]
    return torch.nan_to_num(torch.abs(gy) + 2.0 * torch.square(gy), nan=0.0)


def jump_yaw_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize trunk yaw rotation away from nominal forward heading (yaw=0).
    
    Prevents the robot from twisting its body (up to 40-50 deg) to farm asymmetric scissor kick.
    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    siny = 2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2])
    cosy = 1.0 - 2.0 * (quat[:, 2] ** 2 + quat[:, 3] ** 2)
    yaw = torch.atan2(siny, cosy)
    ang_vel_z = asset.data.root_link_ang_vel_w[:, 2]
    cost = torch.square(yaw) * 2.5 + torch.abs(yaw) * 1.5 + torch.square(ang_vel_z) * 0.25
    return torch.nan_to_num(cost, nan=0.0)


def yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def spawn_frame_offset(
    start_xy: torch.Tensor, start_yaw: torch.Tensor, vec_xy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(forward, left) components of vec_xy in the spawn heading frame."""
    c, s = torch.cos(start_yaw), torch.sin(start_yaw)
    d = vec_xy - start_xy
    return c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]


def _jump_spawn_frame(env: ManagerBasedRlEnv, asset: Entity):
    """Trunk xy and yaw latched at the first step of each episode.

    reset_base spawns at ±0.5 m and any yaw, so env_origins and world x say
    nothing about how far or which way the robot travelled.
    """
    xy = asset.data.root_link_pos_w[:, :2]
    yaw = yaw_from_quat(asset.data.root_link_quat_w)
    if (not hasattr(env, "_jump_spawn_xy")) or env._jump_spawn_xy.shape != xy.shape:
        env._jump_spawn_xy = xy.detach().clone()
        env._jump_spawn_yaw = yaw.detach().clone()
    fresh = env.episode_length_buf <= 1
    env._jump_spawn_xy = torch.where(fresh.view(-1, 1), xy.detach(), env._jump_spawn_xy)
    env._jump_spawn_yaw = torch.where(fresh, yaw.detach(), env._jump_spawn_yaw)
    return env._jump_spawn_xy, env._jump_spawn_yaw, xy, yaw


def jump_lateral_drift_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize sideways velocity and displacement from the spawn spot, in the spawn heading frame.

    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    start_xy, start_yaw, xy, _ = _jump_spawn_frame(env, asset)
    _, y_drift = spawn_frame_offset(start_xy, start_yaw, xy)
    _, vy = spawn_frame_offset(
        torch.zeros_like(xy), start_yaw, asset.data.root_link_lin_vel_w[:, :2]
    )
    cost = torch.square(vy) * 2.0 + torch.square(y_drift) * 10.0 + torch.abs(y_drift) * 1.0
    return torch.nan_to_num(cost, nan=0.0)


def jump_sagittal_drift_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize forward/backward displacement from the spawn spot and forward velocity,
    in the spawn heading frame, with extra cost for forward leaping.

    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    start_xy, start_yaw, xy, _ = _jump_spawn_frame(env, asset)
    dx, _ = spawn_frame_offset(start_xy, start_yaw, xy)
    v_x, _ = spawn_frame_offset(
        torch.zeros_like(xy), start_yaw, asset.data.root_link_lin_vel_w[:, :2]
    )
    forward_bias = torch.clamp(dx, min=0.0)
    cost = torch.square(v_x) * 2.0 + torch.square(dx) * 15.0 + torch.abs(dx) * 2.0 + forward_bias * 10.0
    return torch.nan_to_num(cost, nan=0.0)


def jump_yaw_drift_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """|trunk yaw - spawn yaw| (rad). Run 105 turned 12° in flight.

    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _, start_yaw, _, yaw = _jump_spawn_frame(env, asset)
    err = torch.atan2(torch.sin(yaw - start_yaw), torch.cos(yaw - start_yaw))
    return torch.nan_to_num(torch.abs(err), nan=0.0)


def foot_offset_cost(start_xy: torch.Tensor, now_xy: torch.Tensor) -> torch.Tensor:
    """Sum over both feet of horizontal distance from where each foot started."""
    return torch.linalg.norm(now_xy - start_xy, dim=-1).sum(dim=-1)


def jump_foot_landing_offset_penalty(
    env: ManagerBasedRlEnv,
    min_step: int = 14,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost for feet ending up away from their takeoff spot.

    Run 101 dragged both feet back 18 mm during the push, swung them forward
    in the air, and landed them +12 / +18 mm ahead. On video that reads as
    stepping a foot forward, not a jump. Trunk drift alone did not price it.

    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    feet_xy = asset.data.site_pos_w[:, env._foot_site_ids, :2]
    step_count = env.episode_length_buf
    if (not hasattr(env, "_foot_start_xy")) or env._foot_start_xy.shape != feet_xy.shape:
        env._foot_start_xy = feet_xy.detach().clone()
    fresh = step_count <= 1
    env._foot_start_xy = torch.where(
        fresh.view(-1, 1, 1), feet_xy.detach(), env._foot_start_xy
    )
    active = (step_count >= min_step).float()
    cost = active * foot_offset_cost(env._foot_start_xy, feet_xy)
    return torch.nan_to_num(cost, nan=0.0)


def foot_slip_cost(
    prev_xy: torch.Tensor,
    now_xy: torch.Tensor,
    feet_z: torch.Tensor,
    floor_z: torch.Tensor,
    max_height: float,
    dt: float,
) -> torch.Tensor:
    """Sum of horizontal foot speeds (m/s) over feet within max_height of the floor."""
    speed = torch.linalg.norm(now_xy - prev_xy, dim=-1) / dt
    low = (feet_z - floor_z.unsqueeze(-1)) < max_height
    return (speed * low.float()).sum(dim=-1)


def jump_foot_slip_penalty(
    env: ManagerBasedRlEnv,
    max_step: int = 14,
    max_height: float = 0.004,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost for horizontal foot speed below max_height up to max_step.

    Runs 103-106 hopped ~7 mm at steps 4-6, swept the feet back ~22 mm
    (0.4 m/s), re-landed on the toes, and pushed off with the feet behind the
    CoM, which threw the body forward.

    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    feet = asset.data.site_pos_w[:, env._foot_site_ids, :]
    now_xy = feet[..., :2]
    step_count = env.episode_length_buf
    if (not hasattr(env, "_foot_slip_prev_xy")) or env._foot_slip_prev_xy.shape != now_xy.shape:
        env._foot_slip_prev_xy = now_xy.detach().clone()
    fresh = (step_count <= 1).view(-1, 1, 1)
    prev_xy = torch.where(fresh, now_xy.detach(), env._foot_slip_prev_xy)
    env._foot_slip_prev_xy = now_xy.detach().clone()
    active = (step_count <= max_step).float()
    cost = active * foot_slip_cost(
        prev_xy, now_xy, feet[..., 2], env.scene.terrain.env_origins[:, 2],
        max_height, env.step_dt,
    )
    return torch.nan_to_num(cost, nan=0.0)


def feet_lateral_rail_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize lateral foot spread and sideways foot bias relative to trunk centerline.
    
    Prevents the trailing foot from flaring outwards (reaching -150mm) or splaying sideways.
    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    trunk_y = asset.data.root_link_pos_w[:, 1].unsqueeze(1)
    feet_rel_y = asset.data.site_pos_w[:, env._foot_site_ids, 1] - trunk_y
    left_err = torch.square(feet_rel_y[:, 0] - 0.042)
    right_err = torch.square(feet_rel_y[:, 1] - (-0.042))
    mid_y = 0.5 * (feet_rel_y[:, 0] + feet_rel_y[:, 1])
    center_err = torch.square(mid_y)
    cost = left_err * 20.0 + right_err * 20.0 + center_err * 40.0
    return torch.nan_to_num(cost, nan=0.0)


# ---------------------------------------------------------------------------
# Jump Pose Transition rewards (Run 87)
# Goal: transition from deep squat (Z=0.075m) to jump target pose (full
# extension, plantar-flexed) quickly while maintaining balance.
# ---------------------------------------------------------------------------

def squat_to_jump_pose_reward(
    env: ManagerBasedRlEnv,
    target_joint_pos: dict[str, float],
    std_hip: float = 0.15,
    std_knee: float = 0.10,
    std_ankle: float = 0.10,
    max_step: int = 14,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian reward for matching the jump target pose joint positions.

    Rewards the robot for reaching the jump target pose (full extension from deep squat)
    during the takeoff launch window (step <= max_step).
    Releasing this reward after max_step allows the legs to flex/tuck in flight and
    align to flat feet for landing and standing.

    Joint mapping (servo indices on the groundcontact model):
      Left leg:  0=hip_yaw, 1=hip_roll, 2=hip_pitch, 3=knee, 4=ankle
      Neck/head: 5-8 (excluded here)
      Right leg: 9=hip_yaw, 10=hip_roll, 11=hip_pitch, 12=knee, 13=ankle

    Args:
        target_joint_pos: dict mapping regex patterns to target angles (rad).
            Must cover the 10 leg joints (indices 0-4, 9-13).
        std_hip:   Gaussian std for hip_yaw / hip_roll / hip_pitch errors (rad).
        std_knee:  Gaussian std for knee errors (rad) — tighter for full extension.
        std_ankle: Gaussian std for ankle errors (rad) — tighter for plantar-flex.
        max_step:  Maximum step index for the takeoff launch phase.
        asset_cfg: robot entity config.

    Returns:
        (num_envs,) tensor ∈ [0, 1]; use with positive weight.
    """
    active = (env.episode_length_buf <= max_step).float()

    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)       # (N, 14) servo-only
    default_pos = _servo_default_joint_pos(env, asset)  # (N, 14)

    # Build target tensor from pattern dict (same logic as mjlab init_state)
    import re as _re
    servo_ids = _servo_joint_ids(env, asset)
    joint_names = [asset.joint_names[i] for i in servo_ids]

    if not hasattr(env, "_jump_target_pos_tensor"):
        target = default_pos[0].clone()  # (14,) fallback to default
        for pattern, value in target_joint_pos.items():
            for idx, name in enumerate(joint_names):
                if _re.match(pattern, name):
                    target[idx] = value
        env._jump_target_pos_tensor = target.unsqueeze(0)  # (1, 14)

    target = env._jump_target_pos_tensor  # (1, 14)
    err = joint_pos - target              # (N, 14)

    # Per-joint std selection: knee (idx 3,12) and ankle (idx 4,13) get tighter std
    std = torch.full((14,), std_hip, device=env.device)
    std[3] = std_knee;  std[4] = std_ankle   # left knee, ankle
    std[12] = std_knee; std[13] = std_ankle  # right knee, ankle

    # Gaussian per joint, then average over the 10 leg joints (skip neck 5-8)
    leg_idx = list(range(0, 5)) + list(range(9, 14))
    err_leg = err[:, leg_idx]      # (N, 10)
    std_leg = std[leg_idx]         # (10,)
    gauss = torch.exp(-torch.square(err_leg) / (std_leg ** 2))  # (N, 10)
    # Stand-curriculum spawns are already past the launch. This term would
    # drag them back into the jump pose for the first 14 steps.
    return active * gauss.mean(dim=1) * (1.0 - _stand_curriculum_mask(env))


def jump_pose_height_reward(
    env: ManagerBasedRlEnv,
    target_z: float = 0.120,
    std_z: float = 0.015,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian reward for trunk height reaching the jump target pose height.

    Full extension from deep squat raises trunk from Z≈0.075m → Z≈0.117-0.125m.
    This reward provides a height gradient complementing the joint-pose tracking.

    Args:
        target_z: target trunk height above terrain (m). Default 0.120m ≈ standing.
        std_z:    Gaussian std for height error (m). Default 0.015m.
        asset_cfg: robot entity config.

    Returns:
        (num_envs,) tensor ∈ [0, 1]; use with positive weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    err_z = z - target_z
    return torch.exp(-torch.square(err_z) / (std_z ** 2))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Jump Take-off, Landing Cushion, and Standing Rest rewards (Run 89)
# Goal: from deep squat (Z=0.075m), explosive upward thrust to achieve high
# liftoff (Z_peak >= 0.145m), then compliant landing cushion (absorbing impact
# by flexing knees/lowering trunk), smoothly rising to standing (Z=0.118m),
# and completely eliminating rebound hopping.
# ---------------------------------------------------------------------------

def feet_above_floor(feet_z: torch.Tensor, floor_z: torch.Tensor, min_lift: float) -> torch.Tensor:
    """True when every foot site is at least min_lift above the floor."""
    return torch.min(feet_z, dim=-1).values - floor_z >= min_lift


def _jump_feet_lifted(
    env: ManagerBasedRlEnv, asset: Entity, min_lift: float
) -> torch.Tensor:
    if min_lift <= 0.0:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    feet_z = asset.data.site_pos_w[:, env._foot_site_ids, 2]
    return feet_above_floor(feet_z, env.scene.terrain.env_origins[:, 2], min_lift)


def jump_takeoff_vz_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    vz_scale: float = 4.0,
    max_step: int = 18,
    min_foot_lift: float = 0.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward positive vertical velocity when BOTH feet are fully airborne during launch window.

    Restricted to step <= max_step (t <= 0.36s) to prevent the policy from
    farming takeoff Vz via rebound hopping after touchdown.

    Bilateral Contact Check: Both feet must have detached from the ground.
    Fixes the one-foot tiptoe cheat where index 0 was airborne while index 1 pushed the ground.

    min_foot_lift: Run 103 read < 1 N while the feet slid back 16 mm at
    0 mm height, and was paid for that extension as flight.
    """
    active = (env.episode_length_buf <= max_step).float()

    asset: Entity = env.scene[asset_cfg.name]
    lifted = _jump_feet_lifted(env, asset, min_foot_lift).float()
    vz = asset.data.root_link_lin_vel_w[:, 2]  # (N,) world-frame Z velocity

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    # (N, 2) force magnitude per foot
    feet_force_mag = torch.norm(torch.nan_to_num(sensor.data.force, nan=0.0), dim=-1)
    any_contact = torch.any(feet_force_mag > 1.0, dim=-1)   # (N,) True if either foot touching
    both_airborne = ~any_contact                             # (N,) True if BOTH feet off ground

    vz_positive = torch.clamp(vz, min=0.0)             # (N,) only rising phase counts
    reward = active * both_airborne.float() * lifted * vz_positive * vz_scale
    return torch.nan_to_num(reward, nan=0.0)


def flight_height_score(
    trunk_z: torch.Tensor,
    min_foot_z: torch.Tensor,
    floor_z: torch.Tensor,
    stand_z: float,
    target_z: float,
    min_foot_lift: float,
    target_foot_lift: float,
) -> torch.Tensor:
    """Multiplicative body-rise and bilateral-foot-clearance score.

    Either factor alone is cheat-able: extending from the squat raises the
    trunk without a jump, while tucking the legs raises the feet without
    lifting the body. Their product only pays when both improve together.
    """
    body = torch.clamp(
        (trunk_z - stand_z) / max(1e-4, target_z - stand_z),
        min=0.0,
        max=1.25,
    )
    foot_lift = min_foot_z - floor_z
    feet = torch.clamp(
        (foot_lift - min_foot_lift)
        / max(1e-4, target_foot_lift - min_foot_lift),
        min=0.0,
        max=1.25,
    )
    return body * feet


def jump_flight_height_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = 0.118,
    target_z: float = 0.155,
    min_foot_lift: float = 0.004,
    target_foot_lift: float = 0.035,
    min_step: int = 6,
    max_step: int = 20,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pay a high, upright, true bilateral flight instead of foot tucking.

    The finite launch window prevents a goal-state jackpot. Contact and the
    physical foot-height gate both have to agree that the robot is airborne.
    """
    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()
    asset: Entity = env.scene[asset_cfg.name]

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    feet_force_mag = torch.norm(
        torch.nan_to_num(sensor.data.force, nan=0.0), dim=-1
    )
    both_airborne = ~torch.any(feet_force_mag > 1.0, dim=-1)

    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    min_foot_z = torch.min(
        asset.data.site_pos_w[:, env._foot_site_ids, 2], dim=-1
    ).values
    floor_z = env.scene.terrain.env_origins[:, 2]
    trunk_z = asset.data.root_link_pos_w[:, 2] - floor_z
    min_foot_lift_now = min_foot_z - floor_z
    fresh = env.episode_length_buf <= 1
    for name, value in (
        ("_jump_max_trunk_rel_z", trunk_z),
        ("_jump_max_min_foot_lift", min_foot_lift_now),
    ):
        previous = getattr(env, name, None)
        if previous is None or previous.shape != value.shape:
            previous = value.detach().clone()
        previous = torch.where(fresh, value.detach(), torch.maximum(previous, value))
        setattr(env, name, previous)
    env.extras["log"]["Metrics/jump_peak_z_mm"] = (
        env._jump_max_trunk_rel_z.mean() * 1000.0
    )
    env.extras["log"]["Metrics/min_foot_peak_mm"] = (
        env._jump_max_min_foot_lift.mean() * 1000.0
    )
    score = flight_height_score(
        trunk_z,
        min_foot_z,
        floor_z,
        stand_z,
        target_z,
        min_foot_lift,
        target_foot_lift,
    )

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.clamp(cos_tilt, min=0.0, max=1.0)
    lifted = _jump_feet_lifted(env, asset, min_foot_lift)
    reward = active * both_airborne.float() * lifted.float() * upright * score
    return torch.nan_to_num(reward, nan=0.0)


def jump_peak_height_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    target_z: float = 0.150,
    std_z: float = 0.025,
    max_step: int = 24,
    min_foot_lift: float = 0.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian reward for trunk height above target while BOTH feet are airborne in apex window.

    Restricted to step <= max_step (t <= 0.48s) to eliminate rebound hopping.
    Requires true bilateral airborne state (both feet off the ground).
    """
    active = (env.episode_length_buf <= max_step).float()

    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    feet_force_mag = torch.norm(torch.nan_to_num(sensor.data.force, nan=0.0), dim=-1)
    any_contact = torch.any(feet_force_mag > 1.0, dim=-1)
    both_airborne = ~any_contact

    err_z = z - target_z
    gauss = torch.exp(-torch.square(err_z) / (std_z ** 2))
    lifted = _jump_feet_lifted(env, asset, min_foot_lift).float()
    return active * both_airborne.float() * lifted * gauss


def jump_foot_clearance_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_step: int = 6,
    max_step: int = 18,
    target_clearance: float = 0.035,
    ground_offset: float = 0.008,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 2 Aerial Flight: Reward foot clearance (distance above ground) while both feet are airborne.

    Active between step min_step (6, 0.12s) and max_step (18, 0.36s).
    Requires true bilateral airborne state (both feet off ground).
    Directly incentivizes tucking/lifting feet off the floor during the apex of flight.
    """
    step_count = env.episode_length_buf
    active = ((step_count >= min_step) & (step_count <= max_step)).float()

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    feet_force_mag = torch.norm(torch.nan_to_num(sensor.data.force, nan=0.0), dim=-1)
    any_contact = torch.any(feet_force_mag > 1.0, dim=-1)
    both_airborne = (~any_contact).float()

    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    feet_z = asset.data.site_pos_w[:, env._foot_site_ids, 2]
    min_foot_z = torch.min(feet_z, dim=-1).values
    terrain_z = env.scene.terrain.env_origins[:, 2]
    clearance = torch.clamp(min_foot_z - terrain_z - ground_offset, min=0.0)

    # Score ramps up linearly to target_clearance (35mm) and clamps at 1.5
    clearance_score = torch.clamp(clearance / max(1e-4, target_clearance), min=0.0, max=1.5)

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.clamp(cos_tilt, min=0.0)

    reward = active * both_airborne * upright * clearance_score
    return torch.nan_to_num(reward, nan=0.0)


def symmetric_knee_flexion_score(
    left_knee: torch.Tensor,
    right_knee: torch.Tensor,
    target: float,
    sym_std: float,
) -> torch.Tensor:
    """Gaussian track of a bilateral knee pose. Left flexion is +, right is -.

    A clamp that saturated at ``target`` gave Run 94 a full score for a shallow
    symmetric crouch (~0.45 rad) and no further gradient, so it dumped one knee
    and fell. Tracking the target keeps that crouch on the slope and pays less
    when a knee lets go or folds the wrong way.
    """
    err = 0.5 * (
        torch.square(left_knee - target)
        + torch.square(right_knee - (-target))
    )
    return torch.exp(-err / (sym_std ** 2))


def symmetric_hip_pitch_score(
    left_hip: torch.Tensor,
    right_hip: torch.Tensor,
    target: float,
    std: float,
) -> torch.Tensor:
    """Gaussian track of bilateral hip pitch. Left stand is −target, right is +.

    Run 96 held the trunk at 99 mm with the right hip still negative (−10°)
    while the stand target is positive (+26°). The rise score did not look at
    the hips, so that fold carried the rest of the pose.
    """
    err = 0.5 * (
        torch.square(left_hip - (-target))
        + torch.square(right_hip - target)
    )
    return torch.exp(-err / (std ** 2))


def stand_pose_with_hip(
    pose_add: torch.Tensor,
    hip_score: torch.Tensor,
    hip_scale: torch.Tensor,
) -> torch.Tensor:
    """Add hip pitch on top of the pose. Do not average it in, and do not multiply.

    Multiplying by the hip score halved Run 96's late reward and falls rose
    from 5 to 43. Averaging it in as one of four terms, and only after step 50,
    left Run 98's right hip at −12° for 2100 iterations: a full correction was
    worth about 0.16 on the pose, and the crouch had already frozen.
    ``hip_scale`` is 0 at touchdown and 1 when the slew ends, so the landing
    score is unchanged at contact and the wrong-sign hip is a full extra term
    by the time the stand target has arrived.
    """
    return pose_add + hip_scale * hip_score


def foot_load_balance(
    left_force: torch.Tensor,
    right_force: torch.Tensor,
    min_total: float = 1.0,
) -> torch.Tensor:
    """1 when both feet share the load, 0 when one foot carries it or neither touches.

    Run 94 kept the knees symmetric and still fell: from step 15 the left sole
    held about 6 N and the right sole held 0 N while that foot rose to 44 mm.
    """
    total = left_force + right_force
    even = 1.0 - torch.abs(left_force - right_force) / total.clamp(min=1e-6)
    return torch.where(total > min_total, even, torch.zeros_like(total))


def foot_gap_potential_delta(
    gap: torch.Tensor,
    prev_phi: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Potential Φ = −(foot-height gap) only while the landing gate is on.

    Closing the gap pays once. Holding it pays nothing. Opening it costs.
    An inactive step stores Φ = 0 and pays 0, so a staggered touchdown cannot
    collect a gap that accumulated while the gate was off, and a new episode
    cannot refund the previous episode's potential.
    """
    phi = torch.where(active, -gap, torch.zeros_like(gap))
    delta = torch.where(active, phi - prev_phi, torch.zeros_like(phi))
    return delta, phi


def jump_foot_gap_shaping(
    env: ManagerBasedRlEnv,
    min_step: int = 14,
    max_step: int = 30,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pay for bringing the feet to the same height after the jump has started.

    The one-foot landing shows up as a height gap while roll is still near 0,
    which is earlier than the 20° termination. Paying the change in the
    potential does not reward oscillating the gap.
    """
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_foot_site_ids"):
        env._foot_site_ids = [
            asset.site_names.index("left_foot"),
            asset.site_names.index("right_foot"),
        ]
    feet_z = asset.data.site_pos_w[:, env._foot_site_ids, 2]
    gap = torch.abs(feet_z[:, 0] - feet_z[:, 1])

    step_count = env.episode_length_buf
    in_window = (step_count >= min_step) & (step_count <= max_step)
    if (not hasattr(env, "_foot_gap_phi")) or env._foot_gap_phi.shape[0] != gap.shape[0]:
        env._foot_gap_phi = torch.zeros_like(gap)

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    has_jumped = torch.min(sensor.data.last_air_time, dim=-1).values > 0.04

    # Gate the potential itself. Masking only the returned delta let Φ keep
    # tracking a one-foot gap, then paid that gap back when the late foot landed.
    active = in_window & has_jumped
    delta, phi = foot_gap_potential_delta(gap, env._foot_gap_phi, active)
    env._foot_gap_phi = phi.detach()
    return torch.nan_to_num(delta, nan=0.0)


def jump_landing_cushion_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_step: int = 16,
    max_step: int = 30,
    target_cushion_z: float = 0.100,
    std_cushion_z: float = 0.025,
    min_knee_flexion: float = 0.55,
    knee_sym_std: float = 0.40,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 3: Compliant shock-absorbing cushion on landing (t in 0.32s - 0.80s).

    Upon touching down, the robot flexes its knees and slightly lowers its trunk
    (Z ~ 0.100m, between squat 0.075m and standing 0.118m) to absorb impact smoothly.
    Smoothly fades out between step 30 and 40 as the rise-to-stand phase takes over.

    Anti-camping gate: Can ONLY be earned if BOTH feet were airborne for at least 0.04s.
    """
    step_count = env.episode_length_buf
    # Active from min_step with smooth fade-out between step 30 and max_step (40)
    fade = torch.clamp((float(max_step) - step_count.float()) / 10.0, min=0.0, max=1.0)
    active = (step_count >= min_step).float() * fade

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    feet_force_mag = torch.norm(torch.nan_to_num(sensor.data.force, nan=0.0), dim=-1)
    # Any-foot contact let Run 94 farm the cushion while standing on the left sole.
    load_balance = foot_load_balance(feet_force_mag[:, 0], feet_force_mag[:, 1])

    # Has jumped: BOTH feet must have logged air time
    has_jumped = (torch.min(sensor.data.last_air_time, dim=-1).values > 0.04).float()

    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    z_score = torch.exp(-torch.square(z - target_cushion_z) / (std_cushion_z ** 2))

    # Signed symmetric flexion. abs() let one deep knee farm the term while the
    # other leg straightened and rolled the body over before the rise reward.
    joint_pos = _servo_joint_pos(env, asset)
    knee_score = symmetric_knee_flexion_score(
        joint_pos[:, 3],
        joint_pos[:, 12],
        target=min_knee_flexion,
        sym_std=knee_sym_std,
    )

    # Upright check: pitch and roll should stay near 0
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.clamp(cos_tilt, min=0.0)

    reward = active * has_jumped * load_balance * upright * knee_score * z_score
    return torch.nan_to_num(reward, nan=0.0)


def _stand_curriculum_mask(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 on resets that spawned in the post-landing crouch→stand blend."""
    n = env.num_envs
    mask = getattr(env, "_stand_now", None)
    if mask is None or mask.shape[0] != n:
        return torch.zeros(n, device=env.device)
    return mask


# Run 99 parked landing, servo order. Right hip pitch is still the wrong sign.
_RUN99_CROUCH_SERVO = (
    0.0, 0.0, -0.527, 0.784, 0.349,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0, -0.216, -0.644, -0.349,
)
# HOME stand. Right hip pitch is +26°.
_HOME_STAND_SERVO = (
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
)


def stand_curriculum_joints(alpha: torch.Tensor) -> torch.Tensor:
    """Blend Run 99's parked crouch (alpha 0) into the HOME stand (alpha 1)."""
    crouch = torch.tensor(_RUN99_CROUCH_SERVO, device=alpha.device, dtype=alpha.dtype)
    stand = torch.tensor(_HOME_STAND_SERVO, device=alpha.device, dtype=alpha.dtype)
    a = alpha.reshape(-1, 1)
    return crouch + a * (stand - crouch)


def reset_stand_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None = None,
    fraction: float = 0.25,
    crouch_z: float = 0.096,
    stand_z: float = 0.1185,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Spawn some episodes between the measured crouch and the stand.

    Run 98 and Run 99 landed and then held Z ≈ 96 mm with the right hip at
    −12° for the whole rise window. That state was never a reset, so the
    policy never practiced leaving it. These episodes are marked already
    jumped and already past the slew, and the launch reward is off.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device)

    n_env = env.num_envs
    if (not hasattr(env, "_stand_now")) or env._stand_now.shape[0] != n_env:
        env._stand_now = torch.zeros(n_env, device=env.device)
    env._stand_now[env_ids] = 0.0
    if fraction <= 0.0:
        return

    n_pick = max(1, int(len(env_ids) * fraction))
    perm = torch.randperm(len(env_ids), device=env.device)[:n_pick]
    warm_ids = env_ids[perm]
    alpha = torch.rand(n_pick, device=env.device)
    joints = stand_curriculum_joints(alpha)

    asset: Entity = env.scene[asset_cfg.name]
    servo_ids = _servo_joint_ids(env, asset)
    joint_pos = asset.data.joint_pos[warm_ids].clone()
    joint_vel = torch.zeros_like(joint_pos)
    joint_pos[:, servo_ids] = joints
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=warm_ids)

    q_adr = asset.data.indexing.free_joint_q_adr
    root = asset.data.data.qpos[warm_ids][:, q_adr].clone()
    z = crouch_z + alpha * (stand_z - crouch_z)
    root[:, 2] = env.scene.terrain.env_origins[warm_ids, 2] + z
    asset.write_root_link_pose_to_sim(root[:, :7], warm_ids)
    asset.write_root_link_velocity_to_sim(
        torch.zeros(n_pick, 6, device=env.device), warm_ids
    )
    env._stand_now[warm_ids] = 1.0


def jump_landing_rise_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_step: int = 16,
    ramp_steps: int = 34,
    target_stand_z: float = 0.118,
    std_stand_z: float = 0.025,
    target_stand_knee: float = 0.0,
    std_stand_knee: float = 0.60,
    cushion_init_z: float = 0.100,
    cushion_init_knee: float = 0.55,
    target_stand_ankle: float = 0.4530,
    std_stand_ankle: float = 0.20,
    cushion_init_ankle: float = 0.30,
    target_stand_hip: float = 0.4579,
    std_stand_hip: float = 0.50,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Phase 4: Slewed transition from touchdown to standing pose (t >= 0.32s).

    Run 93/94 died around step 27, and this reward used to start at step 28, so
    the stand target was never on-policy. It now starts at touchdown (step 16)
    and slews knee/height/ankle through step 50. Straightening ahead of the slew
    scores worse than holding the cushion knee, which is what Run 94 did at
    step 27 when the left knee dumped and the body rolled over.

    Targets are linearly slewed between min_step (16, 0.32s) and
    min_step + ramp_steps (50, 1.00s).

    Anti-camping gate: Can ONLY be earned if BOTH feet have actually jumped.
    Anti-shuffling gate: Requires continuous bilateral ground contact (both feet bearing weight).
    """
    step_count = env.episode_length_buf
    active = (step_count >= min_step).float()

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    feet_force_mag = torch.norm(torch.nan_to_num(sensor.data.force, nan=0.0), dim=-1)
    # Bilateral contact score: both feet must bear weight to stop foot-shuffling chatter
    min_foot_force = torch.min(feet_force_mag, dim=-1).values
    both_down = torch.clamp(min_foot_force / 2.0, min=0.0, max=1.0)

    has_jumped = (torch.min(sensor.data.last_air_time, dim=-1).values > 0.04).float()

    # Slewed target progression: 0.0 at min_step -> 1.0 at min_step + ramp_steps.
    # Curriculum spawns are already at the stand target, from step 0.
    progress = torch.clamp(
        (step_count.float() - float(min_step)) / float(ramp_steps), min=0.0, max=1.0
    )
    stand_now = _stand_curriculum_mask(env)
    has_jumped = torch.maximum(has_jumped, stand_now)
    active = torch.maximum(active, stand_now)
    progress = torch.maximum(progress, stand_now)
    current_target_z = cushion_init_z + progress * (target_stand_z - cushion_init_z)
    current_target_knee = cushion_init_knee * (1.0 - progress) + target_stand_knee * progress
    current_target_ankle = cushion_init_ankle * (1.0 - progress) + target_stand_ankle * progress

    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    z_score = torch.exp(-torch.square(z - current_target_z) / (std_stand_z ** 2))

    # Knee tracking relative to slewed knee target
    joint_pos = _servo_joint_pos(env, asset)
    knee_err = 0.5 * (
        torch.square(joint_pos[:, 3] - current_target_knee)
        + torch.square(joint_pos[:, 12] - (-current_target_knee))
    )
    knee_score = torch.exp(-knee_err / (std_stand_knee ** 2))

    # Ankle tracking relative to slewed ankle target (left +target, right -target)
    ankle_err = 0.5 * (
        torch.square(joint_pos[:, 4] - current_target_ankle)
        + torch.square(joint_pos[:, 13] - (-current_target_ankle))
    )
    ankle_score = torch.exp(-ankle_err / (std_stand_ankle ** 2))

    # Low velocity in standing: allow gentle motion during rise, damp jitter at rest
    vz = asset.data.root_link_lin_vel_w[:, 2]
    vel_score = torch.exp(-torch.square(vz) / (0.20 ** 2))

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.clamp(cos_tilt, min=0.0)

    # Pose composite ensures non-zero gradient even if one factor lags.
    # Hip pitch is added on top, scaled by the slew. It is 0 at touchdown
    # (landing score unchanged) and a full extra term at step 50.
    pose_add = (z_score + knee_score + ankle_score) / 3.0
    hip_score = symmetric_hip_pitch_score(
        joint_pos[:, 2],
        joint_pos[:, 11],
        target=target_stand_hip,
        std=std_stand_hip,
    )
    pose_score = stand_pose_with_hip(pose_add, hip_score, progress)

    reward = active * has_jumped * both_down * upright * pose_score * vel_score
    return torch.nan_to_num(reward, nan=0.0)


def jump_rebound_hop_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_step: int = 24,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize any feet liftoff (airborne) occurring after the primary jump (t >= 0.48s).

    This strictly enforces a single, clean jump: once the robot has landed,
    any subsequent hopping or bouncing is penalised.

    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    step_count = env.episode_length_buf
    active = (step_count >= min_step).float()

    asset: Entity = env.scene[asset_cfg.name]
    vz = asset.data.root_link_lin_vel_w[:, 2]

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    feet_force_mag = torch.norm(torch.nan_to_num(sensor.data.force, nan=0.0), dim=-1)
    any_contact = torch.any(feet_force_mag > 1.0, dim=-1)
    airborne = ~any_contact

    vz_up = torch.clamp(vz, min=0.0)
    # Cost fires if airborne after landing, scaled higher if thrusting up again
    cost = active * airborne.float() * (1.0 + vz_up * 3.0)
    return torch.nan_to_num(cost, nan=0.0)


def jump_impact_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize high-impact landings (large downward velocity at foot touchdown).

    Discourages ballistic crashes by penalizing |Vz| at the moment of foot contact.
    Returns >= 0 (standard mjlab cost function); use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vz = asset.data.root_link_lin_vel_w[:, 2]  # (N,)

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    feet_force_mag = torch.norm(torch.nan_to_num(sensor.data.force, nan=0.0), dim=-1)
    any_contact = torch.any(feet_force_mag > 1.0, dim=-1)

    # Penalize negative Vz (downward) when in contact — heavy landing
    vz_down = torch.clamp(-vz, min=0.0)  # (N,) only downward velocity
    cost = any_contact.float() * torch.square(vz_down) * 3.0
    return torch.nan_to_num(cost, nan=0.0)


def jump_anti_tiptoe_penalty(
    env: ManagerBasedRlEnv,
    max_plantar_flexion_deg: float = 35.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize excessive plantar-flexion tiptoeing and ankle asymmetry.

    Stops the robot from rolling on tiptoes or using one foot as a ground pivot
    while the other lifts off.
    Returns >= 0; use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)

    # Ankle joints: 4 (left), 13 (right). Signs are opposite: left + is extension, right - is extension.
    # Symmetry: sum should be near zero.
    ankle_asym = torch.abs(joint_pos[:, 4] + joint_pos[:, 13])

    # Excessive tiptoe threshold (35 deg = 0.61 rad)
    thresh = math.radians(max_plantar_flexion_deg)
    l_tiptoe = torch.clamp(torch.abs(joint_pos[:, 4]) - thresh, min=0.0)
    r_tiptoe = torch.clamp(torch.abs(joint_pos[:, 13]) - thresh, min=0.0)

    cost = ankle_asym * 2.0 + (l_tiptoe + r_tiptoe) * 3.0
    return torch.nan_to_num(cost, nan=0.0)

# ==============================================================================
# Ballet Tiptoe Task (Demipointe / Pointe gait)
# ==============================================================================


def _ballet_stance_knee_sq(
    env: ManagerBasedRlEnv,
    asset: Entity,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Compute squared knee flexion error for grounded stance feet (or both legs when standing).

    During walking (cmd >= threshold), only grounded feet must keep a straight knee,
    and at least one knee must remain straight (minimum of the two), so double-knee
    or single-leg flat-foot crouching is still blocked while an airborne swing leg can
    bend naturally (~20-35 deg passé lift) to clear the floor on 68-deg tiptoes.
    During standing (cmd < threshold), both knees must be straight.
    """
    joint_pos = _servo_joint_pos(env, asset)
    l_k2 = torch.square(joint_pos[:, 3])
    r_k2 = torch.square(joint_pos[:, 12])
    both_k2 = l_k2 + r_k2

    sensor = getattr(env.scene, "sensors", {}).get(sensor_name)
    if sensor is None:
        return both_k2
    contact_time = getattr(sensor.data, "current_contact_time", None)
    if contact_time is None:
        return both_k2

    in_contact = (contact_time > 0.0).float()
    contact_k2 = in_contact[:, 0] * l_k2 + in_contact[:, 1] * r_k2
    min_k2 = torch.minimum(l_k2, r_k2)
    walk_k2 = torch.maximum(contact_k2, min_k2)

    cmd = env.command_manager.get_command(command_name)
    if cmd is None:
        return both_k2
    speed = torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])
    standing = speed < command_threshold
    return torch.where(standing, both_k2, walk_k2)


def ballet_ankle_tiptoe_reward(
    env: ManagerBasedRlEnv,
    target_plantar_deg: float = 66.0,
    swing_plantar_deg: float = 68.0,
    stance_plantar_deg: float = 64.0,
    std_rad: float = 0.28,
    knee_std_rad: float = 0.30,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Reward phase-aware tiptoe ankle posture (stance demipointe + swing full-pointe).

    When standing (cmd < threshold): both ankles target ``target_plantar_deg`` (66 deg).
    When walking: the grounded stance foot targets ``stance_plantar_deg`` (64 deg), and as
    a swinging foot leaves the floor (``current_air_time`` ramping 0 -> 0.10 s) the target
    smoothly advances to ``swing_plantar_deg`` (68 deg) without a liftoff cliff.
    Gated on stance knee extension so flat-foot crouching earns ~0.
    Returns [0, 1]; use with positive weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)

    sensor = getattr(env.scene, "sensors", {}).get(sensor_name)
    contact_time = getattr(sensor.data, "current_contact_time", None) if sensor is not None else None
    cmd = env.command_manager.get_command(command_name)

    if contact_time is not None and cmd is not None:
        speed = torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])
        walking = (speed >= command_threshold).unsqueeze(-1)
        in_contact = contact_time > 0.0
        current_air = getattr(sensor.data, "current_air_time", None)
        if current_air is not None:
            air_ramp = torch.clamp(current_air / 0.10, min=0.0, max=1.0) * (~in_contact).float()
        else:
            air_ramp = (~in_contact).float()
        walk_tgt = math.radians(stance_plantar_deg) + air_ramp * math.radians(
            swing_plantar_deg - stance_plantar_deg
        )
        stand_tgt = torch.full_like(walk_tgt, math.radians(target_plantar_deg))
        tgt_rad = torch.where(walking, walk_tgt, stand_tgt)
        l_err = joint_pos[:, 4] - tgt_rad[:, 0]
        r_err = joint_pos[:, 13] + tgt_rad[:, 1]
    else:
        target_rad = math.radians(target_plantar_deg)
        l_err = joint_pos[:, 4] - target_rad
        r_err = joint_pos[:, 13] + target_rad

    sq_err = torch.square(l_err) + torch.square(r_err)
    reward = torch.exp(-sq_err / (2.0 * std_rad * std_rad))

    knee_sq = _ballet_stance_knee_sq(env, asset, sensor_name, command_name, command_threshold)
    knee_gate = torch.exp(-knee_sq / (2.0 * knee_std_rad * knee_std_rad))
    return torch.nan_to_num(reward * knee_gate, nan=0.0)


def ballet_ankle_asymmetry_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize ankle asymmetry during double support (free during single-support swing).

    Returns >= 0; use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)

    # In microduck, left + right = 0 when symmetrical
    asym = torch.abs(joint_pos[:, 4] + joint_pos[:, 13])
    sensor = getattr(env.scene, "sensors", {}).get(sensor_name)
    contact_time = getattr(sensor.data, "current_contact_time", None) if sensor is not None else None
    if contact_time is not None:
        both_down = ((contact_time[:, 0] > 0.0) & (contact_time[:, 1] > 0.0)).float()
        asym = asym * both_down
    return torch.nan_to_num(asym, nan=0.0)


def ballet_straight_knees_reward(
    env: ManagerBasedRlEnv,
    std_rad: float = 0.20,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    min_ankle_deg: float = 26.0,
    target_ankle_deg: float = 55.0,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Reward keeping stance knees extended straight (ballet elegance, not crouching).

    Gated by ankle plantar-flexion: 0 reward at nominal flat foot (<=26 deg),
    linearly ramping to 1.0 at >=55 deg. Evaluates stance/grounded knee(s) during
    walking and both knees when standing.
    Returns [0, 1]; use with positive weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)

    sq_err = _ballet_stance_knee_sq(env, asset, sensor_name, command_name, command_threshold)
    reward = torch.exp(-sq_err / (2.0 * std_rad * std_rad))

    # Tiptoe gate
    l_ankle = joint_pos[:, 4]
    r_ankle = -joint_pos[:, 13]
    mean_ankle_deg = torch.rad2deg(0.5 * (l_ankle + r_ankle))
    gate = torch.clamp((mean_ankle_deg - min_ankle_deg) / (target_ankle_deg - min_ankle_deg), min=0.0, max=1.0)
    return torch.nan_to_num(reward * gate, nan=0.0)


def ballet_tall_trunk_height_reward(
    env: ManagerBasedRlEnv,
    target_height: float = 0.125,
    std_m: float = 0.015,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    min_ankle_deg: float = 26.0,
    target_ankle_deg: float = 55.0,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Reward maintaining an elevated trunk height enabled by tiptoe standing/walking.

    Gated by ankle plantar-flexion and stance knee extension to prevent flat-foot cheating.
    Returns [0, 1]; use with positive weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    trunk_z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]

    err = trunk_z - target_height
    reward = torch.exp(-torch.square(err) / (2.0 * std_m * std_m))

    # Tiptoe gate
    joint_pos = _servo_joint_pos(env, asset)
    l_ankle = joint_pos[:, 4]
    r_ankle = -joint_pos[:, 13]
    mean_ankle_deg = torch.rad2deg(0.5 * (l_ankle + r_ankle))
    gate = torch.clamp((mean_ankle_deg - min_ankle_deg) / (target_ankle_deg - min_ankle_deg), min=0.0, max=1.0)
    knee_sq = _ballet_stance_knee_sq(env, asset, sensor_name, command_name, command_threshold)
    knee_gate = torch.exp(-knee_sq / (2.0 * 0.25 * 0.25))
    return torch.nan_to_num(reward * gate * knee_gate, nan=0.0)


def ballet_flat_foot_contact_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
    min_tiptoe_alignment: float = 0.50,
) -> torch.Tensor:
    """Penalize flat foot ground contacts during walking (forces tiptoe en-pointe steps).

    The foot site local x-axis points downward when on tiptoes (-x_axis_z > 0.50).
    When flat: -x_axis_z <= 0.0.
    Gated by ground contact: only stance feet in contact with ground are penalized if flat.
    Returns >= 0; use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quats = asset.data.site_quat_w[:, asset_cfg.site_ids, :]  # (B, N, 4)
    w, qx, qy, qz = quats[:, :, 0], quats[:, :, 1], quats[:, :, 2], quats[:, :, 3]
    x_axis_z = 2.0 * (qx * qz - w * qy)
    tiptoe_alignment = -x_axis_z

    violation = torch.clamp(min_tiptoe_alignment - tiptoe_alignment, min=0.0)

    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time
    if contact_time is not None:
        violation = violation * (contact_time > 0.0).float()

    return torch.nan_to_num(violation.sum(dim=-1), nan=0.0)


def ballet_graceful_torso_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize torso tilt (pitch and roll) for upright posture during ballet walk.

    Returns >= 0; use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    proj_g = asset.data.projected_gravity_b
    tilt_sq = torch.square(proj_g[:, 0]) + torch.square(proj_g[:, 1])
    return torch.nan_to_num(tilt_sq, nan=0.0)


def ballet_hip_centering_reward(
    env: ManagerBasedRlEnv,
    target_hip_deg: float = 19.2,
    std_rad: float = 0.30,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Reward keeping the fore-aft midpoint of both hips near the demipointe CoM equilibrium.

    Left hip flexes forward negatively (-q_L), right hip flexes forward positively (+q_R).
    Midpoint flexion = 0.5 * (-q_L + q_R). Alternating anti-phase strides (+delta, -delta)
    cancel out in the midpoint, so this centers the stride under the CoM without blocking
    walking steps.
    Returns [0, 1]; use with positive weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    l_flex = -joint_pos[:, 2]
    r_flex = joint_pos[:, 11]
    mid_flex = 0.5 * (l_flex + r_flex)
    target_rad = math.radians(target_hip_deg)
    err = mid_flex - target_rad
    reward = torch.exp(-torch.square(err) / (2.0 * std_rad * std_rad))
    knee_sq = _ballet_stance_knee_sq(env, asset, sensor_name, command_name, command_threshold)
    knee_gate = torch.exp(-knee_sq / (2.0 * 0.30 * 0.30))
    return torch.nan_to_num(reward * knee_gate, nan=0.0)


def ballet_hip_stagger_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    tau_s: float = 1.0,
    target_hip_deg: float = 19.2,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize standing leg stagger / motion AND walking permanent one-leg lead limping.

    During standing (cmd < threshold): penalizes instantaneous |q_hip_L + q_hip_R|,
    deviation from the demipointe hip angle, and leg joint velocity.
    During walking (cmd >= threshold): penalizes 0.5 * |EMA_1s(phi_L - phi_R)| so
    alternating crossover steps cancel out while permanent one-foot-ahead limping is taxed.
    Returns >= 0; use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    joint_vel = _servo_joint_vel(env, asset)
    # diff = -(q_L + q_R) = phi_L - phi_R (0 when legs are side-by-side)
    stagger = -(joint_pos[:, 2] + joint_pos[:, 11])
    leg_vel_sq = torch.sum(
        torch.square(joint_vel[:, :5]) + torch.square(joint_vel[:, 9:14]), dim=-1
    )

    if not hasattr(env, "_ballet_hip_stagger_ema") or env._ballet_hip_stagger_ema.shape[0] != env.num_envs:
        env._ballet_hip_stagger_ema = torch.zeros(env.num_envs, device=env.device)
    fresh = env.episode_length_buf <= 1
    env._ballet_hip_stagger_ema[fresh] = 0.0

    alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
    env._ballet_hip_stagger_ema = (1.0 - alpha) * env._ballet_hip_stagger_ema + alpha * stagger

    cmd = env.command_manager.get_command(command_name)
    speed = torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])
    standing = speed < command_threshold

    target_rad = math.radians(target_hip_deg)
    stand_err = (
        torch.abs(stagger)
        + 0.3 * (torch.abs(-joint_pos[:, 2] - target_rad) + torch.abs(joint_pos[:, 11] - target_rad))
        + 0.06 * leg_vel_sq
    )
    walk_err = 1.5 * torch.abs(env._ballet_hip_stagger_ema)
    cost = torch.where(standing, stand_err, walk_err)
    return torch.nan_to_num(cost, nan=0.0)


def ballet_short_step_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    command_threshold: float = 0.01,
    min_swing_s: float = 0.18,
    min_stance_s: float = 0.18,
) -> torch.Tensor:
    """Penalize frantic high-frequency micro-tapping (short completed air or stance phases).

    At foot touchdown (compute_first_contact), penalizes completed air phases shorter
    than min_swing_s with a smooth linear ramp (1 at 0s -> 0 at min_swing_s).
    At foot liftoff (compute_first_air), penalizes completed stance phases shorter
    than min_stance_s. Does not tax swing initiation continuously at liftoff.
    Returns >= 0; use with negative weight.
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)
    speed = torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])
    settled = (env.episode_length_buf > 5).float()
    active = (speed >= command_threshold).float() * settled

    first_contact = sensor.compute_first_contact(env.step_dt)
    last_air = sensor.data.last_air_time
    assert last_air is not None
    short_swing = (
        first_contact.float()
        * (last_air > 0.0).float()
        * torch.clamp((min_swing_s - last_air) / max(min_swing_s, 1e-4), min=0.0)
    )

    first_air = sensor.compute_first_air(env.step_dt)
    last_contact = sensor.data.last_contact_time
    assert last_contact is not None
    short_stance = (
        first_air.float()
        * (last_contact > 0.0).float()
        * torch.clamp((min_stance_s - last_contact) / max(min_stance_s, 1e-4), min=0.0)
    )

    cost = (short_swing + short_stance).sum(dim=-1) * active
    return torch.nan_to_num(cost, nan=0.0)


def ballet_graceful_stride_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    height_sensor_name: str = "foot_height_scan",
    command_name: str = "twist",
    command_threshold: float = 0.01,
    min_air_s: float = 0.04,
    target_air_s: float = 0.20,
    max_air_s: float = 0.50,
    min_site_z: float = 0.019,
    target_site_z: float = 0.032,
    swing_plantar_deg: float = 68.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward slow, high-clearance, alternating crossover + pointed-toe ballet strides.

    Pays in single support (exactly 1 foot grounded, 1 foot swinging) when walking and
    making velocity progress:
    - air_prog ramps from min_air_s (0.04 s) to target_air_s (0.20 s).
    - clr_prog rewards lifting the swinging foot site from 19 mm to 32 mm.
    - lead_reach rewards the swinging foot crossing AHEAD of the stance foot (blocking
      permanent one-leg-lead limping; uses absolute separation when walking backward).
    - pointe_score rewards extending the airborne swing ankle toward ``swing_plantar_deg``
      (68 deg) while tight velocity/yaw gates prevent marching in place.
    Returns >= 0; use with positive weight.
    """
    from mjlab.sensor import ContactSensor, TerrainHeightSensor
    sensor: ContactSensor = env.scene[sensor_name]
    height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
    asset: Entity = env.scene[asset_cfg.name]

    contact_time = sensor.data.current_contact_time
    current_air = sensor.data.current_air_time
    assert contact_time is not None and current_air is not None

    in_contact = contact_time > 0.0
    single_support = (in_contact.float().sum(dim=-1) == 1.0).float()
    swing_mask = (~in_contact).float()

    air_t = (current_air * swing_mask).sum(dim=-1)
    air_prog = (
        torch.clamp((air_t - min_air_s) / max(target_air_s - min_air_s, 1e-4), min=0.0, max=1.0)
        * (air_t < max_air_s).float()
    )

    foot_heights = height_sensor.data.heights
    swing_site_z = (foot_heights * swing_mask).sum(dim=-1)
    clr_prog = torch.clamp((swing_site_z - min_site_z) / max(target_site_z - min_site_z, 1e-4), min=0.0, max=1.0)

    joint_pos = _servo_joint_pos(env, asset)
    cmd = env.command_manager.get_command(command_name)
    speed = torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])
    active = (speed >= command_threshold).float()

    l_flex = -joint_pos[:, 2]
    r_flex = joint_pos[:, 11]
    lead_reach_l = torch.clamp(l_flex - r_flex, min=0.0, max=0.35) / 0.35
    lead_reach_r = torch.clamp(r_flex - l_flex, min=0.0, max=0.35) / 0.35
    fwd_cross = swing_mask[:, 0] * lead_reach_l + swing_mask[:, 1] * lead_reach_r
    back_sep = torch.clamp(torch.abs(l_flex - r_flex), max=0.35) / 0.35
    lead_reach = torch.where(cmd[:, 0] >= -0.01, fwd_cross, back_sep)

    swing_ank = swing_mask[:, 0] * joint_pos[:, 4] + swing_mask[:, 1] * (-joint_pos[:, 13])
    pointe_score = torch.exp(
        -torch.square(swing_ank - math.radians(swing_plantar_deg)) / (2.0 * 0.25 * 0.25)
    )

    lin_vel_b = asset.data.root_link_lin_vel_b[:, :2]
    ang_vel_b = asset.data.root_link_ang_vel_b[:, 2]
    lin_err_sq = torch.sum(torch.square(cmd[:, :2] - lin_vel_b), dim=-1)
    ang_err_sq = torch.square(cmd[:, 2] - ang_vel_b)
    vel_gate = (
        torch.exp(-lin_err_sq / (2.0 * 0.10 * 0.10))
        * torch.exp(-ang_err_sq / (2.0 * 0.28 * 0.28))
    )
    fwd_gate = torch.where(
        cmd[:, 0] > 0.02,
        torch.clamp(lin_vel_b[:, 0] / torch.clamp(cmd[:, 0], min=0.02), min=0.0, max=1.0),
        torch.ones_like(lin_vel_b[:, 0]),
    )

    reward = (
        active
        * single_support
        * air_prog
        * (0.15 + 0.85 * lead_reach)
        * (0.25 + 0.45 * clr_prog + 0.30 * pointe_score)
        * vel_gate
        * fwd_gate
    )
    return torch.nan_to_num(reward, nan=0.0)


def ballet_head_poise_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize 4-DOF head/neck pose error and angular whipping velocity.

    Locks neck_pitch, head_pitch, head_yaw, and head_roll to HOME + commanded
    ``head_pose`` while damping angular velocity so the 280 g head cannot be whipped
    as a reaction-wheel counterweight.
    Returns >= 0; use with negative weight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    joint_vel = _servo_joint_vel(env, asset)
    default_pos = _servo_default_joint_pos(env, asset)
    cmd = env.command_manager.get_command(command_name)
    head_err = (joint_pos[:, 5:9] - default_pos[:, 5:9]) - cmd[:, 0:4]
    pos_cost = torch.sum(torch.abs(head_err) + torch.square(head_err), dim=-1)
    vel_cost = 0.05 * torch.sum(torch.square(joint_vel[:, 5:9]), dim=-1)
    cost = pos_cost + vel_cost
    return torch.nan_to_num(cost, nan=0.0)


def reset_ballet_tiptoe_jump_spawn(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None = None,
    fraction: float = 0.55,
    ankle_range: tuple[float, float] = (0.60, 1.18),
    knee_range: tuple[float, float] = (-0.02, 0.15),
    hip_pitch_range: tuple[float, float] = (-0.45, -0.25),
    stride_offset_range: tuple[float, float] = (-0.12, 0.12),
    z_range: tuple[float, float] = (0.120, 0.129),
    pitch_range: tuple[float, float] = (-0.06, 0.06),
    roll_range: tuple[float, float] = (-0.04, 0.04),
    lin_vel_x_range: tuple[float, float] = (-0.02, 0.10),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Spawn a fraction of jump episodes mid-ballet tiptoe walk (34°–68° ankles).

    Must run AFTER ``reset_base`` and ``reset_robot_joints``. Bridges the OOD gap
    between flat-footed HOME_FRAME (~26° ankles) and live ``ballet.onnx`` walk
    handover states (45°–66° ankles, alternating swing knee, mild trunk velocity).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device)

    asset: Entity = env.scene[asset_cfg.name]
    q_adr = asset.data.indexing.free_joint_q_adr

    if fraction > 0.0:
        n_pick = max(1, int(len(env_ids) * fraction))
        perm = torch.randperm(len(env_ids), device=env.device)[:n_pick]
        warm_ids = env_ids[perm]

        servo_ids = _servo_joint_ids(env, asset)
        joint_pos = asset.data.joint_pos[warm_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)

        # Shared tiptoe progression u_ank correlates ankle extension with trunk Z
        u_ank = torch.rand(n_pick, device=env.device)
        ank_base = ankle_range[0] + u_ank * (ankle_range[1] - ankle_range[0])
        ank_jit_l = (torch.rand(n_pick, device=env.device) * 2.0 - 1.0) * 0.04
        ank_jit_r = (torch.rand(n_pick, device=env.device) * 2.0 - 1.0) * 0.04
        l_ank = torch.clamp(ank_base + ank_jit_l, 0.50, 1.22)
        r_ank = -torch.clamp(ank_base + ank_jit_r, 0.50, 1.22)

        # Hip pitch: left negative forward, right positive forward, plus alternating stride
        l_hip_base = hip_pitch_range[0] + torch.rand(n_pick, device=env.device) * (
            hip_pitch_range[1] - hip_pitch_range[0]
        )
        stride = stride_offset_range[0] + torch.rand(n_pick, device=env.device) * (
            stride_offset_range[1] - stride_offset_range[0]
        )
        l_hip = l_hip_base - stride
        r_hip = -l_hip_base - stride

        # Forward knee flexion convention: left >= 0, right <= 0
        k_lo, k_hi = knee_range
        l_knee = k_lo + torch.rand(n_pick, device=env.device) * (k_hi - k_lo)
        r_knee = -(k_lo + torch.rand(n_pick, device=env.device) * (k_hi - k_lo))

        # Subtle hip_roll/yaw jitter consistent with walking
        s_pos = joint_pos[:, servo_ids]
        s_pos[:, 0] = (torch.rand(n_pick, device=env.device) * 2.0 - 1.0) * 0.04
        s_pos[:, 9] = (torch.rand(n_pick, device=env.device) * 2.0 - 1.0) * 0.04
        s_pos[:, 2] = l_hip
        s_pos[:, 11] = r_hip
        s_pos[:, 3] = l_knee
        s_pos[:, 12] = r_knee
        s_pos[:, 4] = l_ank
        s_pos[:, 13] = r_ank
        joint_pos[:, servo_ids] = s_pos
        asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=warm_ids)

        root = asset.data.data.qpos[warm_ids][:, q_adr].clone()
        z_jit = (torch.rand(n_pick, device=env.device) * 2.0 - 1.0) * 0.0015
        z = z_range[0] + u_ank * (z_range[1] - z_range[0]) + z_jit
        root[:, 2] = env.scene.terrain.env_origins[warm_ids, 2] + z

        yaw = yaw_from_quat(root[:, 3:7])
        roll = roll_range[0] + torch.rand(n_pick, device=env.device) * (roll_range[1] - roll_range[0])
        pitch = pitch_range[0] + torch.rand(n_pick, device=env.device) * (pitch_range[1] - pitch_range[0])
        cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
        cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
        root[:, 3] = cr * cp * cy + sr * sp * sy
        root[:, 4] = sr * cp * cy - cr * sp * sy
        root[:, 5] = cr * sp * cy + sr * cp * sy
        root[:, 6] = cr * cp * sy - sr * sp * cy
        asset.write_root_link_pose_to_sim(root[:, :7], warm_ids)

        vx_b = lin_vel_x_range[0] + torch.rand(n_pick, device=env.device) * (
            lin_vel_x_range[1] - lin_vel_x_range[0]
        )
        vel = torch.zeros(n_pick, 6, device=env.device)
        vel[:, 0] = vx_b * torch.cos(yaw)
        vel[:, 1] = vx_b * torch.sin(yaw)
        asset.write_root_link_velocity_to_sim(vel, warm_ids)

    # Clear per-episode trunk Z trackers for all reset envs so previous episodes never leak.
    z_all = asset.data.data.qpos[env_ids][:, q_adr][:, 2] - env.scene.terrain.env_origins[env_ids, 2]
    if hasattr(env, "_min_trunk_z") and env._min_trunk_z.shape[0] == env.num_envs:
        env._min_trunk_z[env_ids] = z_all
    if hasattr(env, "_max_trunk_z") and env._max_trunk_z.shape[0] == env.num_envs:
        env._max_trunk_z[env_ids] = z_all


# === Ballet Turn (Arabesque Turn) ===

_ARABESQUE_LEG_IDS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)


def ballet_turn_arabesque_pose_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    turn_cmd_threshold: float = 0.5,
    target_r_hip: float = -0.52,
    target_r_knee: float = 0.88,
    target_r_ankle: float = -1.35,
    std_r_hip: float = 0.55,
    std_r_knee: float = 0.45,
    std_r_ankle: float = 0.55,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward one-legged Arabesque posture (right leg extended straight back, toe pointed) when turning."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)
    turn_mask = cmd[:, 2] > turn_cmd_threshold
    is_turning = turn_mask.float()

    s_left, s_right, feet_pos_w = _foot_sagittal_coords(env, asset)
    origin_z = env.scene.terrain.env_origins[:, 2]
    lf_z = feet_pos_w[:, 0, 2] - origin_z
    rf_z = feet_pos_w[:, 1, 2] - origin_z
    back_dist = s_left - s_right

    r_contact = (sensor.data.found[:, 1] > 0).float()
    not_r_contact = 1.0 - r_contact

    proj_g_z = asset.data.projected_gravity_b[:, 2]
    upright_gate = torch.clamp((-proj_g_z - 0.65) / 0.28, 0.0, 1.0)
    stance_low_gate = torch.clamp((0.040 - lf_z) / 0.025, 0.0, 1.0)

    h_score = torch.clamp((rf_z - 0.008) / 0.087, 0.0, 1.0)
    back_score = torch.clamp((back_dist - 0.005) / 0.060, 0.0, 1.0)

    joint_pos = _servo_joint_pos(env, asset)
    r_hip = joint_pos[:, 11]
    r_knee = joint_pos[:, 12]
    r_ankle = joint_pos[:, 13]
    ext_score = (
        torch.exp(-torch.square((r_hip - target_r_hip) / std_r_hip))
        * torch.exp(-torch.square((r_knee - target_r_knee) / std_r_knee))
        * torch.exp(-torch.square((r_ankle - target_r_ankle) / std_r_ankle))
    )

    reward = (
        is_turning
        * upright_gate
        * stance_low_gate
        * (0.35 * h_score + 0.25 * back_score + 0.40 * h_score * back_score * ext_score * not_r_contact)
    )

    log = env.extras.setdefault("log", {})
    m = turn_mask if bool(torch.any(turn_mask)) else slice(None)
    log["Metrics/arabesque_rf_z_mm"] = torch.mean(rf_z[m] * 1000.0)
    log["Metrics/arabesque_rf_back_mm"] = torch.mean(back_dist[m] * 1000.0)
    log["Metrics/arabesque_r_knee_deg"] = torch.mean(torch.rad2deg(r_knee[m]))
    log["Metrics/arabesque_r_ankle_deg"] = torch.mean(torch.rad2deg(r_ankle[m]))
    log["Metrics/arabesque_r_contact_frac"] = torch.mean(r_contact[m])
    log["Metrics/arabesque_lf_z_mm"] = torch.mean(lf_z[m] * 1000.0)
    log["Metrics/arabesque_tilt_deg"] = torch.mean(
        torch.rad2deg(torch.acos(torch.clamp(-proj_g_z[m], -1.0, 1.0)))
    )

    return torch.nan_to_num(reward, nan=0.0)


def ballet_turn_spin_rate_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    turn_cmd_threshold: float = 0.5,
    std_wz: float = 1.0,
    sustain_air_s: float = 0.90,
    sustain_min: float = 0.35,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward commanded CCW yaw spin velocity gated on sustained single-leg Arabesque form."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)
    turn_mask = cmd[:, 2] > turn_cmd_threshold
    is_turning = turn_mask.float()

    s_left, s_right, feet_pos_w = _foot_sagittal_coords(env, asset)
    origin_z = env.scene.terrain.env_origins[:, 2]
    lf_z = feet_pos_w[:, 0, 2] - origin_z
    rf_z = feet_pos_w[:, 1, 2] - origin_z
    back_dist = s_left - s_right

    not_r_contact = (sensor.data.found[:, 1] == 0).float()
    rf_lift_gate = torch.clamp((rf_z - 0.020) / 0.055, 0.0, 1.0) * not_r_contact
    rf_back_gate = torch.clamp((back_dist - 0.005) / 0.045, 0.0, 1.0)

    proj_g_z = asset.data.projected_gravity_b[:, 2]
    upright_gate = torch.clamp((-proj_g_z - 0.65) / 0.28, 0.0, 1.0)
    stance_low_gate = torch.clamp((0.040 - lf_z) / 0.025, 0.0, 1.0)

    air_time = sensor.data.current_air_time
    r_air = air_time[:, 1] if air_time is not None else torch.zeros_like(rf_z)
    sustain = sustain_min + (1.0 - sustain_min) * torch.clamp(r_air / sustain_air_s, 0.0, 1.0)

    arabesque_gate = rf_lift_gate * (0.30 + 0.70 * rf_back_gate) * upright_gate * stance_low_gate * sustain

    omega_z = asset.data.root_link_ang_vel_w[:, 2]
    wz_cmd = cmd[:, 2].clamp(min=0.5)
    spin_track = 0.75 * torch.exp(-torch.square((omega_z - wz_cmd) / std_wz)) + 0.25 * torch.clamp(
        omega_z / wz_cmd, 0.0, 1.0
    )

    log = env.extras.setdefault("log", {})
    m = turn_mask if bool(torch.any(turn_mask)) else slice(None)
    log["Metrics/arabesque_wz_rad_s"] = torch.mean(omega_z[m])
    log["Metrics/arabesque_gate_mean"] = torch.mean(arabesque_gate[m])
    log["Metrics/arabesque_r_air_s"] = torch.mean(r_air[m])

    return torch.nan_to_num(is_turning * arabesque_gate * spin_track, nan=0.0)


def ballet_turn_stance_pose_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    turn_cmd_threshold: float = 0.5,
    target_l_knee: float = -0.25,
    std_l_knee: float = 0.45,
    target_z: float = 0.124,
    std_z: float = 0.022,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward poised stance leg height and knee extension while turning in Arabesque."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_turning = (cmd[:, 2] > turn_cmd_threshold).float()

    trunk_z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    l_knee = _servo_joint_pos(env, asset)[:, 3]
    upright_gate = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.65) / 0.28, 0.0, 1.0)

    reward = (
        is_turning
        * upright_gate
        * torch.exp(-torch.square((l_knee - target_l_knee) / std_l_knee))
        * torch.exp(-torch.square((trunk_z - target_z) / std_z))
    )
    return torch.nan_to_num(reward, nan=0.0)


def ballet_turn_stand_rest_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    turn_cmd_threshold: float = 0.5,
    target_z: float = 0.117,
    std_z: float = 0.015,
    std_pose: float = 0.25,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward neat, still 2-foot HOME standing rest when turn command is zero."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)
    stand_mask = cmd[:, 2] <= turn_cmd_threshold
    is_standing = stand_mask.float()

    both_grounded = ((sensor.data.found[:, 0] > 0) & (sensor.data.found[:, 1] > 0)).float()
    wz = asset.data.root_link_ang_vel_w[:, 2]
    v_xy_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_w[:, :2]), dim=-1)
    proj_g_xy_sq = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=-1)
    trunk_z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]

    jp_all = _servo_joint_pos(env, asset)
    dp_all = _servo_default_joint_pos(env, asset)
    leg_sq = torch.mean(torch.square(jp_all[:, _ARABESQUE_LEG_IDS] - dp_all[:, _ARABESQUE_LEG_IDS]), dim=-1)
    head_sq = torch.mean(torch.square(jp_all[:, 5:9] - dp_all[:, 5:9]), dim=-1)

    s_left, s_right, _ = _foot_sagittal_coords(env, asset)
    stagger = s_left - s_right

    x_axis_z = _foot_sole_x_axis_z(env, asset)
    sole_sq = torch.sum(torch.square(x_axis_z), dim=-1)

    leg_wide = torch.exp(-leg_sq / (0.70 ** 2))
    z_wide = torch.exp(-torch.square((trunk_z - target_z) / 0.030))
    align_wide = torch.exp(-torch.square(stagger / 0.08))
    sole_wide = torch.exp(-sole_sq / (0.60 ** 2))
    head_wide = torch.exp(-head_sq / (0.50 ** 2))

    still_score = (
        torch.exp(-torch.square(wz / 0.40))
        * torch.exp(-v_xy_sq / 0.04)
        * torch.exp(-proj_g_xy_sq / (0.14 ** 2))
    )
    tight_pose = (
        torch.exp(-torch.square((trunk_z - target_z) / std_z))
        * torch.exp(-leg_sq / (std_pose ** 2))
        * torch.exp(-torch.square(stagger / 0.025))
        * torch.exp(-sole_sq / (0.18 ** 2))
        * torch.exp(-head_sq / (0.25 ** 2))
    )
    reward = is_standing * (
        0.12 * both_grounded
        + 0.18 * leg_wide
        + 0.14 * z_wide
        + 0.14 * align_wide
        + 0.14 * sole_wide
        + 0.08 * head_wide
        + 0.20 * both_grounded * still_score * tight_pose
    )

    log = env.extras.setdefault("log", {})
    sm = stand_mask if bool(torch.any(stand_mask)) else slice(None)
    log["Metrics/arabesque_stand_z_mm"] = torch.mean(trunk_z[sm] * 1000.0)
    log["Metrics/arabesque_stand_stagger_mm"] = torch.mean(torch.abs(stagger[sm]) * 1000.0)

    return torch.nan_to_num(reward, nan=0.0)


def ballet_turn_right_foot_down_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    turn_cmd_threshold: float = 0.5,
) -> torch.Tensor:
    """Penalize right foot touching the floor during an active turn command (>= 0; use negative weight)."""
    sensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)
    is_turning = (cmd[:, 2] > turn_cmd_threshold).float()
    return torch.nan_to_num(is_turning * (sensor.data.found[:, 1] > 0).float(), nan=0.0)


def ballet_turn_stay_in_place_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize world XY translational velocity so turns stay centered in place (>= 0; use negative weight)."""
    asset: Entity = env.scene[asset_cfg.name]
    v_xy_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_w[:, :2]), dim=-1)
    return torch.nan_to_num(v_xy_sq, nan=0.0)


def ballet_turn_stance_hop_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    turn_cmd_threshold: float = 0.5,
    max_free_z: float = 0.018,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Allow tiny micro-pivots on the stance foot while penalizing high aerial hopping (>= 0; use negative weight)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_turning = (cmd[:, 2] > turn_cmd_threshold).float()
    foot_ids = _ensure_foot_site_ids(env, asset)
    lf_z = asset.data.site_pos_w[:, foot_ids[0], 2] - env.scene.terrain.env_origins[:, 2]
    excess = torch.clamp(lf_z - max_free_z, min=0.0)
    cost = excess / 0.020 + torch.square(excess / 0.020)
    return torch.nan_to_num(is_turning * cost, nan=0.0)


def ballet_turn_heel_rock_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    turn_cmd_threshold: float = 0.5,
    threshold: float = 0.10,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize stance-foot heel-rocking (toes tilted up) while allowing flat or pointe pivot (>= 0; negative weight)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_turning = (cmd[:, 2] > turn_cmd_threshold).float()
    x_axis_z = _foot_sole_x_axis_z(env, asset)
    cost = torch.square(torch.clamp(x_axis_z[:, 0] - threshold, min=0.0))
    return torch.nan_to_num(is_turning * cost, nan=0.0)


def ballet_turn_head_yaw_stand_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    turn_cmd_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Center head_yaw back to neutral during 2-foot stand/finish (>= 0; use negative weight)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_standing = (cmd[:, 2] <= turn_cmd_threshold).float()
    jp = _servo_joint_pos(env, asset)
    dp = _servo_default_joint_pos(env, asset)
    return torch.nan_to_num(is_standing * torch.square(jp[:, 7] - dp[:, 7]), nan=0.0)


# === Ballet Bow (Reverence) ===

_BOW_LEG_IDS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
_BOW_HEAD_IDS = (5, 6, 7, 8)


def ballet_bow_envelope(
    phase: torch.Tensor,
    descent_end: float = 0.25,
    hold_end: float = 0.42,
    rise_end: float = 0.67,
) -> torch.Tensor:
    """Smooth cosine ease-in-out bow envelope s(phase) in [0, 1].

    0 -> descent_end: 0 -> 1 (bow down into plie)
    descent_end -> hold_end: 1 (hold bow)
    hold_end -> rise_end: 1 -> 0 (rise back to HOME)
    rise_end -> 1.0: 0 (upright standing rest)
    """
    p = torch.remainder(phase, 1.0)
    down_t = torch.clamp(p / max(descent_end, 1e-6), 0.0, 1.0)
    down_s = 0.5 * (1.0 - torch.cos(math.pi * down_t))
    up_t = torch.clamp((p - hold_end) / max(rise_end - hold_end, 1e-6), 0.0, 1.0)
    up_s = 0.5 * (1.0 + torch.cos(math.pi * up_t))
    s = torch.where(
        p < descent_end,
        down_s,
        torch.where(p < hold_end, torch.ones_like(p), torch.where(p < rise_end, up_s, torch.zeros_like(p))),
    )
    return torch.clamp(s, 0.0, 1.0)


def _ballet_bow_phase_and_s(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.42,
    rise_end: float = 0.67,
) -> tuple[torch.Tensor, torch.Tensor]:
    cmd = env.command_manager.get_command(command_name)
    phase = torch.remainder(torch.atan2(cmd[:, 1], cmd[:, 0]) / (2.0 * math.pi), 1.0)
    s = ballet_bow_envelope(phase, descent_end=descent_end, hold_end=hold_end, rise_end=rise_end)
    return phase, s


def _ballet_bow_pose_reward(
    env: ManagerBasedRlEnv,
    joint_indices: tuple[int, ...],
    bow_joint_targets: tuple[float, ...],
    command_name: str,
    descent_end: float,
    hold_end: float,
    rise_end: float,
    std_wide: float,
    std_sharp: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    _, s = _ballet_bow_phase_and_s(env, command_name, descent_end, hold_end, rise_end)
    idx = list(joint_indices)
    jp = _servo_joint_pos(env, asset)[:, idx]
    dp = _servo_default_joint_pos(env, asset)[:, idx]
    bow_t = torch.as_tensor(bow_joint_targets, dtype=jp.dtype, device=jp.device)[idx]
    target = (1.0 - s.unsqueeze(-1)) * dp + s.unsqueeze(-1) * bow_t.unsqueeze(0)
    err_sq = torch.mean(torch.square(jp - target), dim=-1)
    reward = 0.4 * torch.exp(-err_sq / (std_wide ** 2)) + 0.6 * torch.exp(-err_sq / (std_sharp ** 2))
    return torch.nan_to_num(reward, nan=0.0)


def ballet_bow_pose_legs_reward(
    env: ManagerBasedRlEnv,
    bow_joint_targets: tuple[float, ...],
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.42,
    rise_end: float = 0.67,
    std_wide: float = 0.55,
    std_sharp: float = 0.22,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward slewed leg joint tracking between HOME standing and Ballet Bow plie (>= 0)."""
    return _ballet_bow_pose_reward(
        env, _BOW_LEG_IDS, bow_joint_targets, command_name,
        descent_end, hold_end, rise_end, std_wide, std_sharp, asset_cfg,
    )


def ballet_bow_pose_head_reward(
    env: ManagerBasedRlEnv,
    bow_joint_targets: tuple[float, ...],
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.42,
    rise_end: float = 0.67,
    std_wide: float = 0.45,
    std_sharp: float = 0.18,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward slewed neck/head bowing tracking between HOME and Ballet Bow (>= 0)."""
    return _ballet_bow_pose_reward(
        env, _BOW_HEAD_IDS, bow_joint_targets, command_name,
        descent_end, hold_end, rise_end, std_wide, std_sharp, asset_cfg,
    )


def ballet_bow_trunk_reward(
    env: ManagerBasedRlEnv,
    stand_z: float = 0.115,
    bow_z: float = 0.095,
    bow_pitch: float = 0.40,
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.42,
    rise_end: float = 0.67,
    std_pitch: float = 0.14,
    std_roll: float = 0.08,
    std_z: float = 0.015,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward slewed trunk pitch, height, and zero roll across the bow cycle (>= 0)."""
    asset: Entity = env.scene[asset_cfg.name]
    phase, s = _ballet_bow_phase_and_s(env, command_name, descent_end, hold_end, rise_end)

    g_b = asset.data.projected_gravity_b
    pitch = torch.atan2(g_b[:, 0], -g_b[:, 2])  # + = nose-down forward bow
    roll = torch.atan2(-g_b[:, 1], -g_b[:, 2])
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]

    target_pitch = s * bow_pitch
    target_z = (1.0 - s) * stand_z + s * bow_z

    p_term = torch.square((pitch - target_pitch) / std_pitch)
    z_term = torch.square((z - target_z) / std_z)
    r_term = torch.square(roll / std_roll)

    wide = (torch.exp(-p_term) + torch.exp(-z_term) + torch.exp(-r_term)) / 3.0
    tight = torch.exp(-(p_term + z_term + r_term))
    reward = 0.45 * wide + 0.55 * tight

    log = env.extras.setdefault("log", {})
    hold_mask = (phase >= descent_end) & (phase < hold_end)
    rest_mask = phase >= rise_end
    hm = hold_mask if bool(torch.any(hold_mask)) else slice(None)
    rm = rest_mask if bool(torch.any(rest_mask)) else slice(None)
    log["Metrics/bow_hold_pitch_deg"] = torch.mean(torch.rad2deg(pitch[hm]))
    log["Metrics/bow_hold_z_mm"] = torch.mean(z[hm] * 1000.0)
    log["Metrics/bow_rest_pitch_deg"] = torch.mean(torch.rad2deg(pitch[rm]))
    log["Metrics/bow_rest_z_mm"] = torch.mean(z[rm] * 1000.0)
    log["Metrics/bow_max_abs_roll_deg"] = torch.max(torch.abs(torch.rad2deg(roll)))

    return torch.nan_to_num(reward, nan=0.0)


def ballet_bow_foot_align_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize sagittal foot stagger and trunk XY drift so feet stay neat and planted (>= 0; negative weight)."""
    asset: Entity = env.scene[asset_cfg.name]
    s_left, s_right, _ = _foot_sagittal_coords(env, asset)
    stagger_sq = torch.square((s_left - s_right) / 0.03)
    v_xy_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_w[:, :2]), dim=-1)
    return torch.nan_to_num(stagger_sq + v_xy_sq / 0.04, nan=0.0)


# === Dance (Beat Bounce & Head Groove) ===


def dance_groove_signals(
    phase: torch.Tensor,
    fade_in_end: float = 0.06,
    fade_out_start: float = 0.58,
    active_end: float = 0.66,
    beat_window: float = 0.64,
    num_beats: float = 4.0,
    num_sways: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (amp, bounce, sway) phase signals for Beat Bounce & Head Groove Dance.

    amp in [0, 1], bounce in [0, 1], sway in [-1, 1].
    """
    p = torch.remainder(phase, 1.0)
    fade_in = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp(p / max(fade_in_end, 1e-6), 0.0, 1.0)))
    fade_out = 0.5 * (
        1.0 + torch.cos(math.pi * torch.clamp((p - fade_out_start) / max(active_end - fade_out_start, 1e-6), 0.0, 1.0))
    )
    amp = torch.where(
        p < fade_in_end,
        fade_in,
        torch.where(p < fade_out_start, torch.ones_like(p), torch.where(p < active_end, fade_out, torch.zeros_like(p))),
    )
    amp = torch.clamp(amp, 0.0, 1.0)
    u = torch.clamp(p / max(beat_window, 1e-6), 0.0, 1.0)
    bounce = amp * 0.5 * (1.0 - torch.cos(2.0 * math.pi * num_beats * u))
    sway = amp * torch.sin(2.0 * math.pi * num_sways * u)
    return amp, bounce, sway


def _dance_phase_and_signals(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cmd = env.command_manager.get_command(command_name)
    phase = torch.remainder(torch.atan2(cmd[:, 1], cmd[:, 0]) / (2.0 * math.pi), 1.0)
    amp, bounce, sway = dance_groove_signals(phase)
    return phase, amp, bounce, sway


def _dance_target_joint_pos(
    dp: torch.Tensor,
    bounce: torch.Tensor,
    sway: torch.Tensor,
) -> torch.Tensor:
    """Compute (B, 14) slewed dance joint targets from default pose dp."""
    target = dp.clone()
    # Lower body: upright flat-foot plie bounce + subtle hip roll/yaw groove
    target[:, 0] = 0.04 * bounce
    target[:, 9] = -0.04 * bounce
    target[:, 1] = dp[:, 1] + 0.04 * sway
    target[:, 10] = dp[:, 10] + 0.04 * sway
    target[:, 2] = dp[:, 2] + bounce * (-0.10 - dp[:, 2])
    target[:, 11] = dp[:, 11] + bounce * (0.10 - dp[:, 11])
    target[:, 3] = dp[:, 3] + bounce * (0.85 - dp[:, 3])
    target[:, 12] = dp[:, 12] + bounce * (-0.85 - dp[:, 12])
    target[:, 4] = dp[:, 4] + bounce * (0.95 - dp[:, 4])
    target[:, 13] = dp[:, 13] + bounce * (-0.95 - dp[:, 13])
    # Head 4-DOF musical groove (verified ncon=0 across full phase cycle)
    target[:, 5] = dp[:, 5] + bounce * (0.24 - dp[:, 5])
    target[:, 6] = dp[:, 6] + bounce * (0.58 - dp[:, 6])
    target[:, 7] = 0.55 * sway
    target[:, 8] = 0.24 * sway
    return target


def _dance_pose_reward(
    env: ManagerBasedRlEnv,
    joint_indices: tuple[int, ...],
    command_name: str,
    std_wide: float,
    std_sharp: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    _, _, bounce, sway = _dance_phase_and_signals(env, command_name)
    jp_all = _servo_joint_pos(env, asset)
    dp_all = _servo_default_joint_pos(env, asset)
    target_all = _dance_target_joint_pos(dp_all, bounce, sway)
    idx = list(joint_indices)
    err_sq = torch.mean(torch.square(jp_all[:, idx] - target_all[:, idx]), dim=-1)
    reward = 0.4 * torch.exp(-err_sq / (std_wide ** 2)) + 0.6 * torch.exp(-err_sq / (std_sharp ** 2))
    return torch.nan_to_num(reward, nan=0.0)


def dance_pose_legs_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    std_wide: float = 0.50,
    std_sharp: float = 0.20,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward rhythmic plie bounce and lateral sway leg tracking (>= 0)."""
    return _dance_pose_reward(env, _BOW_LEG_IDS, command_name, std_wide, std_sharp, asset_cfg)


def dance_pose_head_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    std_wide: float = 0.45,
    std_sharp: float = 0.18,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward expressive 4-DOF head groove tracking (>= 0)."""
    return _dance_pose_reward(env, _BOW_HEAD_IDS, command_name, std_wide, std_sharp, asset_cfg)


def dance_trunk_bounce_reward(
    env: ManagerBasedRlEnv,
    stand_z: float = 0.115,
    bounce_z: float = 0.092,
    command_name: str = "twist",
    std_z: float = 0.014,
    std_pitch: float = 0.10,
    std_roll: float = 0.10,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward upright slewed vertical trunk bounce across the dance cycle (>= 0)."""
    asset: Entity = env.scene[asset_cfg.name]
    phase, _, bounce, _ = _dance_phase_and_signals(env, command_name)

    g_b = asset.data.projected_gravity_b
    pitch = torch.atan2(g_b[:, 0], -g_b[:, 2])
    roll = torch.atan2(-g_b[:, 1], -g_b[:, 2])
    tilt = torch.acos(torch.clamp(-g_b[:, 2], -1.0, 1.0))
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]

    target_z = stand_z - (stand_z - bounce_z) * bounce
    z_term = torch.square((z - target_z) / std_z)
    p_term = torch.square(pitch / std_pitch)
    r_term = torch.square(roll / std_roll)

    wide = (torch.exp(-z_term) + torch.exp(-p_term) + torch.exp(-r_term)) / 3.0
    tight = torch.exp(-(z_term + p_term + r_term))
    reward = 0.45 * wide + 0.55 * tight

    jp_all = _servo_joint_pos(env, asset)
    log = env.extras.setdefault("log", {})
    act_mask = (phase >= 0.06) & (phase < 0.58)
    rest_mask = phase >= 0.66
    am = act_mask if bool(torch.any(act_mask)) else slice(None)
    rm = rest_mask if bool(torch.any(rest_mask)) else slice(None)
    log["Metrics/dance_active_min_z_mm"] = torch.min(z[am] * 1000.0)
    log["Metrics/dance_active_max_z_mm"] = torch.max(z[am] * 1000.0)
    log["Metrics/dance_head_yaw_abs_deg"] = torch.max(torch.abs(torch.rad2deg(jp_all[am, 7])))
    log["Metrics/dance_head_roll_abs_deg"] = torch.max(torch.abs(torch.rad2deg(jp_all[am, 8])))
    log["Metrics/dance_rest_z_mm"] = torch.mean(z[rm] * 1000.0)
    log["Metrics/dance_max_tilt_deg"] = torch.max(torch.rad2deg(tilt))

    return torch.nan_to_num(reward, nan=0.0)


# === Owl Look-back (Curious Peek) ===


def owl_look_signals(
    phase: torch.Tensor,
    turn_end: float = 0.22,
    hold_end: float = 0.46,
    return_end: float = 0.68,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (swivel, curious_tilt) phase signals for Owl Look-back.

    swivel in [0, 1] (0 -> +155 deg head_yaw -> 0),
    curious_tilt in [-1, 1] active only during the hold window [turn_end, hold_end).
    """
    p = torch.remainder(phase, 1.0)
    turn_s = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp(p / max(turn_end, 1e-6), 0.0, 1.0)))
    ret_t = torch.clamp((p - hold_end) / max(return_end - hold_end, 1e-6), 0.0, 1.0)
    ret_s = 0.5 * (1.0 + torch.cos(math.pi * ret_t))
    swivel = torch.where(
        p < turn_end,
        turn_s,
        torch.where(p < hold_end, torch.ones_like(p), torch.where(p < return_end, ret_s, torch.zeros_like(p))),
    )
    swivel = torch.clamp(swivel, 0.0, 1.0)

    in_hold = (p >= turn_end) & (p < hold_end)
    hold_u = torch.clamp((p - turn_end) / max(hold_end - turn_end, 1e-6), 0.0, 1.0)
    curious_tilt = torch.where(in_hold, torch.sin(2.0 * math.pi * hold_u), torch.zeros_like(p))
    return swivel, curious_tilt


def _owl_phase_and_signals(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cmd = env.command_manager.get_command(command_name)
    phase = torch.remainder(torch.atan2(cmd[:, 1], cmd[:, 0]) / (2.0 * math.pi), 1.0)
    swivel, curious_tilt = owl_look_signals(phase)
    return phase, swivel, curious_tilt


def _owl_target_joint_pos(
    dp: torch.Tensor,
    swivel: torch.Tensor,
    curious_tilt: torch.Tensor,
) -> torch.Tensor:
    """Compute (B, 14) slewed Owl Look-back joint targets from default pose dp."""
    target = dp.clone()
    # Counterbalanced flat-foot plie: l_hp - l_kn + l_an = 0 (-0.17 - 0.38 + 0.55 = 0)
    target[:, 2] = dp[:, 2] + swivel * (-0.17 - dp[:, 2])
    target[:, 11] = dp[:, 11] + swivel * (0.17 - dp[:, 11])
    target[:, 3] = dp[:, 3] + swivel * (0.38 - dp[:, 3])
    target[:, 12] = dp[:, 12] + swivel * (-0.38 - dp[:, 12])
    target[:, 4] = dp[:, 4] + swivel * (0.55 - dp[:, 4])
    target[:, 13] = dp[:, 13] + swivel * (-0.55 - dp[:, 13])
    # Head swivel (+155 deg = +2.705 rad) + curious head-tilt during peek
    target[:, 5] = dp[:, 5] + swivel * (0.25 - dp[:, 5])
    target[:, 6] = dp[:, 6] + swivel * (0.30 - dp[:, 6]) + 0.08 * curious_tilt
    target[:, 7] = 2.705 * swivel
    target[:, 8] = 0.24 * curious_tilt
    return target


def _owl_pose_reward(
    env: ManagerBasedRlEnv,
    joint_indices: tuple[int, ...],
    command_name: str,
    std_wide: float,
    std_sharp: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    _, swivel, curious_tilt = _owl_phase_and_signals(env, command_name)
    jp_all = _servo_joint_pos(env, asset)
    dp_all = _servo_default_joint_pos(env, asset)
    target_all = _owl_target_joint_pos(dp_all, swivel, curious_tilt)
    idx = list(joint_indices)
    err_sq = torch.mean(torch.square(jp_all[:, idx] - target_all[:, idx]), dim=-1)
    reward = 0.4 * torch.exp(-err_sq / (std_wide ** 2)) + 0.6 * torch.exp(-err_sq / (std_sharp ** 2))
    return torch.nan_to_num(reward, nan=0.0)


def owl_look_pose_legs_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    std_wide: float = 0.50,
    std_sharp: float = 0.20,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward counterbalanced plie leg tracking during Owl Look-back (>= 0)."""
    return _owl_pose_reward(env, _BOW_LEG_IDS, command_name, std_wide, std_sharp, asset_cfg)


def owl_look_pose_head_reward(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    std_wide: float = 0.60,
    std_sharp: float = 0.22,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward +155 deg head swivel and curious head-tilt during Owl Look-back (>= 0)."""
    return _owl_pose_reward(env, _BOW_HEAD_IDS, command_name, std_wide, std_sharp, asset_cfg)


def owl_look_trunk_reward(
    env: ManagerBasedRlEnv,
    stand_z: float = 0.115,
    look_z: float = 0.106,
    command_name: str = "twist",
    std_z: float = 0.014,
    std_pitch: float = 0.10,
    std_roll: float = 0.08,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward upright slewed trunk balance across the Owl Look-back cycle (>= 0)."""
    asset: Entity = env.scene[asset_cfg.name]
    phase, swivel, _ = _owl_phase_and_signals(env, command_name)

    g_b = asset.data.projected_gravity_b
    pitch = torch.atan2(g_b[:, 0], -g_b[:, 2])
    roll = torch.atan2(-g_b[:, 1], -g_b[:, 2])
    tilt = torch.acos(torch.clamp(-g_b[:, 2], -1.0, 1.0))
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]

    target_z = stand_z - (stand_z - look_z) * swivel
    z_term = torch.square((z - target_z) / std_z)
    p_term = torch.square(pitch / std_pitch)
    r_term = torch.square(roll / std_roll)

    wide = (torch.exp(-z_term) + torch.exp(-p_term) + torch.exp(-r_term)) / 3.0
    tight = torch.exp(-(z_term + p_term + r_term))
    reward = 0.45 * wide + 0.55 * tight

    jp_all = _servo_joint_pos(env, asset)
    log = env.extras.setdefault("log", {})
    hold_mask = (phase >= 0.22) & (phase < 0.46)
    rest_mask = phase >= 0.68
    hm = hold_mask if bool(torch.any(hold_mask)) else slice(None)
    rm = rest_mask if bool(torch.any(rest_mask)) else slice(None)
    log["Metrics/owl_hold_head_yaw_deg"] = torch.mean(torch.rad2deg(jp_all[hm, 7]))
    log["Metrics/owl_hold_head_roll_abs_deg"] = torch.max(torch.abs(torch.rad2deg(jp_all[hm, 8])))
    log["Metrics/owl_hold_z_mm"] = torch.mean(z[hm] * 1000.0)
    log["Metrics/owl_rest_z_mm"] = torch.mean(z[rm] * 1000.0)
    log["Metrics/owl_rest_head_yaw_deg"] = torch.mean(torch.rad2deg(jp_all[rm, 7]))
    log["Metrics/owl_max_tilt_deg"] = torch.max(torch.rad2deg(tilt))

    return torch.nan_to_num(reward, nan=0.0)


# === Back Kick (Arabesque High Kick) ===
# Phase schedule (period = 4.0 s, randomize_phase = False, runtime auto-exit at phi=0.70 / 2.80 s):
#   phi in [0.00, 0.20): smoothstep 0 -> 1 (shift CoM left & sweep right leg up/back)
#   phi in [0.20, 0.45): 1.0 hold (1.00 s pure arabesque apex, 0.80 s - 1.80 s)
#   phi in [0.45, 0.65): smoothstep 1 -> 0 (controlled return, 1.80 s - 2.60 s)
#   phi in [0.65, 1.00): 0.0 upright HOME_FRAME rest (2.60 s - 4.00 s)

_BK_APEX_POSE = (
    0.00,   # 0: left_hip_yaw
    -0.20,  # 1: left_hip_roll (centers CoM_y over left stance sole)
    -0.35,  # 2: left_hip_pitch
    0.15,   # 3: left_knee (tall stance leg)
    0.45,   # 4: left_ankle (sole flat at +14 deg trunk pitch)
    0.15,   # 5: neck_pitch (proud chest/neck counter-pose)
    0.35,   # 6: head_pitch (chin up looking forward)
    0.00,   # 7: head_yaw
    0.00,   # 8: head_roll
    0.00,   # 9: right_hip_yaw
    0.15,   # 10: right_hip_roll (slight lateral clearance)
    -0.55,  # 11: right_hip_pitch (backward arabesque extension)
    0.88,   # 12: right_knee
    -1.35,  # 13: right_ankle (pointed toe)
)
_BK_TRACK_IDS = [1, 3, 4, 5, 6, 7, 10, 11, 12, 13]
_BK_TRACK_SIGMAS = [0.18, 0.20, 0.20, 0.20, 0.22, 0.25, 0.20, 0.25, 0.25, 0.30]


def back_kick_envelope(phase: torch.Tensor) -> torch.Tensor:
    """Smooth C1 phase envelope in [0, 1] for Arabesque Back Kick."""
    p = phase.clamp(0.0, 1.0)
    t_up = (p / 0.20).clamp(0.0, 1.0)
    k_up = t_up * t_up * (3.0 - 2.0 * t_up)
    t_dn = ((p - 0.45) / 0.20).clamp(0.0, 1.0)
    k_dn = 1.0 - t_dn * t_dn * (3.0 - 2.0 * t_dn)
    return torch.where(
        p < 0.20,
        k_up,
        torch.where(p < 0.45, torch.ones_like(p), torch.where(p < 0.65, k_dn, torch.zeros_like(p))),
    )


def _back_kick_phase_and_k(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    cmd = env.command_manager.get_command("twist")
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2.0 * math.pi)) % 1.0
    return phase, back_kick_envelope(phase)


def _back_kick_site_ids(env: ManagerBasedRlEnv, asset) -> list[int]:
    ids = getattr(env, "_bk_foot_site_ids", None)
    if ids is None:
        ids, _ = asset.find_sites(["left_foot", "right_foot"], preserve_order=True)
        env._bk_foot_site_ids = list(ids)
    return env._bk_foot_site_ids


def _back_kick_trunk_fwd_xy(root_quat_w: torch.Tensor) -> torch.Tensor:
    """Trunk local +X unit vector projected onto world XY."""
    w, x, y, z = root_quat_w[:, 0], root_quat_w[:, 1], root_quat_w[:, 2], root_quat_w[:, 3]
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w * z)
    fwd = torch.stack((fx, fy), dim=-1)
    return fwd / (torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp(min=1e-6))


def _back_kick_update_spawn_ref(env: ManagerBasedRlEnv, asset, site_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture left-foot XY and trunk yaw at episode start (non-accumulating)."""
    B = env.num_envs
    l_xy = asset.data.site_pos_w[:, site_ids[0], :2]
    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    yaw = torch.atan2(fwd_xy[:, 1], fwd_xy[:, 0])
    if not hasattr(env, "_bk_spawn_left_xy") or env._bk_spawn_left_xy.shape[0] != B:
        env._bk_spawn_left_xy = l_xy.detach().clone()
        env._bk_spawn_yaw = yaw.detach().clone()
    init_mask = env.episode_length_buf <= 1
    if torch.any(init_mask):
        env._bk_spawn_left_xy[init_mask] = l_xy[init_mask].detach()
        env._bk_spawn_yaw[init_mask] = yaw[init_mask].detach()
    return env._bk_spawn_left_xy, env._bk_spawn_yaw


def _back_kick_trunk_rp(root_quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate body roll and pitch (rad) from trunk_base quaternion."""
    w, x, y, z = root_quat_w[:, 0], root_quat_w[:, 1], root_quat_w[:, 2], root_quat_w[:, 3]
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr, cosr)
    sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0)
    pitch = torch.asin(sinp)
    return roll, pitch


def back_kick_arabesque_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward right-leg arabesque height/extension, pose, and graceful upper-body lean."""
    asset = env.scene[asset_cfg.name]
    phase, k = _back_kick_phase_and_k(env)
    site_ids = _back_kick_site_ids(env, asset)
    feet_pos_w = asset.data.site_pos_w[:, site_ids, :]
    rf_w = feet_pos_w[:, 1, :]
    rf_z = rf_w[:, 2]

    trunk_w = asset.data.root_link_pos_w
    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    rf_rel_xy = rf_w[:, :2] - trunk_w[:, :2]
    rf_back = -(rf_rel_xy * fwd_xy).sum(dim=-1)

    # World-space clearance & backward reach (two-sided tracking along envelope)
    rf_z_req = 0.008 + 0.140 * k
    rf_z_score = torch.exp(-(((rf_z - rf_z_req) / 0.045) ** 2))

    rf_back_req = 0.075 * k
    rf_back_score = torch.exp(-(((rf_back - rf_back_req) / 0.035) ** 2))

    # Joint-space arabesque pose tracking
    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    apex = torch.tensor(_BK_APEX_POSE, device=env.device, dtype=jp.dtype).unsqueeze(0)
    q_tgt = (1.0 - k.unsqueeze(-1)) * jp_def + k.unsqueeze(-1) * apex

    idx = _BK_TRACK_IDS
    sig = torch.tensor(_BK_TRACK_SIGMAS, device=env.device, dtype=jp.dtype).unsqueeze(0)
    pose_score = torch.exp(-(((jp[:, idx] - q_tgt[:, idx]) / sig) ** 2)).mean(dim=-1)

    # Graceful trunk lean (-10 deg roll, +20 deg pitch) at apex
    roll, pitch = _back_kick_trunk_rp(asset.data.root_link_quat_w)
    roll_tgt = math.radians(-10.0) * k
    pitch_tgt = math.radians(20.0) * k
    trunk_pose_score = torch.exp(-(((roll - roll_tgt) / 0.18) ** 2 + ((pitch - pitch_tgt) / 0.18) ** 2))

    active = (k > 0.02).float()
    reward = active * (0.35 * rf_z_score + 0.25 * rf_back_score + 0.25 * pose_score + 0.15 * trunk_pose_score)

    sensor = env.scene[sensor_name]
    found = sensor.data.found > 0
    hold_mask = (phase >= 0.20) & (phase < 0.45)
    hm = hold_mask if torch.any(hold_mask) else torch.ones_like(hold_mask)
    log = env.extras.setdefault("log", {})
    log["Metrics/back_kick_rf_z_mm"] = torch.mean(rf_z * 1000.0)
    log["Metrics/back_kick_rf_back_mm"] = torch.mean(rf_back * 1000.0)
    log["Metrics/back_kick_hold_rf_z_mm"] = torch.mean(rf_z[hm] * 1000.0)
    log["Metrics/back_kick_hold_rf_back_mm"] = torch.mean(rf_back[hm] * 1000.0)
    log["Metrics/back_kick_hold_l_contact"] = torch.mean(found[hm, 0].float())
    log["Metrics/back_kick_hold_r_contact"] = torch.mean(found[hm, 1].float())
    return torch.nan_to_num(reward, nan=0.0)


def back_kick_stance_support_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = 0.115,
    apex_z: float = 0.124,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward solid left-foot ground support during kick; fades to 0 by phi=0.65 rest."""
    asset = env.scene[asset_cfg.name]
    phase, k = _back_kick_phase_and_k(env)
    sensor = env.scene[sensor_name]
    found = sensor.data.found > 0
    l_contact = found[:, 0].float()
    both_contact = (found[:, 0] & found[:, 1]).float()

    z = asset.data.root_link_pos_w[:, 2]
    z_tgt = stand_z + (apex_z - stand_z) * k
    z_score = torch.exp(-(((z - z_tgt) / 0.025) ** 2))

    support = torch.where(k > 0.08, l_contact, both_contact)
    rest_w = ((phase - 0.60) / 0.05).clamp(0.0, 1.0)
    reward = (1.0 - rest_w) * (0.55 * support + 0.45 * z_score * l_contact)
    return torch.nan_to_num(reward, nan=0.0)


def back_kick_stand_rest_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = 0.115,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward settled HOME_FRAME upright rest during phi >= 0.55 with wide+narrow gradients."""
    asset = env.scene[asset_cfg.name]
    phase, _ = _back_kick_phase_and_k(env)
    gate = ((phase - 0.55) / 0.10).clamp(0.0, 1.0)

    proj_g = asset.data.projected_gravity_b
    cos_tilt = (-proj_g[:, 2]).clamp(-1.0, 1.0)
    tilt = torch.acos(cos_tilt)
    upright = 0.5 * torch.exp(-((tilt / 0.45) ** 2)) + 0.5 * torch.exp(-((tilt / 0.12) ** 2))

    z = asset.data.root_link_pos_w[:, 2]
    z_score = torch.exp(-(((z - stand_z) / 0.020) ** 2))

    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    j_err = jp - jp_def
    pose_score = (
        0.5 * torch.exp(-((j_err / 0.55) ** 2)).mean(dim=-1)
        + 0.5 * torch.exp(-((j_err / 0.15) ** 2)).mean(dim=-1)
    )

    site_ids = _back_kick_site_ids(env, asset)
    feet_pos_w = asset.data.site_pos_w[:, site_ids, :]
    rf_z = feet_pos_w[:, 1, 2]
    rf_excess = (rf_z - 0.008).clamp(min=0.0)
    rf_down = 0.5 * torch.exp(-((rf_excess / 0.08) ** 2)) + 0.5 * torch.exp(-((rf_excess / 0.02) ** 2))

    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    stagger = ((feet_pos_w[:, 0, :2] - feet_pos_w[:, 1, :2]) * fwd_xy).sum(dim=-1).abs()
    align = torch.exp(-((stagger / 0.025) ** 2))

    sensor = env.scene[sensor_name]
    both_grounded = (sensor.data.found > 0).all(dim=-1).float()

    lin_vel = asset.data.root_link_lin_vel_w
    ang_vel = asset.data.root_link_ang_vel_b
    calm = torch.exp(-(torch.sum(lin_vel ** 2, dim=-1) / 0.04 + torch.sum(ang_vel ** 2, dim=-1) / 0.25))

    reward = gate * (
        0.20 * upright
        + 0.20 * pose_score
        + 0.20 * rf_down
        + 0.15 * both_grounded
        + 0.10 * align
        + 0.075 * z_score * both_grounded
        + 0.075 * calm * both_grounded
    )

    rest_mask = phase >= 0.70
    rm = rest_mask if torch.any(rest_mask) else torch.ones_like(rest_mask)
    log = env.extras.setdefault("log", {})
    log["Metrics/back_kick_rest_z_mm"] = torch.mean(z[rm] * 1000.0)
    log["Metrics/back_kick_rest_tilt_deg"] = torch.mean(torch.rad2deg(tilt[rm]))
    log["Metrics/back_kick_rest_rf_z_mm"] = torch.mean(rf_z[rm] * 1000.0)
    log["Metrics/back_kick_max_tilt_deg"] = torch.max(torch.rad2deg(tilt))
    return torch.nan_to_num(reward, nan=0.0)


def back_kick_rest_airborne_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing right foot remaining airborne or trunk tilted in rest."""
    asset = env.scene[asset_cfg.name]
    phase, _ = _back_kick_phase_and_k(env)
    gate = ((phase - 0.60) / 0.08).clamp(0.0, 1.0)

    site_ids = _back_kick_site_ids(env, asset)
    rf_z = asset.data.site_pos_w[:, site_ids[1], 2]
    sensor = env.scene[sensor_name]
    r_air = (sensor.data.found[:, 1] == 0).float()

    proj_g = asset.data.projected_gravity_b
    tilt = torch.acos((-proj_g[:, 2]).clamp(-1.0, 1.0))

    rf_up = (rf_z - 0.015).clamp(min=0.0) / 0.10
    tilt_ex = (tilt - math.radians(10.0)).clamp(min=0.0) / 0.35
    return torch.nan_to_num(gate * (r_air + 2.0 * rf_up + 0.5 * tilt_ex), nan=0.0)


def back_kick_right_foot_down_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing right foot ground contact or low height during kick window."""
    asset = env.scene[asset_cfg.name]
    phase, k = _back_kick_phase_and_k(env)
    site_ids = _back_kick_site_ids(env, asset)
    rf_z = asset.data.site_pos_w[:, site_ids[1], 2]

    sensor = env.scene[sensor_name]
    r_contact = (sensor.data.found[:, 1] > 0).float()

    kick_win = ((phase >= 0.12) & (phase < 0.50)).float() * k
    low_pen = (0.065 - rf_z).clamp(min=0.0) / 0.065
    cost = kick_win * (r_contact + 1.5 * low_pen)
    return torch.nan_to_num(cost, nan=0.0)


def back_kick_stance_hop_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing stance (left) foot air-time or vertical hopping."""
    asset = env.scene[asset_cfg.name]
    site_ids = _back_kick_site_ids(env, asset)
    l_z = asset.data.site_pos_w[:, site_ids[0], 2]
    sensor = env.scene[sensor_name]
    l_air = (sensor.data.found[:, 0] == 0).float()
    excess_z = (l_z - 0.015).clamp(min=0.0) / 0.02
    cost = l_air + excess_z
    return torch.nan_to_num(cost, nan=0.0)


def back_kick_stay_in_place_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing left-foot XY drift and trunk yaw rotation from spawn."""
    asset = env.scene[asset_cfg.name]
    site_ids = _back_kick_site_ids(env, asset)
    spawn_xy, spawn_yaw = _back_kick_update_spawn_ref(env, asset, site_ids)

    l_xy = asset.data.site_pos_w[:, site_ids[0], :2]
    xy_err = (torch.linalg.norm(l_xy - spawn_xy, dim=-1) - 0.015).clamp(min=0.0) / 0.03

    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    yaw = torch.atan2(fwd_xy[:, 1], fwd_xy[:, 0])
    dyaw = torch.atan2(torch.sin(yaw - spawn_yaw), torch.cos(yaw - spawn_yaw)).abs()
    yaw_err = (dyaw - 0.14).clamp(min=0.0) / 0.25

    return torch.nan_to_num(xy_err + yaw_err, nan=0.0)


def back_kick_heel_rock_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing tipping back onto the left stance heel."""
    asset = env.scene[asset_cfg.name]
    sole_x_z = _foot_sole_x_axis_z(env, asset)[:, 0]
    cost = (sole_x_z - 0.06).clamp(min=0.0)
    return torch.nan_to_num(cost, nan=0.0)


def back_kick_rest_feet_flat_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) applying feet_flat_penalty during settled rest (phi >= 0.65)."""
    phase, _ = _back_kick_phase_and_k(env)
    gate = ((phase - 0.65) / 0.05).clamp(0.0, 1.0)
    return torch.nan_to_num(gate * feet_flat_penalty(env, asset_cfg=asset_cfg), nan=0.0)


# === Moonwalk (Episodic Showcase) ===
# Phase schedule (period = 5.0 s, randomize_phase = False, runtime auto-exit at phi=0.70 / 3.50 s):
#   phi in [0.00, 0.06): smoothstep 0 -> 1 (0.00-0.30 s, enter first heel-pop)
#   phi in [0.06, 0.46): 4 alternating half-strides (0.50 s each; 2 full L+R cycles)
#   phi in [0.46, 0.54): smoothstep 1 -> 0 (2.30-2.70 s, decelerate to rest)
#   phi in [0.54, 1.00): 0.0 upright HOME_FRAME rest (2.70-5.00 s)


def moonwalk_envelope(phase: torch.Tensor) -> torch.Tensor:
    """Smooth C1 phase envelope in [0, 1] for episodic Moonwalk."""
    p = phase.clamp(0.0, 1.0)
    t_up = (p / 0.06).clamp(0.0, 1.0)
    k_up = t_up * t_up * (3.0 - 2.0 * t_up)
    t_dn = ((p - 0.46) / 0.08).clamp(0.0, 1.0)
    k_dn = 1.0 - t_dn * t_dn * (3.0 - 2.0 * t_dn)
    return torch.where(
        p < 0.06,
        k_up,
        torch.where(p < 0.46, torch.ones_like(p), torch.where(p < 0.54, k_dn, torch.zeros_like(p))),
    )


_MW_STANCE_L_P0 = (0.004, 0.023, 0.405)
_MW_STANCE_L_P05 = (-0.094, 0.310, 0.789)
_MW_STANCE_L_P1 = (-0.328, 0.393, 1.107)
_MW_GLIDE_R_P0 = (0.245, -0.289, -0.534)
_MW_GLIDE_R_P05 = (0.083, -0.105, -0.188)
_MW_GLIDE_R_P1 = (0.099, 0.352, 0.253)
_MW_LEG_IDS = [2, 3, 4, 11, 12, 13]


def _moonwalk_phase_info(
    env: ManagerBasedRlEnv,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cmd = env.command_manager.get_command("twist")
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2.0 * math.pi)) % 1.0
    k_mv = moonwalk_envelope(phase)
    stride_p = ((phase - 0.06) / 0.10).clamp(0.0, 3.9999)
    half_idx = stride_p.long()
    u = stride_p - half_idx.float()
    left_is_stance = (half_idx % 2) == 0
    w_mid = torch.sin(math.pi * u).clamp(min=0.0).sqrt()
    return phase, k_mv, half_idx, u, left_is_stance, w_mid


def _moonwalk_pop_gate(
    env: ManagerBasedRlEnv,
    asset,
    left_is_stance: torch.Tensor,
    w_mid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute stance heel-pop angle (rad) and gait gate suppressing flat-foot buzzing."""
    sole_xz = _foot_sole_x_axis_z(env, asset)
    st_idx = torch.where(left_is_stance, 0, 1)
    bi = torch.arange(env.num_envs, device=env.device)
    pop_st = sole_xz[bi, st_idx]
    pop_deg_rad = torch.asin((-pop_st).clamp(-1.0, 1.0))
    pop_gate = ((pop_deg_rad - math.radians(5.0)) / math.radians(13.0)).clamp(0.0, 1.0)
    gait_gate = 0.10 + 0.90 * torch.where(w_mid > 0.35, pop_gate, torch.ones_like(pop_gate))
    return pop_deg_rad, pop_gate, gait_gate


def _moonwalk_quad(u: torch.Tensor, p0: tuple[float, float, float], p05: tuple[float, float, float], p1: tuple[float, float, float], device, dtype) -> torch.Tensor:
    t0 = torch.tensor(p0, device=device, dtype=dtype).unsqueeze(0)
    t05 = torch.tensor(p05, device=device, dtype=dtype).unsqueeze(0)
    t1 = torch.tensor(p1, device=device, dtype=dtype).unsqueeze(0)
    uu = u.unsqueeze(-1)
    w0 = (1.0 - uu) * (1.0 - 2.0 * uu)
    w05 = 4.0 * uu * (1.0 - uu)
    w1 = uu * (2.0 * uu - 1.0)
    return w0 * t0 + w05 * t05 + w1 * t1


def moonwalk_pose_reward(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward MuJoCo-verified alternating popped-heel & flat-glide joint trajectory + upright head."""
    asset = env.scene[asset_cfg.name]
    _, k_mv, _, u, left_is_stance, _ = _moonwalk_phase_info(env)
    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)

    q_l_st = _moonwalk_quad(u, _MW_STANCE_L_P0, _MW_STANCE_L_P05, _MW_STANCE_L_P1, env.device, jp.dtype)
    q_r_gl = _moonwalk_quad(u, _MW_GLIDE_R_P0, _MW_GLIDE_R_P05, _MW_GLIDE_R_P1, env.device, jp.dtype)
    even_tgt = torch.cat((q_l_st, q_r_gl), dim=-1)
    odd_tgt = torch.cat((-q_r_gl, -q_l_st), dim=-1)
    mw_tgt = torch.where(left_is_stance.unsqueeze(-1), even_tgt, odd_tgt)

    def_6 = jp_def[:, _MW_LEG_IDS]
    q_tgt = (1.0 - k_mv.unsqueeze(-1)) * def_6 + k_mv.unsqueeze(-1) * mw_tgt
    leg_score = torch.exp(-(((jp[:, _MW_LEG_IDS] - q_tgt) / 0.32) ** 2)).mean(dim=-1)
    head_score = torch.exp(-(((jp[:, 5:9] - jp_def[:, 5:9]) / 0.12) ** 2)).mean(dim=-1)

    active = (k_mv > 0.02).float()
    return torch.nan_to_num(active * (0.75 * leg_score + 0.25 * head_score), nan=0.0)


def _moonwalk_site_ids(env: ManagerBasedRlEnv, asset) -> list[int]:
    ids = getattr(env, "_mw_foot_site_ids", None)
    if ids is None:
        ids, _ = asset.find_sites(["left_foot", "right_foot"], preserve_order=True)
        env._mw_foot_site_ids = list(ids)
    return env._mw_foot_site_ids


def _moonwalk_update_spawn_ref(
    env: ManagerBasedRlEnv, asset
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture trunk XY, forward XY, and yaw at episode start (safe clone init)."""
    B = env.num_envs
    xy = asset.data.root_link_pos_w[:, :2]
    fwd = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    yaw = torch.atan2(fwd[:, 1], fwd[:, 0])
    if not hasattr(env, "_mw_spawn_xy") or env._mw_spawn_xy.shape[0] != B:
        env._mw_spawn_xy = xy.detach().clone()
        env._mw_spawn_fwd = fwd.detach().clone()
        env._mw_spawn_yaw = yaw.detach().clone()
    init_mask = env.episode_length_buf <= 1
    if torch.any(init_mask):
        env._mw_spawn_xy[init_mask] = xy[init_mask].detach()
        env._mw_spawn_fwd[init_mask] = fwd[init_mask].detach()
        env._mw_spawn_yaw[init_mask] = yaw[init_mask].detach()
    return env._mw_spawn_xy, env._mw_spawn_fwd, env._mw_spawn_yaw


def moonwalk_gait_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward alternating popped-heel stance + flat low-skim backward glide (zero free idle)."""
    asset = env.scene[asset_cfg.name]
    phase, k_mv, _, u, left_is_stance, w_mid = _moonwalk_phase_info(env)
    site_ids = _moonwalk_site_ids(env, asset)
    spawn_xy, spawn_fwd, _ = _moonwalk_update_spawn_ref(env, asset)

    feet_pos_w = asset.data.site_pos_w[:, site_ids, :]
    feet_quat_w = asset.data.site_quat_w[:, site_ids, :]
    feet_vel_w = asset.data.site_lin_vel_w[:, site_ids, :2]
    feet_vel_xy = torch.linalg.norm(feet_vel_w, dim=-1)

    trunk_w = asset.data.root_link_pos_w
    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    s_feet = ((feet_pos_w[:, :, :2] - trunk_w[:, None, :2]) * fwd_xy[:, None, :]).sum(dim=-1)
    z_feet = feet_pos_w[:, :, 2] - env.scene.terrain.env_origins[:, 2:3]

    sole_xz = _foot_sole_x_axis_z(env, asset)
    rzz = 1.0 - 2.0 * (feet_quat_w[:, :, 1] ** 2 + feet_quat_w[:, :, 2] ** 2)

    sensor = env.scene[sensor_name]
    found = sensor.data.found > 0
    fz = sensor.data.force.reshape(env.num_envs, 2, 3)[:, :, 2].abs()

    st_idx = torch.where(left_is_stance, 0, 1)
    gl_idx = 1 - st_idx
    bi = torch.arange(env.num_envs, device=env.device)

    c_st = found[bi, st_idx].float()
    pop_st = sole_xz[bi, st_idx]
    v_st = feet_vel_xy[bi, st_idx]
    s_st = s_feet[bi, st_idx]

    flat_xz_gl = sole_xz[bi, gl_idx]
    rzz_gl = rzz[bi, gl_idx]
    z_gl = z_feet[bi, gl_idx]
    s_gl = s_feet[bi, gl_idx]
    fz_gl = fz[bi, gl_idx]

    pop_deg_rad = torch.asin((-pop_st).clamp(-1.0, 1.0))
    pop_prog = (pop_deg_rad / math.radians(22.0)).clamp(0.0, 1.1)
    pop_score = c_st * (0.5 * pop_prog + 0.5 * torch.exp(-(((pop_st + 0.37) / 0.20) ** 2)))

    glide_free = torch.where(found[bi, gl_idx], (fz_gl < 2.0).float() * 0.6, torch.ones_like(c_st))
    flat_gl = torch.exp(-((flat_xz_gl / 0.18) ** 2)) * torch.exp(-(((1.0 - rzz_gl) / 0.07) ** 2))
    skim_gl = torch.exp(-(((z_gl - 0.008) / 0.010) ** 2))
    glide_score = glide_free * flat_gl * skim_gl

    gl_vel_w = torch.where(left_is_stance.unsqueeze(-1), feet_vel_w[:, 1, :], feet_vel_w[:, 0, :])
    v_gl_back = (-(gl_vel_w * fwd_xy).sum(dim=-1) / 0.18).clamp(0.0, 1.2)
    plant_st = c_st * torch.exp(-((v_st / 0.10) ** 2))
    glide_motion = v_gl_back * plant_st

    s_st_tgt = -0.040 + 0.036 * u
    s_gl_tgt = -0.004 - 0.036 * u
    stride_score = (
        0.5 * torch.exp(-(((s_st - s_st_tgt) / 0.025) ** 2))
        + 0.5 * torch.exp(-(((s_gl - s_gl_tgt) / 0.025) ** 2))
    ) * (0.2 + 0.8 * pop_prog)

    reward = k_mv * w_mid * (
        0.30 * pop_score + 0.25 * glide_score + 0.25 * glide_motion + 0.20 * stride_score
    )

    active_mask = (phase >= 0.06) & (phase < 0.46)
    am = active_mask if torch.any(active_mask) else torch.ones_like(active_mask)
    pop_deg = torch.rad2deg(pop_deg_rad)
    back_dist_mm = -((trunk_w[:, :2] - spawn_xy) * spawn_fwd).sum(dim=-1) * 1000.0
    vx_b = asset.data.root_link_lin_vel_b[:, 0]

    log = env.extras.setdefault("log", {})
    log["Metrics/mw_vx_mps"] = torch.mean(vx_b[am])
    log["Metrics/mw_stance_pop_deg"] = torch.mean(pop_deg[am])
    log["Metrics/mw_glide_flat"] = torch.mean(rzz_gl[am])
    log["Metrics/mw_glide_z_mm"] = torch.mean(z_gl[am] * 1000.0)
    log["Metrics/mw_backward_dist_mm"] = torch.mean(back_dist_mm)
    return torch.nan_to_num(reward, nan=0.0)


def moonwalk_backward_vel_reward(
    env: ManagerBasedRlEnv,
    target_vx: float = -0.10,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Track smooth backward velocity gated by actual popped-heel gait execution."""
    asset = env.scene[asset_cfg.name]
    _, k_mv, _, _, left_is_stance, w_mid = _moonwalk_phase_info(env)
    _, _, gait_gate = _moonwalk_pop_gate(env, asset, left_is_stance, w_mid)
    lin_vel_b = asset.data.root_link_lin_vel_b
    ang_vel_b = asset.data.root_link_ang_vel_b

    vx_neg = (-lin_vel_b[:, 0]).clamp(min=0.0)
    prog_lin = (vx_neg / abs(target_vx)).clamp(0.0, 1.15)
    vel_gauss = torch.exp(-(((lin_vel_b[:, 0] - target_vx) / 0.07) ** 2))
    straight_gate = torch.exp(-((lin_vel_b[:, 1] / 0.07) ** 2)) * torch.exp(-((ang_vel_b[:, 2] / 0.35) ** 2))
    return torch.nan_to_num(k_mv * gait_gate * straight_gate * (0.55 * prog_lin + 0.45 * vel_gauss), nan=0.0)


def moonwalk_smooth_torso_reward(
    env: ManagerBasedRlEnv,
    target_z: float = 0.120,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Keep trunk upright, steady, and head level (gated by motion & heel pop)."""
    asset = env.scene[asset_cfg.name]
    _, k_mv, _, _, left_is_stance, w_mid = _moonwalk_phase_info(env)
    _, _, gait_gate = _moonwalk_pop_gate(env, asset, left_is_stance, w_mid)
    active = (k_mv > 0.05).float()
    motion_gate = (-asset.data.root_link_lin_vel_b[:, 0] / 0.06).clamp(0.0, 1.0)

    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    vz = asset.data.root_link_lin_vel_w[:, 2]
    z_score = torch.exp(-(((z - target_z) / 0.018) ** 2))
    vz_score = torch.exp(-((vz / 0.08) ** 2))

    proj_g = asset.data.projected_gravity_b
    tilt = torch.acos((-proj_g[:, 2]).clamp(-1.0, 1.0))
    upright = torch.exp(-((tilt / 0.18) ** 2))

    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    head_score = torch.exp(-(((jp[:, 5:9] - jp_def[:, 5:9]) / 0.12) ** 2)).mean(dim=-1)

    return torch.nan_to_num(
        active * motion_gate * gait_gate * (0.25 * z_score + 0.20 * vz_score + 0.30 * upright + 0.25 * head_score),
        nan=0.0,
    )


def moonwalk_stand_rest_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = 0.115,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward settled HOME_FRAME upright rest during phi >= 0.50 for clean handover."""
    asset = env.scene[asset_cfg.name]
    phase, _, _, _, _, _ = _moonwalk_phase_info(env)
    gate = ((phase - 0.50) / 0.08).clamp(0.0, 1.0)

    proj_g = asset.data.projected_gravity_b
    tilt = torch.acos((-proj_g[:, 2]).clamp(-1.0, 1.0))
    upright = 0.5 * torch.exp(-((tilt / 0.45) ** 2)) + 0.5 * torch.exp(-((tilt / 0.12) ** 2))

    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    z_score = torch.exp(-(((z - stand_z) / 0.020) ** 2))

    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    j_err = jp - jp_def
    pose_score = (
        0.5 * torch.exp(-((j_err / 0.55) ** 2)).mean(dim=-1)
        + 0.5 * torch.exp(-((j_err / 0.15) ** 2)).mean(dim=-1)
    )

    site_ids = _moonwalk_site_ids(env, asset)
    feet_pos_w = asset.data.site_pos_w[:, site_ids, :]
    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    stagger = ((feet_pos_w[:, 0, :2] - feet_pos_w[:, 1, :2]) * fwd_xy).sum(dim=-1).abs()
    align = torch.exp(-((stagger / 0.025) ** 2))

    sensor = env.scene[sensor_name]
    both_grounded = (sensor.data.found > 0).all(dim=-1).float()

    lin_vel = asset.data.root_link_lin_vel_w
    ang_vel = asset.data.root_link_ang_vel_b
    calm = torch.exp(-(torch.sum(lin_vel ** 2, dim=-1) / 0.04 + torch.sum(ang_vel ** 2, dim=-1) / 0.25))

    reward = gate * (
        0.22 * upright
        + 0.22 * pose_score
        + 0.18 * both_grounded
        + 0.14 * align
        + 0.12 * z_score * both_grounded
        + 0.12 * calm * both_grounded
    )

    rest_mask = phase >= 0.64
    rm = rest_mask if torch.any(rest_mask) else torch.ones_like(rest_mask)
    log = env.extras.setdefault("log", {})
    log["Metrics/mw_rest_z_mm"] = torch.mean(z[rm] * 1000.0)
    log["Metrics/mw_rest_tilt_deg"] = torch.mean(torch.rad2deg(tilt[rm]))
    log["Metrics/mw_max_tilt_deg"] = torch.max(torch.rad2deg(tilt))
    return torch.nan_to_num(reward, nan=0.0)


def moonwalk_no_hop_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
    """Cost (>= 0) penalizing flight phases where neither foot touches ground."""
    sensor = env.scene[sensor_name]
    both_air = (sensor.data.found <= 0).all(dim=-1).float()
    return torch.nan_to_num(both_air, nan=0.0)


def moonwalk_stand_still_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
    """Cost (>= 0) penalizing stationary shuffling or keeping stance heel flat."""
    _, k_mv, _, _, left_is_stance, w_mid = _moonwalk_phase_info(env)
    sensor = env.scene[sensor_name]
    fz = sensor.data.force.reshape(env.num_envs, 2, 3)[:, :, 2].abs()
    both_heavy = ((fz[:, 0] > 2.5) & (fz[:, 1] > 2.5)).float()
    asset = env.scene["robot"]
    _, pop_gate, _ = _moonwalk_pop_gate(env, asset, left_is_stance, w_mid)
    slow_pen = (0.06 + asset.data.root_link_lin_vel_b[:, 0]).clamp(min=0.0) / 0.06
    flat_pen = w_mid * (1.0 - pop_gate)
    return torch.nan_to_num(k_mv * (0.4 * w_mid * both_heavy + 0.6 * slow_pen + 0.8 * flat_pen), nan=0.0)


def moonwalk_head_poise_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) holding neck/head near HOME_FRAME and curbing counterweight head drop."""
    asset = env.scene[asset_cfg.name]
    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    jv = asset.data.joint_vel[:, _servo_joint_ids(env, asset)]
    pos_err = torch.sum((jp[:, 5:9] - jp_def[:, 5:9]) ** 2, dim=-1)
    vel_err = 0.03 * torch.sum(jv[:, 5:9] ** 2, dim=-1)
    return torch.nan_to_num(pos_err + vel_err, nan=0.0)


def moonwalk_high_lift_penalty(
    env: ManagerBasedRlEnv,
    max_z: float = 0.024,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) preventing high-marching on the gliding foot only."""
    asset = env.scene[asset_cfg.name]
    _, k_mv, _, _, left_is_stance, _ = _moonwalk_phase_info(env)
    site_ids = _moonwalk_site_ids(env, asset)
    z_feet = asset.data.site_pos_w[:, site_ids, 2] - env.scene.terrain.env_origins[:, 2:3]
    gl_idx = torch.where(left_is_stance, 1, 0)
    bi = torch.arange(env.num_envs, device=env.device)
    z_gl = z_feet[bi, gl_idx]
    excess = (z_gl - max_z).clamp(min=0.0) / 0.03
    return torch.nan_to_num(k_mv * excess, nan=0.0)


def moonwalk_glide_drag_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    max_fz: float = 2.5,
) -> torch.Tensor:
    """Cost (>= 0) penalizing heavy downward load on the backward-gliding foot."""
    _, k_mv, _, _, left_is_stance, w_mid = _moonwalk_phase_info(env)
    sensor = env.scene[sensor_name]
    force_z = sensor.data.force.reshape(env.num_envs, 2, 3)[:, :, 2].abs()
    gl_idx = torch.where(left_is_stance, 1, 0)
    bi = torch.arange(env.num_envs, device=env.device)
    fz_glide = force_z[bi, gl_idx]
    return torch.nan_to_num(k_mv * w_mid * (fz_glide - max_fz).clamp(min=0.0) / 5.0, nan=0.0)


def moonwalk_straight_line_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing lateral drift and heading yaw drift from spawn line."""
    asset = env.scene[asset_cfg.name]
    spawn_xy, spawn_fwd, spawn_yaw = _moonwalk_update_spawn_ref(env, asset)

    xy = asset.data.root_link_pos_w[:, :2]
    perp = torch.stack((-spawn_fwd[:, 1], spawn_fwd[:, 0]), dim=-1)
    lat_err = ((xy - spawn_xy) * perp).sum(dim=-1).abs()
    lat_cost = (lat_err - 0.025).clamp(min=0.0) / 0.04

    fwd = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    yaw = torch.atan2(fwd[:, 1], fwd[:, 0])
    dyaw = torch.atan2(torch.sin(yaw - spawn_yaw), torch.cos(yaw - spawn_yaw)).abs()
    yaw_cost = (dyaw - 0.17).clamp(min=0.0) / 0.25

    return torch.nan_to_num(lat_cost + yaw_cost, nan=0.0)


def moonwalk_rest_feet_flat_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) applying feet_flat_penalty during settled rest (phi >= 0.56)."""
    phase, _, _, _, _, _ = _moonwalk_phase_info(env)
    gate = ((phase - 0.56) / 0.06).clamp(0.0, 1.0)
    return torch.nan_to_num(gate * feet_flat_penalty(env, asset_cfg=asset_cfg), nan=0.0)


def moonwalk_upright_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing trunk tilt > 10 deg to prevent pitch runaway."""
    asset = env.scene[asset_cfg.name]
    tilt = torch.acos((-asset.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
    return torch.nan_to_num(((tilt - math.radians(10.0)).clamp(min=0.0) / 0.25) ** 2, nan=0.0)


# === Passe (Flamingo 1-Leg Balance Hold) ===
# Phase schedule (period = 4.0 s, randomize_phase = False, runtime auto-exit at phi=0.70 / 2.80 s):
#   phi in [0.00, 0.18): smoothstep 0 -> 1 (0.00-0.72 s, shift left & tuck right leg forward-up)
#   phi in [0.18, 0.44): 1.0 hold (1.04 s statue-still Passe balance, 0.72-1.76 s)
#   phi in [0.44, 0.64): smoothstep 1 -> 0 (1.76-2.56 s, controlled two-foot descent)
#   phi in [0.64, 1.00): 0.0 upright HOME_FRAME rest (2.56-4.00 s)

_PASSE_APEX_POSE = (
    0.00,    # 0: left_hip_yaw
    +0.24,   # 1: left_hip_roll (positive keeps left sole flat, ncon=0)
    -0.44,   # 2: left_hip_pitch
    0.02,    # 3: left_knee (tall straight stance leg)
    0.42,    # 4: left_ankle
    0.3491,  # 5: neck_pitch (HOME_FRAME)
    0.3491,  # 6: head_pitch (HOME_FRAME)
    0.00,    # 7: head_yaw
    0.00,    # 8: head_roll
    0.00,    # 9: right_hip_yaw
    -0.25,   # 10: right_hip_roll (abducts leg clearly outward, ncon=0)
    1.35,    # 11: right_hip_pitch (clean open forward lift)
    -0.45,   # 12: right_knee (open triangle, not crushed into belly)
    0.25,    # 13: right_ankle (clean pointed foot)
)
_PASSE_TRACK_IDS = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
_PASSE_TRACK_SIGMAS = [0.18, 0.20, 0.20, 0.14, 0.14, 0.16, 0.16, 0.22, 0.20, 0.24, 0.24, 0.28]


def passe_envelope(phase: torch.Tensor) -> torch.Tensor:
    """Smooth C1 phase envelope in [0, 1] for Passé 1-leg balance hold."""
    p = phase.clamp(0.0, 1.0)
    t_up = (p / 0.18).clamp(0.0, 1.0)
    k_up = t_up * t_up * (3.0 - 2.0 * t_up)
    t_dn = ((p - 0.44) / 0.20).clamp(0.0, 1.0)
    k_dn = 1.0 - t_dn * t_dn * (3.0 - 2.0 * t_dn)
    return torch.where(
        p < 0.18,
        k_up,
        torch.where(p < 0.44, torch.ones_like(p), torch.where(p < 0.64, k_dn, torch.zeros_like(p))),
    )


def _passe_phase_and_k(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    cmd = env.command_manager.get_command("twist")
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2.0 * math.pi)) % 1.0
    return phase, passe_envelope(phase)


def _passe_site_ids(env: ManagerBasedRlEnv, asset) -> list[int]:
    ids = getattr(env, "_passe_foot_site_ids", None)
    if ids is None:
        ids, _ = asset.find_sites(["left_foot", "right_foot"], preserve_order=True)
        env._passe_foot_site_ids = list(ids)
    return env._passe_foot_site_ids


def _passe_update_spawn_ref(
    env: ManagerBasedRlEnv, asset, site_ids: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture left-foot XY and trunk yaw at episode start (safe clone init)."""
    B = env.num_envs
    l_xy = asset.data.site_pos_w[:, site_ids[0], :2]
    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    yaw = torch.atan2(fwd_xy[:, 1], fwd_xy[:, 0])
    if not hasattr(env, "_passe_spawn_left_xy") or env._passe_spawn_left_xy.shape[0] != B:
        env._passe_spawn_left_xy = l_xy.detach().clone()
        env._passe_spawn_yaw = yaw.detach().clone()
    init_mask = env.episode_length_buf <= 1
    if torch.any(init_mask):
        env._passe_spawn_left_xy[init_mask] = l_xy[init_mask].detach()
        env._passe_spawn_yaw[init_mask] = yaw[init_mask].detach()
    return env._passe_spawn_left_xy, env._passe_spawn_yaw


def passe_pose_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward two-sided right-foot tuck height/forward reach, pose, upright roll, and hold calm."""
    asset = env.scene[asset_cfg.name]
    phase, k = _passe_phase_and_k(env)
    site_ids = _passe_site_ids(env, asset)
    feet_pos_w = asset.data.site_pos_w[:, site_ids, :]
    lf_w, rf_w = feet_pos_w[:, 0, :], feet_pos_w[:, 1, :]
    rf_z = rf_w[:, 2] - env.scene.terrain.env_origins[:, 2]

    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    right_xy = torch.stack((fwd_xy[:, 1], -fwd_xy[:, 0]), dim=-1)
    rf_fwd = ((rf_w[:, :2] - lf_w[:, :2]) * fwd_xy).sum(dim=-1)
    rf_out = ((rf_w[:, :2] - lf_w[:, :2]) * right_xy).sum(dim=-1)

    rf_z_req = 0.008 + 0.100 * k
    rf_z_score = torch.exp(-(((rf_z - rf_z_req) / 0.030) ** 2))

    rf_fwd_req = 0.080 * k
    rf_fwd_score = torch.exp(-(((rf_fwd - rf_fwd_req) / 0.028) ** 2))

    rf_out_req = 0.100 - 0.020 * k
    rf_out_score = torch.exp(-(((rf_out - rf_out_req) / 0.032) ** 2))

    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    apex = torch.tensor(_PASSE_APEX_POSE, device=env.device, dtype=jp.dtype).unsqueeze(0)
    q_tgt = (1.0 - k.unsqueeze(-1)) * jp_def + k.unsqueeze(-1) * apex
    sig = torch.tensor(_PASSE_TRACK_SIGMAS, device=env.device, dtype=jp.dtype).unsqueeze(0)
    pose_score = torch.exp(-(((jp[:, _PASSE_TRACK_IDS] - q_tgt[:, _PASSE_TRACK_IDS]) / sig) ** 2)).mean(dim=-1)

    roll, pitch = _back_kick_trunk_rp(asset.data.root_link_quat_w)
    roll_tgt = math.radians(-26.0) * k
    trunk_score = torch.exp(-(((roll - roll_tgt) / 0.22) ** 2 + (pitch / 0.10) ** 2))

    ang_vel_b = asset.data.root_link_ang_vel_b
    calm = torch.exp(-(torch.sum(ang_vel_b ** 2, dim=-1) / 0.25))
    hold_calm = torch.where(k > 0.9, calm, torch.ones_like(calm))

    active = (k > 0.02).float()
    reward = active * (
        0.26 * rf_z_score
        + 0.20 * rf_fwd_score
        + 0.14 * rf_out_score
        + 0.20 * pose_score
        + 0.14 * trunk_score
        + 0.06 * hold_calm
    )

    sensor = env.scene[sensor_name]
    found = sensor.data.found > 0
    tilt = torch.acos((-asset.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
    hold_mask = (phase >= 0.18) & (phase < 0.44)
    hm = hold_mask if torch.any(hold_mask) else torch.ones_like(hold_mask)
    log = env.extras.setdefault("log", {})
    log["Metrics/passe_hold_rf_z_mm"] = torch.mean(rf_z[hm] * 1000.0)
    log["Metrics/passe_hold_rf_fwd_mm"] = torch.mean(rf_fwd[hm] * 1000.0)
    log["Metrics/passe_hold_rf_out_mm"] = torch.mean(rf_out[hm] * 1000.0)
    log["Metrics/passe_hold_pitch_deg"] = torch.mean(torch.rad2deg(pitch[hm]))
    log["Metrics/passe_hold_tilt_deg"] = torch.mean(torch.rad2deg(tilt[hm]))
    log["Metrics/passe_hold_l_contact"] = torch.mean(found[hm, 0].float())
    log["Metrics/passe_hold_r_contact"] = torch.mean(found[hm, 1].float())
    return torch.nan_to_num(reward, nan=0.0)


def passe_stance_support_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = 0.115,
    apex_z: float = 0.130,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward solid left-foot ground support and tall stance height; fades to 0 by phi=0.64."""
    asset = env.scene[asset_cfg.name]
    phase, k = _passe_phase_and_k(env)
    sensor = env.scene[sensor_name]
    found = sensor.data.found > 0
    l_contact = found[:, 0].float()
    both_contact = (found[:, 0] & found[:, 1]).float()

    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    z_tgt = stand_z + (apex_z - stand_z) * k
    z_score = torch.exp(-(((z - z_tgt) / 0.025) ** 2))

    support = torch.where(k > 0.08, l_contact, both_contact)
    rest_w = ((phase - 0.62) / 0.06).clamp(0.0, 1.0)
    return torch.nan_to_num((1.0 - rest_w) * (0.55 * support + 0.45 * z_score * l_contact), nan=0.0)


def passe_stand_rest_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = 0.115,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward settled HOME_FRAME upright rest during phi >= 0.60 with wide+narrow gradients."""
    asset = env.scene[asset_cfg.name]
    phase, _ = _passe_phase_and_k(env)
    gate = ((phase - 0.60) / 0.08).clamp(0.0, 1.0)

    proj_g = asset.data.projected_gravity_b
    tilt = torch.acos((-proj_g[:, 2]).clamp(-1.0, 1.0))
    upright = 0.5 * torch.exp(-((tilt / 0.45) ** 2)) + 0.5 * torch.exp(-((tilt / 0.12) ** 2))

    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    z_score = torch.exp(-(((z - stand_z) / 0.020) ** 2))

    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    j_err = jp - jp_def
    pose_score = (
        0.5 * torch.exp(-((j_err / 0.55) ** 2)).mean(dim=-1)
        + 0.5 * torch.exp(-((j_err / 0.15) ** 2)).mean(dim=-1)
    )

    site_ids = _passe_site_ids(env, asset)
    feet_pos_w = asset.data.site_pos_w[:, site_ids, :]
    rf_z = feet_pos_w[:, 1, 2] - env.scene.terrain.env_origins[:, 2]
    rf_excess = (rf_z - 0.008).clamp(min=0.0)
    rf_down = 0.5 * torch.exp(-((rf_excess / 0.08) ** 2)) + 0.5 * torch.exp(-((rf_excess / 0.02) ** 2))

    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    stagger = ((feet_pos_w[:, 0, :2] - feet_pos_w[:, 1, :2]) * fwd_xy).sum(dim=-1).abs()
    align = torch.exp(-((stagger / 0.025) ** 2))

    sensor = env.scene[sensor_name]
    both_grounded = (sensor.data.found > 0).all(dim=-1).float()

    lin_vel = asset.data.root_link_lin_vel_w
    ang_vel = asset.data.root_link_ang_vel_b
    calm = torch.exp(-(torch.sum(lin_vel ** 2, dim=-1) / 0.04 + torch.sum(ang_vel ** 2, dim=-1) / 0.25))

    reward = gate * (
        0.17 * upright
        + 0.20 * pose_score
        + 0.165 * rf_down
        + 0.15 * both_grounded
        + 0.10 * align
        + 0.14 * z_score * both_grounded
        + 0.075 * calm * both_grounded
    )

    rest_mask = phase >= 0.70
    rm = rest_mask if torch.any(rest_mask) else torch.ones_like(rest_mask)
    log = env.extras.setdefault("log", {})
    log["Metrics/passe_rest_z_mm"] = torch.mean(z[rm] * 1000.0)
    log["Metrics/passe_rest_tilt_deg"] = torch.mean(torch.rad2deg(tilt[rm]))
    log["Metrics/passe_rest_rf_z_mm"] = torch.mean(rf_z[rm] * 1000.0)
    log["Metrics/passe_max_tilt_deg"] = torch.max(torch.rad2deg(tilt))
    return torch.nan_to_num(reward, nan=0.0)


def passe_right_foot_down_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing right foot ground contact or low height during hold window."""
    asset = env.scene[asset_cfg.name]
    phase, k = _passe_phase_and_k(env)
    site_ids = _passe_site_ids(env, asset)
    rf_z = asset.data.site_pos_w[:, site_ids[1], 2] - env.scene.terrain.env_origins[:, 2]

    sensor = env.scene[sensor_name]
    r_contact = (sensor.data.found[:, 1] > 0).float()
    win = ((phase >= 0.12) & (phase < 0.45)).float() * k
    low_pen = (0.065 - rf_z).clamp(min=0.0) / 0.065
    return torch.nan_to_num(win * (r_contact + 1.5 * low_pen), nan=0.0)


def passe_rest_airborne_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing right foot airborne or trunk tilted in rest."""
    asset = env.scene[asset_cfg.name]
    phase, _ = _passe_phase_and_k(env)
    gate = ((phase - 0.64) / 0.08).clamp(0.0, 1.0)
    site_ids = _passe_site_ids(env, asset)
    rf_z = asset.data.site_pos_w[:, site_ids[1], 2] - env.scene.terrain.env_origins[:, 2]
    sensor = env.scene[sensor_name]
    r_air = (sensor.data.found[:, 1] == 0).float()
    tilt = torch.acos((-asset.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
    rf_up = (rf_z - 0.015).clamp(min=0.0) / 0.10
    tilt_ex = (tilt - math.radians(10.0)).clamp(min=0.0) / 0.35
    return torch.nan_to_num(gate * (r_air + 2.0 * rf_up + 0.5 * tilt_ex), nan=0.0)


def passe_stance_hop_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing stance (left) foot air-time or hopping."""
    asset = env.scene[asset_cfg.name]
    site_ids = _passe_site_ids(env, asset)
    l_z = asset.data.site_pos_w[:, site_ids[0], 2] - env.scene.terrain.env_origins[:, 2]
    sensor = env.scene[sensor_name]
    l_air = (sensor.data.found[:, 0] == 0).float()
    excess_z = (l_z - 0.018).clamp(min=0.0) / 0.02
    return torch.nan_to_num(l_air + excess_z, nan=0.0)


def passe_stay_in_place_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing left-foot XY drift and trunk yaw rotation from spawn."""
    asset = env.scene[asset_cfg.name]
    site_ids = _passe_site_ids(env, asset)
    spawn_xy, spawn_yaw = _passe_update_spawn_ref(env, asset, site_ids)

    l_xy = asset.data.site_pos_w[:, site_ids[0], :2]
    xy_err = (torch.linalg.norm(l_xy - spawn_xy, dim=-1) - 0.015).clamp(min=0.0) / 0.03

    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    yaw = torch.atan2(fwd_xy[:, 1], fwd_xy[:, 0])
    dyaw = torch.atan2(torch.sin(yaw - spawn_yaw), torch.cos(yaw - spawn_yaw)).abs()
    yaw_err = (dyaw - 0.14).clamp(min=0.0) / 0.25
    return torch.nan_to_num(xy_err + yaw_err, nan=0.0)


def passe_heel_rock_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing tipping back onto the left stance heel."""
    asset = env.scene[asset_cfg.name]
    sole_x_z = _foot_sole_x_axis_z(env, asset)[:, 0]
    return torch.nan_to_num((sole_x_z - 0.06).clamp(min=0.0), nan=0.0)


def passe_head_poise_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) keeping head/neck steady near HOME_FRAME."""
    asset = env.scene[asset_cfg.name]
    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    jv = asset.data.joint_vel[:, _servo_joint_ids(env, asset)]
    pos_err = torch.sum((jp[:, 5:9] - jp_def[:, 5:9]) ** 2, dim=-1)
    vel_err = 0.03 * torch.sum(jv[:, 5:9] ** 2, dim=-1)
    return torch.nan_to_num(pos_err + vel_err, nan=0.0)


def passe_rest_feet_flat_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) applying feet_flat_penalty during settled rest (phi >= 0.64)."""
    phase, _ = _passe_phase_and_k(env)
    gate = ((phase - 0.64) / 0.05).clamp(0.0, 1.0)
    return torch.nan_to_num(gate * feet_flat_penalty(env, asset_cfg=asset_cfg), nan=0.0)


def passe_pitch_guard_penalty(
    env: ManagerBasedRlEnv,
    max_pitch_deg: float = 6.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing forward/backward trunk hunching (|pitch| > max_pitch_deg)."""
    asset = env.scene[asset_cfg.name]
    _, pitch = _back_kick_trunk_rp(asset.data.root_link_quat_w)
    lim = math.radians(max_pitch_deg)
    ex = (pitch.abs() - lim).clamp(min=0.0) / math.radians(8.0)
    return torch.nan_to_num(ex ** 2 + 0.3 * ex, nan=0.0)












# === Alternating 180° Graceful Upright Ballet Pivot Turn (Passé / Coupé Glide & Arabesque) ===
# Zero-slip, zero-hop 8-step pure-turnout alternating single-leg hip-yaw rotation (+180 deg CCW)
# matching the runtime `ground_pick` phase contract (`period = 5.0 s`, auto-exit phi=0.70 / 3.50 s).


def _pivot_mirror_pose(q: tuple[float, ...]) -> tuple[float, ...]:
    """Mirror a 14-DOF servo pose across the sagittal plane (L 0..4 <-> R 9..13)."""
    out = [0.0] * 14
    for i in range(5):
        out[i] = -q[9 + i]
        out[9 + i] = -q[i]
    out[5] = q[5]
    out[6] = q[6]
    out[7] = -q[7]
    out[8] = -q[8]
    return tuple(out)


# Pre-verified L/R poses in robot_allcollisions.xml (`self_ncon = 0`)
# Upright low-lift (~29 mm) coupé glide for Passé pivot so trunk roll stays near vertical (<= 8 deg)
_PIVOT_PASSE_L = (
    0.00, -0.05, -0.4579, -0.0049, 0.453,
    0.3491, 0.3491, 0.0, 0.0,
    0.00, +0.05, +0.05, -1.00, -1.00,
)
_PIVOT_PASSE_R = _pivot_mirror_pose(_PIVOT_PASSE_L)

_PIVOT_ARAB_L = (
    0.00, +0.32, -0.40, 0.04, 0.40,
    0.3491, 0.3491, 0.0, 0.0,
    0.00, 0.00, -0.48, 0.85, -1.15,
)
_PIVOT_ARAB_R = _pivot_mirror_pose(_PIVOT_ARAB_L)

_PIVOT_HY_MAX = math.radians(22.5)
_PIVOT_HY_APEX_FREE = math.radians(14.0)
_PIVOT_TARGET_YAW = 8.0 * _PIVOT_HY_MAX


def _pivot_smoothstep(x: torch.Tensor) -> torch.Tensor:
    t = x.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _pivot_pulse(p: torch.Tensor, p0: float, p1: float, p2: float, p3: float) -> torch.Tensor:
    up = _pivot_smoothstep((p - p0) / max(p1 - p0, 1e-6))
    dn = 1.0 - _pivot_smoothstep((p - p2) / max(p3 - p2, 1e-6))
    return torch.where(p < p1, up, torch.where(p < p2, torch.ones_like(p), dn)) * ((p >= p0) & (p < p3)).float()


def pivot_phase_schedule(
    phase: torch.Tensor,
    n_steps: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(k_l, k_r, target_dyaw, l_hy_tgt, r_hy_tgt, rest_gate)` for Pure-Turnout pivot turns.

    Supports:
      - ``n_steps == 8`` (PassePivot Run 08): 4×2-step upright +180° cycles over ``[0.000, 0.600)``
        (``S = 0.075``, ``0.375 s/step`` at ``5.0 s``), breaths at ``i * 0.075 + 0.0655``.
      - ``n_steps == 4`` (ArabesquePivot Run 04): 2×2-step adagio +90° cycles over ``[0.000, 0.660)``
        (``S = 0.165``, ``0.99 s/step`` = ``0.672 s`` lift/sweep + ``0.318 s`` breath at ``6.0 s``),
        breaths at ``i * 0.165 + 0.1385``.
    ``lhy ∈ [0°, +22.5°]`` and ``rhy ∈ [-22.5°, 0°]`` always (never pigeon-toed).
    """
    p = phase.clamp(0.0, 1.0)
    hy = _PIVOT_HY_MAX
    hy_ap = _PIVOT_HY_APEX_FREE
    if n_steps not in (4, 8):
        raise ValueError(f"Unsupported n_steps={n_steps}; expected 4 or 8")

    k_l = torch.zeros_like(p)
    k_r = torch.zeros_like(p)
    target_dyaw = torch.full_like(p, float(n_steps) * hy)
    l_hy_tgt = torch.zeros_like(p)
    r_hy_tgt = torch.zeros_like(p)

    if n_steps == 8:
        step_span = 0.075
        up_off, dn_off, end_off, u_off, u_dur, pre_dur, rel_dur = (
            0.014, 0.042, 0.056, 0.008, 0.044, 0.018, 0.014
        )
        rest_start, rest_dur = 0.585, 0.045
    else:
        step_span = 0.165
        up_off, dn_off, end_off, u_off, u_dur, pre_dur, rel_dur = (
            0.036, 0.074, 0.112, 0.026, 0.068, 0.036, 0.032
        )
        rest_start, rest_dur = 0.640, 0.045

    for i in range(n_steps - 1, -1, -1):
        p0 = i * step_span
        p_up = p0 + up_off
        p_dn = p0 + dn_off
        p_end = p0 + end_off
        p_next = (i + 1) * step_span
        u = _pivot_smoothstep((p - (p0 + u_off)) / u_dur)
        in_slot = p < p_next
        dy_i = i * hy + hy * u
        target_dyaw = torch.where(in_slot, dy_i, target_dyaw)
        if i % 2 == 0:
            k_l = k_l + _pivot_pulse(p, p0, p_up, p_dn, p_end)
            l_i = hy * u
            a = -hy_ap * _pivot_smoothstep((p - p0) / pre_dur)
            b = -hy_ap + (-hy + hy_ap) * _pivot_smoothstep((p - p_dn) / rel_dur)
            r_i = torch.where(p < p0 + pre_dur, a, torch.where(p < p_dn, torch.full_like(p, -hy_ap), b))
            l_hy_tgt = torch.where(in_slot, l_i, l_hy_tgt)
            r_hy_tgt = torch.where(in_slot, r_i, r_hy_tgt)
        else:
            k_r = k_r + _pivot_pulse(p, p0, p_up, p_dn, p_end)
            r_i = -hy * (1.0 - u)
            a = hy + (hy_ap - hy) * _pivot_smoothstep((p - p0) / pre_dur)
            b = hy_ap * (1.0 - _pivot_smoothstep((p - p_dn) / rel_dur))
            l_i = torch.where(p < p0 + pre_dur, a, torch.where(p < p_dn, torch.full_like(p, hy_ap), b))
            l_hy_tgt = torch.where(in_slot, l_i, l_hy_tgt)
            r_hy_tgt = torch.where(in_slot, r_i, r_hy_tgt)

    rest_gate = _pivot_smoothstep((p - rest_start) / rest_dur)
    return k_l, k_r, target_dyaw, l_hy_tgt, r_hy_tgt, rest_gate


def _pivot_n_steps(env: ManagerBasedRlEnv) -> int:
    return int(getattr(env.command_manager.get_term("twist").cfg, "n_steps", 8))


def _pivot_phase_and_sched(
    env: ManagerBasedRlEnv,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cmd = env.command_manager.get_command("twist")
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2.0 * math.pi)) % 1.0
    k_l, k_r, tgt_dyaw, l_hy, r_hy, rest_gate = pivot_phase_schedule(phase, n_steps=_pivot_n_steps(env))
    return phase, k_l, k_r, tgt_dyaw, l_hy, r_hy, rest_gate


def _pivot_site_ids(env: ManagerBasedRlEnv, asset) -> list[int]:
    ids = getattr(env, "_pivot_foot_site_ids", None)
    if ids is None:
        ids, _ = asset.find_sites(["left_foot", "right_foot"], preserve_order=True)
        env._pivot_foot_site_ids = list(ids)
    return env._pivot_foot_site_ids


def _pivot_update_spawn_ref(env: ManagerBasedRlEnv, asset) -> tuple[torch.Tensor, torch.Tensor]:
    """Return episode spawn XY and reference yaw (populated by PivotPhaseCommand.reset when active)."""
    B = env.num_envs
    if getattr(env, "_pivot_cmd_sets_spawn", False) and hasattr(env, "_pivot_spawn_xy") and env._pivot_spawn_xy.shape[0] == B:
        return env._pivot_spawn_xy, env._pivot_spawn_yaw
    xy = asset.data.root_link_pos_w[:, :2]
    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    yaw = torch.atan2(fwd_xy[:, 1], fwd_xy[:, 0])
    if not hasattr(env, "_pivot_spawn_xy") or env._pivot_spawn_xy.shape[0] != B:
        env._pivot_spawn_xy = xy.detach().clone()
        env._pivot_spawn_yaw = yaw.detach().clone()
    init_mask = env.episode_length_buf <= 1
    if torch.any(init_mask):
        env._pivot_spawn_xy[init_mask] = xy[init_mask].detach()
        env._pivot_spawn_yaw[init_mask] = yaw[init_mask].detach()
    return env._pivot_spawn_xy, env._pivot_spawn_yaw


def _pivot_stance_free_indices(
    k_l: torch.Tensor, k_r: torch.Tensor, env: ManagerBasedRlEnv
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    l_is_stance = k_l >= k_r
    st_idx = torch.where(l_is_stance, 0, 1)
    fr_idx = 1 - st_idx
    bi = torch.arange(env.num_envs, device=env.device)
    return st_idx, fr_idx, bi, l_is_stance


def pivot_yaw_track_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_arab_z: float = 0.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward tracking the CCW yaw trajectory cleanly on alternating single-leg support."""
    asset = env.scene[asset_cfg.name]
    phase, k_l, k_r, tgt_dyaw, _, _, _ = _pivot_phase_and_sched(env)
    _, spawn_yaw = _pivot_update_spawn_ref(env, asset)
    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    cur_yaw = torch.atan2(fwd_xy[:, 1], fwd_xy[:, 0])
    dyaw = torch.atan2(torch.sin(cur_yaw - spawn_yaw), torch.cos(cur_yaw - spawn_yaw))
    err_yaw = torch.atan2(torch.sin(cur_yaw - (spawn_yaw + tgt_dyaw)), torch.cos(cur_yaw - (spawn_yaw + tgt_dyaw)))

    score = 0.70 * torch.exp(-((err_yaw / 0.14) ** 2)) + 0.30 * torch.exp(-((err_yaw / 0.45) ** 2))

    sensor = env.scene[sensor_name]
    found = sensor.data.found > 0
    st_idx, fr_idx, bi, _ = _pivot_stance_free_indices(k_l, k_r, env)
    st_cnt = found[bi, st_idx]
    fr_cnt = found[bi, fr_idx]
    single_leg_ok = (st_cnt & (~fr_cnt)).float()

    k_max = torch.maximum(k_l, k_r)
    if min_arab_z > 0.0:
        site_ids = _pivot_site_ids(env, asset)
        feet_pos_w = asset.data.site_pos_w[:, site_ids, :]
        z_feet = feet_pos_w[:, :, 2] - env.scene.terrain.env_origins[:, 2:3]
        fr_z = z_feet[bi, fr_idx]
        fr_fwd = ((feet_pos_w[bi, fr_idx, :2] - feet_pos_w[bi, st_idx, :2]) * fwd_xy).sum(dim=-1)
        lift_gate = ((fr_z - 0.030) / max(min_arab_z - 0.030, 1e-3)).clamp(0.0, 1.0)
        back_gate = ((-fr_fwd + 0.010) / 0.065).clamp(0.0, 1.0)
        arab_gate = single_leg_ok * (0.20 + 0.80 * (0.60 * lift_gate + 0.40 * back_gate))
        gate = torch.where(k_max > 0.60, 0.10 + 0.90 * arab_gate, torch.ones_like(k_max))
    else:
        gate = torch.where(k_max > 0.60, 0.15 + 0.85 * single_leg_ok, torch.ones_like(k_max))
    reward = score * gate

    hold_mask = k_max > 0.70
    hm = hold_mask if torch.any(hold_mask) else torch.ones_like(hold_mask)
    end_mask = phase >= (0.62 if _pivot_n_steps(env) == 8 else 0.67)

    end_yaw_abs = torch.where(dyaw < -1.0, dyaw + 2.0 * math.pi, dyaw)
    full_mask = getattr(env, "_pivot_is_full_ep", torch.ones(env.num_envs, dtype=torch.bool, device=env.device))
    full_end = full_mask & end_mask
    log = env.extras.setdefault("log", {})
    log["Metrics/pivot_end_yaw_deg"] = (
        torch.mean(torch.rad2deg(end_yaw_abs[end_mask]))
        if torch.any(end_mask)
        else torch.tensor(0.0, device=env.device)
    )
    log["Metrics/pivot_phase_max"] = torch.max(phase)
    log["Metrics/pivot_full_phase_max"] = (
        torch.max(phase[full_mask]) if torch.any(full_mask) else torch.tensor(0.0, device=env.device)
    )
    log["Metrics/pivot_full_end_yaw_deg"] = (
        torch.mean(torch.rad2deg(end_yaw_abs[full_end]))
        if torch.any(full_end)
        else torch.tensor(0.0, device=env.device)
    )
    log["Metrics/pivot_yaw_err_deg"] = torch.mean(torch.rad2deg(err_yaw.abs()))
    log["Metrics/pivot_free_contact_hold"] = torch.mean(fr_cnt[hm].float())
    log["Metrics/pivot_stance_contact_hold"] = torch.mean(st_cnt[hm].float())
    return torch.nan_to_num(reward, nan=0.0)


def pivot_hip_yaw_track_reward(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Always-on tight tracking of left & right hip_yaw pre-wind / sweep targets across all phases."""
    asset = env.scene[asset_cfg.name]
    _, _, _, _, l_hy, r_hy, _ = _pivot_phase_and_sched(env)
    jp = _servo_joint_pos(env, asset)
    err_l = jp[:, 0] - l_hy
    err_r = jp[:, 9] - r_hy
    score = 0.5 * (torch.exp(-((err_l / 0.10) ** 2)) + torch.exp(-((err_r / 0.10) ** 2)))
    log = env.extras.setdefault("log", {})
    log["Metrics/pivot_hip_yaw_err_deg"] = torch.mean(torch.rad2deg(0.5 * (err_l.abs() + err_r.abs())))
    return torch.nan_to_num(score, nan=0.0)


def pivot_pose_reward(
    env: ManagerBasedRlEnv,
    style: str = "passe",
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward mirrored Passé or Arabesque single-leg pivot poses + pre-wound hip_yaw targets."""
    if style not in ("passe", "arabesque"):
        raise ValueError(f"Unknown pivot style: {style}")
    asset = env.scene[asset_cfg.name]
    _, k_l, k_r, _, l_hy, r_hy, rest_gate = _pivot_phase_and_sched(env)
    site_ids = _pivot_site_ids(env, asset)
    feet_pos_w = asset.data.site_pos_w[:, site_ids, :]
    z_feet = feet_pos_w[:, :, 2] - env.scene.terrain.env_origins[:, 2:3]

    st_idx, fr_idx, bi, l_is_stance = _pivot_stance_free_indices(k_l, k_r, env)
    st_xy = feet_pos_w[bi, st_idx, :2]
    fr_xy = feet_pos_w[bi, fr_idx, :2]
    fr_z = z_feet[bi, fr_idx]

    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    fr_fwd = ((fr_xy - st_xy) * fwd_xy).sum(dim=-1)

    k_max = torch.maximum(k_l, k_r)
    if style == "passe":
        pose_l_t = torch.tensor(_PIVOT_PASSE_L, device=env.device)
        pose_r_t = torch.tensor(_PIVOT_PASSE_R, device=env.device)
        fr_z_req = 0.004 + 0.030 * k_max
        fr_fwd_req = 0.008 * k_max
        roll_tgt = torch.zeros_like(k_max)
        pitch_tgt = torch.zeros_like(k_max)
    else:
        pose_l_t = torch.tensor(_PIVOT_ARAB_L, device=env.device)
        pose_r_t = torch.tensor(_PIVOT_ARAB_R, device=env.device)
        fr_z_req = 0.008 + 0.122 * k_max
        fr_fwd_req = -0.072 * k_max
        roll_tgt = math.radians(-24.0) * k_l + math.radians(24.0) * k_r
        pitch_tgt = math.radians(4.0) * k_max

    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    w_def = (1.0 - k_l - k_r).clamp(min=0.0).unsqueeze(-1)
    q_tgt = w_def * jp_def + k_l.unsqueeze(-1) * pose_l_t.unsqueeze(0) + k_r.unsqueeze(-1) * pose_r_t.unsqueeze(0)
    q_tgt[:, 0] = l_hy
    q_tgt[:, 9] = r_hy

    # Free only stance hip_pitch/ankle during single-leg balance while keeping head & neck poised.
    jw = torch.ones_like(jp)
    l_bal = k_l > 0.10
    r_bal = k_r > 0.10
    jw[l_bal, 2] = 0.0
    jw[l_bal, 4] = 0.0
    jw[r_bal, 11] = 0.0
    jw[r_bal, 13] = 0.0
    pose_score = (torch.exp(-(((jp - q_tgt) / 0.24) ** 2)) * jw).sum(dim=-1) / jw.sum(dim=-1).clamp(min=1.0)
    if style == "passe":
        fr_z_score = torch.exp(-(((fr_z - fr_z_req) / 0.016) ** 2))
        fr_reach_score = torch.exp(-(((fr_fwd - fr_fwd_req) / 0.024) ** 2))
    else:
        fr_z_score = (
            0.5 * torch.exp(-(((fr_z - fr_z_req) / 0.085) ** 2))
            + 0.5 * torch.exp(-(((fr_z - fr_z_req) / 0.032) ** 2))
        )
        fr_reach_score = (
            0.5 * torch.exp(-(((fr_fwd - fr_fwd_req) / 0.085) ** 2))
            + 0.5 * torch.exp(-(((fr_fwd - fr_fwd_req) / 0.032) ** 2))
        )

    roll, pitch = _back_kick_trunk_rp(asset.data.root_link_quat_w)
    trunk_score = torch.exp(
        -(((roll - roll_tgt) / (0.14 if style == "passe" else 0.25)) ** 2 + ((pitch - pitch_tgt) / (0.16 if style == "passe" else 0.28)) ** 2)
    )

    ang_vel_b = asset.data.root_link_ang_vel_b
    calm = torch.exp(-(torch.sum(ang_vel_b ** 2, dim=-1) / 0.25))
    hold_calm = torch.where(k_max > 0.70, calm, torch.ones_like(calm))

    active = 1.0 - rest_gate
    if style == "passe":
        reward = active * (
            0.30 * fr_z_score
            + 0.18 * fr_reach_score
            + 0.30 * pose_score
            + 0.14 * trunk_score
            + 0.08 * hold_calm
        )
    else:
        arab_prog = 0.5 * fr_z_score + 0.5 * fr_reach_score
        reward = active * (
            0.28 * fr_z_score
            + 0.24 * fr_reach_score
            + 0.18 * (fr_z_score * fr_reach_score)
            + (0.18 * pose_score + 0.08 * trunk_score + 0.04 * hold_calm) * (0.25 + 0.75 * arab_prog)
        )

    hold_mask = k_max > 0.70
    hm = hold_mask if torch.any(hold_mask) else torch.ones_like(hold_mask)
    log = env.extras.setdefault("log", {})
    log["Metrics/pivot_hold_free_z_mm"] = torch.mean(fr_z[hm] * 1000.0)
    log["Metrics/pivot_hold_reach_mm"] = torch.mean(fr_fwd[hm] * 1000.0)
    return torch.nan_to_num(reward, nan=0.0)


def pivot_stance_support_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = 0.115,
    apex_z: float = 0.128,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward solid alternating stance support AND centered double-support transfer breaths before phi=0.685."""
    asset = env.scene[asset_cfg.name]
    phase, k_l, k_r, _, _, _, rest_gate = _pivot_phase_and_sched(env)
    sensor = env.scene[sensor_name]
    found = sensor.data.found > 0
    st_idx, _, bi, _ = _pivot_stance_free_indices(k_l, k_r, env)
    st_contact = found[bi, st_idx].float()
    both_contact = (found[:, 0] & found[:, 1]).float()

    k_max = torch.maximum(k_l, k_r)
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    z_tgt = stand_z + (apex_z - stand_z) * k_max
    z_score = torch.exp(-(((z - z_tgt) / 0.016) ** 2))

    proj_g = asset.data.projected_gravity_b
    tilt = torch.acos((-proj_g[:, 2]).clamp(-1.0, 1.0))
    ds_upright = both_contact * (0.5 + 0.5 * torch.exp(-((tilt / 0.25) ** 2)))

    support = torch.where(k_max > 0.15, st_contact, ds_upright)
    height_cnt = torch.where(k_max > 0.15, st_contact, both_contact)
    return torch.nan_to_num((1.0 - rest_gate) * (0.55 * support + 0.45 * z_score * height_cnt), nan=0.0)


def pivot_stand_rest_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    stand_z: float = 0.115,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward upright HOME_FRAME parallel rest at +90° yaw during phi >= 0.64."""
    asset = env.scene[asset_cfg.name]
    phase, _, _, _, _, _, rest_gate = _pivot_phase_and_sched(env)
    _, spawn_yaw = _pivot_update_spawn_ref(env, asset)

    proj_g = asset.data.projected_gravity_b
    tilt = torch.acos((-proj_g[:, 2]).clamp(-1.0, 1.0))
    upright = 0.5 * torch.exp(-((tilt / 0.45) ** 2)) + 0.5 * torch.exp(-((tilt / 0.12) ** 2))

    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    z_score = torch.exp(-(((z - stand_z) / 0.020) ** 2))

    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    j_err = jp - jp_def
    pose_score = (
        0.5 * torch.exp(-((j_err / 0.55) ** 2)).mean(dim=-1)
        + 0.5 * torch.exp(-((j_err / 0.15) ** 2)).mean(dim=-1)
    )

    site_ids = _pivot_site_ids(env, asset)
    feet_pos_w = asset.data.site_pos_w[:, site_ids, :]
    fwd_xy = _back_kick_trunk_fwd_xy(asset.data.root_link_quat_w)
    stagger = ((feet_pos_w[:, 0, :2] - feet_pos_w[:, 1, :2]) * fwd_xy).sum(dim=-1).abs()
    align = torch.exp(-((stagger / 0.025) ** 2))

    n_steps = _pivot_n_steps(env)
    target_yaw = float(n_steps) * _PIVOT_HY_MAX
    cur_yaw = torch.atan2(fwd_xy[:, 1], fwd_xy[:, 0])
    yaw_err = torch.atan2(
        torch.sin(cur_yaw - (spawn_yaw + target_yaw)),
        torch.cos(cur_yaw - (spawn_yaw + target_yaw)),
    )
    yaw_score = 0.5 * torch.exp(-((yaw_err / 0.45) ** 2)) + 0.5 * torch.exp(-((yaw_err / 0.14) ** 2))

    sensor = env.scene[sensor_name]
    both_grounded = (sensor.data.found > 0).all(dim=-1).float()

    lin_vel = asset.data.root_link_lin_vel_w
    ang_vel = asset.data.root_link_ang_vel_b
    calm = torch.exp(-(torch.sum(lin_vel ** 2, dim=-1) / 0.04 + torch.sum(ang_vel ** 2, dim=-1) / 0.25))

    reward = rest_gate * (
        0.16 * upright
        + 0.16 * pose_score
        + 0.18 * yaw_score
        + 0.12 * both_grounded
        + 0.08 * align
        + 0.22 * z_score * both_grounded
        + 0.08 * calm * both_grounded
    )

    rm = phase >= (0.64 if n_steps == 8 else 0.69)
    rm = rm if torch.any(rm) else torch.ones_like(rm)
    log = env.extras.setdefault("log", {})
    log["Metrics/pivot_rest_z_mm"] = torch.mean(z[rm] * 1000.0)
    log["Metrics/pivot_rest_tilt_deg"] = torch.mean(torch.rad2deg(tilt[rm]))
    log["Metrics/pivot_rest_stagger_mm"] = torch.mean(stagger[rm] * 1000.0)
    return torch.nan_to_num(reward, nan=0.0)


def pivot_free_foot_down_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_free_z: float = 0.022,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing free-foot contact or low height during single-leg pivot hold."""
    asset = env.scene[asset_cfg.name]
    _, k_l, k_r, _, _, _, _ = _pivot_phase_and_sched(env)
    site_ids = _pivot_site_ids(env, asset)
    z_feet = asset.data.site_pos_w[:, site_ids, 2] - env.scene.terrain.env_origins[:, 2:3]
    st_idx, fr_idx, bi, _ = _pivot_stance_free_indices(k_l, k_r, env)
    del st_idx
    fr_z = z_feet[bi, fr_idx]

    sensor = env.scene[sensor_name]
    fr_contact = (sensor.data.found[bi, fr_idx] > 0).float()
    k_max = torch.maximum(k_l, k_r)
    win = (k_max > 0.80).float() * k_max
    low_pen = (min_free_z - fr_z).clamp(min=0.0) / max(min_free_z, 1e-4)
    return torch.nan_to_num(win * (fr_contact + 1.5 * low_pen), nan=0.0)


def pivot_stance_hop_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing stance foot hopping or lifting during single-leg sweeps."""
    asset = env.scene[asset_cfg.name]
    _, k_l, k_r, _, _, _, _ = _pivot_phase_and_sched(env)
    site_ids = _pivot_site_ids(env, asset)
    z_feet = asset.data.site_pos_w[:, site_ids, 2] - env.scene.terrain.env_origins[:, 2:3]
    st_idx, _, bi, _ = _pivot_stance_free_indices(k_l, k_r, env)
    st_z = z_feet[bi, st_idx]

    sensor = env.scene[sensor_name]
    st_air = (sensor.data.found[bi, st_idx] == 0).float()
    excess_z = (st_z - 0.010).clamp(min=0.0) / 0.015
    k_max = torch.maximum(k_l, k_r)
    active = (k_max > 0.25).float()
    return torch.nan_to_num(active * (st_air + 1.5 * excess_z), nan=0.0)


def pivot_stance_slip_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing stance-foot XY sliding and world yaw twist on the floor."""
    asset = env.scene[asset_cfg.name]
    _, k_l, k_r, _, _, _, _ = _pivot_phase_and_sched(env)
    site_ids = _pivot_site_ids(env, asset)
    st_idx, _, bi, _ = _pivot_stance_free_indices(k_l, k_r, env)

    v_xy = torch.linalg.norm(asset.data.site_lin_vel_w[:, site_ids, :2][bi, st_idx], dim=-1)
    wz_foot = asset.data.site_ang_vel_w[:, site_ids, 2][bi, st_idx].abs()

    sensor = env.scene[sensor_name]
    st_cnt = (sensor.data.found[bi, st_idx] > 0).float()
    k_max = torch.maximum(k_l, k_r)
    active = (k_max > 0.20).float() * st_cnt

    slip_cost = ((v_xy - 0.015).clamp(min=0.0) / 0.05).clamp(max=4.0) + 0.8 * ((wz_foot - 0.15).clamp(min=0.0) / 0.30).clamp(max=4.0)
    log = env.extras.setdefault("log", {})
    hm = k_max > 0.60
    hm = hm if torch.any(hm) else torch.ones_like(hm)
    log["Metrics/pivot_stance_vxy_mm_s"] = torch.mean(v_xy[hm] * 1000.0)
    log["Metrics/pivot_stance_wz_deg_s"] = torch.mean(torch.rad2deg(wz_foot[hm]))
    return torch.nan_to_num(active * slip_cost, nan=0.0)


def pivot_stay_in_place_penalty(
    env: ManagerBasedRlEnv,
    max_drift: float = 0.025,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing trunk XY drift beyond max_drift from spawn XY."""
    asset = env.scene[asset_cfg.name]
    spawn_xy, _ = _pivot_update_spawn_ref(env, asset)
    drift = torch.linalg.norm(asset.data.root_link_pos_w[:, :2] - spawn_xy, dim=-1)
    return torch.nan_to_num((drift - max_drift).clamp(min=0.0) / 0.03, nan=0.0)


def pivot_rest_airborne_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing airborne feet, tilted trunk, or crouching low in rest."""
    asset = env.scene[asset_cfg.name]
    phase, _, _, _, _, _, _ = _pivot_phase_and_sched(env)
    gate_start = 0.61 if _pivot_n_steps(env) == 8 else 0.67
    gate = ((phase - gate_start) / 0.04).clamp(0.0, 1.0)
    sensor = env.scene[sensor_name]
    any_air = (~(sensor.data.found > 0).all(dim=-1)).float()
    tilt = torch.acos((-asset.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
    tilt_ex = (tilt - math.radians(10.0)).clamp(min=0.0) / 0.35
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    low_z = (0.105 - z).clamp(min=0.0) / 0.02
    return torch.nan_to_num(gate * (any_air + 0.5 * tilt_ex + 2.0 * low_z), nan=0.0)


def pivot_rest_feet_flat_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) applying feet_flat_penalty during settled rest."""
    phase, _, _, _, _, _, _ = _pivot_phase_and_sched(env)
    gate_start = 0.62 if _pivot_n_steps(env) == 8 else 0.68
    gate = ((phase - gate_start) / 0.04).clamp(0.0, 1.0)
    return torch.nan_to_num(gate * feet_flat_penalty(env, asset_cfg=asset_cfg), nan=0.0)


def pivot_head_poise_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) keeping head & neck upright and proud near HOME_FRAME without drooping."""
    asset = env.scene[asset_cfg.name]
    jp = _servo_joint_pos(env, asset)
    jp_def = _servo_default_joint_pos(env, asset)
    jv = asset.data.joint_vel[:, _servo_joint_ids(env, asset)]
    pos_err = torch.sum((jp[:, 5:9] - jp_def[:, 5:9]) ** 2, dim=-1)
    droop = (-0.18 - jp[:, 5]).clamp(min=0.0) ** 2
    head_drop = (jp[:, 6] - 0.58).clamp(min=0.0) ** 2
    vel_err = 0.03 * torch.sum(jv[:, 5:9] ** 2, dim=-1)
    log = env.extras.setdefault("log", {})
    log["Metrics/pivot_neck_pitch_min_deg"] = torch.rad2deg(torch.min(jp[:, 5]))
    log["Metrics/pivot_neck_pitch_mean_deg"] = torch.rad2deg(torch.mean(jp[:, 5]))
    log["Metrics/pivot_head_pitch_max_deg"] = torch.rad2deg(torch.max(jp[:, 6]))
    return torch.nan_to_num(pos_err + 4.0 * droop + 4.0 * head_drop + vel_err, nan=0.0)


def pivot_trunk_roll_penalty(
    env: ManagerBasedRlEnv,
    max_roll_deg: float = 8.0,
    max_pitch_deg: float = 8.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost (>= 0) penalizing excessive lateral roll or sagittal pitch waddle during upright pivot turns."""
    asset = env.scene[asset_cfg.name]
    roll, pitch = _back_kick_trunk_rp(asset.data.root_link_quat_w)
    r_lim = math.radians(max_roll_deg)
    p_lim = math.radians(max_pitch_deg)
    roll_ex = (roll.abs() - r_lim).clamp(min=0.0) / r_lim
    pitch_ex = (pitch.abs() - p_lim).clamp(min=0.0) / p_lim
    log = env.extras.setdefault("log", {})
    log["Metrics/pivot_max_abs_roll_deg"] = torch.rad2deg(torch.max(roll.abs()))
    log["Metrics/pivot_mean_abs_roll_deg"] = torch.rad2deg(torch.mean(roll.abs()))
    return torch.nan_to_num(roll_ex ** 2 + 0.5 * (pitch_ex ** 2) + 0.3 * roll_ex, nan=0.0)
