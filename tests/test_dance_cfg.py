"""Tests for Microduck Beat Bounce & Head Groove Dance environment configuration."""

import mujoco
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks, load_rl_cfg
from mjlab_microduck.robot.microduck_constants import HOME_FRAME
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_dance_env_cfg import (
    DANCE_PERIOD,
    ENABLE_SYMMETRY,
    make_microduck_dance_env_cfg,
)


def test_dance_task_registered():
    assert "Mjlab-Dance-Flat-MicroDuck" in list_tasks()


def test_dance_groove_signals_boundaries_and_peaks():
    # Key phases over u = clamp(phase / 0.64, 0, 1):
    #   phase=0.00 -> amp=0, bounce=0, sway=0
    #   phase=0.08 -> u=0.125 (beat 1 peak bounce=1, sway=+1)
    #   phase=0.24 -> u=0.375 (beat 2 peak bounce=1, sway=-1)
    #   phase=0.70, 0.95 -> rest (amp=0, bounce=0, sway=0)
    phases = torch.tensor([0.0, 0.08, 0.24, 0.70, 0.95])
    amp, bounce, sway = microduck_mdp.dance_groove_signals(phases)
    assert torch.isclose(amp[0], torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(bounce[0], torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(sway[0], torch.tensor(0.0), atol=1e-5)

    assert torch.isclose(amp[1], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(bounce[1], torch.tensor(1.0), atol=1e-4)
    assert torch.isclose(sway[1], torch.tensor(1.0), atol=1e-4)

    assert torch.isclose(amp[2], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(bounce[2], torch.tensor(1.0), atol=1e-4)
    assert torch.isclose(sway[2], torch.tensor(-1.0), atol=1e-4)

    assert torch.allclose(amp[3:], torch.zeros(2), atol=1e-6)
    assert torch.allclose(bounce[3:], torch.zeros(2), atol=1e-6)
    assert torch.allclose(sway[3:], torch.zeros(2), atol=1e-6)


def test_dance_rewards_and_signs():
    cfg = make_microduck_dance_env_cfg()
    assert cfg.episode_length_s == 4.0
    assert cfg.scene.entities["robot"].init_state == HOME_FRAME

    twist = cfg.commands["twist"]
    assert isinstance(twist, microduck_mdp.GroundPickPhaseCommandCfg)
    assert twist.period == DANCE_PERIOD
    assert twist.randomize_phase is False

    r = cfg.rewards
    assert "upright" not in r, "dance_trunk_bounce handles pitch + roll"

    # Positive task rewards
    for name in (
        "dance_pose_legs",
        "dance_pose_head",
        "dance_trunk_bounce",
        "feet_grounded",
    ):
        assert name in r and r[name].weight > 0

    # Self-negating penalties (return <= 0, positive weight)
    assert "foot_xy_drift" in r
    assert r["foot_xy_drift"].func is microduck_mdp.foot_xy_drift_penalty
    assert r["foot_xy_drift"].weight > 0

    assert "knee_hyperextension" in r
    assert r["knee_hyperextension"].func is microduck_mdp.knee_hyperextension_penalty
    assert r["knee_hyperextension"].weight > 0
    assert r["knee_hyperextension"].params["limit_rad"] == 0.08

    # Standard cost penalties (return >= 0, negative weight)
    for name in (
        "feet_flat",
        "ballet_bow_foot_align",
        "body_ang_vel",
        "angular_momentum",
        "dof_pos_limits",
        "action_rate_l2",
        "neck_action_rate_l2",
        "self_collisions",
        "soft_landing",
        "joint_torques_l2",
    ):
        assert name in r and r[name].weight < 0


def test_dance_condim4_events_and_terminations():
    cfg = make_microduck_dance_env_cfg()
    robot_cfg = cfg.scene.entities["robot"]
    spec = robot_cfg.spec_fn()
    for col in robot_cfg.collisions:
        col.edit_spec(spec)
    model = spec.compile()
    for geom_name in ("left_foot_collision", "right_foot_collision"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        assert gid >= 0
        assert model.geom_condim[gid] == 4
        assert model.geom_friction[gid][1] > 0.0

    for ev_name in ("expand_bam_friction_fields", "foot_friction", "foot_torsional_friction", "ballet_tiptoe_spawn"):
        assert ev_name in cfg.events
    assert cfg.events["expand_bam_friction_fields"].mode == "startup"
    assert cfg.events["foot_torsional_friction"].params["axes"] == [1]

    for term in ("time_out", "nan_state", "fell_over", "fell_down"):
        assert term in cfg.terminations
    assert cfg.terminations["nan_state"].params["sensor_names"] == ("feet_ground_contact",)


def test_dance_symmetry_disabled_and_obs_parity():
    assert ENABLE_SYMMETRY is False
    rl_cfg = load_rl_cfg("Mjlab-Dance-Flat-MicroDuck")
    assert getattr(rl_cfg.algorithm, "symmetry_cfg", None) is None

    cfg = make_microduck_dance_env_cfg()
    actor_terms = cfg.observations["actor"].terms
    assert list(actor_terms.keys()) == [
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "actions",
        "command",
        "head_command",
        "body_command",
    ]
    assert actor_terms["head_command"].params["dim"] == 4
    assert actor_terms["body_command"].params["dim"] == 6
    assert list(cfg.observations["critic"].terms.keys()) == [
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "actions",
        "command",
        "foot_air_time",
        "foot_contact",
        "foot_contact_forces",
        "head_command",
        "body_command",
    ]
