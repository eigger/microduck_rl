"""Regression tests for Mjlab-Moonwalk-Flat-MicroDuck configuration."""

from __future__ import annotations

import math

import pytest
import torch
from mjlab.tasks.registry import list_tasks

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.tasks.mdp import GroundPickPhaseCommandCfg, moonwalk_envelope
from mjlab_microduck.tasks.microduck_moonwalk_env_cfg import (
    ENABLE_SYMMETRY,
    MOONWALK_PERIOD,
    MicroduckMoonwalkRlCfg,
    make_microduck_moonwalk_env_cfg,
)


def test_moonwalk_registered() -> None:
    assert "Mjlab-Moonwalk-Flat-MicroDuck" in list_tasks()


def test_moonwalk_envelope_boundaries() -> None:
    phases = torch.tensor([0.0, 0.06, 0.26, 0.46, 0.54, 0.70, 0.99])
    vals = moonwalk_envelope(phases)
    assert vals[0].item() == pytest.approx(0.0, abs=1e-6)
    assert vals[1].item() == pytest.approx(1.0, abs=1e-6)
    assert vals[2].item() == pytest.approx(1.0, abs=1e-6)
    assert vals[3].item() == pytest.approx(1.0, abs=1e-6)
    assert vals[4].item() == pytest.approx(0.0, abs=1e-6)
    assert vals[5].item() == pytest.approx(0.0, abs=1e-6)
    assert vals[6].item() == pytest.approx(0.0, abs=1e-6)


def test_moonwalk_command_and_symmetry() -> None:
    cfg = make_microduck_moonwalk_env_cfg()
    cmd = cfg.commands["twist"]
    assert isinstance(cmd, GroundPickPhaseCommandCfg)
    assert cmd.period == pytest.approx(MOONWALK_PERIOD)
    assert cmd.randomize_phase is False
    assert ENABLE_SYMMETRY is False
    assert MicroduckMoonwalkRlCfg.experiment_name == "moonwalk"


def test_moonwalk_obs_parity_and_play_split() -> None:
    cfg = make_microduck_moonwalk_env_cfg()
    actor_terms = list(cfg.observations["actor"].terms.keys())
    critic_terms = list(cfg.observations["critic"].terms.keys())
    assert actor_terms == [
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "actions",
        "command",
        "head_command",
        "body_command",
    ]
    assert critic_terms == [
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
    assert cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag == 1
    assert cfg.observations["actor"].terms["joint_vel"].delay_max_lag == 1

    play_cfg = make_microduck_moonwalk_env_cfg(play=True)
    assert play_cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag == 0
    assert play_cfg.observations["actor"].terms["joint_vel"].delay_max_lag == 0
    assert play_cfg.events["ballet_tiptoe_spawn"].params["fraction"] == 0.0


def test_moonwalk_reward_signs_physics_and_terminations() -> None:
    cfg = make_microduck_moonwalk_env_cfg()

    # Positive task rewards
    for name in (
        "moonwalk_pose",
        "moonwalk_gait",
        "moonwalk_backward_vel",
        "moonwalk_smooth_torso",
        "moonwalk_stand_rest",
    ):
        assert cfg.rewards[name].weight > 0.0

    # Standard cost penalties (>= 0, negative weights)
    for name in (
        "moonwalk_stand_still",
        "moonwalk_head_poise",
        "moonwalk_upright",
        "moonwalk_no_hop",
        "moonwalk_high_lift",
        "moonwalk_glide_drag",
        "moonwalk_straight_line",
        "moonwalk_rest_feet_flat",
        "body_ang_vel",
        "angular_momentum",
        "dof_pos_limits",
        "action_rate_l2",
        "neck_action_rate_l2",
        "self_collisions",
        "soft_landing",
        "joint_torques_l2",
    ):
        assert cfg.rewards[name].weight < 0.0

    # Self-negating penalties (<= 0, positive weights); foot_xy_drift must be absent
    assert "foot_xy_drift" not in cfg.rewards
    assert cfg.rewards["knee_hyperextension"].weight > 0.0
    assert cfg.rewards["knee_hyperextension"].params["limit_rad"] == pytest.approx(0.40)

    # Condim=4, BAM delay_min_lag=0, and BAM startup event
    robot = cfg.scene.entities["robot"]
    assert robot.collisions[0].condim[r"^(left|right)_foot_collision$"] == 4
    for act in robot.articulation.actuators:
        if hasattr(act, "delay_min_lag"):
            assert act.delay_min_lag == 0
    assert "expand_bam_friction_fields" in cfg.events
    assert "nan_state" in cfg.terminations
    assert cfg.terminations["fell_over"].params["limit_angle"] == pytest.approx(math.radians(45.0))
