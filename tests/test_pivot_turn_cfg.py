"""Regression tests for Mjlab-PassePivot-Flat-MicroDuck & Mjlab-ArabesquePivot-Flat-MicroDuck."""

import math
import torch
import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks, load_env_cfg

from mjlab_microduck.tasks import mdp as microduck_mdp


def test_pivot_tasks_registered():
    tasks = set(list_tasks())
    assert "Mjlab-PassePivot-Flat-MicroDuck" in tasks
    assert "Mjlab-ArabesquePivot-Flat-MicroDuck" in tasks


def test_pivot_phase_schedule_invariants():
    phases = torch.linspace(0.0, 1.0, 1001)
    k_l, k_r, tgt_dyaw, l_hy, r_hy, rest_gate = microduck_mdp.pivot_phase_schedule(phases)

    # Disjoint single-leg envelopes; zero overlap at all times
    assert float((k_l * k_r).max()) == 0.0
    assert float(k_l.max()) > 0.999
    assert float(k_r.max()) > 0.999

    # Monotonic CCW yaw progression from 0 to pi (+180 deg), then exact pi hold
    assert abs(float(tgt_dyaw[0])) < 1e-6
    diffs = tgt_dyaw[1:] - tgt_dyaw[:-1]
    assert float(diffs.min()) >= -1e-6
    assert abs(float(tgt_dyaw[-1]) - math.pi) < 1e-5
    assert torch.allclose(tgt_dyaw[phases >= 0.60], torch.full_like(tgt_dyaw[phases >= 0.60], math.pi), atol=1e-5)

    # Pure-turnout bounds: l_hy in [0, +22.5 deg], r_hy in [-22.5 deg, 0], both 0 at rest
    max_hy = math.radians(22.5) + 1e-5
    assert float(l_hy.min()) >= -1e-5 and float(l_hy.max()) <= max_hy
    assert float(r_hy.max()) <= 1e-5 and float(r_hy.min()) >= -max_hy
    assert float(l_hy[phases >= 0.60].abs().max()) < 1e-5
    assert float(r_hy[phases >= 0.60].abs().max()) < 1e-5

    # Double-support transfer breath midpoints: even -> V-stance (+22.5/-22.5), odd -> HOME (0/0)
    mid_p = torch.tensor([i * 0.075 + 0.0655 for i in range(7)])
    mkl, mkr, _, mlhy, mrhy, _ = microduck_mdp.pivot_phase_schedule(mid_p)
    assert float(mkl.abs().max()) < 1e-5
    assert float(mkr.abs().max()) < 1e-5
    assert torch.allclose(mlhy[0::2], torch.full((4,), math.radians(22.5)), atol=1e-4)
    assert torch.allclose(mrhy[0::2], torch.full((4,), -math.radians(22.5)), atol=1e-4)
    assert float(mlhy[1::2].abs().max()) < 1e-4
    assert float(mrhy[1::2].abs().max()) < 1e-4

    # Rest gate off at start and 1.0 by phi=0.64
    assert float(rest_gate[0]) == 0.0
    assert float(rest_gate[phases >= 0.64].min()) > 0.999

    # Also verify 4-step adagio +90 deg schedule (ArabesquePivot Run 04)
    k4_l, k4_r, dy4, l4_hy, r4_hy, rg4 = microduck_mdp.pivot_phase_schedule(phases, n_steps=4)
    assert float((k4_l * k4_r).max()) == 0.0
    assert abs(float(dy4[-1]) - 0.5 * math.pi) < 1e-5
    mid4 = torch.tensor([i * 0.165 + 0.1385 for i in range(3)])
    m4l, m4r, _, m4lhy, m4rhy, _ = microduck_mdp.pivot_phase_schedule(mid4, n_steps=4)
    assert float(m4l.abs().max()) < 1e-5 and float(m4r.abs().max()) < 1e-5
    assert torch.allclose(m4lhy[0::2], torch.full((2,), math.radians(22.5)), atol=1e-4)
    assert float(m4lhy[1::2].abs().max()) < 1e-4 and float(m4rhy[1::2].abs().max()) < 1e-4
    assert float(rg4[phases >= 0.69].min()) > 0.999


def test_pivot_cfg_invariants():
    for tid, style, expected_knee_lim, expected_period, expected_nsteps in (
        ("Mjlab-PassePivot-Flat-MicroDuck", "passe", 0.08, 5.0, 8),
        ("Mjlab-ArabesquePivot-Flat-MicroDuck", "arabesque", 1.02, 6.0, 4),
    ):
        cfg = load_env_cfg(tid)
        play_cfg = load_env_cfg(tid, play=True)
        assert cfg.episode_length_s == expected_period
        twist_cmd = cfg.commands["twist"]
        assert twist_cmd.period == expected_period
        assert twist_cmd.n_steps == expected_nsteps
        assert cfg.rewards["pivot_head_poise"].weight <= -4.0
        assert twist_cmd.randomize_phase is False
        assert twist_cmd.mid_spawn_fraction == 0.50
        assert play_cfg.commands["twist"].mid_spawn_fraction == 0.0
        assert cfg.terminations["fell_over"].params["limit_angle"] > math.radians(30.0)

        # BAM & condim=4 invariants
        robot_cfg = cfg.scene.entities["robot"]
        assert robot_cfg.collisions[0].condim[r"^(left|right)_foot_collision$"] == 4
        for act in robot_cfg.articulation.actuators:
            if hasattr(act, "delay_min_lag"):
                assert act.delay_min_lag == 0

        # Style and knee limit check
        assert cfg.rewards["pivot_pose"].params["style"] == style
        assert cfg.rewards["knee_hyperextension"].params["limit_rad"] == expected_knee_lim

        # Verified upright low-lift Passe vs tilted Arabesque stance hip_roll conventions
        assert abs(microduck_mdp._PIVOT_PASSE_L[1]) < 0.15
        assert abs(microduck_mdp._PIVOT_PASSE_R[10]) < 0.15
        assert microduck_mdp._PIVOT_ARAB_L[1] > 0.2
        assert microduck_mdp._PIVOT_ARAB_R[10] < -0.2

        # Observation 61D / 74D parity terms exist
        actor_terms = cfg.observations["actor"].terms
        critic_terms = cfg.observations["critic"].terms
        assert "base_lin_vel" not in actor_terms
        assert "base_lin_vel" in critic_terms
        assert "head_command" in actor_terms and "body_command" in actor_terms
        assert "head_command" in critic_terms and "body_command" in critic_terms


def test_pivot_reward_sign_conventions():
    for tid in ("Mjlab-PassePivot-Flat-MicroDuck", "Mjlab-ArabesquePivot-Flat-MicroDuck"):
        cfg = load_env_cfg(tid)
        for name in ("pivot_yaw_track", "pivot_hip_yaw_track", "pivot_pose", "pivot_stance_support", "pivot_stand_rest"):
            assert cfg.rewards[name].weight > 0.0, f"{name} must be positive"
        for name in (
            "pivot_free_foot_down",
            "pivot_stance_hop",
            "pivot_stance_slip",
            "pivot_stay_in_place",
            "pivot_rest_airborne",
            "pivot_rest_feet_flat",
            "pivot_head_poise",
            "pivot_trunk_roll",
            "body_ang_vel",
            "angular_momentum",
            "dof_pos_limits",
            "action_rate_l2",
            "neck_action_rate_l2",
            "self_collisions",
            "soft_landing",
            "joint_torques_l2",
        ):
            assert cfg.rewards[name].weight < 0.0, f"{name} cost must have negative weight"
        # Self-negating penalty (returns <= 0) must have POSITIVE weight
        assert cfg.rewards["knee_hyperextension"].weight > 0.0
