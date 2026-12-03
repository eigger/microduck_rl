"""Microduck Arabesque Alternating 90° Adagio Ballet Pivot Turn environment configuration.

Zero-slip, zero-hop 4-step adagio pure-turnout +90° CCW phase contract (``period = 6.0 s``,
``φ ∈ [0.000, 0.660)`` / ``3.96 s``: ``0.672 s`` lift/sweep + ``0.318 s`` breath per step, auto-exit ``φ = 0.70 / 4.20 s``)
with proud upright head poise, stretched-back Arabesque poses, and ``knee_hyperextension limit_rad = 1.02``
matching straight-leg Arabesque anatomy.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

from mjlab_microduck.tasks.microduck_passe_pivot_env_cfg import (
    _make_pivot_rl_cfg,
    make_pivot_env_cfg,
)

ENABLE_SYMMETRY = False


def make_microduck_arabesque_pivot_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create Microduck Arabesque Alternating 90° Adagio Pivot Turn env cfg."""
    del rough
    return make_pivot_env_cfg(style="arabesque", knee_limit_rad=1.02, play=play)


MicroduckArabesquePivotRlCfg = _make_pivot_rl_cfg("arabesque_pivot", "run04_arabesque_pivot_adagio90")
