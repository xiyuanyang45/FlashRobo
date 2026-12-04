"""LiberoEnv that keeps the episode's MuJoCo scene open between calls (opt-in; PEAR's LiberoEnv is unchanged).

The mechanism, the measurements and the robosuite pitfall it had to work around all live in persist_scene.py; this
module is only the LIBERO binding of it.  Measured against the replay path: bit-exact over 24 episodes /
368 rounds (sim_persist_check.py) and 1699.6 -> 1963.5 tok/GPU/s of rollout generation at concurrency 15.

Usage: put this directory on PYTHONPATH and name ``persist_libero_env.PersistentLiberoEnv`` as the env class.
Libero90Env in libero90_env.py is this class plus the libero_90 suite.
"""
from __future__ import annotations

from pear.envs.libero.controller import MotionController
from pear.envs.libero.env import LiberoEnv

from persist_scene import PersistentSceneMixin


class PersistentLiberoEnv(PersistentSceneMixin, LiberoEnv):
    _CONTROLLER = MotionController
