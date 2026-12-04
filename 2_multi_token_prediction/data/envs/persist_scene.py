"""Keeping a LIBERO episode's MuJoCo scene open between calls, as a mixin over any of PEAR's LIBERO env classes.

Builds on PEAR (https://github.com/mit-han-lab/pear, Apache License 2.0): `rollout` below follows the structure of
PEAR's LiberoEnv.rollout (pear/envs/libero/env.py at d604856a) and calls PEAR's own scene, controller and observation
helpers; what it changes is that the scene is kept open between calls instead of re-opened and replayed.

PEAR's LiberoEnv/LiberoProEnv.rollout re-opens the scene every call, replays the whole native-action history from the
initial state unrendered, carries out the new action and closes the scene again: per round ~2.8 s of scene
construction plus ~0.0115 s per replayed step (11-20 measurement), and the replay grows with the episode, so one
episode costs O(T^2) physics where O(T) is needed.

This mixin keeps the scene of the episode it served last.  A call whose ``history`` equals the native actions the
instance has executed so far (same length, bitwise equal) continues from the live scene: no re-open, no replay.  Any
other call (first call, another episode in between, a mismatched history) falls back to the original path, so the
results stay correct whatever the caller does.  Whether the live scene equals the replayed one bit for bit (MuJoCo
determinism) is what sim_persist_check.py measures; nothing here assumes it.

v2 (11-20): the per-round frame render (_get_observations(force_update=True)) is side-effect free here.  In robosuite
a forced update advances every observable's sampling clock (_time_since_last_sample, _sampled, _current_delay) and
rewrites the obs cache, so after it the live scene's later proprioception -- and so the controller's native actions --
differ from a fresh replay (v1 diverged from the second action on).  Here the observables' sampling state, the obs
cache, numpy's global RNG and the MuJoCo data are saved before the render and restored after it, and the controller
is handed the observation of the last executed step (as the replay path hands it), not the rendered one.

v3 (11-23): split out of persist_libero_env.py so LIBERO-PRO can use it too.  Two things differ per family and are
therefore NOT hard-coded here:
  * the MotionController class -- each family has its own module (pear.envs.libero.controller vs
    pear.envs.libero_pro.controller); a concrete class names it in _CONTROLLER;
  * the instruction -- LiberoProEnv._instruction() reads the bddl file for the `lan` and `task` perturbations, whose
    whole point is that the instruction changed, while LiberoEnv takes it from the benchmark.  _instruction_text()
    below calls the family's _instruction() when it has one, so a Pro episode cannot silently carry the unperturbed
    text (it would look completely normal and be wrong).
Both families mirror left/right the same way, which is why that part stays here.
"""
from __future__ import annotations

import copy
import re
from typing import Any

import numpy as np
from PIL import Image

from pear.sim.schemas import EnvResult


class PersistentSceneMixin:
    """Mix in BEFORE the env class: ``class X(PersistentSceneMixin, LiberoEnv)``.  Set _CONTROLLER."""

    _CONTROLLER: Any = None        # the family's MotionController, set by the concrete class
    _live: "PersistentSceneMixin | None" = None   # the one instance of this PROCESS whose scene is open

    def __init__(self, *args, **kwargs) -> None:
        # the families' signatures differ (LiberoEnv takes suite/task/trial, LiberoProEnv also a perturbation)
        super().__init__(*args, **kwargs)
        if self._CONTROLLER is None:
            raise TypeError(f"{type(self).__name__} must set _CONTROLLER to its family's MotionController")
        self._done_actions = np.zeros((0, self.ACTION_DIM), dtype=np.float64)  # executed in the live scene
        self._live_obs: dict | None = None
        self.stats = {"continued": 0, "replayed": 0}

    def _drop(self) -> None:
        self._close_scene()
        self._done_actions = np.zeros((0, self.ACTION_DIM), dtype=np.float64)
        self._live_obs = None
        if PersistentSceneMixin._live is self:
            PersistentSceneMixin._live = None

    def _instruction_text(self) -> str:
        """The family's instruction, mirrored like its own rollout mirrors it."""
        own = getattr(self, "_instruction", None)
        raw = own() if callable(own) else str(self._benchmark().get_task(self.task_id).language)
        return re.sub(r"\b(left|right)\b", lambda match: self.MIRRORED_SIDE_BY_SIDE[match.group(1)], str(raw))

    # the integration state of mjData (what mj_step reads); this mujoco build has no mj_copyData
    _MJ_FIELDS = ("qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos",
                  "mocap_quat", "userdata", "plugin_state")
    _OBS_FIELDS = ("_time_since_last_sample", "_sampled", "_current_delay", "_current_observed_value")

    def _render_side_effect_free(self):
        env = self.scene.env
        saved_obs = {n: {f: copy.deepcopy(getattr(o, f)) for f in self._OBS_FIELDS if hasattr(o, f)}
                     for n, o in env._observables.items()}
        saved_cache = dict(env._obs_cache)
        rng = np.random.get_state()
        d = self.scene.sim.data._data
        state = {f: np.array(getattr(d, f), copy=True) for f in self._MJ_FIELDS}
        t_sim = float(d.time)
        try:
            return env._get_observations(force_update=True)
        finally:
            for f, v in state.items():
                getattr(d, f)[...] = v
            d.time = t_sim
            np.random.set_state(rng)
            env._obs_cache = saved_cache
            for n, o in env._observables.items():
                for f, v in saved_obs[n].items():
                    setattr(o, f, v)

    def rollout(self, history: list[list[float]], action: dict[str, Any] | None) -> EnvResult:
        controller = self._CONTROLLER
        max_step_n = self.MAX_STEP_N_BY_SUITE[self.suite]
        history = np.asarray(history, dtype=np.float64).reshape(-1, self.ACTION_DIM)
        if len(history) > max_step_n:
            raise ValueError(f"{len(history)} history actions exceed the {self.suite} budget of {max_step_n} steps")

        live = PersistentSceneMixin._live
        if live is not None and live is not self:  # one open scene per process: another episode's goes
            live._drop()
        can_continue = (
            self.scene is not None
            and self._live_obs is not None
            and len(history) == len(self._done_actions)
            and np.array_equal(history, self._done_actions)
        )

        try:
            if can_continue:
                observation = self._live_obs
                self.stats["continued"] += 1
            else:
                observation = self._open_scene()
                for native_action in history:
                    observation = self._step(native_action)
                self._done_actions = history.copy()
                self.stats["replayed"] += 1
            PersistentSceneMixin._live = self

            actions: list[list[float]] = []
            rewards: list[float] = []
            outcome = None
            done = len(history) >= max_step_n
            if action is not None and not done:
                with self._no_render():
                    observation, actions, rewards, done, outcome = controller(
                        self.scene, observation, action
                    ).move(max_step_n - len(history))

            result: EnvResult = {
                "images": None,
                "state": controller.state(self.scene, observation),
                "actions": actions,
                "rewards": rewards,
                "done": done,
                "executed": len(actions),
                "outcome": outcome,
                "instruction": self._instruction_text(),
            }
            if not done:
                step_obs = observation               # what the replay path would hand the next controller
                if len(history) or actions:
                    observation = self._render_side_effect_free()
                result["images"] = [
                    Image.fromarray(
                        np.ascontiguousarray(
                            observation[self.OBSERVATION_KEY_BY_CAMERA[camera]][::-1, ::-1], dtype=np.uint8
                        )
                    )
                    for camera in self.CAMERAS
                ]
                if actions:
                    self._done_actions = np.concatenate(
                        [self._done_actions, np.asarray(actions, dtype=np.float64).reshape(-1, self.ACTION_DIM)]
                    )
                self._live_obs = step_obs
            else:
                self._drop()
        except Exception:
            self._drop()
            raise
        result["persist"] = dict(self.stats)
        return result
