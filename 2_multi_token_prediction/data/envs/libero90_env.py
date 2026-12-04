"""LIBERO-90 as a PEAR env suite: the 90 short-horizon tasks of LIBERO-100 that PEAR's env classes leave out.

PEAR's LiberoEnv knows four suites (libero_spatial 220, libero_object 280, libero_goal 300, libero_10 520 native
steps).  The installed LIBERO package registers a fifth benchmark, ``libero_90`` (90 tasks, bddl files and pruned
init states present), which PEAR never names, so LiberoEnv.__init__ rejects it.  These subclasses add the suite and
nothing else; PEAR's classes are unchanged and every other suite behaves exactly as before.

STEP_N_LIBERO_90 is OUR choice, not PEAR's: LIBERO-90 holds the short tasks of LIBERO-100 (LIBERO-10 holds the long
ones), but about a third of its instructions are two-stage ("... and put the bowl on top of it"), so the budget sits
between PEAR's libero_goal (300) and libero_10 (520).  It only bounds an episode; a task that finishes early ends on
its own outcome.

Usage (data generation): --env-class libero90_env.Libero90Env with this directory on PYTHONPATH.
Libero90ReplayEnv is the same suite on PEAR's re-open-and-replay path, for A/B checks.
"""
from __future__ import annotations

from pear.envs.libero.env import LiberoEnv

from persist_libero_env import PersistentLiberoEnv

STEP_N_LIBERO_90 = 400


class Libero90ReplayEnv(LiberoEnv):
    """PEAR's replay-every-call env, with libero_90 added."""

    MAX_STEP_N_BY_SUITE = {**LiberoEnv.MAX_STEP_N_BY_SUITE, "libero_90": STEP_N_LIBERO_90}


class Libero90Env(PersistentLiberoEnv):
    """The persistent-scene env, with libero_90 added."""

    MAX_STEP_N_BY_SUITE = {**PersistentLiberoEnv.MAX_STEP_N_BY_SUITE, "libero_90": STEP_N_LIBERO_90}
