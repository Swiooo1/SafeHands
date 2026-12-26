"""
Compatibility patch for robosuite 1.5.2 x mujoco 3.10.

Problem: robosuite 1.5.2 controllers call `mj_fullM(m, dst, qM)` with the **old signature**, while mujoco 3.10
changed it to `mj_fullM(m, data, dst)` (2nd argument changed from the sparse mass matrix to MjData). Calling it
directly raises `TypeError: mj_fullM(): incompatible function arguments`.

WARNING, key point: the new mj_fullM computes the dense inertia matrix from the **full (forward-computed) state of
MjData**, **not** just from qM. So "build a temporary MjData and only fill qM" yields an **all-zero matrix** --
the controller `torques = M*(kp*err) + gravity comp` degenerates to gravity compensation only, and the arm
**stays exactly still** (a subtle trap: no error, but the arm does not move).

Correct fix: the patch must use the **real MjData**. Approach:
  1. hook the constructor of robosuite's MjData wrapper and register every real `mujoco.MjData` by `id(raw MjModel)`;
  2. monkeypatch `mujoco.mj_fullM`: on an old-style call, look up the real data and compute with the new signature `mj_fullM(m, data, dst)`.

Idempotent; call apply() after importing robosuite (sim.env does this automatically).
"""
from __future__ import annotations
import mujoco

_PATCHED = False
_REAL_DATA: dict[int, "mujoco.MjData"] = {}        # id(raw MjModel) -> real MjData


def apply() -> None:
    """Apply the patch (idempotent). Must be called once robosuite is importable."""
    global _PATCHED
    if _PATCHED:
        return

    # 1) hook the robosuite MjData wrapper and register the real data
    from robosuite.utils import binding_utils
    orig_init = binding_utils.MjData.__init__

    def init_and_register(self, model):
        orig_init(self, model)
        try:
            _REAL_DATA[id(self._model._model)] = self._data
        except Exception:
            pass
    binding_utils.MjData.__init__ = init_and_register

    # 2) mj_fullM compatibility: old-style (m, dst_ndarray, qM) -> new-style (m, real_data, dst)
    orig_fullM = mujoco.mj_fullM

    def fullM_compat(m, a, b):
        if isinstance(a, mujoco.MjData):           # already a new-style call
            return orig_fullM(m, a, b)
        d = _REAL_DATA.get(id(m))                  # old style: a=dst, b=qM (ignored; recomputed from the real data)
        if d is None:
            raise RuntimeError(
                "mj_compat: no real MjData registered for this model -- make sure apply() ran before creating the robosuite env")
        orig_fullM(m, d, a)                        # real data + new signature, writes into dst=a
    mujoco.mj_fullM = fullM_compat

    _PATCHED = True
