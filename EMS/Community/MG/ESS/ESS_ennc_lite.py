from __future__ import annotations

import json
import os
from typing import Tuple

import numpy as np

from .ESS import ESS


class ESS_ennc_lite(ESS):
    """
    ENNC-lite ESS backend.

    It approximates ENNC voltage behavior with a fast lookup table V = f(SoE, I, T),
    exported offline from ENNC weights. Runtime is NumPy-only for GA compatibility.
    """

    def __init__(
        self,
        model,
        Q,
        p_S_max,
        a,
        b,
        B,
        eta,
        SoE_0,
        V_n,
        SoE_min,
        SoE_max,
        Q_n,
        ennc_lite_model=None,
        temp_c=25.0,
        min_voltage_v=2.5,
        max_voltage_v=5.0,
        fallback_to_nominal_voltage=True,
    ):
        super().__init__(model, Q, p_S_max, a, b, B, eta, SoE_0, V_n, SoE_min, SoE_max, Q_n)
        if not ennc_lite_model:
            raise ValueError("[*CIPAR*] 'ennc_lite_model' path is required for model='ennc_lite'.")

        self.ennc_lite_model = self._resolve_path(ennc_lite_model)
        self.temp_c = float(temp_c)
        self.min_voltage_v = float(min_voltage_v)
        self.max_voltage_v = float(max_voltage_v)
        self.fallback_to_nominal_voltage = bool(fallback_to_nominal_voltage)
        self._last_v = float(V_n)

        self.soc_grid = None
        self.i_grid = None
        self.t_grid = None
        self.v_table = None
        self._load_lite_model()

    def _resolve_path(self, path_value: str) -> str:
        if os.path.isabs(path_value):
            return path_value
        here = os.path.abspath(__file__)
        root = os.path.abspath(os.path.join(here, "..", "..", "..", "..", ".."))
        return os.path.abspath(os.path.join(root, path_value))

    def _load_lite_model(self) -> None:
        if not os.path.exists(self.ennc_lite_model):
            raise FileNotFoundError(f"[*CIPAR*] ENNC-lite model file not found: {self.ennc_lite_model}")
        with open(self.ennc_lite_model, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.soc_grid = np.asarray(data["soc_grid"], dtype=np.float32)
        self.i_grid = np.asarray(data["i_grid"], dtype=np.float32)
        self.t_grid = np.asarray(data["temp_grid"], dtype=np.float32)
        self.v_table = np.asarray(data["voltage_table"], dtype=np.float32)

        if self.v_table.ndim != 3:
            raise ValueError("[*CIPAR*] voltage_table must be 3-D: [temp, soc, current].")
        if self.v_table.shape != (len(self.t_grid), len(self.soc_grid), len(self.i_grid)):
            raise ValueError("[*CIPAR*] ENNC-lite table shape mismatch with grids.")

    @staticmethod
    def _bracket(grid: np.ndarray, x: float) -> Tuple[int, int, float]:
        if x <= grid[0]:
            return 0, 0, 0.0
        if x >= grid[-1]:
            n = len(grid) - 1
            return n, n, 0.0
        hi = int(np.searchsorted(grid, x))
        lo = hi - 1
        g0 = float(grid[lo])
        g1 = float(grid[hi])
        w = 0.0 if g1 == g0 else (x - g0) / (g1 - g0)
        return lo, hi, float(w)

    def _interp_voltage(self, soc: float, current_a: float, temp_c: float) -> float:
        ti0, ti1, tw = self._bracket(self.t_grid, temp_c)
        si0, si1, sw = self._bracket(self.soc_grid, soc)
        ii0, ii1, iw = self._bracket(self.i_grid, current_a)

        def bi_interp(temp_idx: int) -> float:
            v00 = float(self.v_table[temp_idx, si0, ii0])
            v01 = float(self.v_table[temp_idx, si0, ii1])
            v10 = float(self.v_table[temp_idx, si1, ii0])
            v11 = float(self.v_table[temp_idx, si1, ii1])
            v0 = v00 + iw * (v01 - v00)
            v1 = v10 + iw * (v11 - v10)
            return v0 + sw * (v1 - v0)

        vt0 = bi_interp(ti0)
        vt1 = bi_interp(ti1)
        v = vt0 + tw * (vt1 - vt0)
        return float(np.clip(v, self.min_voltage_v, self.max_voltage_v))

    def _current_from_power(self, p_kw: float) -> float:
        if p_kw == 0:
            return 0.0
        soc = float(np.clip(self.SoE, 0.0, 1.0))
        try:
            i0 = p_kw / max(self._last_v, 1e-6)
            v = self._interp_voltage(soc, i0, self.temp_c)
            self._last_v = v
            return p_kw / max(v, 1e-6)
        except Exception:
            if self.fallback_to_nominal_voltage:
                return p_kw / max(float(self.V_n), 1e-6)
            raise

    def update_SoE_ch(self, p_GL_S, p_GL, delta_t):
        p_eff = p_GL_S * self.eta
        i = self._current_from_power(p_eff)
        en = abs(i * delta_t) / max(float(self.Q_n), 1e-9)
        self.SoE = self.SoE + en
        excess = 0.0
        if self.SoE > self.SoE_max:
            excess_energy = (self.SoE - self.SoE_max) * self.Q
            self.SoE = self.SoE_max
            excess = max(0.0, excess_energy)
        return excess

    def update_SoE_dch(self, p_GL_S, delta_t):
        p_eff = p_GL_S / self.eta
        i = self._current_from_power(p_eff)
        en = abs(i * delta_t) / max(float(self.Q_n), 1e-9)
        self.SoE = self.SoE - en
        lack = 0.0
        if self.SoE < self.SoE_min:
            missing_energy = (self.SoE_min - self.SoE) * self.Q
            self.SoE = self.SoE_min
            lack = max(0.0, missing_energy)
        return lack

    def get_wear_cost(self, SoE_prev, p_S_k, delta_t):
        return super().get_wear_cost(SoE_prev, p_S_k, delta_t)
