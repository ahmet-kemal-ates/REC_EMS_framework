"""
ESS_kan.py -- KAN-based ESS model for the CIPAR Labs REC HEMS framework.

Drop-in replacement for ESS_ennc_lite.py.  Requires one file produced by
KAN_ESS training (training/train.py):
    splines_kan.json    B-spline layers + norm params + OCV polynomial

Runtime dependencies: numpy only (no PyTorch at inference time).

Inference:  [I_norm, SoC, T_norm, dI_norm]  ->  V_norm  ->  V [V]
            using exact B-spline evaluation (zero approximation error).
dI is the current step (I[k] - I[k-1]), tracked internally across calls.

Unit convention (matches ESS_ennc_lite):
    power  : kW
    voltage: V  (cell-level, ~3–5 V)
    current: kW/V  (= p_kW / V_cell; numerically in same range as cell amps)
    Q_n    : same denominator as ennc_lite (pass Q_n explicitly in config)

Interface (same as base ESS class):
    update_SoE_ch(p_GL_S, p_GL, delta_t)   -> excess [kW]
    update_SoE_dch(p_GL_S, delta_t)        -> lack   [kW]
    get_wear_cost(SoE_prev, p_S_k, delta_t) -> C_b_k  [EUR]
"""

import os
import json
import numpy as np

from .ESS import ESS


# ---------------------------------------------------------------------------
# B-spline NumPy evaluation  (mirrors training/kan_model.py exactly)
# ---------------------------------------------------------------------------

def _b_splines_numpy(x, grid, spline_order):
    """
    Cox-de Boor recursion.

    x    : (batch, in_features)
    grid : (in_features, n_knots)
    Returns (batch, in_features, grid_size + spline_order)
    """
    x_e   = x[:, :, np.newaxis]
    bases = ((x_e >= grid[:, :-1]) & (x_e < grid[:, 1:])).astype(np.float32)
    for k in range(1, spline_order + 1):
        d1 = grid[:, k:-1]   - grid[:, :-(k + 1)]
        d2 = grid[:, k + 1:] - grid[:, 1:(-k)]
        d1 = np.where(np.abs(d1) > 1e-8, d1, 1.0)
        d2 = np.where(np.abs(d2) > 1e-8, d2, 1.0)
        bases = (
            (x_e - grid[:, :-(k + 1)]) / d1 * bases[:, :, :-1]
            + (grid[:, k + 1:] - x_e)  / d2 * bases[:, :, 1:]
        )
    return bases


def _eval_splines_numpy(layers_data, x):
    """
    Pure-NumPy forward pass through an exported KAN.

    layers_data : list of dicts from export_splines()
    x           : (batch, in_features) float32
    Returns     : (batch, out_features) float32
    """
    for ld in layers_data:
        grid  = np.array(ld["grid"],                 dtype=np.float32)
        ssw   = np.array(ld["scaled_spline_weight"], dtype=np.float32)
        bw    = np.array(ld["base_weight"],          dtype=np.float32)
        order = int(ld["spline_order"])

        silu     = x / (1.0 + np.exp(-x.astype(np.float64))).astype(np.float32)
        base_out = silu @ bw.T

        B, F       = x.shape
        bases_flat = _b_splines_numpy(x, grid, order).reshape(B, -1)
        ssw_flat   = ssw.reshape(ssw.shape[0], -1)
        spline_out = bases_flat @ ssw_flat.T

        x = base_out + spline_out
    return x


# ---------------------------------------------------------------------------
# ESS_kan
# ---------------------------------------------------------------------------

class ESS_kan(ESS):
    """
    KAN-based ESS model.  Uses exact B-spline inference from splines_kan.json.

    The model takes 4 inputs: [I_norm, SoC, T_norm, dI_norm].
    Current (I) is in kW/V units matching the ennc_lite convention:
        I = p_kW / V_cell
    dI is the current step (I[k] - I[k-1]), tracked internally so the EMS
    interface remains unchanged.

    Parameters
    ----------
    splines_dir : str
        Directory containing splines_kan.json.  Defaults to the KAN/
        folder at the framework root (two levels above EMS/).
    temp_c : float
        Fixed cell temperature [degC] used at inference time (default 25).
    All other parameters are forwarded to the ESS base class.
    """

    def __init__(self, model="KAN", Q=5.0, p_S_max=7.0,
                 a=694.0, b=0.795, B=0.0, eta=0.98,
                 SoE_0=0.5, V_n=3.6, SoE_min=0.15, SoE_max=0.95,
                 Q_n=None, splines_dir=None, temp_c=25.0):

        if Q_n is None:
            Q_n = (Q * 1e3) / V_n   # Ah — only used if not set in config

        super().__init__(model, Q, p_S_max, a, b, B, eta,
                         SoE_0, V_n, SoE_min, SoE_max, Q_n)

        self.temp_c = float(temp_c)

        # ── Resolve splines path ───────────────────────────────────────────
        if splines_dir is None:
            # Default: <framework_root>/KAN/splines_kan.json
            here = os.path.abspath(__file__)
            # ESS_kan.py is at EMS/Community/MG/ESS/ -> go up 4 levels
            framework_root = os.path.abspath(
                os.path.join(here, "..", "..", "..", "..", "..")
            )
            splines_dir = os.path.join(framework_root, "KAN")

        splines_path = os.path.join(splines_dir, "splines_kan.json")
        if not os.path.exists(splines_path):
            raise FileNotFoundError(
                f"[*CIPAR*] KAN splines file not found: {splines_path}"
            )

        with open(splines_path, "r") as f:
            data = json.load(f)

        self._layers    = data["layers"]
        norm            = data["norm"]
        self._norm      = norm
        self._ocv_coefs = np.array(data["ocv_coefs"], dtype=np.float64)

        # Normalisation shorthands
        self._V_min     = float(norm["V_min"])
        self._V_max     = float(norm["V_max"])
        self._I_abs_max = float(norm["I_abs_max"])
        self._T_min     = float(norm["T_min"])
        self._T_max     = float(norm["T_max"])

        # Stateful: track previous current (kW/V) for dI computation
        self._I_prev = 0.0
        # Last known voltage for warm-start (cell-level, V)
        self._last_v = float(V_n) if V_n < 10.0 else self._V_min + 0.5 * (self._V_max - self._V_min)

    # ── Internal helpers ───────────────────────────────────────────────────

    def _ocv(self, soc):
        """OCV-SoC polynomial estimate [V]."""
        return float(np.polyval(self._ocv_coefs, np.clip(soc, 0.0, 1.0)))

    def _predict_V(self, I, soc, T_C=25.0):
        """
        Predict terminal voltage [V] from inputs.

        Parameters
        ----------
        I    : float  current in kW/V units (= p_kW / V_cell), positive = discharge
        soc  : float  state-of-charge [0, 1]
        T_C  : float  temperature [degC]
        """
        I_abs_max = self._I_abs_max + 1e-15

        I_n  = np.float32(I / I_abs_max)
        S_n  = np.float32(np.clip(soc, 0.0, 1.0))
        T_n  = np.float32(
            (T_C - self._T_min) / (self._T_max - self._T_min + 1e-15)
        )
        dI_n = np.float32((I - self._I_prev) / I_abs_max)

        x    = np.array([[I_n, S_n, T_n, dI_n]], dtype=np.float32)
        V_n  = float(_eval_splines_numpy(self._layers, x)[0, 0])
        V    = V_n * (self._V_max - self._V_min) + self._V_min
        return float(np.clip(V, self._V_min, self._V_max))

    def _current_from_power(self, p_kw):
        """
        Compute current [kW/V] from power [kW].

        Uses KAN-predicted voltage (same convention as ESS_ennc_lite:
            i = p_kW / V_cell,  en = i * delta_t / Q_n).
        Updates the internal previous-current state.
        """
        if p_kw == 0:
            self._I_prev = 0.0
            return 0.0

        soc = float(np.clip(self.SoE, 0.0, 1.0))

        # Warm-start: use last known voltage or OCV
        V_warm = self._last_v
        if abs(V_warm) < 0.1:
            V_warm = self._ocv(soc)
        if abs(V_warm) < 0.1:
            V_warm = self._V_min + 0.5 * (self._V_max - self._V_min)

        I_est = p_kw / max(V_warm, 1e-6)

        try:
            V_kan = self._predict_V(I_est, soc, self.temp_c)
            if abs(V_kan) > 0.1:
                self._last_v = V_kan
                I_est = p_kw / V_kan
        except Exception:
            pass

        self._I_prev = I_est
        return I_est

    # ── ESS interface ──────────────────────────────────────────────────────

    def update_SoE_ch(self, p_GL_S, p_GL, delta_t):
        """
        Charging update.

        Parameters
        ----------
        p_GL_S  : float  scheduled charge power (positive, [kW])
        p_GL    : float  available grid/local power [kW]
        delta_t : float  time step [h]

        Returns
        -------
        excess  : float  power that could not be stored [kW]
        """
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
        """
        Discharging update.

        Parameters
        ----------
        p_GL_S  : float  scheduled discharge power (positive, [kW])
        delta_t : float  time step [h]

        Returns
        -------
        lack    : float  power deficit [kW]
        """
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
        """Battery wear cost — delegates to base ESS (same formula as ennc_lite)."""
        return super().get_wear_cost(SoE_prev, p_S_k, delta_t)
