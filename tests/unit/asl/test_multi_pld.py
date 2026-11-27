"""Unit tests for multi-PLD ASL Buxton general kinetic model."""

from __future__ import annotations

import numpy as np

from osipy.asl.quantification.cbf import ASLQuantificationParams, quantify_cbf
from osipy.asl.quantification.multi_pld import (
    MultiPLDParams,
    _buxton_model_pcasl_batch,
    quantify_multi_pld,
)


def _reference_buxton_pcasl(
    plds_s: np.ndarray,
    cbf: float,
    att_s: float,
    m0: float,
    tau_s: float,
    t1b_s: float,
    t1t_s: float,
    alpha: float,
    lam: float,
) -> np.ndarray:
    """Reference pCASL Buxton (1998) Eq. 5 forward model with t = PLD + tau."""
    f = cbf / 6000.0
    t1_app = 1.0 / (1.0 / t1t_s + f / lam)
    m0b = m0 / lam
    t = plds_s + tau_s
    scale = 2.0 * m0b * f * t1_app * alpha * np.exp(-att_s / t1b_s)
    dm = np.zeros_like(plds_s, dtype=float)
    r2 = (t >= att_s) & (t < att_s + tau_s)
    r3 = t >= att_s + tau_s
    dm[r2] = scale * (1.0 - np.exp(-(t[r2] - att_s) / t1_app))
    dm[r3] = (
        scale
        * np.exp(-(t[r3] - tau_s - att_s) / t1_app)
        * (1.0 - np.exp(-tau_s / t1_app))
    )
    return dm


class TestBuxtonMultiPLD:
    """Tests for Buxton general kinetic model in multi-PLD ASL."""

    def test_forward_model_uses_inflow_time_and_partition_coefficient(self) -> None:
        """Forward signal should match Buxton (1998) Eq. 5 across all three regimes."""
        # Include PLDs in all three Buxton regimes for ATT=2.2 s, tau=1.8 s:
        # t = PLD + tau = [2.0, 2.5, 3.5, 4.0, 4.5] vs ATT=2.2, ATT+tau=4.0.
        plds_s = np.array([0.2, 0.7, 1.7, 2.2, 2.7], dtype=float)
        cbf = 60.0
        att_s = 2.2
        m0 = 1000.0
        tau_s = 1.8
        t1b_s = 1.65
        t1t_s = 1.33
        alpha = 0.85
        lam = 0.9

        got = _buxton_model_pcasl_batch(
            plds=plds_s,
            cbf=np.array([cbf]),
            att=np.array([att_s]),
            m0=np.array([m0]),
            tau=tau_s,
            t1_blood=t1b_s,
            t1_tissue=t1t_s,
            alpha=alpha,
            lam=lam,
            xp=np,
        )[:, 0]

        expected = _reference_buxton_pcasl(
            plds_s, cbf, att_s, m0, tau_s, t1b_s, t1t_s, alpha, lam
        )
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-12)
        # First point has t = 2.0 < ATT = 2.2 -> zero; second has ATT <= t < ATT + tau -> positive
        assert got[0] == 0.0
        assert got[1] > 0.0
        # Peak occurs at PLD == ATT (t == ATT + tau)
        assert np.argmax(got) == 3

    def test_single_compartment_limit_matches_single_pld_pcasl(self) -> None:
        """For PLD >= ATT with T1_app -> T1b, Buxton model matches Alsop (2015) single-PLD."""
        pld_ms = 2000.0
        tau_ms = 1800.0
        t1b_ms = 1650.0
        alpha = 0.85
        lam = 0.9
        m0 = 1000.0
        cbf_true = 60.0
        att_s = 1.2

        # With T1_tissue = T1_blood and negligible outflow (high lambda only in t1_app),
        # check direct ratio against single-PLD at small f/lam (f/lam ~ 0.011 vs 1/t1b ~ 0.606).
        # Using a very small CBF makes t1_app == t1_blood to < 0.02%.
        cbf_small = 1.0
        dm = _buxton_model_pcasl_batch(
            plds=np.array([pld_ms / 1000.0]),
            cbf=np.array([cbf_small]),
            att=np.array([att_s]),
            m0=np.array([m0]),
            tau=tau_ms / 1000.0,
            t1_blood=t1b_ms / 1000.0,
            t1_tissue=t1b_ms / 1000.0,
            alpha=alpha,
            lam=lam,
            xp=np,
        )[0, 0]

        single_params = ASLQuantificationParams(
            pld=pld_ms,
            label_duration=tau_ms,
            t1_blood=t1b_ms,
            t1_tissue=t1b_ms,
            partition_coefficient=lam,
            labeling_efficiency=alpha,
        )
        res = quantify_cbf(
            delta_m=np.full((2, 2, 1), dm),
            m0=m0,
            params=single_params,
        )
        np.testing.assert_allclose(res.cbf_map.values, cbf_small, rtol=1e-3)
        assert cbf_true > 0

    def test_quantify_multi_pld_recovers_buxton_ground_truth(self) -> None:
        """quantify_multi_pld should recover true CBF and ATT from noiseless Buxton data."""
        plds_ms = np.array([200.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0])
        params = MultiPLDParams(
            plds=plds_ms,
            label_duration=1800.0,
            t1_blood=1650.0,
            t1_tissue=1330.0,
            partition_coefficient=0.9,
            labeling_efficiency=0.85,
        )
        cbf_true = 60.0
        att_true_ms = 1200.0
        m0 = 1000.0

        dm = _reference_buxton_pcasl(
            plds_s=plds_ms / 1000.0,
            cbf=cbf_true,
            att_s=att_true_ms / 1000.0,
            m0=m0,
            tau_s=params.label_duration / 1000.0,
            t1b_s=params.t1_blood / 1000.0,
            t1t_s=params.t1_tissue / 1000.0,
            alpha=params.labeling_efficiency,
            lam=params.partition_coefficient,
        )
        delta_m = np.broadcast_to(dm, (2, 2, 1, len(plds_ms))).copy()

        result = quantify_multi_pld(delta_m=delta_m, m0=m0, params=params)

        np.testing.assert_allclose(result.cbf_map.values, cbf_true, rtol=1e-2)
        np.testing.assert_allclose(result.att_map.values, att_true_ms, rtol=1e-2)
        assert result.r_squared is not None
        assert np.all(result.r_squared > 0.999)
        assert np.all(result.quality_mask)
