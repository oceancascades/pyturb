"""Goodman cleaning must detrend each FFT segment before windowing it."""

from pathlib import Path

import numpy as np
import pytest
import scipy.signal as sig

from pyturb._pfile import to_xarray
from pyturb.pfile import load_pfile_phys
from pyturb.profile import ProfileConfig, process_profile
from pyturb.signal import clean_spec

FS = 512.0
N_FFT = 512
N_DISS = 2048
STEP = N_DISS - N_FFT // 2

# 60 s from the middle of a glider upcast (~637 dbar, U_EM ~0.25 m/s).
PFILE = Path(__file__).parent / "data" / "RIOT_SL684_0251_cut.p"
EMC_HARMONICS_HZ = (30, 60, 90, 120)


def _n_samples(n_windows: int) -> int:
    return N_DISS + (n_windows - 1) * STEP


def _reference_clean_spec(y, refs, fs, n_fft, n_diss):
    """Goodman cleaning of one channel, one window at a time, from scipy spectra."""
    kw = dict(fs=fs, window="hann", nperseg=n_fft, detrend="linear")
    n_c = refs.shape[1]
    step = n_diss - n_fft // 2
    n_seg = (n_diss - n_fft // 2) // (n_fft // 2)
    bias = 1 / (1 - 1.02 * n_c / n_seg)
    out = []
    for start in range(0, len(y) - n_diss + 1, step):
        yw, rw = y[start : start + n_diss], refs[start : start + n_diss]
        yy = sig.csd(yw, yw, **kw)[1].real
        yc = np.array([sig.csd(rw[:, j], yw, **kw)[1] for j in range(n_c)])
        cc = np.array(
            [
                [sig.csd(rw[:, j], rw[:, i], **kw)[1] for j in range(n_c)]
                for i in range(n_c)
            ]
        )
        coherent = [
            (yc[:, f] @ np.linalg.solve(cc[:, :, f], yc[:, f].conj())).real
            for f in range(len(yy))
        ]
        out.append(bias * (yy - np.array(coherent)))
    return np.maximum(out, 0)


def _red_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    """High-passed red noise, so most variance sits in the lowest FFT bins."""
    red = sig.sosfilt(sig.butter(1, 1.0, fs=FS, output="sos"), rng.normal(size=n))
    return sig.sosfiltfilt(sig.butter(1, 0.5, "high", fs=FS, output="sos"), red)


class TestSynthetic:
    @pytest.fixture
    def signals(self):
        rng = np.random.default_rng(0)
        n = _n_samples(20)
        ref = rng.normal(size=(n, 2))
        y = rng.normal(size=n) + 0.5 * ref[:, 0] - 0.3 * ref[:, 1]
        return y, ref

    @pytest.mark.parametrize("target", ["signal", "reference"])
    @pytest.mark.parametrize("offset, slope", [(100.0, 0.0), (0.0, 10.0), (-5.0, -2.0)])
    def test_unchanged_by_offset_and_linear_drift(self, signals, target, offset, slope):
        y, ref = signals
        line = offset + slope * np.arange(len(y)) / FS
        _, expected = clean_spec(y, ref, N_FFT, FS, N_DISS)
        if target == "signal":
            _, psd = clean_spec(y + line, ref, N_FFT, FS, N_DISS)
        else:
            _, psd = clean_spec(y, ref + line[:, None], N_FFT, FS, N_DISS)
        # The DC bin is numerically zero after detrending.
        np.testing.assert_allclose(psd[:, 1:], expected[:, 1:], rtol=1e-6)

    @pytest.mark.parametrize("n_refs", [1, 2])
    def test_matches_independent_implementation(self, signals, n_refs):
        y, ref = signals
        y = y + _red_noise(np.random.default_rng(1), len(y)) * 20 + 3.0
        ref = ref[:, :n_refs] + 2.0
        _, psd = clean_spec(y, ref, N_FFT, FS, N_DISS)
        expected = _reference_clean_spec(y, ref, FS, N_FFT, N_DISS)
        np.testing.assert_allclose(psd[:, 1:], expected[:, 1:], rtol=1e-8)

    @pytest.mark.parametrize("f_low", [0.7, 1.3, 2.5])
    def test_low_frequency_energy_does_not_leak_into_noise_floor(self, f_low):
        rng = np.random.default_rng(2)
        n = _n_samples(60)
        t = np.arange(n) / FS
        floor = 1e-3
        y = rng.normal(0, floor, n) + np.cos(2 * np.pi * f_low * t)
        freq, psd = clean_spec(y, rng.normal(size=n), N_FFT, FS, N_DISS)
        high = freq > 50
        floor_psd = 2 * floor**2 / FS
        assert psd[:, high].mean() == pytest.approx(floor_psd, rel=0.05)

    def test_recovers_uncontaminated_spectrum_including_lowest_bins(self):
        rng = np.random.default_rng(3)
        n = _n_samples(1000)
        base = _red_noise(rng, n)
        ref = rng.normal(size=n)
        contamination = sig.lfilter([0.02, -0.01], [1.0, -0.5], ref)
        _, psd = clean_spec(base + contamination, ref + 2.0, N_FFT, FS, N_DISS)
        _, truth = sig.welch(base, FS, "hann", N_FFT, detrend="linear")
        ratio = psd.mean(axis=0)[1:] / truth[1:]
        np.testing.assert_allclose(ratio[:5], 1, atol=0.1)
        assert np.median(ratio) == pytest.approx(1, abs=0.02)

    def test_multichannel_matches_single_channel(self, signals):
        y, ref = signals
        both = np.column_stack([y + 4.0, 2 * y[::-1] - 1.0])
        _, psd = clean_spec(both, ref, N_FFT, FS, N_DISS)
        for i in range(2):
            _, single = clean_spec(both[:, i], ref, N_FFT, FS, N_DISS)
            np.testing.assert_allclose(psd[:, i, 1:], single[:, 1:], rtol=1e-8)


@pytest.fixture(scope="module")
def glider():
    return to_xarray(load_pfile_phys(PFILE))


@pytest.fixture(scope="module")
def processed(glider):
    return {
        emc_clean: process_profile(
            glider.copy(deep=True), ProfileConfig(speed="U_EM", emc_clean=emc_clean)
        )
        for emc_clean in (False, True)
    }


class TestRealEMCData:
    def test_segment_is_steady_mid_profile_flight(self, glider):
        assert glider.U_EM.dims == ("t_slow",)
        assert glider.EMC_Cur.dims == ("t_fast",)
        assert 0.22 < glider.U_EM.min() and glider.U_EM.max() < 0.28
        assert np.all(np.diff(glider.P.values[::64]) < 0)
        assert 600 < glider.P.min() and glider.P.max() < 650

    @pytest.mark.parametrize("probe", ["sh1", "sh2"])
    @pytest.mark.parametrize("refs", [("EMC_Cur",), ("Ax", "Ay", "EMC_Cur")])
    def test_matches_independent_implementation(self, glider, probe, refs):
        n = _n_samples(16)
        fs = float(glider.fs_fast)
        y = glider[probe].values[:n].astype(float)
        c = np.column_stack([glider[r].values[:n] for r in refs]).astype(float)
        _, psd = clean_spec(y, c, N_FFT, fs, N_DISS)
        expected = _reference_clean_spec(y, c, fs, N_FFT, N_DISS)
        np.testing.assert_allclose(psd[:, 1:], expected[:, 1:], rtol=1e-6)

    @pytest.mark.parametrize("probe", ["sh1", "sh2"])
    def test_unchanged_by_offset_and_linear_drift(self, glider, probe):
        n = _n_samples(16)
        fs = float(glider.fs_fast)
        y = glider[probe].values[:n].astype(float)
        c = glider.EMC_Cur.values[:n].astype(float)
        line = 1.0 + 0.5 * np.arange(n) / fs
        _, expected = clean_spec(y, c, N_FFT, fs, N_DISS)
        _, psd = clean_spec(y + line, c + line, N_FFT, fs, N_DISS)
        np.testing.assert_allclose(psd[:, 1:], expected[:, 1:], rtol=1e-5)

    @pytest.mark.parametrize("probe", ["sh1", "sh2"])
    def test_removes_emc_harmonics(self, processed, probe):
        freq = processed[True].frequency.values
        raw, clean = (processed[k][f"S_{probe}"].mean("time").values for k in (0, 1))
        for f0 in EMC_HARMONICS_HZ:
            peak = np.argmin(np.abs(freq - f0))
            beside = np.r_[peak - 5 : peak - 2, peak + 3 : peak + 6]
            assert raw[peak] > 5 * np.median(raw[beside])
            assert clean[peak] < 2 * np.median(clean[beside])

    @pytest.mark.parametrize("probe", ["sh1", "sh2"])
    def test_preserves_spectrum_below_emc_harmonics(self, processed, probe):
        freq = processed[True].frequency.values
        raw, clean = (processed[k][f"S_{probe}"].mean("time").values for k in (0, 1))
        band = (freq >= 1) & (freq <= 10)
        np.testing.assert_allclose(clean[band] / raw[band], 1, atol=0.2)

    @pytest.mark.parametrize("probe", [1, 2])
    def test_epsilon_unbiased_by_cleaning(self, processed, probe):
        raw, clean = (processed[k][f"eps_{probe}"].values for k in (0, 1))
        ratio = clean / raw
        assert np.median(ratio) == pytest.approx(1, abs=0.1)
        assert np.mean(np.abs(np.log(ratio)) < np.log(2)) >= 0.9

    def test_epsilon_level_and_quality(self, processed):
        ds = processed[True]
        eps = [np.exp(np.log(ds[f"eps_{i}"]).mean().item()) for i in (1, 2)]
        assert all(3e-9 < e < 1.2e-8 for e in eps)
        assert 0.5 < eps[0] / eps[1] < 2
        for i in (1, 2):
            assert (ds[f"eps_{i}_qc"] == 1).mean() >= 0.8
