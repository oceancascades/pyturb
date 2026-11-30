"""Uncleaned spectra are detrended before windowing."""

import numpy as np
import pytest
import scipy.signal as sig

from pyturb._pfile import to_xarray
from pyturb.pfile import load_pfile_phys
from pyturb.signal import clean_spec, window_psd
from pyturb.temperature import estimate_chi, kraichnan_spectrum

from .test_goodman_detrend import FS, N_DISS, N_FFT, PFILE, STEP, _n_samples


def _reference_psd(y, fs):
    return np.array(
        [
            sig.welch(y[i : i + N_DISS], fs, "hann", N_FFT, detrend="linear")[1]
            for i in range(0, len(y) - N_DISS + 1, STEP)
        ]
    )


@pytest.fixture(scope="module")
def glider():
    return to_xarray(load_pfile_phys(PFILE))


class TestSynthetic:
    @pytest.fixture
    def noise(self):
        return np.random.default_rng(0).normal(size=_n_samples(20))

    @pytest.mark.parametrize("offset, slope", [(100.0, 0.0), (0.0, 10.0), (-5.0, -2.0)])
    def test_unchanged_by_offset_and_linear_drift(self, noise, offset, slope):
        line = offset + slope * np.arange(len(noise)) / FS
        _, expected = window_psd(noise, FS, N_FFT, N_DISS)
        _, psd = window_psd(noise + line, FS, N_FFT, N_DISS)
        np.testing.assert_allclose(psd[:, 1:], expected[:, 1:], rtol=1e-6)

    def test_matches_scipy_welch(self, noise):
        y = noise + 3 + np.arange(len(noise)) / FS
        _, psd = window_psd(y, FS, N_FFT, N_DISS)
        np.testing.assert_allclose(psd[:, 1:], _reference_psd(y, FS)[:, 1:], rtol=1e-8)

    def test_matches_clean_spec_with_unrelated_reference(self):
        rng = np.random.default_rng(1)
        n = _n_samples(1000)
        y = sig.lfilter([1], [1, -0.99], rng.normal(size=n)) + 5
        _, uncleaned = window_psd(y, FS, N_FFT, N_DISS)
        _, cleaned = clean_spec(y, rng.normal(size=n), N_FFT, FS, N_DISS)
        ratio = (cleaned.mean(axis=0) / uncleaned.mean(axis=0))[1:]
        np.testing.assert_allclose(ratio, 1, atol=0.05)

    def test_input_not_modified(self, noise):
        before = noise.copy()
        window_psd(noise, FS, N_FFT, N_DISS)
        np.testing.assert_array_equal(noise, before)

    @pytest.mark.parametrize("W", [0.25, 0.6])
    @pytest.mark.parametrize("mean_gradient", [0.0, 1.0, 3.0])
    def test_chi_recovered_with_background_gradient(self, W, mean_gradient):
        chi, eps = 1e-8, 1e-8
        rng = np.random.default_rng(2)
        n = _n_samples(60)
        freq = np.fft.rfftfreq(n, 1 / FS)
        psd = np.zeros_like(freq)
        psd[1:] = kraichnan_spectrum(freq[1:] / W, chi, eps) / W
        phases = rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size)
        y = np.fft.irfft(np.sqrt(psd * FS * n / 4) * phases, n)
        y = y + mean_gradient * y.std()
        f, spectra = window_psd(y, FS, N_FFT, N_DISS)
        estimates = [estimate_chi(f, P, W=W, eps=eps)[0] for P in spectra]
        assert np.median(estimates) == pytest.approx(chi, rel=0.1)


class TestRealData:
    @pytest.mark.parametrize("var", ["sh1", "sh2", "gradT1", "gradT2"])
    def test_matches_scipy_welch(self, glider, var):
        fs = float(glider.fs_fast)
        y = glider[var].values[: _n_samples(16)]
        _, psd = window_psd(y, fs, N_FFT, N_DISS)
        expected = _reference_psd(y.astype(float), fs)
        np.testing.assert_allclose(psd[:, 1:], expected[:, 1:], rtol=1e-6)

    @pytest.mark.parametrize("var", ["gradT1", "gradT2"])
    def test_unchanged_by_mean_gradient(self, glider, var):
        fs = float(glider.fs_fast)
        y = glider[var].values[: _n_samples(16)].astype(float)
        _, expected = window_psd(y, fs, N_FFT, N_DISS)
        _, psd = window_psd(y + 10 * y.std(), fs, N_FFT, N_DISS)
        np.testing.assert_allclose(psd[:, 1:], expected[:, 1:], rtol=1e-6)
