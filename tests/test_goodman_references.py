"""Choice and validation of Goodman noise references."""

import logging

import numpy as np
import pytest

from pyturb._pfile import to_xarray
from pyturb.pfile import load_pfile_phys
from pyturb.profile import ProfileConfig, process_profile
from pyturb.signal import clean_spec

from .test_goodman_detrend import FS, N_FFT, PFILE
from .test_goodman_gradT import VMP_PFILE

SPECTRA = ["S_sh1", "S_sh2", "S_gradT1", "S_gradT2"]


def _process(ds, **kwargs):
    return process_profile(ds.copy(deep=True), ProfileConfig(**kwargs))


@pytest.fixture(scope="module")
def glider():
    return to_xarray(load_pfile_phys(PFILE))


@pytest.fixture(scope="module")
def vmp():
    return to_xarray(load_pfile_phys(VMP_PFILE))


class TestTooFewSegments:
    @pytest.mark.parametrize(
        "n_fft_per_diss, n_refs, usable",
        [(4, 4, True), (2, 2, True), (2, 3, False), (2, 4, False), (1, 1, False)],
    )
    def test_nan_when_references_reach_segment_count(
        self, caplog, n_fft_per_diss, n_refs, usable
    ):
        rng = np.random.default_rng(0)
        n_diss = n_fft_per_diss * N_FFT
        n = 3 * n_diss
        y, refs = rng.normal(size=n), rng.normal(size=(n, n_refs))
        with caplog.at_level(logging.WARNING, logger="pyturb.signal"):
            freq, psd = clean_spec(y, refs, N_FFT, FS, n_diss)
        assert psd.shape[-1] == freq.size
        if usable:
            assert np.all(psd[:, 1:] > 0)
            assert not caplog.text
        else:
            assert np.all(np.isnan(psd))
            assert "FFT segments" in caplog.text

    def test_profile_survives_with_epsilon_flagged(self, glider):
        ds = _process(glider, speed="U_EM", accel_clean=True, diss_len_sec=2.0)
        for i in (1, 2):
            assert np.all(np.isnan(ds[f"eps_{i}"]))
            assert np.all(ds[f"eps_{i}_qc"] >= 4)
        assert np.all(np.isfinite(ds.pressure))
        assert np.all(np.isfinite(ds.S_gradT1))


class TestSlowEMCChannel:
    @pytest.fixture(scope="class")
    def slow_emc(self, glider):
        ds = glider.copy(deep=True)
        ds["EMC_Cur"] = ("t_slow", glider.EMC_Cur.values[::8])
        return ds

    def test_skipped_with_warning(self, slow_emc, caplog):
        with caplog.at_level(logging.WARNING, logger="pyturb.profile"):
            ds = _process(slow_emc, speed="U_EM")
        assert "EMC_Cur" in caplog.text
        uncleaned = _process(slow_emc, speed="U_EM", emc_clean=False)
        for name in SPECTRA:
            np.testing.assert_array_equal(ds[name], uncleaned[name])

    def test_accelerometers_still_used(self, slow_emc):
        ds = _process(slow_emc, speed="U_EM", accel_clean=True)
        accel_only = _process(slow_emc, speed="U_EM", accel_clean=True, emc_clean=False)
        for name in SPECTRA:
            np.testing.assert_array_equal(ds[name], accel_only[name])


class TestMissingReferenceWarnings:
    def test_silent_by_default_without_emc(self, vmp, caplog):
        with caplog.at_level(logging.WARNING, logger="pyturb.profile"):
            _process(vmp)
        assert "Goodman" not in caplog.text

    def test_warns_when_accelerometers_missing(self, glider, caplog):
        with caplog.at_level(logging.WARNING, logger="pyturb.profile"):
            _process(glider.drop_vars(["Ax", "Ay"]), speed="U_EM", accel_clean=True)
        assert "Goodman" in caplog.text and "Ax" in caplog.text

    def test_silent_when_references_present(self, glider, caplog):
        with caplog.at_level(logging.WARNING, logger="pyturb.profile"):
            _process(glider, speed="U_EM", accel_clean=True)
        assert "Goodman" not in caplog.text
