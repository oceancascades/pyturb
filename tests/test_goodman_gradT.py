"""Temperature gradient spectra are cleaned with the EM current only."""

from pathlib import Path

import numpy as np
import pytest

from pyturb._pfile import to_xarray
from pyturb.pfile import load_pfile_phys
from pyturb.profile import ProfileConfig, process_profile
from pyturb.signal import window_psd

from .test_goodman_detrend import PFILE, _reference_clean_spec

VMP_PFILE = Path(__file__).parent / "data" / "RIOTSHAKE_VMP142_0010_cut.p"
PROBES = ["gradT1", "gradT2"]


def _process(ds, **kwargs):
    return process_profile(ds.copy(deep=True), ProfileConfig(**kwargs))


def _peak_to_side(freq, psd, f0):
    peak = np.argmin(np.abs(freq - f0))
    beside = np.r_[peak - 5 : peak - 2, peak + 3 : peak + 6]
    return psd[peak] / np.median(psd[beside])


class TestSyntheticContamination:
    """Synthetic EM current noise added to VMP data, which has no EM current meter."""

    TONES_HZ = (7.0, 15.0, 30.0, 60.0)
    # Despiking is nonlinear, so the added noise changes which samples it replaces.
    NO_DESPIKE = dict(despike_thresh=1e9)

    @pytest.fixture(scope="class")
    def datasets(self):
        clean = to_xarray(load_pfile_phys(VMP_PFILE))
        rng = np.random.default_rng(0)
        t = clean.t_fast.values
        emc = sum(np.cos(2 * np.pi * f * t + f) for f in self.TONES_HZ)
        clean["EMC_Cur"] = ("t_fast", emc + rng.normal(0, 0.01, t.size) + 0.5)
        dirty = clean.copy(deep=True)
        for probe in PROBES:
            clean[probe] = clean[probe].astype(float)
            dirty[probe] = clean[probe] + 2 * clean[probe].std().item() * clean.EMC_Cur
        return clean, dirty

    @pytest.fixture(scope="class")
    def processed(self, datasets):
        clean, dirty = datasets
        return {
            "truth": _process(clean, **self.NO_DESPIKE),
            "cleaned": _process(dirty, **self.NO_DESPIKE),
            "uncleaned": _process(dirty, emc_clean=False, **self.NO_DESPIKE),
        }

    @pytest.mark.parametrize("probe", PROBES)
    def test_spectrum_recovered(self, processed, probe):
        truth, cleaned, uncleaned = (
            processed[k][f"S_{probe}"].values[:, 1:]
            for k in ("truth", "cleaned", "uncleaned")
        )
        np.testing.assert_allclose(cleaned, truth, rtol=1e-3)
        assert np.max(uncleaned / truth) > 100

    @pytest.mark.parametrize("probe", [1, 2])
    def test_chi_recovered(self, processed, probe):
        truth, cleaned, uncleaned = (
            processed[k][f"chi_{probe}"].values
            for k in ("truth", "cleaned", "uncleaned")
        )
        assert np.isfinite(truth).any()
        np.testing.assert_allclose(cleaned, truth, rtol=1e-3)
        assert np.nanmin(uncleaned / truth) > 5

    def test_no_change_without_emc_channel(self, datasets):
        ds = datasets[0].drop_vars("EMC_Cur")
        on, off = _process(ds), _process(ds, emc_clean=False)
        for probe in PROBES:
            np.testing.assert_array_equal(on[f"S_{probe}"], off[f"S_{probe}"])


class TestRealEMCData:
    @pytest.fixture(scope="class")
    def glider(self):
        return to_xarray(load_pfile_phys(PFILE))

    @pytest.fixture(scope="class")
    def processed(self, glider):
        return {
            (accel, emc): _process(
                glider, speed="U_EM", accel_clean=accel, emc_clean=emc
            )
            for accel in (False, True)
            for emc in (False, True)
        }

    @pytest.mark.parametrize(
        "probe, harmonics, min_raw",
        [("gradT1", (15, 30, 45, 60, 90, 120), 10), ("gradT2", (90, 120), 2)],
    )
    def test_removes_emc_harmonics(self, processed, probe, harmonics, min_raw):
        freq = processed[False, True].frequency.values
        raw, clean = (
            processed[False, emc][f"S_{probe}"].mean("time").values
            for emc in (False, True)
        )
        for f0 in harmonics:
            assert _peak_to_side(freq, raw, f0) > min_raw
            assert _peak_to_side(freq, clean, f0) < 2

    @pytest.mark.parametrize("probe", PROBES)
    def test_matches_independent_implementation(self, processed, probe):
        ds, raw = processed[False, True], processed[False, False]
        fs, n_fft, n_diss = float(ds.fs_fast), int(ds.n_fft), int(ds.n_diss)
        y = ds[f"{probe}_clean"].values.astype(float)
        ref = ds.EMC_Cur.values.astype(float)[:, None]
        expected = _reference_clean_spec(y, ref, fs, n_fft, n_diss)
        ratio = ds[f"S_{probe}"].values / raw[f"S_{probe}"].values
        _, uncleaned = window_psd(y, fs, n_fft, n_diss)
        np.testing.assert_allclose(
            ratio[:, 1:], (expected / uncleaned)[:, 1:], rtol=1e-4
        )

    @pytest.mark.parametrize("probe", PROBES)
    @pytest.mark.parametrize("emc", [False, True])
    def test_accelerometers_not_used(self, processed, probe, emc):
        np.testing.assert_array_equal(
            processed[True, emc][f"S_{probe}"], processed[False, emc][f"S_{probe}"]
        )

    @pytest.mark.parametrize("probe", ["sh1", "sh2"])
    def test_shear_still_uses_accelerometers(self, processed, probe):
        assert not np.array_equal(
            processed[True, True][f"S_{probe}"], processed[False, True][f"S_{probe}"]
        )

    @pytest.mark.parametrize("probe", [1, 2])
    def test_chi_finite_and_not_raised(self, processed, probe):
        raw, clean = (processed[False, e][f"chi_{probe}"].values for e in (False, True))
        assert np.isfinite(clean).mean() >= 0.8
        assert 0.5 < np.nanmedian(clean / raw) < 1.05
