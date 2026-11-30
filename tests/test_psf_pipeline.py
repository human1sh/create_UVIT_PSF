"""Offline unit tests for UVIT PSF extraction and 1D Moffat+Exponential fitting."""

from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")

import numpy as np
from astropy.io import fits
from astropy.table import Table

from src.psf_pipeline import (
    _fit_and_select_psfs,
    compute_moffat_fwhm,
    detect_band_name,
    fit_1d_psf_profile,
)


def test_detect_band_name_from_header_and_path() -> None:
    assert detect_band_name({"FILTER": "N242W"}, "/tmp/unknown.fits") == "N242W"
    assert detect_band_name({}, "/data/F148W_RD=217.532,63.855/F148W_RD=217.532,63.855.fits") == "F148W"
    assert detect_band_name({}, "/tmp/NGC1234_final_image.fits") == "F148W"


def _make_synthetic_star_cutout(
    size: int = 81,
    pxs: float = 0.417,
    im0: float = 500.0,
    alpha: float = 1.4,
    beta: float = 2.5,
    ie0: float = 8.0,
    h0: float = 3.5,
) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    r_arcsec = np.hypot(xx - center, yy - center) * pxs
    moffat = im0 * (1.0 + (r_arcsec / alpha) ** 2) ** (-beta)
    exp_tail = ie0 * np.exp(-r_arcsec / h0)
    return moffat + exp_tail


def test_fit_1d_psf_profile_recovers_moffat_fwhm() -> None:
    pxs = 0.417
    alpha_true, beta_true = 1.8, 2.5
    expected_fwhm = compute_moffat_fwhm(alpha_true, beta_true)
    cutout = _make_synthetic_star_cutout(pxs=pxs, alpha=alpha_true, beta=beta_true, ie0=2.0)

    res = fit_1d_psf_profile(cutout, pxs=pxs)
    assert np.isclose(res["fwhm_arcsec"], expected_fwhm, atol=0.15)
    assert res["alpha"] > 0.0
    assert res["beta"] > 0.5


def test_fit_and_select_psfs_non_interactive_saves_outputs(tmp_path: Path) -> None:
    cutout = _make_synthetic_star_cutout()
    hdr = fits.Header({"FILTER": "F148W"})
    stars = [SimpleNamespace(data=cutout)]

    accepted = _fit_and_select_psfs(
        stars=stars,
        sky_bkg=0.05,
        pxs=0.417,
        output_dir=str(tmp_path),
        header=hdr,
        name="F148W",
        interactive=False,
        auto_accept=True,
    )

    assert accepted == [1]
    assert "SKY" not in hdr  # original header is not mutated
    assert (tmp_path / "Star_1-PSF-FIT.fits").is_file()
    assert (tmp_path / "Star_1-PSF-PAR.fits").is_file()
    assert (tmp_path / "Star_1-PSF-1DP.png").is_file()

    par_table = Table.read(tmp_path / "Star_1-PSF-PAR.fits")
    assert len(par_table) == 1
    assert np.isclose(par_table["bkg"][0], 0.05)
