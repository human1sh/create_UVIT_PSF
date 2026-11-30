"""Automated UVIT FUV/NUV PSF extraction, 1D Moffat+Exponential fitting, and selection."""

from __future__ import annotations

import os
import re
from typing import Any

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import NDData
from astropy.table import Table
from astropy.visualization import ZScaleInterval
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord
from lmfit import Model, Parameters
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from photutils.centroids import centroid_2dg
from photutils.detection import IRAFStarFinder
from photutils.isophote import Ellipse, EllipseGeometry
from photutils.psf import extract_stars


def detect_band_name(header: fits.Header | dict[str, Any], fits_path: str) -> str:
    """Detect UVIT FUV (`F*`) or NUV (`N*`) filter band from FITS header, filename, or parent directory."""
    fname = os.path.splitext(os.path.basename(fits_path))[0].upper()
    parent_dir = os.path.basename(os.path.dirname(fits_path)).upper()
    filter_val = str(header.get("FILTER", "")).upper().strip()
    band_val = str(header.get("BAND", "")).upper().strip()
    band_pattern = re.compile(r"^(?:FUV|NUV|[FN]\d{3}[A-Z]?)$")
    for item in (filter_val, band_val, fname, parent_dir):
        if not item:
            continue
        tokens = item.replace("_", " ").replace("-", " ").replace(".", " ").replace("=", " ").split()
        for token in tokens:
            if band_pattern.match(token):
                return token
    return "F148W"


def compute_moffat_fwhm(alpha: float, beta: float) -> float:
    """Compute Moffat profile FWHM from scale parameter `alpha` and shape `beta`."""
    return float(np.round(2.0 * alpha * np.sqrt(2.0 ** (1.0 / beta) - 1.0), 3))


def _safe_inverse_weights(errors: np.ndarray) -> np.ndarray:
    """Return finite positive inverse-error weights with a floor to avoid single-ring dominance."""
    arr = np.asarray(errors, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0.0)
    fallback = float(np.median(arr[valid])) if np.any(valid) else 1.0
    fallback = fallback if fallback > 0.0 else 1.0
    safe_err = np.where(valid, arr, fallback)
    safe_err = np.maximum(safe_err, 0.05 * fallback)
    return 1.0 / safe_err


def fit_1d_psf_profile(
    data: np.ndarray,
    pxs: float = 0.417,
    tail_arcsec: float = 6.0,
) -> dict[str, Any]:
    """Fit a 1D isophotal radial profile using a two-stage Moffat + Exponential model."""
    c = centroid_2dg(data)
    geom = EllipseGeometry(x0=c[0], y0=c[1], sma=3, eps=0.01, pa=0.0)
    ellipse = Ellipse(data, geometry=geom)
    isolist = ellipse.fit_image(
        fix_eps=True,
        fix_center=True,
        minsma=0.01,
        maxsma=min(34.0, max(6.0, min(data.shape) * 0.45)),
        step=0.10,
        linear=False,
        minit=20000,
    )
    psf_tab = Table(isolist.to_table())
    psf = Table()
    psf["sma_a"] = psf_tab["sma"] * pxs
    psf["int_i"] = psf_tab["intens"]
    psf["int_i_e"] = psf_tab["intens_err"]
    im0 = float(psf["int_i"][0])

    def exp_fn(r, Ie0, h0):
        return Ie0 * np.exp(-r / h0)

    def mof_fn(r, alpha, beta):
        return im0 * (1.0 + (r / alpha) ** 2) ** (-beta)

    def total_model(r, alpha, beta, Ie0, h0):
        return mof_fn(r, alpha, beta) + exp_fn(r, Ie0, h0)

    psf_exp = psf[psf["sma_a"] > tail_arcsec]
    if len(psf_exp) < 2:
        raise ValueError(f"Insufficient outer-tail isophotes (r > {tail_arcsec}\") for exponential fit.")

    par_exp = Parameters()
    par_exp.add_many(
        ("Ie0", max(float(np.median(psf_exp["int_i"])), 1e-3), True, 0.0, None),
        ("h0", 2.0, True, 1e-3, None),
    )
    res_exp = Model(exp_fn).fit(
        psf_exp["int_i"],
        par_exp,
        r=psf_exp["sma_a"],
        weights=_safe_inverse_weights(psf_exp["int_i_e"]),
    )

    ie0_val = float(res_exp.params["Ie0"].value)
    h0_val = float(res_exp.params["h0"].value)

    par_full = Parameters()
    par_full.add_many(
        ("alpha", 1.5, True, 1e-3, None),
        ("beta", 1.5, True, 0.1, None),
        ("Ie0", ie0_val, False, None, None),
        ("h0", h0_val, False, None, None),
    )
    res_full = Model(total_model).fit(
        psf["int_i"],
        par_full,
        r=psf["sma_a"],
        weights=_safe_inverse_weights(psf["int_i_e"]),
    )

    alpha_val = float(res_full.params["alpha"].value)
    beta_val = float(res_full.params["beta"].value)
    fwhm_1d = compute_moffat_fwhm(alpha_val, beta_val)

    psf["int_m"] = mof_fn(psf["sma_a"], alpha_val, beta_val)
    psf["int_e"] = exp_fn(psf["sma_a"], ie0_val, h0_val)
    psf["int_t"] = res_full.best_fit

    return {
        "table": psf,
        "Im0": im0,
        "alpha": alpha_val,
        "beta": beta_val,
        "Ie0": ie0_val,
        "h0": h0_val,
        "fwhm_arcsec": fwhm_1d,
    }


def process_uvit_image(
    fits_path: str,
    output_dir: str = "output",
    cutout_size: int = 81,
    max_candidates: int = 15,
    interactive: bool = True,
    auto_accept: bool = False,
) -> list[int]:
    """Automated PSF extraction pipeline specifically built for UVIT (FUV / NUV) images."""
    os.makedirs(output_dir, exist_ok=True)
    pxs = 0.417  # UVIT pixel scale (arcsec/pixel)

    print(f"\n[+] Loading UVIT FITS File: {fits_path}")
    with fits.open(fits_path) as hdul:
        img_hdr = hdul[0].header.copy()
        img_data = hdul[0].data.astype(float)
    band_name = detect_band_name(img_hdr, fits_path)
    print(f"[+] Detected Filter Band: UVIT-{band_name}")
    wcs = WCS(img_hdr)
    height, width = img_data.shape
    xc, yc = width // 2, height // 2

    # Query Gaia DR3 Catalog (lazy import avoids network check when running offline helpers/tests)
    from astroquery.gaia import Gaia

    print("[+] Querying Gaia DR3 Catalog...")
    center_sky = pixel_to_skycoord(xc, yc, wcs=wcs)
    Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
    Gaia.ROW_LIMIT = -1
    gaia_query = Gaia.cone_search_async(center_sky, radius=u.Quantity(14, u.arcmin)).get_results()
    gaia_coords = SkyCoord(gaia_query["ra"], gaia_query["dec"], unit="deg")
    gaia_query["xpix"], gaia_query["ypix"] = wcs.world_to_pixel(gaia_coords)
    xy_coords = np.column_stack((gaia_query["xpix"], gaia_query["ypix"]))

    # Automatic background estimation if SKY keyword is missing
    sky_bkg = float(img_hdr.get("SKY", np.nanmedian(img_data)))
    threshold = 20.0 * sky_bkg
    print(f"[+] Detecting candidate stars via IRAFStarFinder (Threshold: {threshold:.4f})...")
    iraf = IRAFStarFinder(
        xycoords=xy_coords,
        fwhm=3.5,
        threshold=threshold,
        exclude_border=True,
        roundness_range=(0.0, 2.0),
        sharpness_range=(0.0, 2.0),
        n_brightest=max_candidates,
    )
    df = iraf(img_data)
    if df is None or len(df) == 0:
        print("[-] No valid star candidates found matching criteria.")
        return []

    # Filter out stars in extreme outer edges (>2000 pixels from center)
    valid_indices = [
        i
        for i, (x, y) in enumerate(zip(df["x_centroid"], df["y_centroid"]))
        if np.hypot(x - xc, y - yc) <= 2000.0
    ]
    df = df[valid_indices]
    if len(df) == 0:
        print("[-] No valid star candidates within 2000 px radius.")
        return []
    print(f"[+] Identified {len(df)} candidate stars.")

    if interactive:
        _plot_field_overlay(img_data, df, xc, yc, img_hdr)

    # Extract Cutouts
    star_sky_coords = pixel_to_skycoord(df["x_centroid"], df["y_centroid"], wcs=wcs)
    table = Table()
    table["x"] = np.round(df["x_centroid"], 4)
    table["y"] = np.round(df["y_centroid"], 4)
    table["ra"] = np.round(star_sky_coords.ra, 4)
    table["dec"] = np.round(star_sky_coords.dec, 4)
    nddata = NDData(data=img_data)
    extracted_stars = extract_stars(nddata, table, size=cutout_size)

    return _fit_and_select_psfs(
        extracted_stars,
        sky_bkg,
        pxs,
        output_dir,
        img_hdr,
        band_name,
        interactive=interactive,
        auto_accept=auto_accept,
    )


def _plot_field_overlay(data: np.ndarray, df: Table, xc: int, yc: int, header: fits.Header) -> None:
    """Display overview map of detected UVIT stars using native Astropy WCSAxes."""
    wcs = WCS(header)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1, projection=wcs)
    vmin, vmax = ZScaleInterval().get_limits(data)
    im = ax.imshow(data, vmin=vmin, vmax=vmax, cmap="gray", origin="lower")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Counts")
    ax.scatter(
        df["x_centroid"],
        df["y_centroid"],
        edgecolors="lime",
        facecolors="none",
        s=100,
        linewidths=2.0,
        label="Candidates",
    )
    circle = plt.Circle((xc, yc), 2000, color="red", fill=False, linewidth=1.5, label="FOV Limit")
    ax.add_patch(circle)
    ax.set_xlabel("Right Ascension")
    ax.set_ylabel("Declination")
    ax.grid(color="white", alpha=0.3, linestyle="dotted")
    fig.suptitle("Detected UVIT Candidate Stars", fontsize=16, y=0.92)
    plt.show()
    plt.close(fig)


def _build_diagnostic_figure(
    data: np.ndarray,
    psf: Table,
    fit_result: dict[str, Any],
    band_name: str,
    temp_img_path: str,
) -> plt.Figure:
    """Render the 2-panel PSF radial fit and residual diagnostic figure."""
    zscale = ZScaleInterval()
    vmin, vmax = zscale.get_limits(data)
    plt.imsave(temp_img_path, data, vmin=vmin, vmax=vmax, cmap="gray", origin="lower")

    fig, ax = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]})
    ax[0].scatter(psf["sma_a"], psf["int_i"], c="black", s=30, label="PSF Flux")
    ax[0].errorbar(psf["sma_a"], psf["int_i"], yerr=psf["int_i_e"], color="black", linestyle="None", capsize=7)
    ax[0].plot(psf["sma_a"], psf["int_t"], c="black", linestyle="dashed", linewidth=2, label="Best-fit model")
    ax[0].plot(
        psf["sma_a"],
        psf["int_m"],
        c="red",
        linestyle="dashed",
        linewidth=2,
        label=f"Moffat (FWHM={fit_result['fwhm_arcsec']} arcsec)",
    )
    ax[0].plot(psf["sma_a"], psf["int_e"], c="blue", linestyle="dashed", linewidth=2, label="Exponential")
    ax[0].set_xlim(0, 14)
    ax[0].tick_params(axis="x", labelbottom=False)
    ax[0].set_yscale("log")
    ax[0].set_ylabel(f"UVIT-{band_name} flux [cts]")
    ax[0].grid(visible=True, linestyle="dotted")
    ax[0].legend()

    im = plt.imread(temp_img_path)
    ab = AnnotationBbox(OffsetImage(im, zoom=1.00), (0.85, 0.40), xycoords="axes fraction", frameon=False)
    ax[0].add_artist(ab)

    difference = (psf["int_i"] - psf["int_t"]) / np.where(psf["int_i"] != 0, psf["int_i"], 1.0)
    ax[1].plot(psf["sma_a"], difference, color="blue", linestyle="-")
    ax[1].scatter(psf["sma_a"], difference, color="blue", s=10)
    ax[1].set_xlim(0, 14)
    ax[1].set_yticks(np.arange(-0.5, 1.0, 0.5))
    ax[1].set_ylim(-1.0, +1.0)
    ax[1].set_xlabel("Aperture radius (arcsec)")
    ax[1].set_ylabel("Residual")
    ax[1].grid(visible=True, linestyle="dotted")
    fig.subplots_adjust(hspace=0.0)
    return fig


def _fit_and_select_psfs(
    stars: Any,
    sky_bkg: float,
    pxs: float,
    output_dir: str,
    header: fits.Header,
    name: str,
    interactive: bool = True,
    auto_accept: bool = False,
) -> list[int]:
    """Fit 1D Moffat+Exponential profiles and inspect/save accepted candidates."""
    os.makedirs(output_dir, exist_ok=True)
    accepted_candidates: list[int] = []
    hdr_out = header.copy()
    if "SKY" not in hdr_out:
        hdr_out["SKY"] = float(sky_bkg)

    for idx, star in enumerate(stars, start=1):
        data = np.asarray(star.data, dtype=np.float64)
        fname = f"Star_{idx}"
        print(f"\n==================== Candidate Star #{idx} ====================")
        try:
            fit_result = fit_1d_psf_profile(data, pxs=pxs)
            psf = fit_result["table"]
            temp_img_path = os.path.join(output_dir, f"{fname}-PSF-PNG.png")
            fig = _build_diagnostic_figure(data, psf, fit_result, name, temp_img_path)

            if interactive:
                plt.show()

            print(f"Candidate #{idx} Fit Results:")
            print(f" -> Derived FWHM: {fit_result['fwhm_arcsec']} arcsec")
            print(f" -> Moffat Alpha: {fit_result['alpha']:.4f} | Beta: {fit_result['beta']:.4f}")

            if interactive:
                keep = input(f"Keep Candidate #{idx}? [y/N]: ").strip().lower() == "y"
            else:
                keep = auto_accept

            if keep:
                out_fits = os.path.join(output_dir, f"{fname}-PSF-FIT.fits")
                out_par = os.path.join(output_dir, f"{fname}-PSF-PAR.fits")
                out_plot = os.path.join(output_dir, f"{fname}-PSF-1DP.png")

                fits.writeto(out_fits, data, hdr_out, overwrite=True)
                fig.savefig(out_plot, bbox_inches="tight")

                stat = Table()
                stat["bkg"] = [float(hdr_out["SKY"])]
                stat["Im0_1d"] = [np.round(fit_result["Im0"], 6)]
                stat["alpha_1d"] = [np.round(fit_result["alpha"], 6)]
                stat["beta_1d"] = [np.round(fit_result["beta"], 6)]
                stat["Ie0_1d"] = [np.round(fit_result["Ie0"], 6)]
                stat["h0_1d"] = [np.round(fit_result["h0"], 6)]
                stat["FWHM_1d"] = [fit_result["fwhm_arcsec"]]
                stat.write(out_par, overwrite=True)
                accepted_candidates.append(idx)
                print(f"[✓] Saved star #{idx} profile to '{out_plot}' and parameter tables to '{output_dir}/'")
            else:
                if os.path.exists(temp_img_path):
                    os.remove(temp_img_path)
                print(f"[x] Candidate #{idx} discarded.")
            plt.close(fig)

        except Exception as e:
            print(f"[-] Failed to process candidate #{idx}: {e}")

    print(f"\n[+] Workflow complete. Saved {len(accepted_candidates)} selected PSF profiles into '{output_dir}/'.")
    return accepted_candidates
