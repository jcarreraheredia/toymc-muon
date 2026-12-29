"""Inversión tomográfica 2D regularizada de densidad volcánica (muografía + gravimetría).

Resuelve el problema inverso linealizado / MAP (Tarantola 2005; Lesparre et al. 2010;
Nishiyama et al. 2014) a partir de conteos simulados con el flujo acoplado Guan-2015
escalado por altitud y supresión de fondo ML (`residual_dnn`, `gbdt`, `classical_cuts`
o sin filtro).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from .source import guan2015_differential_flux
from .volcano import G_GRAVITATIONAL_SI
from .volcano_model import VolcanoModel, _e_min_from_opacity_g_cm2

ML_FILTER_PRESETS: dict[str, dict[str, Any]] = {
    "residual_dnn": {
        "label": "PyTorch Residual DNN (CUDA)",
        "signal_eff": 0.95,
        "bkg_rejection": 0.7869,
    },
    "gbdt": {
        "label": "GBDT (HistGradientBoosting)",
        "signal_eff": 0.95,
        "bkg_rejection": 0.7994,
    },
    "classical_cuts": {
        "label": "Cortes clásicos",
        "signal_eff": 0.95,
        "bkg_rejection": 0.1539,
    },
    "none": {
        "label": "Sin filtro ML",
        "signal_eff": 1.00,
        "bkg_rejection": 0.0,
    },
}


def integrated_guan2015_flux_table(
    elev_deg: np.ndarray,
    altitude_m: float = 0.0,
    opacity_mwe_grid: np.ndarray | None = None,
    e_max_gev: float = 2e5,
    n_e_points: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula la tabla de flujo integral I(X, elev, h) [cm^-2 s^-1 sr^-1].

    Integra el flujo diferencial de Guan et al. (2015) escalado por altitud desde
    `E_min(X)` hasta `e_max_gev` para cada elevación y opacidad en `opacity_mwe_grid`.
    """
    elev_arr = np.asarray(elev_deg, dtype=float)
    if opacity_mwe_grid is None:
        opac_grid = np.linspace(0.0, 12000.0, 180)
    else:
        opac_grid = np.asarray(opacity_mwe_grid, dtype=float)

    e_grid = np.geomspace(1.0, float(e_max_gev), int(max(n_e_points, 40)))
    # Mínima energía para atravesar cada opacidad [m.w.e.] -> 1 m.w.e. = 100 g/cm^2
    e_min_arr = np.asarray(_e_min_from_opacity_g_cm2(opac_grid * 100.0), dtype=float)

    flux_table = np.zeros((len(elev_arr), len(opac_grid)), dtype=float)
    log_e = np.log(e_grid)

    for i, el in enumerate(elev_arr):
        cos_theta = float(np.clip(np.sin(np.radians(float(el))), 1e-3, 1.0))
        dphi = guan2015_differential_flux(e_grid, cos_theta, altitude_m=altitude_m)
        # Integral de cola en log(E): dE = E * d(log E)
        integrand = dphi * e_grid
        # Trapecio acumulado desde el borde superior (alta energía) hacia baja energía
        seg = 0.5 * (integrand[:-1] + integrand[1:]) * np.diff(log_e)
        tail_at_nodes = np.empty_like(e_grid)
        tail_at_nodes[-1] = 0.0
        tail_at_nodes[:-1] = np.cumsum(seg[::-1])[::-1]

        log_tail = np.log(np.maximum(tail_at_nodes, 1e-30))
        e_safe = np.clip(e_min_arr, e_grid[0], e_grid[-1])
        vals = np.where(
            e_min_arr >= e_grid[-1],
            0.0,
            np.exp(np.interp(np.log(e_safe), log_e, log_tail)),
        )
        # Asegurar monotonicidad no creciente estricta ante ruido numérico
        flux_table[i, :] = np.minimum.accumulate(np.maximum(vals, 0.0))

    return opac_grid, flux_table


def simulate_muography_campaign(
    volcano_model: VolcanoModel,
    origin_m: list[float] | np.ndarray = (-2300.0, 0.0, 1050.0),
    elev_deg: np.ndarray | None = None,
    azim_deg: np.ndarray | None = None,
    exposure_months: float = 6.0,
    panel_area_m2: float = 1.0,
    n_panels: int = 1,
    detection_efficiency: float = 0.85,
    altitude_m: float = 4500.0,
    filter_mode: str = "residual_dnn",
    raw_bkg_sky_fraction: float = 2.0e-5,
    bkg_sys_rel_err: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Simula una campaña sintética 2D de muografía con ruido Poisson y fondo residual."""
    if filter_mode not in ML_FILTER_PRESETS:
        raise ValueError(f"filter_mode desconocido: {filter_mode!r}. Opciones: {sorted(ML_FILTER_PRESETS)}")

    orig = np.asarray(origin_m, dtype=float)
    el_arr = np.linspace(2.0, 32.0, 16) if elev_deg is None else np.asarray(elev_deg, dtype=float)
    az_arr = np.linspace(-30.0, 30.0, 21) if azim_deg is None else np.asarray(azim_deg, dtype=float)

    d_el_rad = float(np.radians(np.mean(np.diff(el_arr)))) if len(el_arr) > 1 else float(np.radians(2.0))
    d_az_rad = float(np.radians(np.mean(np.diff(az_arr)))) if len(az_arr) > 1 else float(np.radians(3.0))
    d_omega = np.cos(np.radians(el_arr))[:, None] * abs(d_el_rad * d_az_rad)
    d_omega = np.broadcast_to(d_omega, (len(el_arr), len(az_arr))).copy()

    maps = volcano_model.opacity_map(orig, el_arr, az_arr)
    path_m = np.asarray(maps["path_length_m"], dtype=float)
    true_opac_mwe = np.asarray(maps["opacity_mwe"], dtype=float)
    true_rho = np.asarray(maps["mean_density_g_cm3"], dtype=float)
    rock_mask = path_m >= 10.0

    opac_grid, flux_table = integrated_guan2015_flux_table(el_arr, altitude_m=altitude_m)

    finfo = ML_FILTER_PRESETS[filter_mode]
    sig_eff = float(finfo["signal_eff"])
    bkg_rej = float(finfo["bkg_rejection"])

    area_cm2 = float(panel_area_m2) * float(n_panels) * 1e4
    t_sec = float(exposure_months) * 30.4375 * 86400.0
    exposure_factor = area_cm2 * d_omega * t_sec * float(detection_efficiency)

    expected_signal = np.zeros_like(path_m)
    expected_bkg = np.zeros_like(path_m)
    open_sky_flux = flux_table[:, 0]

    for i in range(len(el_arr)):
        row_op = np.clip(true_opac_mwe[i, :], opac_grid[0], opac_grid[-1])
        row_flux = np.interp(row_op, opac_grid, flux_table[i, :])
        expected_signal[i, :] = np.where(
            rock_mask[i, :],
            row_flux * exposure_factor[i, :] * sig_eff,
            0.0,
        )
        expected_bkg[i, :] = np.where(
            rock_mask[i, :],
            float(raw_bkg_sky_fraction) * open_sky_flux[i] * (1.0 - bkg_rej) * exposure_factor[i, :],
            0.0,
        )

    rng = np.random.default_rng(int(seed))
    obs_signal = np.where(rock_mask, rng.poisson(np.maximum(expected_signal, 0.0)), 0).astype(float)
    obs_bkg = np.where(rock_mask, rng.poisson(np.maximum(expected_bkg, 0.0)), 0).astype(float)
    obs_total = obs_signal + obs_bkg

    bkg_est = np.where(
        rock_mask,
        np.maximum(expected_bkg * (1.0 + rng.normal(0.0, float(bkg_sys_rel_err), size=expected_bkg.shape)), 0.0),
        0.0,
    )
    net_counts = np.where(rock_mask, np.maximum(obs_total - bkg_est, 0.5), 0.0)
    sigma_counts = np.where(
        rock_mask,
        np.sqrt(np.maximum(obs_total, 1.0) + (float(bkg_sys_rel_err) * expected_bkg) ** 2),
        np.nan,
    )

    return {
        "origin_m": orig,
        "elev_deg": el_arr,
        "azim_deg": az_arr,
        "d_omega": d_omega,
        "rock_mask": rock_mask,
        "path_length_m": path_m,
        "true_opacity_mwe": true_opac_mwe,
        "true_density_g_cm3": np.where(rock_mask, true_rho, np.nan),
        "expected_signal": expected_signal,
        "expected_bkg": expected_bkg,
        "obs_signal": obs_signal,
        "obs_bkg": obs_bkg,
        "obs_total": obs_total,
        "net_counts": net_counts,
        "sigma_counts": sigma_counts,
        "opacity_mwe_grid": opac_grid,
        "flux_table": flux_table,
        "exposure_factor": exposure_factor,
        "signal_eff": sig_eff,
        "bkg_rejection": bkg_rej,
        "filter_mode": filter_mode,
        "filter_label": str(finfo["label"]),
        "exposure_months": float(exposure_months),
        "panel_area_m2": float(panel_area_m2),
        "n_panels": int(n_panels),
        "altitude_m": float(altitude_m),
        "raw_bkg_sky_fraction": float(raw_bkg_sky_fraction),
        "bkg_sys_rel_err": float(bkg_sys_rel_err),
        "seed": int(seed),
    }


def _invert_flux_to_opacity(
    flux_val: float,
    opac_grid: np.ndarray,
    flux_row: np.ndarray,
) -> float:
    """Invierte la relación monótona decreciente opacidad -> flujo en escala logarítmica."""
    floor = 1e-25
    f_rev = np.log(np.maximum(flux_row[::-1], floor))
    op_rev = opac_grid[::-1]
    target = float(np.log(max(flux_val, floor)))
    return float(np.interp(target, f_rev, op_rev))


def invert_density_2d(
    campaign: dict[str, Any],
    prior_density_g_cm3: float = 2.50,
    prior_sigma_g_cm3: float = 0.60,
    smoothing_lambda: float = 1.5,
    use_gravimetry: bool = False,
    grav_noise_mgal: float = 0.05,
    grav_weight: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Ejecuta inversión tomográfica 2D regularizada (Tikhonov / MAP) de densidad.

    Si `use_gravimetry=True`, acopla una red sintética de 11 estaciones gravimétricas
    sobre el flanco del volcán para restringir conjuntamente el modelo de densidad.
    """
    el_arr = np.asarray(campaign["elev_deg"], dtype=float)
    az_arr = np.asarray(campaign["azim_deg"], dtype=float)
    rock_mask = np.asarray(campaign["rock_mask"], dtype=bool)
    path_m = np.asarray(campaign["path_length_m"], dtype=float)
    true_rho = np.asarray(campaign["true_density_g_cm3"], dtype=float)
    net_counts = np.asarray(campaign["net_counts"], dtype=float)
    sigma_counts = np.asarray(campaign["sigma_counts"], dtype=float)
    opac_grid = np.asarray(campaign["opacity_mwe_grid"], dtype=float)
    flux_table = np.asarray(campaign["flux_table"], dtype=float)
    exp_factor = np.asarray(campaign["exposure_factor"], dtype=float)
    sig_eff = float(campaign["signal_eff"])
    d_omega = np.asarray(campaign["d_omega"], dtype=float)
    orig = np.asarray(campaign["origin_m"], dtype=float)

    n_el, n_az = rock_mask.shape
    raw_opac = np.full((n_el, n_az), np.nan, dtype=float)
    raw_rho = np.full((n_el, n_az), np.nan, dtype=float)
    sigma_rho_raw = np.full((n_el, n_az), np.nan, dtype=float)

    for i in range(n_el):
        f_row = flux_table[i, :]
        for j in range(n_az):
            if not rock_mask[i, j]:
                continue
            denom = max(float(exp_factor[i, j]) * sig_eff, 1e-30)
            net_flux = float(net_counts[i, j]) / denom
            op_est = _invert_flux_to_opacity(net_flux, opac_grid, f_row)
            pm = float(path_m[i, j])
            rho_est = float(np.clip(op_est / pm, 0.5, 4.0))
            raw_opac[i, j] = op_est
            raw_rho[i, j] = rho_est

            # Sensibilidad local |dN / drho| por diferencia finita
            drho = 0.05
            op_lo = np.clip((rho_est - drho) * pm, opac_grid[0], opac_grid[-1])
            op_hi = np.clip((rho_est + drho) * pm, opac_grid[0], opac_grid[-1])
            n_lo = float(np.interp(op_lo, opac_grid, f_row)) * denom
            n_hi = float(np.interp(op_hi, opac_grid, f_row)) * denom
            dndrho = abs(n_hi - n_lo) / (2.0 * drho)
            sig_r = float(sigma_counts[i, j]) / max(dndrho, 1e-9)
            # Píxeles opacos dominados por fondo o bajo límite Poisson no aportan sesgo artificial
            if float(net_counts[i, j]) < max(3.0, 1.5 * float(sigma_counts[i, j])) or dndrho < 1e-3:
                sig_r = 2.5
                raw_rho[i, j] = float(prior_density_g_cm3)
            sigma_rho_raw[i, j] = float(np.clip(sig_r, 0.03, 2.5))

    # Indexar los M píxeles de roca
    rock_coords = np.argwhere(rock_mask)
    m_pix = len(rock_coords)
    if m_pix == 0:
        raise ValueError("No hay píxeles de roca visibles para invertir.")

    idx_map = np.full((n_el, n_az), -1, dtype=int)
    for k, (i, j) in enumerate(rock_coords):
        idx_map[i, j] = k

    d_mu = np.array([raw_rho[i, j] for i, j in rock_coords], dtype=float)
    s_mu = np.array([sigma_rho_raw[i, j] for i, j in rock_coords], dtype=float)
    rho_true_vec = np.array([true_rho[i, j] for i, j in rock_coords], dtype=float)
    m0 = np.full(m_pix, float(prior_density_g_cm3), dtype=float)

    inv_var_d = 1.0 / (s_mu * s_mu)
    inv_var_p = 1.0 / max(float(prior_sigma_g_cm3) ** 2, 1e-6)

    h_mat = lil_matrix((m_pix, m_pix), dtype=float)
    rhs = inv_var_d * d_mu + inv_var_p * m0
    for k in range(m_pix):
        h_mat[k, k] += inv_var_d[k] + inv_var_p

    # Regularización espacial de primer orden (suavizado Tikhonov 2D entre vecinos)
    lam = float(max(smoothing_lambda, 0.0))
    if lam > 0.0:
        for k, (i, j) in enumerate(rock_coords):
            for di, dj in ((0, 1), (1, 0)):
                ni, nj = i + di, j + dj
                if 0 <= ni < n_el and 0 <= nj < n_az and idx_map[ni, nj] >= 0:
                    kn = int(idx_map[ni, nj])
                    h_mat[k, k] += lam
                    h_mat[kn, kn] += lam
                    h_mat[k, kn] -= lam
                    h_mat[kn, k] -= lam

    g_obs: np.ndarray | None = None
    g_pred: np.ndarray | None = None
    grav_stations_y: np.ndarray | None = None
    h_dense_add = None

    if use_gravimetry:
        rng = np.random.default_rng(int(seed) + 1001)
        grav_stations_y = np.linspace(-1800.0, 1800.0, 11)
        n_st = len(grav_stations_y)
        st_x = float(orig[0]) + 400.0
        st_z = float(orig[2])
        g_kernel = np.zeros((n_st, m_pix), dtype=float)

        for k, (i, j) in enumerate(rock_coords):
            el_rad = np.radians(float(el_arr[i]))
            az_rad = np.radians(float(az_arr[j]))
            ce = np.cos(el_rad)
            ray_d = np.array([ce * np.cos(az_rad), ce * np.sin(az_rad), np.sin(el_rad)], dtype=float)
            t_mid = max(abs(float(orig[0])) / max(ce * np.cos(az_rad), 0.2), float(path_m[i, j]))
            p_mid = orig + t_mid * ray_d
            vol_m3 = (t_mid * t_mid * float(d_omega[i, j])) * float(path_m[i, j])

            for s_idx, sy in enumerate(grav_stations_y):
                dx = float(p_mid[0]) - st_x
                dy = float(p_mid[1]) - float(sy)
                dz = float(p_mid[2]) - st_z
                r2 = dx * dx + dy * dy + dz * dz + 100.0**2
                # G_SI * (1000 kg/m^3) * V_m3 * dz / r^3 * 1e5 mGal/(m/s^2)
                g_kernel[s_idx, k] = G_GRAVITATIONAL_SI * 1000.0 * vol_m3 * dz / (r2 ** 1.5) * 1e5

        g_sig = max(float(grav_noise_mgal), 1e-4)
        g_true = g_kernel @ (rho_true_vec - m0)
        g_obs = g_true + rng.normal(0.0, g_sig, size=n_st)
        gw = float(max(grav_weight, 0.0)) / (g_sig * g_sig)
        h_dense_add = gw * (g_kernel.T @ g_kernel)
        rhs = rhs + gw * (g_kernel.T @ (g_obs + g_kernel @ m0))

    h_csr = h_mat.tocsc()
    if h_dense_add is not None:
        h_full = h_csr.toarray() + h_dense_add
        m_hat = np.linalg.solve(h_full, rhs)
        cov = np.linalg.inv(h_full)
        g_pred = (g_kernel @ (m_hat - m0)) if use_gravimetry else None
    else:
        m_hat = spsolve(h_csr, rhs)
        cov = np.linalg.inv(h_csr.toarray())

    m_hat = np.clip(m_hat, 0.5, 4.0)
    sigma_post_vec = np.sqrt(np.maximum(np.diag(cov), 1e-9))

    inv_rho = np.full((n_el, n_az), np.nan, dtype=float)
    post_sigma = np.full((n_el, n_az), np.nan, dtype=float)
    for k, (i, j) in enumerate(rock_coords):
        inv_rho[i, j] = float(m_hat[k])
        post_sigma[i, j] = float(sigma_post_vec[k])

    anomaly = np.where(rock_mask, inv_rho - float(prior_density_g_cm3), np.nan)
    residual = np.where(rock_mask, inv_rho - true_rho, np.nan)

    rmse_raw = float(np.sqrt(np.mean((d_mu - rho_true_vec) ** 2)))
    rmse_inv = float(np.sqrt(np.mean((m_hat - rho_true_vec) ** 2)))
    bias_inv = float(np.mean(m_hat - rho_true_vec))
    if np.std(m_hat) > 1e-9 and np.std(rho_true_vec) > 1e-9:
        pearson_r = float(np.corrcoef(m_hat, rho_true_vec)[0, 1])
    else:
        pearson_r = 0.0

    # Contraste y SNR del conducto central vs flancos laterales
    el_grid, az_grid = np.meshgrid(el_arr, az_arr, indexing="ij")
    rock_els = el_grid[rock_mask]
    el_lo = float(np.percentile(rock_els, 30))
    el_hi = float(np.percentile(rock_els, 80))
    band = rock_mask & (el_grid >= el_lo) & (el_grid <= el_hi)
    conduit_mask = band & (np.abs(az_grid) <= 8.0)
    flank_mask = band & (np.abs(az_grid) >= 14.0) & (np.abs(az_grid) <= 26.0)

    if np.any(conduit_mask) and np.any(flank_mask):
        cond_vals = inv_rho[conduit_mask]
        flank_vals = inv_rho[flank_mask]
        cond_mean = float(np.mean(cond_vals))
        flank_mean = float(np.mean(flank_vals))
        cond_err = float(np.sqrt(np.sum(post_sigma[conduit_mask] ** 2)) / len(cond_vals))
        flank_err = float(np.sqrt(np.sum(post_sigma[flank_mask] ** 2)) / len(flank_vals))
        contrast = cond_mean - flank_mean
        contrast_err = float(np.hypot(cond_err, flank_err))
        snr = float(abs(contrast) / max(contrast_err, 1e-6))
        detected = bool(contrast < 0.0 and snr >= 3.0)
    else:
        cond_mean = float("nan")
        flank_mean = float("nan")
        contrast = float("nan")
        snr = 0.0
        detected = False

    metrics: dict[str, Any] = {
        "n_rock_pixels": int(m_pix),
        "total_signal_counts": float(np.sum(campaign["obs_signal"])),
        "total_bkg_counts": float(np.sum(campaign["obs_bkg"])),
        "rmse_raw_g_cm3": rmse_raw,
        "rmse_inverted_g_cm3": rmse_inv,
        "bias_inverted_g_cm3": bias_inv,
        "pearson_r": pearson_r,
        "mean_posterior_sigma_g_cm3": float(np.mean(sigma_post_vec)),
        "conduit_mean_rho_g_cm3": cond_mean,
        "flank_mean_rho_g_cm3": flank_mean,
        "density_contrast_g_cm3": contrast,
        "conduit_snr_sigma": snr,
        "conduit_detected": detected,
        "use_gravimetry": bool(use_gravimetry),
        "filter_mode": str(campaign["filter_mode"]),
        "exposure_months": float(campaign["exposure_months"]),
        "n_panels": int(campaign["n_panels"]),
        "altitude_m": float(campaign["altitude_m"]),
        "smoothing_lambda": lam,
    }

    return {
        "elev_deg": el_arr,
        "azim_deg": az_arr,
        "rock_mask": rock_mask,
        "true_density_g_cm3": true_rho,
        "raw_density_g_cm3": raw_rho,
        "inverted_density_g_cm3": inv_rho,
        "anomaly_g_cm3": anomaly,
        "residual_g_cm3": residual,
        "posterior_sigma_g_cm3": post_sigma,
        "obs_total": np.asarray(campaign["obs_total"], dtype=float),
        "grav_stations_y_m": grav_stations_y,
        "grav_obs_mgal": g_obs,
        "grav_pred_mgal": g_pred,
        "metrics": metrics,
    }
