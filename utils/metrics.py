"""
Statistical and spatial evaluation metrics for climate downscaling.
Includes RMSE, MAE, SSIM, extreme percentiles, Brier Score, CRPS, and RAPSD.
"""
import numpy as np
import scipy.stats as scp
from scipy.special import gammaln
from properscoring import crps_gaussian as crps_gaussian_
from skimage.metrics import structural_similarity as ssim


def compute_global_metrics(map_pred, map_gt, model_name, data_range, spatial_mask):
    """
    Compute MSE, MAE, and SSIM per model over a masked domain.
    """
    mse = np.nanmean((map_pred - map_gt) ** 2)
    mae = np.nanmean(np.abs(map_pred - map_gt))

    ssim_vals = []
    ssim_spatial = np.zeros(np.sum(spatial_mask), dtype=np.float32)
    for t in range(map_pred.shape[0]):
        map_pred_t = map_pred[t]
        map_pred_t[~spatial_mask] = np.mean(map_pred[t, spatial_mask])

        map_gt_t = map_gt[t]
        map_gt_t[~spatial_mask] = np.mean(map_gt[t, spatial_mask])

        ssim_masked = ssim(
            map_pred_t, map_gt_t,
            gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
            data_range=data_range, full=True
        )[-1][spatial_mask]
        ssim_t = np.mean(ssim_masked)
        ssim_vals.append(ssim_t)
        ssim_spatial += ssim_masked
    ssim_mean = np.mean(ssim_vals)

    return {
        'Model': model_name,
        'MSE': mse,
        'MAE': mae,
        'SSIM': ssim_mean
    }


def get_year_slices(start_year=2011, end_year=2020):
    """Returns a list of (start_idx, end_idx) temporal slices per year."""
    slices = []
    idx = 0
    for year in range(start_year, end_year + 1):
        if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
            days_in_year = 366  # Leap year
        else:
            days_in_year = 365
        slices.append((idx, idx + days_in_year))
        idx += days_in_year
    return slices


# Spatial and temporal climate metric functions (axis 0 is time dimension)
def bias(pred, gt):
    return np.mean(pred - gt, axis=0)


def mae(pred, gt):
    return np.mean(np.abs(pred - gt), axis=0)


def relative_bias(pred, gt):
    return 100 * (np.mean(pred, axis=0) - np.mean(gt, axis=0)) / np.mean(gt, axis=0)


def rmse(pred, gt):
    return np.sqrt(np.mean((pred - gt) ** 2, axis=0))


def std_ratio(pred, gt):
    return np.std(pred, axis=0) / np.std(gt, axis=0)


def p02_bias(pred, gt):
    return np.percentile(pred, 2, axis=0) - np.percentile(gt, 2, axis=0)


def p05_bias(pred, gt):
    return np.percentile(pred, 5, axis=0) - np.percentile(gt, 5, axis=0)


def p98_bias(pred, gt):
    return np.percentile(pred, 98, axis=0) - np.percentile(gt, 98, axis=0)


def p99_bias(pred, gt):
    return 100 * (np.percentile(pred, 99, axis=0) - np.percentile(gt, 99, axis=0)) / np.percentile(gt, 99, axis=0)


def r01_bias(pred, gt):
    pred_r01 = np.mean(pred >= 1, axis=0)
    gt_r01 = np.mean(gt >= 1, axis=0)
    return 100 * (pred_r01 - gt_r01) / gt_r01


def sdii_bias(pred, gt):
    """Simple Daily Intensity Index (SDII) bias for wet days (>= 1 mm)."""
    pred_wet_vals = np.where(pred >= 1, pred, 0)
    gt_wet_vals = np.where(gt >= 1, gt, 0)

    pred_sdii = np.sum(pred_wet_vals, axis=0) / np.maximum(np.sum(pred >= 1, axis=0), 1)
    gt_sdii = np.sum(gt_wet_vals, axis=0) / np.maximum(np.sum(gt >= 1, axis=0), 1)
    return 100 * (pred_sdii - gt_sdii) / gt_sdii


def tn_n_bias(pred, gt, start_year=2011, end_year=2020):
    slices = get_year_slices(start_year, end_year)
    pred_yearly_min = np.array([np.min(pred[start:end, :], axis=0) for (start, end) in slices])
    gt_yearly_min = np.array([np.min(gt[start:end, :], axis=0) for (start, end) in slices])
    return np.mean(pred_yearly_min - gt_yearly_min, axis=0)


def tx_x_bias(pred, gt, start_year=2011, end_year=2020):
    slices = get_year_slices(start_year, end_year)
    pred_yearly_max = np.array([np.max(pred[start:end, :], axis=0) for (start, end) in slices])
    gt_yearly_max = np.array([np.max(gt[start:end, :], axis=0) for (start, end) in slices])
    return np.mean(pred_yearly_max - gt_yearly_max, axis=0)


def rx1day_bias(pred, gt, start_year=2011, end_year=2020):
    slices = get_year_slices(start_year, end_year)
    pred_rx1day = np.array([np.max(pred[start:end, :], axis=0) for (start, end) in slices])
    gt_rx1day = np.array([np.max(gt[start:end, :], axis=0) for (start, end) in slices])
    return 100 * (np.mean(pred_rx1day, axis=0) - np.mean(gt_rx1day, axis=0)) / np.mean(gt_rx1day, axis=0)


def interannual_var_ratio(pred, gt, start_year=2011, end_year=2020):
    slices = get_year_slices(start_year, end_year)

    # 1. Annual mean per year
    pred_means = np.array([np.mean(pred[start:end, :], axis=0) for (start, end) in slices])
    gt_means = np.array([np.mean(gt[start:end, :], axis=0) for (start, end) in slices])

    # 2. Standard deviation across annual means
    pred_std = np.std(pred_means, axis=0, ddof=0)
    gt_std = np.std(gt_means, axis=0, ddof=0)

    return pred_std / gt_std


def bs_threshold_gaussian(obs, mean, std, thr):
    """
    Calculate Brier score for Gaussian predictions at specified threshold(s).
    """
    mean = np.asarray(mean)
    std = np.asarray(std)
    obs = np.asarray(obs)
    if isinstance(thr, np.ndarray):
        assert thr.ndim == obs.ndim, 'thr must have the same dims as obs if passed as ndarray'
        thr_expanded = np.expand_dims(thr, 0)
        scalar_thr = True
    else:
        thr = np.asarray(thr, dtype=float)
        assert thr.ndim <= 1, "thr must be scalar, 1-D, or np.ndarray"
        thr_expanded = thr.reshape((-1,) + (1,) * obs.ndim)
        scalar_thr = thr.size == 1

    mean_expanded = np.expand_dims(mean, 0)
    std_expanded = np.expand_dims(std, 0)

    pred_exc_prob = scp.norm.cdf(thr_expanded, loc=mean_expanded, scale=std_expanded)
    obs_exc = (obs <= thr_expanded).astype(float)
    bs = (obs_exc - pred_exc_prob) ** 2
    return bs if not scalar_thr else bs.squeeze(0)


def crps_gaussian(y, mean, sigma):
    return crps_gaussian_(x=y, mu=mean, sig=sigma)


def pdf_bernoulli_gamma(x, p, alpha, scale, shift=0.1):
    x = np.asarray(x, dtype=float)
    dens = np.zeros_like(x, dtype=float)
    mask = x > shift
    if np.any(mask):
        z = x[mask] - shift
        dens[mask] = p * scp.gamma.pdf(z, a=alpha, scale=scale)
    return dens


def _cdf_bernoulli_gamma(x, p, alpha, scale, shift=0.1):
    """
    CDF of Bernoulli-Gamma mixture distribution:
        X = 0           with probability 1 - p
        X = shift + Z   with probability p, where Z ~ Gamma(alpha, scale)
    """
    return np.where(
        x <= shift,
        1.0 - p,
        1.0 - p + p * scp.gamma.cdf(x - shift, a=alpha, scale=scale)
    )


def bs_threshold_bernoulli_gamma(obs, p, alpha, scale, thr, shift=0.1):
    """
    Brier score for thresholded Bernoulli-Gamma precipitation distribution.
    """
    obs = np.asarray(obs, dtype=float)
    p = np.asarray(p, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if isinstance(thr, np.ndarray):
        assert thr.ndim == obs.ndim, 'thr must have the same dims as obs'
        thr_expanded = np.expand_dims(thr, 0)
        scalar_thr = True
    else:
        thr = np.asarray(thr, dtype=float)
        assert thr.ndim <= 1, "thr must be scalar, 1-D, or np.ndarray"
        thr_expanded = thr.reshape((-1,) + (1,) * obs.ndim)
        scalar_thr = thr.size == 1

    obs_exp = np.expand_dims(obs, 0)
    p_exp = np.expand_dims(p, 0)
    alpha_exp = np.expand_dims(alpha, 0)
    scale_exp = np.expand_dims(scale, 0)

    pred_prob = _cdf_bernoulli_gamma(
        thr_expanded, p_exp, alpha_exp, scale_exp, shift=shift
    )
    obs_event = (obs_exp <= thr_expanded).astype(float)

    bs = (obs_event - pred_prob) ** 2
    bs[np.isnan(obs_exp)] = np.nan

    return bs.squeeze(0) if scalar_thr else bs


def gini_gamma(alpha):
    """Returns the Gini ratio for Gamma(shape=alpha, scale=1) in vectorized form."""
    alpha = np.asarray(alpha, dtype=float)
    return np.exp(
        gammaln(alpha + 0.5) - (0.5 * np.log(np.pi) + gammaln(alpha + 1.0))
    )


def crps_bernoulli_gamma(y, p, alpha, scale, thr=0.1):
    """
    CRPS closed-form expression for Bernoulli-Gamma mixture distribution:
        X = 0           with probability 1 - p
        X = thr + Z     with probability p, where Z ~ Gamma(alpha, scale)
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    scale = np.asarray(scale, dtype=float)

    mu = alpha * scale
    w = y - thr

    G1 = scp.gamma.cdf(w, a=alpha, scale=scale)
    G2 = scp.gamma.cdf(w, a=alpha + 1, scale=scale)

    eta = np.where(w >= 0,
                   w * (2 * G1 - 1) - mu * (2 * G2 - 1),
                   mu - w)

    gini = gini_gamma(alpha)

    crps = (
        (1 - p) * np.abs(y)
        + p * eta
        - p * (1 - p) * (thr + mu)
        - (p ** 2) * mu * gini
    )
    return crps


def compute_brier_score(pred, obs, model_type, threshold, bg_shift=0.1):
    if model_type == 'gaussian':
        mean = pred['mean']
        std = pred['sigma']
        return bs_threshold_gaussian(obs, mean, std, threshold).mean(0)

    elif model_type == 'bernoulli_gamma':
        p = pred['p']
        alpha = pred['shape']
        scale = pred['scale']
        return bs_threshold_bernoulli_gamma(obs, p, alpha, scale, threshold, shift=bg_shift).mean(0)

    elif model_type in ['diffusion', 'deterministic', 'multivariate']:
        pred_det = np.asarray(pred['determ_preds'])
        obs = np.asarray(obs)
        assert pred_det.shape == obs.shape
        threshold = np.asarray(threshold)
        return (((pred_det > threshold).astype(float) - (obs > threshold).astype(float)) ** 2).mean(0)
    else:
        raise ValueError(f"Unsupported model type '{model_type}'.")


def compute_crps(pred, obs, model_type, bg_shift=0.1):
    if model_type == 'gaussian':
        mean = pred['mean']
        std = pred['sigma']
        return crps_gaussian(obs, mean, std).mean(0)

    elif model_type == 'bernoulli_gamma':
        p = pred['p']
        alpha = pred['shape']
        scale = pred['scale']
        return crps_bernoulli_gamma(obs, p, alpha, scale, thr=bg_shift).mean(0)

    elif model_type in ['diffusion', 'deterministic', 'multivariate']:
        assert pred['determ_preds'].shape == obs.shape
        return mae(pred['determ_preds'], obs)

    else:
        raise ValueError(f"Unsupported model type '{model_type}'.")


def compute_ssim(pred, obs, reshaping_mask, data_range):
    time_dim, spat_dim = pred.shape
    assert np.sum(reshaping_mask) == spat_dim
    ssim_value = np.zeros(spat_dim, dtype=np.float32)
    full_shape = reshaping_mask.shape
    for pr_, obs_ in zip(pred, obs):
        map_pred_t = np.empty(full_shape, dtype=np.float32)
        map_gt_t = np.empty(full_shape, dtype=np.float32)

        map_pred_t[reshaping_mask] = pr_
        map_pred_t[~reshaping_mask] = np.mean(pr_)

        map_gt_t[reshaping_mask] = obs_
        map_gt_t[~reshaping_mask] = np.mean(obs_)
        ssim_value += ssim(map_pred_t, map_gt_t, data_range=data_range, full=True)[-1][reshaping_mask]

    return ssim_value / time_dim


def compute_centred_coord_array(M, N):
    """
    Compute a 2D coordinate array, where the origin is at the center.
    """
    if M % 2 == 1:
        s1 = np.s_[-int(M / 2): int(M / 2) + 1]
    else:
        s1 = np.s_[-int(M / 2): int(M / 2)]

    if N % 2 == 1:
        s2 = np.s_[-int(N / 2): int(N / 2) + 1]
    else:
        s2 = np.s_[-int(N / 2): int(N / 2)]

    YC, XC = np.ogrid[s1, s2]
    return YC, XC


def rapsd(
    field, fft_method=None, return_freq=False, d=1.0, normalize=False, **fft_kwargs
):
    """
    Compute radially averaged power spectral density (RAPSD) from a 2D field.
    """
    if len(field.shape) != 2:
        raise ValueError(
            f"{len(field.shape)} dimensions found, expected 2"
        )

    if np.sum(np.isnan(field)) > 0:
        raise ValueError("Input field should not contain NaNs.")

    m, n = field.shape

    yc, xc = compute_centred_coord_array(m, n)
    r_grid = np.sqrt(xc * xc + yc * yc).round()
    l = max(field.shape[0], field.shape[1])

    if l % 2 == 1:
        r_range = np.arange(0, int(l / 2) + 1)
    else:
        r_range = np.arange(0, int(l / 2))

    if fft_method is not None:
        psd = fft_method.fftshift(fft_method.fft2(field, **fft_kwargs))
        psd = np.abs(psd) ** 2 / psd.size
    else:
        psd = field

    result = []
    for r in r_range:
        mask = r_grid == r
        psd_vals = psd[mask]
        result.append(np.mean(psd_vals))

    result = np.array(result)

    if normalize:
        result /= np.sum(result)

    if return_freq:
        freq = np.fft.fftfreq(l, d=d)
        freq = freq[r_range]
        return result, freq
    else:
        return result