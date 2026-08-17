"""
Compute multivariate and probabilistic metrics (Energy Score, Variogram Score)
for an ensemble of predictions from stochastic baseline models (DeepESD-STO / UNet-STO).
Reads .npz files produced by train_benchmark.py.
"""
import numpy as np
import os
import argparse
from tqdm import tqdm
import scoringrules as sr

from utils.domain_config import get_domain_config


def predict_gaussian(mean, s_dev, n=1):
    """Draw n stochastic realizations from Gaussian distributions N(mean, s_dev^2)."""
    assert mean.shape == s_dev.shape
    return np.random.normal(loc=mean, scale=s_dev, size=(n, *s_dev.shape)).astype(np.float32)


def predict_bernoulli_gamma(shape, scale, p, n=1, threshold=0.1):
    """Draw n stochastic realizations from Bernoulli-Gamma precipitation distribution."""
    desired_shape = (n, *shape.shape)
    p_random = np.random.uniform(0, 1, size=desired_shape).astype(np.float32)
    occurrence = (p >= p_random).astype(np.float32)

    amount = np.random.gamma(shape=shape, scale=scale, size=desired_shape).astype(np.float32)
    epsilon = 1e-06
    effective_threshold = threshold - epsilon
    amount = amount + effective_threshold
    return occurrence * amount


def load_param_array(npz_obj, keys, mask=None):
    """Extract array matching one of the candidate keys and apply mask if 3D."""
    found_key = None
    for k in keys:
        if k in npz_obj:
            found_key = k
            break
    if found_key is None:
        raise KeyError(f"None of the keys {keys} found in .npz archive (available: {list(npz_obj.keys())})")

    arr = npz_obj[found_key]
    if arr.ndim == 3 and mask is not None:
        return arr[:, mask]
    return arr


def main(args):
    domain_cfg = get_domain_config(args.domain)
    main_path = os.path.dirname(os.path.abspath(__file__))
    results_dir = args.results_dir if args.results_dir else os.path.join(main_path, "results", "benchmarks")

    # Determine default paths if not explicitly provided
    domain_suffix = domain_cfg.name.lower()
    tasmax_path = args.tasmax_file or os.path.join(results_dir, f"predicciones_deepesd_STO_tasmax_{domain_suffix}.npz")
    tasmin_path = args.tasmin_file or os.path.join(results_dir, f"predicciones_deepesd_STO_tasmin_{domain_suffix}.npz")
    pr_path = args.pr_file or os.path.join(results_dir, f"predicciones_unet_STO_pr_{domain_suffix}.npz")

    # Fallback to local directory if not found in results_dir
    if not os.path.exists(tasmax_path):
        local_candidate = os.path.join(main_path, f"predicciones_deepesd_STO_tasmax_{domain_suffix}.npz")
        if os.path.exists(local_candidate):
            tasmax_path = local_candidate

    if not os.path.exists(tasmin_path):
        local_candidate = os.path.join(main_path, f"predicciones_deepesd_STO_tasmin_{domain_suffix}.npz")
        if os.path.exists(local_candidate):
            tasmin_path = local_candidate

    if not os.path.exists(pr_path):
        local_candidate = os.path.join(main_path, f"predicciones_unet_STO_pr_{domain_suffix}.npz")
        if os.path.exists(local_candidate):
            pr_path = local_candidate

    print(f"--- Multivariate STO Evaluation ({domain_cfg.name}) ---")
    print(f"Loading tasmax STO from: {tasmax_path}")
    print(f"Loading tasmin STO from: {tasmin_path}")
    print(f"Loading pr STO from:     {pr_path}")

    if not os.path.exists(tasmax_path) or not os.path.exists(tasmin_path) or not os.path.exists(pr_path):
        raise FileNotFoundError(
            f"Could not find one or more required .npz prediction files:\n"
            f"  - tasmax: {tasmax_path} (exists: {os.path.exists(tasmax_path)})\n"
            f"  - tasmin: {tasmin_path} (exists: {os.path.exists(tasmin_path)})\n"
            f"  - pr:     {pr_path} (exists: {os.path.exists(pr_path)})\n"
            f"Please run `train_benchmark.py` with `--loss STO` or specify file paths explicitly via `--tasmax_file`, `--tasmin_file`, `--pr_file`."
        )

    # 1. Load Ground Truth observations
    dataset_cls = domain_cfg.rocio_dataset
    ds = dataset_cls('test', nanimputation=False, prec_log_transform=False)
    iberian_mask = ds.iberian_mask
    gts = ds.data[:, :, iberian_mask].copy().astype(np.float32)

    var_to_channel_idx = {('prec' if var == 'precipitation' else var): idx for idx, var in enumerate(ds.variables)}
    prec_idx = var_to_channel_idx['prec']

    # 2. Load distributional parameters from .npz files
    tasmax_npz = np.load(tasmax_path)
    tasmin_npz = np.load(tasmin_path)
    pr_npz = np.load(pr_path)

    mean_maxtemp = load_param_array(tasmax_npz, ['mean'], iberian_mask).astype(np.float32)
    std_dev_maxtemp = load_param_array(tasmax_npz, ['std', 'sigma'], iberian_mask).astype(np.float32)

    mean_mintemp = load_param_array(tasmin_npz, ['mean'], iberian_mask).astype(np.float32)
    std_dev_mintemp = load_param_array(tasmin_npz, ['std', 'sigma'], iberian_mask).astype(np.float32)

    p_prec = load_param_array(pr_npz, ['p'], iberian_mask).astype(np.float32)
    shape_prec = load_param_array(pr_npz, ['shape'], iberian_mask).astype(np.float32)
    scale_prec = load_param_array(pr_npz, ['scale'], iberian_mask).astype(np.float32)

    days, n_vars, n_points = gts.shape
    print(f"Dataset shape: {days} days, {n_vars} variables, {n_points} masked grid points")
    print(f"Ensemble size: {args.nmembers} stochastic members")

    # 3. Log-transform and standardize Ground Truth observations
    gts_scaled = gts.copy()
    gts_scaled[:, prec_idx, :] = np.log1p(gts_scaled[:, prec_idx, :])
    gt_mean = gts_scaled.mean(axis=0, keepdims=True)
    gt_std = gts_scaled.std(axis=0, keepdims=True)
    gts_scaled = (gts_scaled - gt_mean) / gt_std

    # 4. Compute metrics across days
    energy_score = np.empty((days, n_points), dtype=np.float32)
    variogram_score_p0_5 = np.empty((days, n_points), dtype=np.float32)
    variogram_score_p1 = np.empty((days, n_points), dtype=np.float32)
    variogram_score_p2 = np.empty((days, n_points), dtype=np.float32)
    tmax_greater_tmin_rate = np.empty(days, dtype=np.float32)

    for d in tqdm(range(days), desc="Computing Energy & Variogram Scores day-wise"):
        y_true = gts_scaled[d]  # (n_vars, n_points)

        # Generate stochastic ensemble realizations for day d
        preds_maxtemp = predict_gaussian(mean_maxtemp[d], std_dev_maxtemp[d], n=args.nmembers)
        preds_mintemp = predict_gaussian(mean_mintemp[d], std_dev_mintemp[d], n=args.nmembers)
        preds_prec = predict_bernoulli_gamma(shape_prec[d], scale_prec[d], p_prec[d], n=args.nmembers)

        # Physical consistency check (Tmax > Tmin)
        tmax_greater_tmin_rate[d] = np.mean(preds_maxtemp > preds_mintemp)

        # Stack and normalize simulated ensemble
        fct = np.stack([preds_maxtemp, preds_mintemp, np.log1p(preds_prec)], axis=1)  # (nmembers, n_vars, n_points)
        fct = (fct - gt_mean) / gt_std

        energy_score[d] = sr.es_ensemble(y_true, fct, m_axis=0, v_axis=1)
        variogram_score_p0_5[d] = sr.vs_ensemble(y_true, fct, m_axis=0, v_axis=1, p=0.5)
        variogram_score_p1[d] = sr.vs_ensemble(y_true, fct, m_axis=0, v_axis=1, p=1.0)
        variogram_score_p2[d] = sr.vs_ensemble(y_true, fct, m_axis=0, v_axis=1, p=2.0)

    print("\n" + "=" * 50)
    print(f" MULTIVARIATE STOCHASTIC ENSEMBLE RESULTS ({args.nmembers} members) ")
    print("=" * 50)
    print(f"Energy Score (Median):           {np.median(energy_score):.4f}")
    print(f"Energy Score (Mean):             {np.mean(energy_score):.4f}")
    print(f"Variogram Score p=0.5 (Median):  {np.median(variogram_score_p0_5):.4f}")
    print(f"Variogram Score p=1.0 (Median):  {np.median(variogram_score_p1):.4f}")
    print(f"Variogram Score p=2.0 (Median):  {np.median(variogram_score_p2):.4f}")
    print(f"Physical Consistency Tmax > Tmin: {np.mean(tmax_greater_tmin_rate) * 100:.2f}%")

    if args.save_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
        np.savez_compressed(
            args.save_path,
            ES=energy_score,
            VS_p0_5=variogram_score_p0_5,
            VS_p1=variogram_score_p1,
            VS_p2=variogram_score_p2,
            consistency_tmax_tmin=tmax_greater_tmin_rate
        )
        print(f"Results saved to: {args.save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multivariate metrics on stochastic baseline ensembles")
    parser.add_argument("--domain", type=str, choices=['Canary', 'Iberian', 'canary', 'iberian'], default="Canary",
                        help="Domain ('Canary' or 'Iberian').")
    parser.add_argument("--nmembers", type=int, default=20, help="Number of stochastic ensemble realizations.")
    parser.add_argument("--tasmax_file", type=str, default=None, help="Path to tasmax STO .npz prediction file.")
    parser.add_argument("--tasmin_file", type=str, default=None, help="Path to tasmin STO .npz prediction file.")
    parser.add_argument("--pr_file", type=str, default=None, help="Path to pr STO .npz prediction file.")
    parser.add_argument("--results_dir", type=str, default=None, help="Directory containing STO prediction .npz files.")
    parser.add_argument("--save_path", type=str, default=None, help="Optional path to save computed metrics .npz.")
    args = parser.parse_args()
    main(args)