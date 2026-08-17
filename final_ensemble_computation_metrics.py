"""
Compute multivariate and probabilistic metrics for an ensemble of predictions (ClimDiT / ClimDiT-RF Ensembles).
Calculates CRPS, Brier Scores for extreme thresholds, Energy Score, Variogram Score, and Tmax > Tmin consistency.
"""
import numpy as np
import os
import glob
import argparse
from tqdm import tqdm
import scoringrules as sr
import properscoring as ps

from utils.domain_config import get_domain_config


def main(args):
    domain_cfg = get_domain_config(args.domain)
    main_path = os.path.dirname(os.path.abspath(__file__))

    # Locate prediction ensemble files
    if args.samples_pattern:
        pattern = args.samples_pattern
    else:
        pattern = os.path.join(main_path, "results", f"samples_ensemble_*_{domain_cfg.name.lower()}*", "*.npz")

    files = sorted(glob.glob(pattern))
    if len(files) == 0:
        # Fallback to local samples directory
        pattern = os.path.join(main_path, "samples", "*.npz")
        files = sorted(glob.glob(pattern))

    if len(files) == 0:
        raise FileNotFoundError(
            f"No ensemble .npz prediction files found matching pattern:\n  '{pattern}'\n"
            f"Please run `sample.py` or `sample_rf.py` with `--num-samples <N>` and specify `--samples_pattern <glob_pattern>`."
        )

    n_members_total = len(files)
    requested_sizes = [int(s) for s in args.ensemble_sizes.split(',')]
    requested_sizes = [s for s in requested_sizes if s <= n_members_total]
    if len(requested_sizes) == 0:
        requested_sizes = [n_members_total]

    print(f"--- Ensemble Metrics Evaluation ({domain_cfg.name} Domain) ---")
    print(f"Found {n_members_total} ensemble realization files.")
    print(f"Evaluating ensemble sizes: {requested_sizes}")

    # 1. Ground Truth observations
    dataset_cls = domain_cfg.rocio_dataset
    ds = dataset_cls('test', nanimputation=False, prec_log_transform=False)
    iberian_mask = ds.iberian_mask
    gts_raw = ds.data[:, :, iberian_mask].astype(np.float32)

    var_to_channel_idx = {('prec' if var == 'precipitation' else var): idx for idx, var in enumerate(ds.variables)}
    prec_idx = var_to_channel_idx['prec']
    tmax_idx = var_to_channel_idx['maxtemp']
    tmin_idx = var_to_channel_idx['mintemp']

    days, n_vars, n_points = gts_raw.shape
    print(f"Dataset: {days} days, {n_vars} variables, {n_points} points")

    # 2. Load all raw ensemble predictions into memory
    ens_raw = np.empty((n_members_total, days, n_vars, n_points), dtype=np.float32)
    for i, f in enumerate(tqdm(files, desc="Reading ensemble members")):
        data = np.load(f)
        preds = data["preds"].astype(np.float32)
        if preds.ndim == 4 and preds.shape[1] == n_vars:
            ens_raw[i] = preds[:, :, iberian_mask] if preds.shape[2:] == iberian_mask.shape else preds[0]
        else:
            ens_raw[i] = preds

    # 3. Ground Truth scaling parameters
    gts_scaled = gts_raw.copy()
    gts_scaled[:, prec_idx, :] = np.log1p(gts_scaled[:, prec_idx, :])
    gt_mean = gts_scaled.mean(axis=0, keepdims=True)
    gt_std = gts_scaled.std(axis=0, keepdims=True)
    gts_scaled = (gts_scaled - gt_mean) / gt_std

    # 4. Thresholds for Brier Score
    bs_configs = {
        'p98_maxtemp': ('percentile', 98, 'maxtemp'),
        'p02_mintemp': ('percentile', 2, 'mintemp'),
        'p99_prec': ('percentile', 99, 'prec'),
        '10mm_prec': ('absolute', 10, 'prec'),
        '1mm_prec': ('absolute', 1, 'prec')
    }

    calculated_thresholds = {}
    for key, (t_type, val, var_name) in bs_configs.items():
        idx = var_to_channel_idx[var_name]
        if t_type == 'percentile':
            calculated_thresholds[key] = np.percentile(gts_raw[:, idx, :], val, axis=0)
        elif t_type == 'absolute':
            calculated_thresholds[key] = val

    vs_p_values = [0.5, 1.0, 2.0]

    # 5. Main loop over ensemble sizes
    for n_samples in requested_sizes:
        print(f"\n{'='*50}")
        print(f" Computing metrics for N={n_samples} ensemble members ")
        print(f"{'='*50}")

        energy_score = np.empty((days, n_points), dtype=np.float32)
        variogram_scores = {p: np.empty((days, n_points), dtype=np.float32) for p in vs_p_values}
        tmax_greater_tmin = np.empty((days, n_points), dtype=np.float32)

        crps_full = np.empty_like(gts_raw)
        mean_pred = np.empty_like(gts_raw)
        bs_full = {thr_key: np.empty((days, n_points), dtype=np.float32) for thr_key in calculated_thresholds.keys()}

        sub_ens_raw = ens_raw[:n_samples]

        for d in tqdm(range(days), desc=f"Evaluating N={n_samples}"):
            y_true_r = gts_raw[d]
            y_true_s = gts_scaled[d]

            fct_r = sub_ens_raw[:, d]

            mean_pred[d] = fct_r.mean(axis=0)

            # Probabilistic metrics
            for v in range(n_vars):
                crps_full[d, v] = ps.crps_ensemble(y_true_r[v], fct_r[:, v, :].T)

            # Brier Scores
            for thr_key, thr_val in calculated_thresholds.items():
                var_name = bs_configs[thr_key][2]
                v_idx = var_to_channel_idx[var_name]

                if thr_key == 'p02_mintemp':
                    obs_binary = (y_true_r[v_idx] < thr_val).astype(np.float32)
                    prob_forecast = np.mean(fct_r[:, v_idx, :] < thr_val, axis=0)
                else:
                    obs_binary = (y_true_r[v_idx] > thr_val).astype(np.float32)
                    prob_forecast = np.mean(fct_r[:, v_idx, :] > thr_val, axis=0)

                bs_full[thr_key][d] = ps.brier_score(obs_binary, prob_forecast)

            # Physical consistency
            tmax_greater_tmin[d] = (fct_r[:, tmax_idx, :] > fct_r[:, tmin_idx, :]).mean(axis=0)

            # Scaled multivariate metrics
            fct_s = fct_r.copy()
            fct_s[:, prec_idx, :] = np.log1p(fct_s[:, prec_idx, :])
            fct_s = (fct_s - gt_mean) / gt_std

            energy_score[d] = sr.es_ensemble(y_true_s, fct_s, m_axis=0, v_axis=1)
            for p in vs_p_values:
                variogram_scores[p][d] = sr.vs_ensemble(y_true_s, fct_s, m_axis=0, v_axis=1, p=p)

        print(f"\n--- Results Summary (N={n_samples} members) ---")
        print(f"  Energy Score (Mean):            {np.mean(energy_score):.4f}")
        print(f"  Energy Score (Median):          {np.median(energy_score):.4f}")
        for p in vs_p_values:
            print(f"  Variogram Score p={p} (Median): {np.median(variogram_scores[p]):.4f}")
        print(f"  CRPS Tmax:                      {np.mean(crps_full[:, tmax_idx, :]):.4f}")
        print(f"  CRPS Tmin:                      {np.mean(crps_full[:, tmin_idx, :]):.4f}")
        print(f"  CRPS Precipitation:             {np.mean(crps_full[:, prec_idx, :]):.4f}")
        print(f"  Tmax > Tmin Consistency:        {np.mean(tmax_greater_tmin) * 100:.2f}%")

        if args.save_path:
            save_file = args.save_path.format(n_samples=n_samples, domain=domain_cfg.name)
            os.makedirs(os.path.dirname(os.path.abspath(save_file)), exist_ok=True)
            results_dict = {
                'gts': gts_raw,
                'preds': mean_pred,
                'ES': energy_score,
                'crps': crps_full,
                'TmaxGreaterTmin': tmax_greater_tmin
            }
            for p in vs_p_values:
                results_dict[f'VS_p{str(p).replace(".", "_")}'] = variogram_scores[p]
            for key in calculated_thresholds.keys():
                results_dict[f'{key}'] = bs_full[key]

            np.savez_compressed(save_file, **results_dict)
            print(f"Results saved to: {save_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute probabilistic and multivariate ensemble metrics")
    parser.add_argument("--domain", type=str, choices=['Canary', 'Iberian', 'canary', 'iberian'], default="Canary")
    parser.add_argument("--samples_pattern", type=str, default=None,
                        help="Glob pattern matching ensemble .npz prediction files.")
    parser.add_argument("--ensemble_sizes", type=str, default="1,20,50,100",
                        help="Comma-separated list of ensemble sizes to evaluate (e.g., '1,20,50,100').")
    parser.add_argument("--save_path", type=str, default=None,
                        help="Optional output template path for saving metrics (e.g. 'results/metrics_{domain}_N{n_samples}.npz').")
    args = parser.parse_args()
    main(args)