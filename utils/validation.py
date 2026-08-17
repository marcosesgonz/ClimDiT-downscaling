"""
Unified evaluation and validation routines for generative downscaling models (ClimDiT & ClimDiT-RF).
Computes normalized and physical spatial RMSE, extreme percentile biases (P02, P98), and Composite Validation Score.
"""
from time import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from diffusers import AutoencoderKL


def perform_validation_balanced(
    accelerator: Accelerator,
    ema_model: torch.nn.Module,
    vae: AutoencoderKL | None,
    sampler,
    val_loader: DataLoader,
    rocio_dataset_for_utils,
    latent_size: list,
    global_step: int,
    vae_scale_factor: float,
    save_predictions: bool = False,
    extremes_weight: float = 0.25,
    metric_prefix: str = "val",
    save_predictions_pth: str | None = None,
):
    ema_model.eval()

    # Spatial mask and variable names
    iberian_mask_np = rocio_dataset_for_utils.iberian_mask
    mask_h_indices, mask_w_indices = np.where(iberian_mask_np)
    variable_keys = ['MaxT', 'MinT', 'Prec']

    all_masked_preds_norm = []
    all_masked_gts_norm = []

    accelerator.print(f"\n---- Starting Evaluation ({metric_prefix.upper()}) @ Step {global_step} ----")
    val_start_time = time()

    unwrapped_ema = accelerator.unwrap_model(ema_model)
    model_in_channels = getattr(unwrapped_ema, 'in_channels', 4)
    unwrapped_vae = accelerator.unwrap_model(vae) if vae is not None else None

    # Handle RectifiedFlow wrapper vs GaussianDiffusion sampler
    is_rf = hasattr(sampler, 'sample_stochastic') or hasattr(sampler, 'sample_euler')

    if is_rf:
        original_model = sampler.model
        sampler.model = ema_model

    with torch.no_grad():
        for y_val, x_val_gt in val_loader:
            model_kwargs = dict(y=y_val)

            if is_rf:
                shape = (y_val.shape[0], model_in_channels, *latent_size)
                generated_latents = sampler.sample_stochastic(
                    shape=shape,
                    steps=100,
                    model_kwargs=model_kwargs,
                    device=accelerator.device
                )
            else:
                z = torch.randn(
                    y_val.shape[0], model_in_channels, *latent_size,
                    device=accelerator.device
                )
                generated_latents = sampler.p_sample_loop(
                    ema_model.forward, z.shape, z, clip_denoised=False,
                    model_kwargs=model_kwargs, progress=False, device=accelerator.device
                )

            # Decode only if VAE is present
            if unwrapped_vae is not None:
                recon_hr_norm = unwrapped_vae.decode(generated_latents / vae_scale_factor).sample
            else:
                recon_hr_norm = generated_latents

            gathered_recons_norm, gathered_x_true_norm = accelerator.gather_for_metrics((recon_hr_norm, x_val_gt))

            if accelerator.is_main_process:
                recons_norm_np = gathered_recons_norm.cpu().numpy()
                gt_norm_np = gathered_x_true_norm.cpu().numpy()

                masked_preds_norm = recons_norm_np[:, :, mask_h_indices, mask_w_indices]
                masked_gts_norm = gt_norm_np[:, :, mask_h_indices, mask_w_indices]

                all_masked_preds_norm.append(masked_preds_norm)
                all_masked_gts_norm.append(masked_gts_norm)

    if is_rf:
        sampler.model = original_model

    accelerator.wait_for_everyone()

    composite_score = float('inf')

    if accelerator.is_main_process:
        preds_norm_array = np.concatenate(all_masked_preds_norm, axis=0)
        gts_norm_array = np.concatenate(all_masked_gts_norm, axis=0)

        metrics_log = {}
        total_norm_score_sum = 0

        accelerator.print(f"--- {metric_prefix.upper()} Metrics (Score based on NORMALIZED data) ---")

        # 1. Normalized Score
        for i, var_name in enumerate(variable_keys):
            p_var = preds_norm_array[:, i, :]
            g_var = gts_norm_array[:, i, :]

            mse_norm = np.mean((p_var - g_var) ** 2, axis=0)
            spatial_mean_rmse_norm = np.mean(np.sqrt(mse_norm))

            p98_pred = np.percentile(p_var, 98, axis=0)
            p98_gt = np.percentile(g_var, 98, axis=0)
            spatial_mean_bias_p98_norm = np.mean(p98_pred - p98_gt)
            spatial_mae_bias_p98_norm = np.mean(np.abs(p98_pred - p98_gt))
            spatial_rmse_bias_p98_norm = np.sqrt(np.mean((p98_pred - p98_gt) ** 2))

            p02_pred = np.percentile(p_var, 2, axis=0)
            p02_gt = np.percentile(g_var, 2, axis=0)
            spatial_mean_bias_p02_norm = np.mean(p02_pred - p02_gt)
            spatial_mae_bias_p02_norm = np.mean(np.abs(p02_pred - p02_gt))
            spatial_rmse_bias_p02_norm = np.sqrt(np.mean((p02_pred - p02_gt) ** 2))

            var_score_norm = spatial_mean_rmse_norm + extremes_weight * (spatial_rmse_bias_p98_norm + spatial_rmse_bias_p02_norm)
            total_norm_score_sum += var_score_norm

            metrics_log[f"{metric_prefix}_norm/{var_name}_rmse_spatial_mean"] = spatial_mean_rmse_norm
            metrics_log[f"{metric_prefix}_norm/{var_name}_score"] = var_score_norm
            metrics_log[f"{metric_prefix}_norm/{var_name}_p02_bias"] = spatial_mean_bias_p02_norm
            metrics_log[f"{metric_prefix}_norm/{var_name}_p02_bias_mae"] = spatial_mae_bias_p02_norm
            metrics_log[f"{metric_prefix}_norm/{var_name}_p02_bias_rmse"] = spatial_rmse_bias_p02_norm
            metrics_log[f"{metric_prefix}_norm/{var_name}_p98_bias"] = spatial_mean_bias_p98_norm
            metrics_log[f"{metric_prefix}_norm/{var_name}_p98_bias_mae"] = spatial_mae_bias_p98_norm
            metrics_log[f"{metric_prefix}_norm/{var_name}_p98_bias_rmse"] = spatial_rmse_bias_p98_norm
            metrics_log[f"{metric_prefix}_norm/{var_name}_biases_spatial_mean"] = abs(spatial_mean_bias_p98_norm) + abs(spatial_mean_bias_p02_norm)

        composite_score = total_norm_score_sum / len(variable_keys)
        metrics_log[f"{metric_prefix}/composite_score"] = composite_score

        # 2. Physical Metrics
        preds_phys_array = rocio_dataset_for_utils.recover_raw(np.expand_dims(preds_norm_array, axis=-1)).squeeze(axis=-1)
        gts_phys_array = rocio_dataset_for_utils.recover_raw(np.expand_dims(gts_norm_array, axis=-1)).squeeze(axis=-1)

        for i, var_name in enumerate(variable_keys):
            p_phys = preds_phys_array[:, i, :]
            g_phys = gts_phys_array[:, i, :]

            rmse_phys = np.mean(np.sqrt(np.mean((p_phys - g_phys) ** 2, axis=0)))
            rmse_p98_phys = np.sqrt(np.mean((np.percentile(p_phys, 98, axis=0) - np.percentile(g_phys, 98, axis=0)) ** 2))
            rmse_p02_phys = np.sqrt(np.mean((np.percentile(p_phys, 2, axis=0) - np.percentile(g_phys, 2, axis=0)) ** 2))

            metrics_log[f"{metric_prefix}_physical/{var_name}_rmse"] = rmse_phys
            metrics_log[f"{metric_prefix}_physical/{var_name}_p98_rmse"] = rmse_p98_phys
            metrics_log[f"{metric_prefix}_physical/{var_name}_p02_rmse"] = rmse_p02_phys

            accelerator.print(
                f"{var_name} (Phys): RMSE={rmse_phys:.2f} | P02rmse={rmse_p02_phys:.2f} | P98rmse={rmse_p98_phys:.2f}"
            )

        accelerator.log(metrics_log, step=global_step)
        accelerator.print(f">>> {metric_prefix.upper()} GLOBAL COMPOSITE SCORE: {composite_score:.4f} <<<")

        if save_predictions and save_predictions_pth:
            suffix = "final_test" if metric_prefix == "test" else f"step_{global_step}"
            save_path = f"{save_predictions_pth.rstrip('.npz')}_{suffix}.npz"
            np.savez_compressed(save_path, preds=preds_phys_array, gts=gts_phys_array)
            accelerator.print(f"Predictions saved to {save_path}")

    val_end_time = time()
    accelerator.print(f"--- Evaluation Finished. Duration: {((val_end_time - val_start_time)/60):.2f} min ---")
    return composite_score
