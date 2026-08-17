"""
Quantitative evaluation script for climate VAE autoencoders (Canary and Iberian domains).
Computes spatial RMSE and latent distribution statistics.
"""
import argparse
import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from diffusers.models import AutoencoderKL
from datasets import ROCIOdataset, ROCIOdatasetCanarias
from accelerate import Accelerator
from utils.domain_config import get_domain_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation of VAE models for multivariate climate fields.")
    parser.add_argument('--domain', type=str, choices=['Canary', 'Iberian', 'canary', 'iberian'], default='Canary',
                        help="Target spatial domain to evaluate.")
    parser.add_argument('--batch_size', type=int, default=16,
                        help="Batch size for dataloader.")
    parser.add_argument('--kl_scale', type=float, default=1e-8,
                        help="KL divergence scale factor.")
    parser.add_argument('--save_results', action='store_true',
                        help="Save generated tensors and latents to an .npz file.")
    parser.add_argument('--vae_folder', type=str, default=None,
                        help="Path or folder name for the fine-tuned VAE checkpoint.")
    parser.add_argument('--preprocessing', type=str, choices=['normalize', 'standardize', 'mixed', 'mixed_scaling'], default='normalize',
                        help="Data preprocessing method.")
    return parser.parse_args()


def get_vae_path(main_path, domain, vae_folder=None):
    if vae_folder is not None:
        if os.path.exists(vae_folder):
            if os.path.exists(os.path.join(vae_folder, 'best')):
                return os.path.join(vae_folder, 'best')
            return vae_folder
        domain_cfg = get_domain_config(domain)
        target = os.path.join(main_path, domain_cfg.default_ckpt_dir, vae_folder)
        if os.path.exists(os.path.join(target, 'best')):
            return os.path.join(target, 'best')
        if os.path.exists(target):
            return target
        return vae_folder

    domain_cfg = get_domain_config(domain)
    default_path = os.path.join(main_path, domain_cfg.default_vae_dir)
    if os.path.exists(os.path.join(default_path, 'best')):
        return os.path.join(default_path, 'best')
    if os.path.exists(default_path):
        return default_path
    return "stabilityai/sdxl-vae"


def main():
    args = parse_args()

    accelerator = Accelerator()
    print(f"Active device: {accelerator.device}")
    main_path = os.path.dirname(os.path.abspath(__file__))
    domain_cfg = get_domain_config(args.domain)

    # Data loading
    ds_object = domain_cfg.rocio_dataset
    train_dataset = ds_object(data_split='train', prec_log_transform=True)
    val_dataset = ds_object(data_split='test', prec_log_transform=True)

    # Preprocessing
    if args.preprocessing == 'normalize':
        train_dataset = train_dataset.normalize()
        val_dataset = val_dataset.normalize(
            min_val=train_dataset.min_val, max_val=train_dataset.max_val)
    elif args.preprocessing == 'standardize':
        train_dataset = train_dataset.standarize()
        val_dataset = val_dataset.standarize(
            mean_val=train_dataset.mean_val, std_val=train_dataset.std_val)
    elif args.preprocessing in ['mixed', 'mixed_scaling']:
        train_dataset = train_dataset.apply_mixed_scaling()
        val_dataset = val_dataset.apply_mixed_scaling(
            temp_means=train_dataset.temp_means,
            temp_stds=train_dataset.temp_stds,
            prec_std=train_dataset.prec_std)

    spatial_mask_np = getattr(train_dataset, 'spatial_mask', getattr(train_dataset, 'iberian_mask', None))
    mask_tensor = torch.tensor(spatial_mask_np, dtype=torch.bool, device=accelerator.device)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Load VAE model
    vae_finetuned_path = get_vae_path(main_path, args.domain, args.vae_folder)
    print(f"[INFO] Loading VAE model from: {vae_finetuned_path}")
    vae = AutoencoderKL.from_pretrained(vae_finetuned_path)
    vae.eval()

    criterion = nn.MSELoss()
    if hasattr(val_dataset, 'variables') and 'tasmax' in val_dataset.variables:
        eval_vars = {'tasmax': 0, 'pr': 1}
    else:
        eval_vars = {'MaxT': 0, 'MinT': 1, 'Prec': 2}

    val_variables_losses = {k: 0.0 for k in eval_vars.keys()}
    vae, val_loader = accelerator.prepare(vae, val_loader)

    val_loss = 0
    val_mse_loss = 0
    all_masked_preds = []
    all_masked_gts = []
    all_z_means = []
    all_z_stds = []
    all_z_samples = []

    with torch.no_grad():
        for idx, batch in enumerate(val_loader):
            batch = batch.to(accelerator.device)

            model = vae.module if accelerator.num_processes > 1 else vae

            latent_distribution = model.encode(batch).latent_dist
            sampled_z = latent_distribution.sample()
            recon = model.decode(sampled_z).sample

            all_z_means.append(latent_distribution.mean.cpu().numpy())
            all_z_stds.append(latent_distribution.std.cpu().numpy())
            all_z_samples.append(sampled_z.cpu().numpy())

            masked_mse_loss = criterion(recon[:, :, mask_tensor], batch[:, :, mask_tensor])
            loss = masked_mse_loss + args.kl_scale * latent_distribution.kl().mean()

            print(f"Batch: {idx}/{len(val_loader)} - Loss: {loss.item():.6f}")

            unnorm_recon = train_dataset.recover_raw(recon.cpu().numpy())
            unnorm_batch = train_dataset.recover_raw(batch.cpu().numpy())

            for key, ch_idx in eval_vars.items():
                val_variables_losses[key] += np.mean((unnorm_recon[:, ch_idx, spatial_mask_np] - unnorm_batch[:, ch_idx, spatial_mask_np]) ** 2)

            val_mse_loss += masked_mse_loss.item()
            val_loss += loss.item()
            all_masked_preds.append(unnorm_recon)
            all_masked_gts.append(unnorm_batch)

    # Concatenate batches
    all_z_means = np.concatenate(all_z_means, axis=0)
    all_z_stds = np.concatenate(all_z_stds, axis=0)
    all_z_samples = np.concatenate(all_z_samples, axis=0)
    all_masked_gts = np.concatenate(all_masked_gts, axis=0)
    all_masked_preds = np.concatenate(all_masked_preds, axis=0)

    # Optional saving
    if args.save_results:
        vae_folder_name = os.path.basename(os.path.normpath(vae_finetuned_path))
        save_path = f'Results_VAE_{vae_folder_name}_{domain_cfg.name}_test_{args.preprocessing}.npz'
        np.savez(save_path,
                 gts=all_masked_gts,
                 preds=all_masked_preds,
                 z_mean=all_z_means,
                 z_std=all_z_stds)
        print(f"\n[INFO] Results saved to: {save_path}")

    val_mse_loss /= len(val_loader)
    val_loss /= len(val_loader)

    print("\n--- RMSE Evaluation Results ---")
    for key in val_variables_losses.keys():
        val_variables_losses[key] = np.sqrt(val_variables_losses[key] / len(val_loader))
        print(f'{key}: {val_variables_losses[key]:.5f}')

    print(f'\nVal Loss: {val_loss:.6f} | MSE Loss: {val_mse_loss:.6f}')

    # --------------------------------------------------------------------------
    # Latent Space Statistics
    # --------------------------------------------------------------------------
    print("\n--- Latent Space Statistics ---")
    print(f'Mean predicted Mu: {np.mean(all_z_means):.4f}')
    print(f'Mean predicted Sigma: {np.mean(all_z_stds):.4f}')

    print(f'Empirical Mean (Sampled Z): {np.mean(all_z_samples):.4f}')
    print(f'Empirical Std (Sampled Z): {np.std(all_z_samples):.4f}')
    print(f'Empirical Std (Z means): {np.std(all_z_means):.4f}')


if __name__ == "__main__":
    main()