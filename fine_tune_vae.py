"""
Fine-tune SDXL-VAE on normalized high-resolution climate fields (Tmax, Tmin, Precipitation).
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
from torch.utils.data import DataLoader
from diffusers.models import AutoencoderKL
from datasets import ROCIOdataset, ROCIOdatasetCanarias
import os
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed
import json
import argparse
from utils.domain_config import get_domain_config


def save_meta(path, epoch, best_val_mse):
    with open(os.path.join(path, 'training_meta.json'), 'w') as f:
        json.dump({
            "start_epoch": epoch,
            "best_val_mse_loss": best_val_mse
        }, f)


def load_meta(path, resume_train=False):
    meta_path = os.path.join(path, 'training_meta.json')
    if os.path.exists(meta_path) and resume_train:
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        return meta["start_epoch"] + 1, meta["best_val_mse_loss"]
    return 0, float("inf")


def mformat(n: float):
    s = f"{n:.10e}"
    base, exp = s.split('e')
    exp = int(exp)
    base = base.replace('.', '').rstrip('0')
    shifted_decimals = len(base) - 1
    adjusted_exp = exp + shifted_decimals
    return f"{base}m{abs(adjusted_exp)}"


# --- Final Test Evaluation Function ---
def evaluate_test_set(accelerator, config, args, output_dir_best, test_dataset):
    """
    Loads best checkpoint, executes inference on the test split, and computes reconstruction RMSE.
    """
    accelerator.print("\n" + "=" * 40)
    accelerator.print("   STARTING FINAL TEST EVALUATION")
    accelerator.print("=" * 40)

    # 1. Load best model
    accelerator.print(f"Loading best model from: {output_dir_best}")
    try:
        vae = AutoencoderKL.from_pretrained(output_dir_best, local_files_only=True)
    except Exception as e:
        accelerator.print(f"Error loading best model: {e}")
        return

    vae.eval()
    vae.to(accelerator.device)

    test_loader = DataLoader(test_dataset, batch_size=config['val_batch_size_per_gpu'], shuffle=False, num_workers=args.num_workers)

    # Spatial mask
    spatial_mask_np = getattr(test_dataset, 'spatial_mask', getattr(test_dataset, 'iberian_mask', None))

    # Evaluation variables
    if hasattr(test_dataset, 'variables') and 'tasmax' in test_dataset.variables:
        eval_vars = {'tasmax': 0, 'pr': 1}
    else:
        eval_vars = {'MaxT': 0, 'MinT': 1, 'Prec': 2}

    test_variables_losses = {k: 0.0 for k in eval_vars.keys()}
    all_masked_preds = []
    all_masked_gts = []

    # Inference loop
    accelerator.print("Running inference on Test set...")
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            batch = batch.to(accelerator.device)

            # Encode -> Decode
            latent_distribution = vae.encode(batch).latent_dist
            recon = vae.decode(latent_distribution.mode()).sample

            # Unnormalize back to raw physical scale
            unnorm_recon = test_dataset.recover_raw(recon.cpu().numpy())
            unnorm_batch = test_dataset.recover_raw(batch.cpu().numpy())

            # Variable-wise RMSE over spatial domain
            for key, ch_idx in eval_vars.items():
                diff_squared = (unnorm_recon[:, ch_idx, spatial_mask_np] - unnorm_batch[:, ch_idx, spatial_mask_np]) ** 2
                test_variables_losses[key] += np.mean(diff_squared)

            all_masked_preds.append(unnorm_recon)
            all_masked_gts.append(unnorm_batch)

    # 3. Consolidate results
    all_masked_gts = np.concatenate(all_masked_gts, axis=0)
    all_masked_preds = np.concatenate(all_masked_preds, axis=0)

    print("\n--- Test Set Results (RMSE) ---")
    for key in test_variables_losses.keys():
        rmse = np.sqrt(test_variables_losses[key] / len(test_loader))
        test_variables_losses[key] = rmse
        print(f'{key}: {rmse:.5f}')

    # 4. Save results
    save_path = os.path.dirname(output_dir_best)

    npz_path = os.path.join(save_path, 'VAE_test_predictions.npz')
    np.savez(npz_path, gts=all_masked_gts, preds=all_masked_preds)

    accelerator.print(f"Saved predictions to: {npz_path}")
    accelerator.print("=" * 40 + "\n")


# ---------------------- CONFIGURATION ---------------------- #
def main(args):
    set_seed(args.seed)
    domain_cfg = get_domain_config(args.domain)

    scaling_type = {'standardize': "Std", 'normalize': "Norm", 'mixed_scaling': "Mixed"}[args.preprocessing]

    accelerator = Accelerator(log_with='wandb', gradient_accumulation_steps=args.gradient_accumulation_steps)
    name_experiment = f'VAE_SDXL_{domain_cfg.name}_{scaling_type}_kl{mformat(args.kl_scale)}_TotalB{args.batch_size_per_device*accelerator.num_processes}_lr{mformat(args.lr)}_PrecLogT'
    config = {
        "batch_size_per_gpu": args.batch_size_per_device,
        "val_batch_size_per_gpu": args.val_batch_size_per_device,
        "lr": args.lr,
        "kl_scale": args.kl_scale,
        "weight_decay": args.weight_decay_lr,
        'gradient_accum_steps': args.gradient_accumulation_steps,
        "epochs": args.epochs,
        "original_model": "stabilityai/sdxl-vae",
        "scaling": scaling_type
    }
    main_path = os.path.dirname(os.path.abspath(__file__))
    accelerator.init_trackers(
        project_name=f"VAE-training-{domain_cfg.name}",
        config=config,
        init_kwargs={"wandb": {"dir": main_path, "name": name_experiment}}
    )

    output_dir = os.path.join(main_path, domain_cfg.default_ckpt_dir, name_experiment)
    if accelerator.is_main_process:
        if os.path.exists(output_dir) and args.resume_training:
            accelerator.print(f"Warning: {output_dir} already exists. Resuming training")
        else:
            os.makedirs(output_dir, exist_ok=True)
        accelerator.print(f"Saving weights in {output_dir}")

    output_dir_best = os.path.join(output_dir, 'best')
    output_dir_latest = os.path.join(output_dir, 'latest')
    os.makedirs(output_dir_best, exist_ok=True)
    os.makedirs(output_dir_latest, exist_ok=True)

    accelerator.print(accelerator.num_processes, accelerator.device)

    if os.path.exists(os.path.join(output_dir_latest, "config.json")) and args.resume_training:
        accelerator.print("Resuming from save_pretrained() weights...")
        vae = AutoencoderKL.from_pretrained(output_dir_latest)
    elif args.safetensor_folder_w is not None and os.path.exists(args.safetensor_folder_w):
        accelerator.print(f'Loading VAE weights from {args.safetensor_folder_w}')
        vae = AutoencoderKL.from_pretrained(args.safetensor_folder_w, local_files_only=True)
    else:
        accelerator.print('Loading original sdxl-vae weights (stabilityai/sdxl-vae)...')
        vae = AutoencoderKL.from_pretrained("stabilityai/sdxl-vae")

    # ---------------------- DATA LOADING ---------------------- #
    dataset_object = domain_cfg.rocio_dataset
    train_dataset = dataset_object(data_split='train', prec_log_transform=True)
    val_dataset = dataset_object(data_split='val', prec_log_transform=True)
    test_dataset = dataset_object(data_split='test', prec_log_transform=True)

    # Data scaling
    if args.preprocessing == 'standardize':
        accelerator.print("Applying Standardization (Mean/Std)...")
        train_dataset.standarize()
        val_dataset.standarize(mean_val=train_dataset.mean_val, std_val=train_dataset.std_val)
        if test_dataset is not None:
            test_dataset.standarize(mean_val=train_dataset.mean_val, std_val=train_dataset.std_val)
    elif args.preprocessing == 'normalize':
        accelerator.print("Applying Normalization (Min/Max [-1, 1])...")
        train_dataset.normalize()
        val_dataset.normalize(min_val=train_dataset.min_val, max_val=train_dataset.max_val)
        if test_dataset is not None:
            test_dataset.normalize(min_val=train_dataset.min_val, max_val=train_dataset.max_val)
    else:
        accelerator.print("Applying Mixed Scaling...")
        train_dataset.apply_mixed_scaling()
        val_dataset.apply_mixed_scaling(temp_means=train_dataset.temp_means, temp_stds=train_dataset.temp_stds, prec_std=train_dataset.prec_std)
        if test_dataset is not None:
            test_dataset.apply_mixed_scaling(temp_means=train_dataset.temp_means, temp_stds=train_dataset.temp_stds, prec_std=train_dataset.prec_std)

    # Spatial mask
    spatial_mask_np = getattr(train_dataset, 'spatial_mask', getattr(train_dataset, 'iberian_mask', None))
    mask_tensor = torch.tensor(spatial_mask_np, dtype=torch.bool, device=accelerator.device)

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size_per_gpu'], shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['val_batch_size_per_gpu'], shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # ---------------------- TRAINING ---------------------- #
    def train_vae(vae, train_loader, val_loader, epochs=30, lr=1e-4, kl_scale=1e-6, weight_decay=1e-4):
        start_epoch, best_val_mse_loss = load_meta(output_dir, resume_train=args.resume_training)
        counter = 0
        optimizer = optim.AdamW(vae.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()

        vae, optimizer, train_loader, val_loader = accelerator.prepare(
            vae, optimizer, train_loader, val_loader
        )

        for epoch in range(start_epoch, epochs):
            if epoch == start_epoch:
                # Initial Validation check
                vae.eval()
                sum_loss, sum_mse, count = 0.0, 0.0, 0
                with torch.no_grad():
                    for batch in val_loader:
                        if accelerator.num_processes > 1:
                            latent_distribution = vae.module.encode(batch).latent_dist
                            recon = vae.module.decode(latent_distribution.sample()).sample
                        else:
                            latent_distribution = vae.encode(batch).latent_dist
                            recon = vae.decode(latent_distribution.mode()).sample

                        masked_mse_loss = criterion(recon[:, :, mask_tensor], batch[:, :, mask_tensor])
                        loss = masked_mse_loss + kl_scale * latent_distribution.kl().mean()

                        sum_mse += masked_mse_loss.item() * batch.size(0)
                        sum_loss += loss.item() * batch.size(0)
                        count += batch.size(0)
                totals = torch.tensor([sum_loss, sum_mse, count], device=accelerator.device)
                totals = accelerator.reduce(totals, reduction="sum")
                val_loss_mean = (totals[0] / totals[2]).item()
                val_mse_mean = (totals[1] / totals[2]).item()

                accelerator.print(f'Starting weights: Val Loss: {val_loss_mean:.4f} MSE Loss: {val_mse_mean:.4f}')

            vae.train()
            sum_train_loss, count = 0, 0
            for batch in train_loader:
                with accelerator.accumulate(vae):
                    if accelerator.num_processes > 1:
                        latent_distribution = vae.module.encode(batch).latent_dist
                        recon = vae.module.decode(latent_distribution.sample()).sample
                    else:
                        latent_distribution = vae.encode(batch).latent_dist
                        recon = vae.decode(latent_distribution.sample()).sample
                    loss = criterion(recon[:, :, mask_tensor], batch[:, :, mask_tensor]) + kl_scale * latent_distribution.kl().mean()
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        optimizer.step()
                        optimizer.zero_grad()

                    sum_train_loss += loss.item() * batch.size(0)
                    count += batch.size(0)
            totals = torch.tensor([sum_train_loss, count], device=accelerator.device)
            totals = accelerator.reduce(totals, reduction="sum")
            train_loss_mean = (totals[0] / totals[1]).item()

            # Validation step
            vae.eval()
            sum_loss, sum_mse, count = 0.0, 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    if accelerator.num_processes > 1:
                        latent_distribution = vae.module.encode(batch).latent_dist
                        recon = vae.module.decode(latent_distribution.sample()).sample
                    else:
                        latent_distribution = vae.encode(batch).latent_dist
                        recon = vae.decode(latent_distribution.sample()).sample
                    masked_mse_loss = criterion(recon[:, :, mask_tensor], batch[:, :, mask_tensor])
                    loss = masked_mse_loss + kl_scale * latent_distribution.kl().mean()

                    sum_mse += masked_mse_loss.item() * batch.size(0)
                    sum_loss += loss.item() * batch.size(0)
                    count += batch.size(0)

            totals = torch.tensor([sum_loss, sum_mse, count], device=accelerator.device)
            totals = accelerator.reduce(totals, reduction="sum")
            val_loss_mean = (totals[0] / totals[2]).item()
            val_mse_mean = (totals[1] / totals[2]).item()

            accelerator.print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss_mean:.5f}, Val Loss: {val_loss_mean:.6f}  MSE Loss: {val_mse_mean:.6f}")

            accelerator.log({
                "epoch": epoch + 1,
                "train_loss": train_loss_mean,
                "val_loss": val_loss_mean,
                "val_mse_loss": val_mse_mean
            }, step=epoch)

            if val_mse_mean < best_val_mse_loss:
                best_val_mse_loss = val_mse_mean
                counter = 0
                is_best = True
            else:
                counter += 1
                is_best = False

            if accelerator.is_main_process:
                unwrapped_vae = accelerator.unwrap_model(vae)
                unwrapped_vae.save_pretrained(output_dir_latest, safe_serialization=True)

                # Save best model
                if is_best:
                    unwrapped_vae.save_pretrained(output_dir_best, safe_serialization=True)

                save_meta(output_dir, epoch, best_val_mse_loss)

            if counter >= args.patience:
                accelerator.print("Early stopping triggered.")
                break

    # ---------------------- EXECUTE TRAINING ---------------------- #
    train_vae(
        vae, train_loader, val_loader,
        epochs=config['epochs'],
        lr=config['lr'],
        kl_scale=config['kl_scale'],
        weight_decay=config['weight_decay']
    )

    accelerator.wait_for_everyone()

    # ---------------------- TEST EVALUATION ---------------------- #
    if accelerator.is_main_process and test_dataset is not None:
        del vae
        torch.cuda.empty_cache()

        evaluate_test_set(
            accelerator=accelerator,
            config=config,
            args=args,
            output_dir_best=output_dir_best,
            test_dataset=test_dataset
        )

    accelerator.end_training()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune SDXL-VAE on climate fields")
    parser.add_argument("--domain", type=str, choices=['Canary', 'Iberian', 'canary', 'iberian'], default="Canary")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Validation split fraction.")
    parser.add_argument("--epochs", type=int, default=350, help="Number of epochs.")
    parser.add_argument("--batch-size-per-device", type=int, default=1, help="Batch size per GPU.")
    parser.add_argument("--val-batch-size-per-device", type=int, default=12, help="Validation batch size.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Grad accumulation steps.")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience (0 = disabled).")
    parser.add_argument("--lr", type=float, default=1e-4, help='Learning rate')
    parser.add_argument("--weight-decay-lr", type=float, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--kl-scale", type=float, default=1e-8)
    parser.add_argument("--resume_training", action='store_true', help='Resume previous training')
    parser.add_argument("--safetensor-folder-w", type=str, default=None, help="Path to checkpoint.")
    parser.add_argument("--preprocessing", type=str, choices=['standardize', 'normalize', 'mixed_scaling'], default='normalize', help="Choose preprocessing method.")

    args = parser.parse_args()
    main(args)