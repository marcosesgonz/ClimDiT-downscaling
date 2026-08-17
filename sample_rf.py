"""
Compute and save one or multiple realizations of the test split using a ClimDiT-RF (Rectified Flow) model.
Supports Euler deterministic solver, stochastic Curved Sampler, and overshooting integration.
"""
import torch
import numpy as np
torch.backends.mps.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = False
from diffusion.rectified_flow import RectifiedFlow
from diffusers.models import AutoencoderKL
from models.ClimDiT import ClimDiT_models
from torch.utils.data import DataLoader
import gc
import argparse
import os
from datasets import prepare_combined_dataset
from utils.domain_config import get_domain_config
from accelerate import Accelerator
from accelerate.utils import set_seed
from time import time


def main(args):
    torch.cuda.empty_cache()
    gc.collect()
    set_seed(args.seed)
    torch.set_grad_enabled(False)
    accelerator = Accelerator()

    main_path = os.path.dirname(os.path.abspath(__file__))

    # Retrieve centralized domain configuration
    domain_cfg = get_domain_config(args.domain)
    image_size = domain_cfg.image_size
    cond_map_h, cond_map_w = domain_cfg.cond_map_size
    rocio_ds_object = domain_cfg.rocio_dataset
    era_ds_object = domain_cfg.era_dataset
    latent_size = list(domain_cfg.latent_size)

    # Model and VAE paths
    vae_path = args.vae_ckpt_folder if args.vae_ckpt_folder else os.path.join(main_path, domain_cfg.default_vae_dir)
    ckpt_path = args.ckpt if args.ckpt else os.path.join(main_path, domain_cfg.default_ckpt_dir, "best_rf_model.pt")

    accelerator.print(f"Domain: {domain_cfg.name}")
    accelerator.print(f"Image Size: {image_size} -> Latent Size: {latent_size}")
    accelerator.print(f"Loading VAE from: {vae_path}")

    model = ClimDiT_models[args.model](
        input_size=latent_size,
        cond_map_height=cond_map_h,
        cond_map_width=cond_map_w,
        learn_sigma=False,
        in_channels=4
    )

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint file '{ckpt_path}' not found. Please provide a valid path via `--ckpt <path_to_model.pt>`."
        )

    accelerator.print(f"Loading ClimDiT-RF checkpoint from: {ckpt_path}")
    state_dict = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    accelerator.print(f"Using EMA weights: {not args.not_ema}")
    if 'ema_model' in state_dict and not args.not_ema:
        state_dict_from_checkpoint = state_dict['ema_model']
    elif 'model' in state_dict:
        state_dict_from_checkpoint = state_dict['model']
    else:
        state_dict_from_checkpoint = state_dict

    model.load_state_dict(state_dict_from_checkpoint)
    model.eval()

    # Rectified Flow wrapper
    rf = RectifiedFlow(model, num_steps=1000, boundary_type='mask')

    # Load VAE
    if not os.path.exists(vae_path):
        raise FileNotFoundError(
            f"VAE checkpoint folder '{vae_path}' not found. Please provide a valid path via `--vae-ckpt-folder <path>`."
        )
    vae = AutoencoderKL.from_pretrained(vae_path, local_files_only=True)
    vae.eval()

    # Datasets
    rocio_train_dataset = rocio_ds_object(data_split='train' if args.with_val else 'train_val', prec_log_transform=True).normalize()
    rocio_test_dataset = rocio_ds_object(
        data_split='test',
        prec_log_transform=True
    ).normalize(
        min_val=rocio_train_dataset.min_val,
        max_val=rocio_train_dataset.max_val
    )
    iberian_mask = torch.tensor(rocio_train_dataset.iberian_mask, dtype=torch.bool).to(accelerator.device)

    era_train_dataset = era_ds_object(data_split='train' if args.with_val else 'train_val').standarize()
    era_test_dataset = era_ds_object(
        data_split='test'
    ).standarize(
        mean_val=era_train_dataset.mean_val,
        std_val=era_train_dataset.std_val
    )

    test_ds = prepare_combined_dataset(era_test_dataset, rocio_test_dataset)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    accelerator.print(f"Total test samples: {len(test_ds)}, Batch size per device: {args.batch_size}")
    accelerator.print(f"Sampling Method: {args.sampling_method} | Steps: {args.num_sampling_steps}")

    model, vae, test_loader = accelerator.prepare(model, vae, test_loader)
    accelerator.wait_for_everyone()

    current_iberian_mask_np = iberian_mask.cpu().numpy()
    mask_h_indices, mask_w_indices = np.where(current_iberian_mask_np)

    for sample_idx in range(args.num_samples):
        all_masked_preds = []
        all_masked_gts = []
        accelerator.print(f"\n--- Sampling run {sample_idx+1}/{args.num_samples} ---")
        init_time = time()

        for y_cond, x_true_batch in test_loader:
            model_kwargs = dict(y=y_cond)
            latent_shape = (y_cond.shape[0], 4, latent_size[0], latent_size[1])

            with torch.no_grad():
                samples = rf.sample(
                    shape=latent_shape,
                    method=args.sampling_method,
                    steps=args.num_sampling_steps,
                    model_kwargs=model_kwargs,
                    device=accelerator.device,
                    overshoot_param=args.overshoot_param
                )

                recon_latents = samples
                scaled_latents = recon_latents / args.vae_scale_factor

                if accelerator.num_processes > 1:
                    recon_batch = vae.module.decode(scaled_latents).sample
                else:
                    recon_batch = vae.decode(scaled_latents).sample

            gathered_recons, gathered_x_true = accelerator.gather_for_metrics((recon_batch, x_true_batch))

            if accelerator.is_main_process:
                unnorm_recons_np = rocio_train_dataset.recover_raw(gathered_recons.cpu().numpy())
                unnorm_x_true_np = rocio_train_dataset.recover_raw(gathered_x_true.cpu().numpy())

                all_masked_preds.append(unnorm_recons_np[:, :, mask_h_indices, mask_w_indices])
                all_masked_gts.append(unnorm_x_true_np[:, :, mask_h_indices, mask_w_indices])

        end_time = time()
        elapsed_time_minutes = (end_time - init_time) / 60
        accelerator.print(f"Processing time: {elapsed_time_minutes:.2f} minutes")

        if (args.save_predictions_pth is not None) and accelerator.is_main_process:
            all_masked_preds = np.concatenate(all_masked_preds, axis=0)
            all_masked_gts = np.concatenate(all_masked_gts, axis=0)
            assert len(all_masked_preds) == len(test_ds)

            os.makedirs(os.path.dirname(os.path.abspath(args.save_predictions_pth)), exist_ok=True)
            save_name = f"{args.save_predictions_pth.rstrip('.npz')}_seed_{args.seed}_sample{sample_idx}.npz"
            np.savez_compressed(
                save_name,
                preds=all_masked_preds,
                gts=all_masked_gts
            )
            accelerator.print(f"Predictions saved in: {save_name}")

    accelerator.end_training()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample predictions or ensembles with ClimDiT-RF (Rectified Flow)")
    parser.add_argument("--domain", type=str, choices=['Canary', 'Iberian', 'canary', 'iberian'], default="Canary",
                        help="Target domain ('Canary' or 'Iberian').")
    parser.add_argument("--not-ema", action="store_true", help="Use 'model' weights instead of 'ema_model'.")
    parser.add_argument('--num-samples', type=int, default=1, help='Number of realizations of the test dataset.')
    parser.add_argument("--save-predictions-pth", type=str, default='samples/results_rf.npz', help="Path to save predictions.")
    parser.add_argument("--model", type=str, choices=list(ClimDiT_models.keys()), default="ClimDiT-PS/2")
    parser.add_argument("--with-val", action="store_true", help="Dataset trained with validation split.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-sampling-steps", type=int, default=50, help="Steps for RF ODE/SDE solver.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", type=str, default=None, help="Path to ClimDiT-RF checkpoint (*.pt).")
    parser.add_argument("--vae-ckpt-folder", type=str, default=None, help="Path to fine-tuned VAE checkpoint directory.")
    parser.add_argument("--vae-scale-factor", type=float, default=1.0, help="VAE scaling factor used during training.")
    parser.add_argument("--sampling-method", type=str, choices=['euler', 'stochastic', 'overshooting'], default='euler',
                        help="Sampling algorithm (default: euler).")
    parser.add_argument("--overshoot-param", type=float, default=0.1, help="Parameter for Overshooting sampler (default: 0.1).")
    args = parser.parse_args()
    main(args)