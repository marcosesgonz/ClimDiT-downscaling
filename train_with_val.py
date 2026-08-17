"""
ClimDiT training script using accelerate package (admits distributed training).
"""
import os
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True 
import numpy as np 
from time import time
from copy import deepcopy
from torch.utils.data import DataLoader
from accelerate import Accelerator, DistributedType 
from accelerate.utils import set_seed

from diffusion import create_diffusion
from diffusers import AutoencoderKL
import wandb

from models.ClimDiT import ClimDiT_models 
from datasets import ERAdataset, ROCIOdataset, ROCIOdatasetCanarias, ERAdatasetCanarias, prepare_combined_dataset
from utils import update_ema, requires_grad, perform_validation_balanced
from utils.domain_config import get_domain_config
import argparse


def main(args):
    # === Reproducibility ===
    set_seed(args.seed) 

    accelerator = Accelerator(
        log_with='wandb',
        gradient_accumulation_steps=args.gradient_accumulation_steps
    )
    
    if accelerator.is_main_process and os.environ.get("WANDB_API_KEY"):
        try:
            wandb.login()
        except Exception as e:
            accelerator.print(f"WandB login failed: {e}")

    # --- CHANGED: Logic for Experiment Name ---
    use_vae = not args.no_vae
    vae_tag = "Latent" if use_vae else "Pixel"
    
    name_experiment = f'CDIT_{args.domain}_{args.model.replace("/", "")}_b{args.global_batch_size}_{vae_tag}_BalancedVal_New'
    
    main_path = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(main_path, 'model_weights_canarias' if args.domain == 'Canary' else 'model_weights_iberian', name_experiment)
    
    if accelerator.is_main_process:
        os.makedirs(output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Configuración WandB
    config_wandb = {
        "model_type": args.model,
        "batch_size": args.global_batch_size,
        "lr": args.lr,
        "domain": args.domain,
        "extremes_weight": args.extremes_weight,
        "use_vae": use_vae 
    }
    accelerator.init_trackers(
        project_name="Diffusion-Canarias" if args.domain=='Canary' else "CDIT-training-steps",
        config=config_wandb,
        init_kwargs={"wandb": {"dir": main_path, "name": name_experiment, "resume": "allow", "id": wandb.util.generate_id() if args.resume_id is None else args.resume_id}}
    )

    # --- Domain Configuration ---
    domain_cfg = get_domain_config(args.domain)
    image_size = domain_cfg.image_size
    cond_map_h, cond_map_w = domain_cfg.cond_map_size
    rocio_ds_object = domain_cfg.rocio_dataset
    era_ds_object = domain_cfg.era_dataset

    # --- Latent Size and Channels Logic ---
    if use_vae:
        latent_size = list(domain_cfg.latent_size)
        model_in_channels = 4  # Standard Latent Diffusion Channels
    else:
        latent_size = list(image_size)
        model_in_channels = domain_cfg.target_channels

    accelerator.print(f"Training Config: Domain={domain_cfg.name} | Use VAE={use_vae} | Input Size={latent_size} | In Channels={model_in_channels}")

    # --- Modelos ---
    model = ClimDiT_models[args.model](
        input_size=latent_size, 
        cond_map_height=cond_map_h, 
        cond_map_width=cond_map_w,
        learn_sigma=True,
        in_channels=model_in_channels
    )
    ema = deepcopy(model)
    requires_grad(ema, False)

    diffusion = create_diffusion(timestep_respacing="", learn_sigma=True)
    
    # --- Optional VAE Loading ---
    vae = None
    if use_vae:
        vae_finetuned_path = args.vae_path if args.vae_path else os.path.join(main_path, domain_cfg.default_vae_dir)
        if not os.path.exists(vae_finetuned_path):
            raise FileNotFoundError(
                f"VAE path '{vae_finetuned_path}' not found. Please provide a valid path via `--vae_path <path>`."
            )
        vae = AutoencoderKL.from_pretrained(vae_finetuned_path, local_files_only=True)
        accelerator.print(f"Loaded VAE from: {vae_finetuned_path}")
        vae.eval()
        vae.requires_grad_(False)
        vae.to(accelerator.device) 
    else:
        accelerator.print("Skipping VAE loading (Pixel Space Training)")

    # --- Optimizer ---
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay_lr)
    
    # --- DATASETS: TRAIN vs VAL vs TEST ---
    rocio_train = rocio_ds_object(data_split='train', prec_log_transform=True).normalize()
    era_train = era_ds_object(data_split='train').standarize()
    
    rocio_val = rocio_ds_object(data_split='val', prec_log_transform=True).normalize(
        min_val=rocio_train.min_val, max_val=rocio_train.max_val
    )
    era_val = era_ds_object(data_split='val').standarize(
        mean_val=era_train.mean_val, std_val=era_train.std_val
    )

    rocio_test = rocio_ds_object(data_split='test', prec_log_transform=True).normalize(
        min_val=rocio_train.min_val, max_val=rocio_train.max_val
    )
    era_test = era_ds_object(data_split='test').standarize(
        mean_val=era_train.mean_val, std_val=era_train.std_val
    )
    
    train_ds = prepare_combined_dataset(era_train, rocio_train)
    val_ds = prepare_combined_dataset(era_val, rocio_val)
    test_ds = prepare_combined_dataset(era_test, rocio_test)
    
    per_device_batch_size = args.global_batch_size // (accelerator.num_processes * args.gradient_accumulation_steps)
    per_device_val_batch_size = args.global_val_batch_size // accelerator.num_processes
    
    train_loader = DataLoader(
        train_ds, batch_size=per_device_batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=per_device_val_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=per_device_val_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False
    )

    if accelerator.is_main_process:
        accelerator.print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    model, ema, opt, train_loader, val_loader, test_loader = accelerator.prepare(
        model, ema, opt, train_loader, val_loader, test_loader
    )
    
    update_ema(ema, accelerator.unwrap_model(model), decay=0)
    
    global_step = 0
    accumulated_train_loss = 0.0
    steps_since_log = 0
    best_composite_score = float("inf")
    no_improve_count = 0

    if args.max_train_steps is None:
        num_updates_per_epoch = len(train_loader) // args.gradient_accumulation_steps
        args.max_train_steps = args.epochs * num_updates_per_epoch

    accelerator.print(f"Start Training. Max Steps: {args.max_train_steps}")
    
    model.train()
    
    # --- TRAINING LOOP ---
    while global_step < args.max_train_steps:
        for y_cond, x_hr_gt in train_loader:
           
            with accelerator.accumulate(model):
                
                # --- CHANGED: Conditional Encoding ---
                if use_vae:
                    with torch.no_grad():
                        x_latents = vae.encode(x_hr_gt).latent_dist.sample() * args.vae_scale_factor
                else:
                    # No VAE: Input is the raw High-Res data
                    x_latents = x_hr_gt
               
                t = torch.randint(0, diffusion.num_timesteps, (x_latents.shape[0],), device=accelerator.device)
               
                loss_dict = diffusion.training_losses(model, x_latents, t, model_kwargs=dict(y=y_cond))
                loss = loss_dict["loss"].mean() 

                accelerator.backward(loss)
               
                if accelerator.sync_gradients:
                    if args.clip_grad_norm > 0:
                        accelerator.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
                    opt.step()
                    opt.zero_grad()
           
            if accelerator.sync_gradients:
                update_ema(ema, accelerator.unwrap_model(model))
                global_step += 1
                accumulated_train_loss += loss.item()
                steps_since_log += 1

                if global_step % args.log_every_n_steps == 0:
                    avg_loss = accumulated_train_loss / steps_since_log
                    if accelerator.is_main_process:
                        accelerator.log({"train/loss": avg_loss, "train/lr": opt.param_groups[0]['lr']}, step=global_step)
                        print(f"Step {global_step} | Loss: {avg_loss:.5f}")
                    accumulated_train_loss = 0.0
                    steps_since_log = 0

                if global_step % args.test_every_n_steps == 0: # and global_step > 26000:
                    current_score = perform_validation_balanced(
                        accelerator, ema, vae, diffusion, val_loader,
                        rocio_val, latent_size, global_step, args.vae_scale_factor,
                        save_predictions=False, 
                        extremes_weight=args.extremes_weight
                    )
                    model.train() 

                    if accelerator.is_main_process:
                        if current_score < best_composite_score:
                            best_composite_score = current_score
                            no_improve_count = 0
                            
                            unwrapped_model = accelerator.unwrap_model(model)
                            unwrapped_ema = accelerator.unwrap_model(ema)
                            ckpt = {
                                "model": unwrapped_model.state_dict(),
                                "ema_model": unwrapped_ema.state_dict(),
                                "opt": opt.state_dict(),
                                "step": global_step,
                                "best_score": best_composite_score
                            }
                            save_path = os.path.join(output_dir, "best_balanced_model.pt")
                            accelerator.save(ckpt, save_path)
                            print(f"\n>>> NEW BEST MODEL! Score: {best_composite_score:.4f} <<<")
                        else:
                            unwrapped_model = accelerator.unwrap_model(model)
                            unwrapped_ema = accelerator.unwrap_model(ema)
                            ckpt = {
                                "model": unwrapped_model.state_dict(),
                                "ema_model": unwrapped_ema.state_dict(),
                                "opt": opt.state_dict(),
                                "step": global_step,
                                "best_score": best_composite_score
                            }
                            save_path = os.path.join(output_dir, "last_balanced_model.pt")
                            accelerator.save(ckpt, save_path)
                            no_improve_count += 1
                            print(f"No improvement. Count: {no_improve_count}")

            if global_step >= args.max_train_steps:
                break
               
    accelerator.wait_for_everyone()
    accelerator.print("\n\n" + "="*50)
    accelerator.print(" TRAINING FINISHED -> STARTING TEST EVALUATION ")
    accelerator.print("="*50)

    del train_loader, val_loader, loss, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_model_path = os.path.join(output_dir, "best_balanced_model.pt")
    if os.path.exists(best_model_path):
        accelerator.print(f"Loading best checkpoint from: {best_model_path}")
        checkpoint = torch.load(best_model_path, map_location='cpu',weights_only=False)
       
        unwrapped_ema = accelerator.unwrap_model(ema)
        unwrapped_ema.load_state_dict(checkpoint['ema_model'])
        ema.eval()
       
        perform_validation_balanced(
            accelerator, ema, vae, diffusion, test_loader,
            rocio_test, latent_size, global_step, args.vae_scale_factor,
            save_predictions=True, 
            extremes_weight=args.extremes_weight,
            metric_prefix="test",
            save_predictions_pth=args.save_predictions_pth
        )
       
    else:
        accelerator.print(f"Warning: Best model checkpoint not found at {best_model_path}. Skipping test.")

    accelerator.end_training()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, choices=['Canary','Iberian'], default="Canary")
    parser.add_argument("--model", type=str, choices=list(ClimDiT_models.keys()), default="ClimDiT-PS/2")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--max_train_steps", type=int, default=400000)
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--global-val-batch-size", type=int, default=128) 
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay-lr", type=float, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every_n_steps", type=int, default=100)
    parser.add_argument("--test_every_n_steps", type=int, default=50000) 
    parser.add_argument("--vae_scale_factor", type=float, default=1.0)
    parser.add_argument("--vae_path", type=str, default=None, help="Path to fine-tuned VAE checkpoint folder.")
    parser.add_argument("--save-predictions-pth",type=str,default='results/ClimDiT/val_preds.npz')
    parser.add_argument("--clip_grad_norm", type=float, default=-1.0)
    parser.add_argument("--resume_id", type=str, default=None)
    parser.add_argument("--extremes_weight", type=float, default=0.25, help="Weight for extreme biases (P98/P02) in the composite validation score.")
    parser.add_argument("--no_vae", action="store_true", help="Train directly in pixel space without VAE compression.")

    args = parser.parse_args()
    main(args)