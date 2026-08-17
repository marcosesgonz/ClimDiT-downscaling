"""
Benchmark inference runtime (seconds per sample / day / year) and peak GPU VRAM across generative and baseline models.
"""
import torch
import gc
import pandas as pd
import os
import argparse

from models.ClimDiT import ClimDiT_models
from models.benchmark_models import UnetMultivariate, DeepESDMultivariate
from diffusers import AutoencoderKL
from utils.domain_config import get_domain_config


def load_or_init_vae(domain, device):
    """Load pre-trained VAE or initialize architecture if weights are not present."""
    main_path = os.path.dirname(os.path.abspath(__file__))
    domain_cfg = get_domain_config(domain)
    vae_path = os.path.join(main_path, domain_cfg.default_vae_dir)

    if os.path.exists(vae_path):
        vae = AutoencoderKL.from_pretrained(vae_path, local_files_only=True).to(device)
    else:
        # Architecture configuration for benchmarking without pretrained weights
        vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=['DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D'],
            up_block_types=['UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D'],
            block_out_channels=[128, 256, 512, 512],
            layers_per_block=2,
            latent_channels=4,
            norm_num_groups=32
        ).to(device)

    vae.eval()
    vae.requires_grad_(False)
    return vae


def profile_model(model_name, domain, batch_size=1, is_generative=True, num_steps=100):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    domain_cfg = get_domain_config(domain)

    image_size = domain_cfg.image_size
    cond_map_h, cond_map_w = domain_cfg.cond_map_size
    unet_padding = domain_cfg.unet_padding

    cond_channels = domain_cfg.cond_channels
    x_shape = (batch_size, cond_channels, cond_map_h, cond_map_w)
    y_shape = (batch_size, image_size[0] * image_size[1])

    vae = None
    vae_time_ms = 0.0

    if is_generative:
        latent_size = list(domain_cfg.latent_size)
        in_channels = 4

        model = ClimDiT_models[model_name](
            input_size=latent_size,
            cond_map_height=cond_map_h,
            cond_map_width=cond_map_w,
            in_channels=in_channels,
            learn_sigma=True
        ).to(device)

        vae = load_or_init_vae(domain, device)

        x = torch.randn(batch_size, in_channels, *latent_size, device=device)
        t = torch.randint(0, 1000, (batch_size,), device=device)
        y_cond = torch.randn(*x_shape, device=device)

    else:
        out_channels = 3
        if model_name == 'DeepESD-MULT':
            model = DeepESDMultivariate(
                x_shape=x_shape, y_shape=y_shape, filters_last_conv=10, out_channels=out_channels
            ).to(device)
        elif model_name == 'UNet-MULT':
            model = UnetMultivariate(
                x_shape=x_shape, y_shape=y_shape, stochastic=False,
                input_padding=unet_padding, kernel_size=3, padding='same',
                batch_norm=False, trans_conv=True, out_channels=out_channels, latent_size=None
            ).to(device)
        else:
            raise ValueError(f"Unknown baseline model '{model_name}'.")

        y_cond = torch.randn(*x_shape, device=device)

    model.eval()

    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        if is_generative:
            _ = model(x, t, y_cond)
            dummy_latent = torch.randn(batch_size, 4, *latent_size, device=device)
            _ = vae.decode(dummy_latent).sample
        else:
            _ = model(y_cond)

    main_peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == 'cuda' else 0.0

    warmups = 10
    runs = 30

    with torch.no_grad():
        for _ in range(warmups):
            if is_generative:
                _ = model(x, t, y_cond)
            else:
                _ = model(y_cond)

        if device.type == 'cuda':
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            torch.cuda.synchronize()
            start_event.record()
            for _ in range(runs):
                if is_generative:
                    _ = model(x, t, y_cond)
                else:
                    _ = model(y_cond)
            end_event.record()
            torch.cuda.synchronize()
            main_avg_time_ms = start_event.elapsed_time(end_event) / runs

            if is_generative:
                dummy_latent = torch.randn(batch_size, 4, *latent_size, device=device)
                for _ in range(warmups):
                    _ = vae.decode(dummy_latent).sample

                start_event.record()
                for _ in range(runs):
                    _ = vae.decode(dummy_latent).sample
                end_event.record()
                torch.cuda.synchronize()
                vae_time_ms = start_event.elapsed_time(end_event) / runs

        else:
            import time
            start = time.time()
            for _ in range(runs):
                if is_generative:
                    _ = model(x, t, y_cond)
                else:
                    _ = model(y_cond)
            main_avg_time_ms = ((time.time() - start) * 1000) / runs

            if is_generative:
                dummy_latent = torch.randn(batch_size, 4, *latent_size, device=device)
                start = time.time()
                for _ in range(runs):
                    _ = vae.decode(dummy_latent).sample
                vae_time_ms = ((time.time() - start) * 1000) / runs

    if is_generative:
        total_time_ms = (main_avg_time_ms * num_steps) + vae_time_ms
        total_time_sec = total_time_ms / 1000.0
    else:
        total_time_ms = main_avg_time_ms
        total_time_sec = total_time_ms / 1000.0

    del model, y_cond
    if is_generative:
        del x, t, vae
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        gc.collect()

    return total_time_sec, main_peak_memory_mb


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile model inference runtime and GPU memory peak")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=100, help="Number of sampling steps for generative models.")
    parser.add_argument("--domain", type=str, default="all", choices=['all', 'Canary', 'Iberian', 'canary', 'iberian'])
    args = parser.parse_args()

    results = []
    models_to_test = {
        'DeepESD-MULT': False,
        'UNet-MULT': False,
        'ClimDiT-PS/2': True,
        'ClimDiT-M/3': True
    }

    domains_to_test = ['Canary', 'Iberian'] if args.domain == 'all' else [args.domain]

    print(f"Starting Multi-Model Benchmark (Batch Size: {args.batch_size}, Steps: {args.steps})...\n")

    for domain in domains_to_test:
        for model_name, is_gen in models_to_test.items():
            print(f"Profiling {model_name} in {domain}...")
            time_sec, mem_mb = profile_model(
                model_name, domain, batch_size=args.batch_size, is_generative=is_gen, num_steps=args.steps
            )

            results.append({
                "Domain": domain,
                "Model": model_name,
                "Inference Time (s / batch)": round(time_sec, 3),
                "Peak VRAM (MB)": round(mem_mb, 2)
            })

    df = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print(" INFERENCE RUNTIME & VRAM PROFILING RESULTS ")
    print("=" * 60)
    print(df.to_string(index=False))