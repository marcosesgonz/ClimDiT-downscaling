"""
Training and evaluation pipeline for deep learning climate downscaling benchmarks (DeepESD and UNet).
Supports univariate, multivariate, deterministic (MSE, SQR, ASYM), and stochastic (STO) setups with optional VAE latent modeling.
"""
import os
import torch
import numpy as np
import argparse
import torch.optim as optim
from torch.utils.data import DataLoader
from diffusers import AutoencoderKL

from datasets import ROCIOdataset, ROCIOdatasetCanarias, ERAdataset, ERAdatasetCanarias, prepare_combined_dataset
from models.benchmark_models import UnetTas, UnetPr, DeepESDtas, DeepESDpr, UnetMultivariate, DeepESDMultivariate
from utils.benchmark_losses import MseLoss, NLLGaussianLoss, NLLBerGammaLoss, Asym
from utils.domain_config import get_domain_config, crop_unet_output
from accelerate.utils import set_seed
from collections import defaultdict


# =====================================================================
# Helper functions
# =====================================================================

def apply_mask_and_flatten(out, mask_tensor):
    """Apply spatial mask and flatten to (batch, pixels)."""
    return out[:, :, mask_tensor].flatten(start_dim=1)


def preprocess_target(y_target, args, threshold_pr=0.1):
    """Apply loss-specific transformations to the target tensor."""
    if args.loss == 'SQR' and args.var_target != 'multivariate':
        y_target = y_target ** 0.5
    if args.var_target == 'pr' and args.loss == 'STO':
        y_target = torch.clamp(y_target - threshold_pr, min=0.0)
    return y_target


def build_model(args, x_shape, y_shape, unet_padding, stochastic, latent_size=None):
    """Instantiate the appropriate benchmark model."""
    if args.var_target == 'multivariate':
        out_channels = 4 if args.use_vae else 3
        if args.model == 'unet':
            return UnetMultivariate(
                x_shape=x_shape, y_shape=y_shape, stochastic=False,
                input_padding=unet_padding, kernel_size=3, padding='same',
                batch_norm=False, trans_conv=True,
                out_channels=out_channels, latent_size=latent_size,
            )
        elif args.model == 'deepesd':
            return DeepESDMultivariate(
                x_shape=x_shape, y_shape=y_shape, filters_last_conv=10,
                out_channels=out_channels,
            )
    elif args.var_target in ('tasmin', 'tasmax'):
        if args.model == 'deepesd':
            return DeepESDtas(x_shape=x_shape, y_shape=y_shape, filters_last_conv=10, stochastic=stochastic)
        elif args.model == 'unet':
            return UnetTas(
                x_shape=x_shape, y_shape=y_shape, stochastic=stochastic,
                input_padding=unet_padding, kernel_size=3, padding='same',
                batch_norm=False, trans_conv=True,
            )
    elif args.var_target == 'pr':
        if args.model == 'deepesd':
            return DeepESDpr(x_shape=x_shape, y_shape=y_shape, filters_last_conv=1, stochastic=stochastic)
        elif args.model == 'unet':
            return UnetPr(
                x_shape=x_shape, y_shape=y_shape, stochastic=stochastic,
                input_padding=unet_padding, kernel_size=3, padding='same',
                batch_norm=False, trans_conv=True,
            )
    raise ValueError(f"Unsupported model/var_target combination: {args.model}/{args.var_target}")


def build_loss(args, device, iberian_mask, rocio_train):
    """Build the loss function (and threshold_pr if needed)."""
    stochastic = args.loss == 'STO'
    threshold_pr = 0.1

    if stochastic:
        if args.var_target in ('tasmin', 'tasmax'):
            return NLLGaussianLoss(ignore_nans=False), threshold_pr
        elif args.var_target == 'pr':
            return NLLBerGammaLoss(ignore_nans=False), threshold_pr
    else:
        if args.loss in ('MSE', 'SQR'):
            return MseLoss(ignore_nans=False), threshold_pr
        elif args.loss == 'ASYM':
            data_name_folder = 'data' if args.domain == 'Iberian' else 'data_canarias'
            asym_path = os.path.join(os.path.dirname(__file__), data_name_folder, 'asym_files')
            print(f"Path for ASYM parameters: {asym_path}")
            os.makedirs(asym_path, exist_ok=True)
            loss_fn = Asym(ignore_nans=False, asym_path=asym_path)
            if loss_fn.parameters_exist():
                loss_fn.load_parameters()
            else:
                print("Computing Gamma distribution parameters for ASYM loss. This may take a while...")
                raw_data_flat_masked = rocio_train.data[:, 0, iberian_mask]
                loss_fn.compute_parameters(data=raw_data_flat_masked, timestamps=rocio_train.timestamps)
            loss_fn.prepare_parameters(device=device)
            return loss_fn, threshold_pr

    raise ValueError(f"Unsupported loss/var_target combination: {args.loss}/{args.var_target}")


def compute_composite_score(all_preds, all_gts, extremes_weight=0.5):
    """Compute multivariate composite validation score (RMSE + extreme biases)."""
    preds = np.concatenate(all_preds, axis=0)
    gts = np.concatenate(all_gts, axis=0)
    total_score = 0.0
    for i in range(preds.shape[1]):
        p_var, g_var = preds[:, i, :], gts[:, i, :]
        mse = np.mean((p_var - g_var) ** 2, axis=0)
        rmse = np.mean(np.sqrt(mse))
        rmse_p98 = np.sqrt(np.mean((np.percentile(p_var, 98, axis=0) - np.percentile(g_var, 98, axis=0)) ** 2))
        rmse_p02 = np.sqrt(np.mean((np.percentile(p_var, 2, axis=0) - np.percentile(g_var, 2, axis=0)) ** 2))
        total_score += rmse + extremes_weight * (rmse_p98 + rmse_p02)
    return total_score / preds.shape[1]


def load_vae(args, device):
    """Load a fine-tuned VAE for use with multivariate benchmarks."""
    main_path = os.path.dirname(os.path.abspath(__file__))
    domain_cfg = get_domain_config(args.domain)
    vae_path = args.vae_path if args.vae_path is not None else os.path.join(main_path, domain_cfg.default_vae_dir)
    if not os.path.exists(vae_path):
        raise FileNotFoundError(
            f"VAE path '{vae_path}' not found. Please specify `--vae_path <path>`."
        )
    print(f"Loading VAE from: {vae_path}")
    vae = AutoencoderKL.from_pretrained(vae_path, local_files_only=True)
    vae.eval()
    vae.requires_grad_(False)
    vae.to(device)
    return vae


def encode_dataset_to_latents(vae, data_tensor, vae_scale_factor, device, batch_size=32):
    """Encode a full dataset (N, C, H, W) through the VAE encoder, returning latents as numpy array."""
    all_latents = []
    n = data_tensor.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = torch.from_numpy(data_tensor[i:i + batch_size]).float().to(device)
            latents = vae.encode(batch).latent_dist.mode() * vae_scale_factor
            all_latents.append(latents.cpu().numpy())
    return np.concatenate(all_latents, axis=0)


# =====================================================================
# Main
# =====================================================================

def main(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    print(f"Active device: {device}")

    var_target_name_dict = {'tasmin': 'mintemp', 'tasmax': 'maxtemp', 'pr': 'precipitation'}
    is_multivariate = args.var_target == 'multivariate'
    use_vae = args.use_vae and is_multivariate
    target_var = ['maxtemp', 'mintemp', 'precipitation'] if is_multivariate else [var_target_name_dict[args.var_target]]
    stochastic = args.loss == 'STO'

    domain_cfg = get_domain_config(args.domain)
    era_ds_object = domain_cfg.era_dataset
    rocio_ds_object = domain_cfg.rocio_dataset
    unet_padding = domain_cfg.unet_padding

    # ----------------------------------------------------------------
    # 1. Datasets
    # ----------------------------------------------------------------
    print(f"Loading datasets for domain {args.domain}...")
    era_train = era_ds_object(data_split='train').standarize(pixel_wise=True)
    era_val = era_ds_object(data_split='val').standarize(
        mean_val=era_train.mean_val, std_val=era_train.std_val, pixel_wise=True,
    )

    if is_multivariate:
        rocio_train = rocio_ds_object(data_split='train', variables=target_var, prec_log_transform=True).normalize()
        rocio_val = rocio_ds_object(data_split='val', variables=target_var, prec_log_transform=True).normalize(
            min_val=rocio_train.min_val, max_val=rocio_train.max_val,
        )
    else:
        rocio_train = rocio_ds_object(data_split='train', variables=target_var, prec_log_transform=False)
        rocio_val = rocio_ds_object(data_split='val', variables=target_var, prec_log_transform=False)

    iberian_mask = rocio_train.iberian_mask
    mask_tensor = torch.tensor(iberian_mask, dtype=torch.bool).to(device)

    # ----------------------------------------------------------------
    # 2. VAE: encode targets to latent space if requested
    # ----------------------------------------------------------------
    vae = None
    latent_size = None

    if use_vae:
        vae = load_vae(args, device)

        print("Encoding train targets into VAE latent space...")
        latent_train = encode_dataset_to_latents(vae, rocio_train.data, args.vae_scale_factor, device)
        print("Encoding validation targets into VAE latent space...")
        latent_val = encode_dataset_to_latents(vae, rocio_val.data, args.vae_scale_factor, device)

        latent_size = (latent_train.shape[2], latent_train.shape[3])  # (27, 27) or (9, 24)
        latent_channels = latent_train.shape[1]  # 4
        print(f"Latent shape: {latent_channels}ch x {latent_size[0]}x{latent_size[1]}")

        latent_y_shape_pixels = latent_size[0] * latent_size[1]

        train_loader = DataLoader(
            torch.utils.data.TensorDataset(
                torch.from_numpy(era_train.data).float(),
                torch.from_numpy(latent_train).float(),
            ),
            batch_size=args.batch_size, shuffle=True,
        )
        val_loader = DataLoader(
            torch.utils.data.TensorDataset(
                torch.from_numpy(era_val.data).float(),
                torch.from_numpy(latent_val).float(),
            ),
            batch_size=args.batch_size, shuffle=False,
        )
        val_rocio_loader = DataLoader(
            prepare_combined_dataset(era_val, rocio_val, masked_rocio=False),
            batch_size=args.batch_size, shuffle=False,
        )
    else:
        train_loader = DataLoader(prepare_combined_dataset(era_train, rocio_train, masked_rocio=True), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(prepare_combined_dataset(era_val, rocio_val, masked_rocio=True), batch_size=args.batch_size, shuffle=False)

    # ----------------------------------------------------------------
    # 3. Model
    # ----------------------------------------------------------------
    x_shape = (args.batch_size, era_train.data.shape[1], era_train.data.shape[2], era_train.data.shape[3])

    if use_vae:
        y_shape = (args.batch_size, latent_y_shape_pixels)
    else:
        y_shape = (args.batch_size, np.sum(iberian_mask))

    print("Initializing benchmark model...")
    model = build_model(args, x_shape, y_shape, unet_padding, stochastic, latent_size=latent_size)
    model = model.to(device)

    # ----------------------------------------------------------------
    # 4. Loss & Optimizer
    # ----------------------------------------------------------------
    loss_function, threshold_pr = build_loss(args, device, iberian_mask, rocio_train)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # ----------------------------------------------------------------
    # 5. Training loop
    # ----------------------------------------------------------------
    best_val_loss = float('inf')
    epochs_no_improve = 0
    model_name = f'{args.model}_{args.loss}_{args.var_target}_{args.domain.lower()}'
    if use_vae:
        model_name += '_vae'
    model_w_path_str = os.path.join(os.path.dirname(__file__), f'model_weights_{args.domain.lower()}')
    os.makedirs(model_w_path_str, exist_ok=True)
    model_path = os.path.join(model_w_path_str, f'{model_name}.pt')

    print(f"Starting training for {model_name}...")
    for epoch in range(args.epochs):
        # --- Train ---
        model.train()
        train_loss = 0.0

        for x_cond, x_true in train_loader:
            x_cond = x_cond.to(device)

            if use_vae:
                y_target = x_true.to(device)
            elif is_multivariate:
                y_target = x_true.to(device)
            else:
                y_target = x_true.squeeze(1).to(device)

            y_target = preprocess_target(y_target, args, threshold_pr)

            out = model(x_cond)

            if args.model == 'unet':
                if use_vae:
                    pass
                else:
                    out = crop_unet_output(out, args.domain)
                    out = apply_mask_and_flatten(out, mask_tensor)

            optimizer.zero_grad()

            if use_vae:
                loss = loss_function(target=y_target.flatten(start_dim=1), output=out.flatten(start_dim=1))
            elif is_multivariate:
                if args.model == 'deepesd':
                    out = out.flatten(start_dim=1)
                loss = loss_function(target=y_target.flatten(start_dim=1), output=out)
            else:
                loss = loss_function(target=y_target, output=out)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        all_masked_preds_norm = []
        all_masked_gts_norm = []
        use_composite = is_multivariate and not args.disable_val_compositescore

        with torch.no_grad():
            if use_vae and use_composite:
                val_iter_rocio = iter(val_rocio_loader)
                for x_cond, x_latent_true in val_loader:
                    x_cond = x_cond.to(device)
                    out = model(x_cond)
                    if args.model == 'deepesd':
                        out = out.view(out.size(0), out.size(1), latent_size[0], latent_size[1])
                    pred_pixels = vae.decode(out / args.vae_scale_factor).sample
                    pred_pixels_masked = pred_pixels[:, :, mask_tensor]
                    all_masked_preds_norm.append(pred_pixels_masked.cpu().numpy())

                    _, x_true_pixels = next(val_iter_rocio)
                    gt_masked = x_true_pixels[:, :, mask_tensor]
                    all_masked_gts_norm.append(gt_masked.numpy())

                val_loss = compute_composite_score(all_masked_preds_norm, all_masked_gts_norm, extremes_weight=0.5)

            elif use_vae and not use_composite:
                for x_cond, x_latent_true in val_loader:
                    x_cond = x_cond.to(device)
                    y_target = x_latent_true.to(device)
                    out = model(x_cond)
                    loss = loss_function(target=y_target.flatten(start_dim=1), output=out.flatten(start_dim=1))
                    val_loss += loss.item()
                val_loss /= len(val_loader)

            else:
                for x_cond, x_true in val_loader:
                    x_cond = x_cond.to(device)
                    out = model(x_cond)

                    if args.model == 'unet':
                        out = crop_unet_output(out, args.domain)

                    if use_composite:
                        if args.model == 'unet':
                            out_masked = out[:, :, mask_tensor]
                        else:
                            out_masked = out
                        all_masked_preds_norm.append(out_masked.cpu().numpy())
                        all_masked_gts_norm.append(x_true.cpu().numpy())
                    else:
                        if is_multivariate:
                            y_target = x_true.to(device)
                            if args.model == 'unet':
                                out = out[:, :, mask_tensor].flatten(start_dim=1)
                            elif args.model == 'deepesd':
                                out = out.flatten(start_dim=1)
                            y_target = y_target.flatten(start_dim=1)
                        else:
                            y_target = x_true.squeeze(1).to(device)
                            y_target = preprocess_target(y_target, args, threshold_pr)
                            if args.model == 'unet':
                                out = apply_mask_and_flatten(out, mask_tensor)
                        loss = loss_function(target=y_target, output=out)
                        val_loss += loss.item()

                if use_composite:
                    val_loss = compute_composite_score(all_masked_preds_norm, all_masked_gts_norm)
                else:
                    val_loss /= len(val_loader)

        train_loss /= len(train_loader)
        print(f"Epoch [{epoch+1}/{args.epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), model_path)
            print(f" -> Model saved to {model_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

    # ----------------------------------------------------------------
    # 6. Test inference
    # ----------------------------------------------------------------
    print("\n--- Starting Test Inference Phase ---")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print("Loading test split...")
    era_test = era_ds_object(data_split='test').standarize(
        mean_val=era_train.mean_val, std_val=era_train.std_val, pixel_wise=True,
    )
    if is_multivariate:
        rocio_test = rocio_ds_object(data_split='test', variables=target_var, prec_log_transform=True).normalize(
            min_val=rocio_train.min_val, max_val=rocio_train.max_val,
        )
    else:
        rocio_test = rocio_ds_object(data_split='test', variables=target_var, prec_log_transform=False)

    if use_vae:
        test_loader = DataLoader(
            prepare_combined_dataset(era_test, rocio_test, masked_rocio=False),
            batch_size=args.batch_size, shuffle=False,
        )
    else:
        test_loader = DataLoader(
            prepare_combined_dataset(era_test, rocio_test, masked_rocio=True),
            batch_size=args.batch_size, shuffle=False,
        )

    results_dict = defaultdict(list)
    mask_np = mask_tensor.cpu().numpy()

    with torch.no_grad():
        for x_cond, x_true in test_loader:
            x_cond = x_cond.to(device)
            out = model(x_cond)

            # --- Multivariate recovery ---
            if is_multivariate:
                if use_vae:
                    if args.model == 'deepesd':
                        out = out.view(out.size(0), out.size(1), latent_size[0], latent_size[1])
                    decoded = vae.decode(out / args.vae_scale_factor).sample
                    pred_full = decoded.cpu().numpy()[:, :, :, :]  
                    pred_recovered = rocio_test.recover_raw(pred_full)
                    out_masked = pred_recovered[:, :, mask_np]

                elif args.model == 'unet':
                    out = crop_unet_output(out, args.domain)
                    pred_full = out.cpu().numpy()
                    pred_recovered = rocio_test.recover_raw(pred_full)
                    out_masked = pred_recovered[:, :, mask_np]

                elif args.model == 'deepesd':
                    out_np = out.cpu().numpy()
                    batch_size_actual = out_np.shape[0]
                    H, W = rocio_test.data.shape[-2], rocio_test.data.shape[-1]
                    pred_full = np.full((batch_size_actual, 3, H, W), np.nan, dtype=np.float32)
                    pred_full[:, :, mask_np] = out_np
                    pred_recovered = rocio_test.recover_raw(pred_full)
                    out_masked = pred_recovered[:, :, mask_np]

                results_dict['maxtemp'].extend(out_masked[:, 0, :])
                results_dict['mintemp'].extend(out_masked[:, 1, :])
                results_dict['precipitation'].extend(out_masked[:, 2, :])
                continue

            # --- Univariate processing ---
            if args.model == 'unet':
                out = crop_unet_output(out, args.domain)
                out = apply_mask_and_flatten(out, mask_tensor)

            if stochastic:
                if args.var_target in ('tasmin', 'tasmax'):
                    dim_target = out.shape[1] // 2
                    mean = out[:, :dim_target]
                    log_var = out[:, dim_target:]
                    s_dev = torch.exp(log_var) ** 0.5
                    pred = torch.normal(mean=mean, std=s_dev)
                    results_dict[args.var_target].extend(pred.cpu().numpy())
                    results_dict['mean'].extend(mean.cpu().numpy())
                    results_dict['std'].extend(s_dev.cpu().numpy())

                elif args.var_target == 'pr':
                    dim_target = out.shape[1] // 3
                    p = out[:, :dim_target]
                    shape = torch.exp(out[:, dim_target:(dim_target * 2)])
                    scale = torch.exp(out[:, (dim_target * 2):])
                    p_random = torch.rand_like(p)
                    occurrence = (p >= p_random).float()
                    gamma_dist = torch.distributions.Gamma(concentration=shape, rate=1.0 / scale)
                    amount = gamma_dist.sample()
                    epsilon = 1e-06
                    amount = amount + (threshold_pr - epsilon)
                    pred = occurrence * amount
                    results_dict[args.var_target].extend(pred.cpu().numpy())
                    results_dict['p'].extend(p.cpu().numpy())
                    results_dict['shape'].extend(shape.cpu().numpy())
                    results_dict['scale'].extend(scale.cpu().numpy())
            else:
                pred = out
                if args.loss == 'SQR' and not is_multivariate:
                    pred = pred ** 2
                results_dict[args.var_target].extend(pred.cpu().numpy())

    for key in results_dict:
        results_dict[key] = np.array(results_dict[key])

    save_path = os.path.join(os.path.dirname(__file__), f'predicciones_{model_name}.npz')
    np.savez(save_path, **results_dict)
    print(f"Predictions saved to {save_path}")
    if is_multivariate:
        print(f"Final shape: maxtemp={results_dict['maxtemp'].shape}, mintemp={results_dict['mintemp'].shape}, precipitation={results_dict['precipitation'].shape}")
    else:
        print(f"Final prediction shape ({args.var_target}): {results_dict[args.var_target].shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline climate downscaling models (DeepESD and UNet)")
    parser.add_argument("--domain", type=str, choices=['Canary', 'Iberian'], default="Iberian")
    parser.add_argument("--model", type=str, choices=['unet', 'deepesd'], required=True)
    parser.add_argument("--var_target", type=str, choices=['tasmin', 'tasmax', 'pr', 'multivariate'], required=True)
    parser.add_argument("--loss", type=str, choices=['MSE', 'SQR', 'ASYM', 'STO'], required=True)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--disable_val_compositescore", action='store_true',
                        help="Disable composite validation score (use standard loss).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    # VAE arguments
    parser.add_argument("--use_vae", action='store_true',
                        help="Train in VAE latent space (only compatible with --var_target multivariate).")
    parser.add_argument("--vae_path", type=str, default=None,
                        help="Path to fine-tuned VAE checkpoint folder.")
    parser.add_argument("--vae_scale_factor", type=float, default=1.0,
                        help="Scale factor for VAE latents (default: 1.0).")
    args = parser.parse_args()

    if args.loss == 'ASYM' and args.var_target != 'pr':
        raise ValueError("The ASYM loss function is only compatible with precipitation ('pr').")
    if args.use_vae and args.var_target != 'multivariate':
        raise ValueError("--use_vae is only compatible with --var_target multivariate.")

    main(args)