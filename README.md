# ClimDiT: Climate Diffusion and Rectified Flow Models for Multivariate Statistical Climate Downscaling

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official implementation of the paper:
> **"Assessing Diffusion and Rectified Flow Models for Multivariate Statistical Climate Downscaling in the Canary Islands"**  
> *Marcos Esquivel-González, Albano González, Juan Carlos Pérez, Jose González-Abad, and Juan Pedro Díaz*  
> *Universidad de La Laguna (ULL) & Instituto de Física de Cantabria (IFCA, CSIC-UC)*  
> Submitted to American Meteorological Society (AMS) Journals.

---

## 📌 Overview

Statistical downscaling translates coarse-resolution global climate simulations (e.g., ERA5 reanalysis) into high-resolution, local-scale atmospheric variables. While standard regression-based deep learning methods (CNNs, UNets, DeepESD) often produce over-smoothed precipitation fields and struggle with extreme events and multivariate uncertainty representation, **ClimDiT** leverages **latent generative modeling** to perform spatially coherent, multivariate statistical climate downscaling.

This repository provides the complete PyTorch implementation for:
1. **ClimDiT**: Gaussian Diffusion Transformer operating in regularized VAE latent space.
2. **ClimDiT-RF**: Rectified Flow variant with deterministic Euler and stochastic curved samplers.
3. **Ensemble assessing**: Multi-realization sampling for probabilistic uncertainty quantification.
4. **CNN Baselines**: DeepESD (MSE,ASYM, Multivariate, Stochastic) and UNet (MSE, ASYM, Multivariate, Stochastic).
5. **Multivariate Evaluation Suite**: Energy Score (ES), Variogram Score (VS), Continuous Ranked Probability Score (CRPS), Brier Score (BS) for extreme thresholds, and cross-variable physical consistency ($T_{\max} > T_{\min}$).


## 🗺️ Supported Domains & Model Architectures

The codebase natively supports two benchmark regional domains with tailored generative backbones:

| Domain | Predictand Dataset | Resolution | Grid Size (HxW) | Paper Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Canary Islands** | ROCIO+_CAN (AEMET) | 2.5 km | 72x192 | *Esquivel-González et al. (2026, In Revision)* |
| **Iberian Peninsula** | ROCIO_IBEB | 5 km | 216x216 | *Esquivel-González et al. (2026, GRL/EDS)* |

Models assessed:
- **`ClimDiT-M/3`** (Presented in Esquivel-González et al. 2026): The ClimDiT-Medium backbone configuration with patch size 3 evaluated in the Iberian Península.
- **`ClimDiT-PS/2`** (New): A lighter transformer architecture, with a patch size of 2, designed for complex domains. For the Canary Islands domain, it offers faster convergence during training and inference, whilst maintaining performance. In the case of the Iberian Peninsula, internal experiments showed no degradation in the model’s performance, but the inference time is similar to that of ClimDiT-M3. 
---

## 🚀 Key Methodological Features

- **100-Step Sampling**: Stable, high-fidelity DDPM sampling in 100 steps (compared to 1,000 steps) with near-identical spatial and probabilistic accuracy.
- **Composite Validation Score (CS)**: Checkpoint selection strategy combining spatial RMSE with extreme percentile biases ($p_{98}$ for $T_{\max}$, $p_{02}$ for $T_{\min}$, and $p_{99}$ for precipitation), preventing over-smoothing during training.
- **Rectified Flow (ClimDiT-RF) variant**: Straight velocity trajectory modeling with deterministic Euler and stochastic curved samplers.

---

## 📂 Repository Structure

```
climate_latent_diffusion/
├── models/                               # Neural Network Architectures
│   ├── ClimDiT.py                        # ClimDiT Backbone (DiT blocks, patchify, cross-attention)
│   ├── benchmark_models.py               # DeepESD and UNet baseline models
│   └── embedding_utils.py                # Timestep and spatial positional embeddings
├── diffusion/                            # Generative Diffusion & Flow Frameworks
│   ├── gaussian_diffusion.py             # Gaussian Diffusion (DDPM/DDIM) process & loss functions
│   ├── rectified_flow.py                 # Rectified Flow integration & sampling algorithms
│   └── respace.py                        # Fast timestep respacing utilities
├── utils/                                # Data Loaders, Domain Configs & Evaluation Metrics
│   ├── domain_config.py                  # Centralized domain dimensions, paddings, and croppings
│   ├── validation.py                     # Unified balanced validation routine (CS score & metrics)
│   ├── metrics.py                        # SSIM, RMSE, MAE, RAPSD, CRPS, Brier Scores
│   ├── benchmark_losses.py               # Bernoulli-Gamma & Gaussian parametric loss functions
│   └── model_utils.py                    # EMA model updates & parameter utilities
├── datasets.py                           # PyTorch Dataset classes for Canary & Iberian domains
├── train_with_val.py                     # Training ClimDiT (Gaussian Diffusion) with CS checkpointing
├── train_with_val_rf.py                  # Training ClimDiT-RF (Rectified Flow) with CS checkpointing
├── train_benchmark.py                    # Training baseline CNN models (DeepESD, UNet)
├── fine_tune_vae.py                      # VAE pre-training / fine-tuning on climate variables
├── eval_vae.py                           # Quantitative evaluation of VAE reconstructions
├── sample.py                             # Sampling & ensemble generation with ClimDiT
├── sample_rf.py                          # Sampling & ensemble generation with ClimDiT-RF
├── evaluate_inference_time_and_vram.py   # Profiling inference runtime and peak GPU VRAM
├── final_ensemble_computation_metrics.py # CRPS, Brier Score, Energy Score & Variogram Score (ClimDiT)
├── compute_multivar_metrics_STOensemble.py # Multivariate metrics for stochastic baseline ensembles
├── requirements.txt                      # Pip dependencies
└── README.md                             # Repository documentation
```

---

## 💻 Installation & Setup

### Environment Setup

```bash
# Clone the repository
git clone https://github.com/<username>/climate_latent_diffusion.git
cd climate_latent_diffusion

# Option A: Conda
conda create -n climate_latent_diff python=3.10 -y
conda activate climate_latent_diff
pip install -r requirements.txt

# Option B: Pip Virtualenv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 📊 Datasets

The models use coarse-resolution atmospheric predictors from **ERA5** reanalysis and high-resolution observations as predictands:

1. **ERA5 Reanalysis (Predictors)**:
   - 13 atmospheric variables at standard pressure levels ($u, v, z, t, q$ at 850, 700, 500 hPa + surface fields).
   - Available from the **Copernicus Climate Data Store (CDS)**: [https://doi.org/10.24381/cds.50314f4c](https://doi.org/10.24381/cds.50314f4c).
2. **ROCIO-CAN+ / ROCIO Dataset (Predictands)**:
   - High-resolution gridded daily observations for maximum temperature ($T_{\max}$), minimum temperature ($T_{\min}$), and precipitation ($pr$).
   - Canary Islands domain ($72 \times 192$ grid, $2.5\text{ km}$, 1990–2022) & Iberian Peninsula ($216 \times 216$ grid, $5\text{ km}$, 1980–2020).
   - Hosted by **AEMET**: [https://www.aemet.es/en/serviciosclimaticos/cambio_climat/datos_diarios?w=2](https://www.aemet.es/en/serviciosclimaticos/cambio_climat/datos_diarios?w=2).

Expected directory layout:
```
climate_latent_diffusion/
├── data_canarias/
│   ├── ROCIO/
│   │   ├── aemet_rocioplus_maxtemp_1990_2022_canarybox.nc
│   │   ├── aemet_rocioplus_mintemp_1990_2022_canarybox.nc
│   │   └── aemet_rocioplus_precipitation_1990_2022_canarybox.nc
│   └── ERA5/
│       ├── ERA_msl_1990_2022_canarias.nc
│       ├── ERA_q_1990_2022_canarias.nc
│       ├── ERA_t_1990_2022_canarias.nc
│       ├── ERA_u_1990_2022_canarias.nc
│       └── ERA_v_1990_2022_canarias.nc
└── data/
    ├── ROCIO/
    │   ├── ROCIO_IBERIA_maxtemp_1980_2020.nc
    │   ├── ROCIO_IBERIA_mintemp_1980_2020.nc
    │   └── ROCIO_IBERIA_precipitation_1980_2020.nc
    └── ERA5/
        ├── ERA_msl_1980_2020_europa.nc
        ├── ERA_q_1980_2020_europa.nc
        ├── ERA_t_1980_2020_europa.nc
        ├── ERA_u_1980_2020_europa.nc
        └── ERA_v_1980_2020_europa.nc
```

---

## 🏋️ Training & Usage Workflow

### 1. Fine-Tuning the Climate VAE
Pre-train or fine-tune the 2D AutoencoderKL on normalized high-resolution climate fields ($T_{\max}$, $T_{\min}$, $\log(1+pr)$):
```bash
# Canary Islands Domain
python fine_tune_vae.py \
    --domain Canary \
    --batch-size-per-device 16 \
    --lr 1e-4 \
    --kl-scale 1e-8 \
    --epochs 500

# Iberian Peninsula Domain
python fine_tune_vae.py \
    --domain Iberian \
    --batch-size-per-device 16 \
    --lr 1e-4 \
    --kl-scale 1e-8 \
    --epochs 500
```

To evaluate VAE reconstruction fidelity (RMSE and latent statistics):
```bash
python eval_vae.py --domain Canary --vae_folder <path_to_vae_folder>
```

### 2. Training ClimDiT (Gaussian Diffusion)
Train the Latent Diffusion Transformer using the Composite Validation Score (CS) for checkpoint selection:
```bash
# Canary Islands (ClimDiT-PS/2)
accelerate launch train_with_val.py \
    --domain Canary \
    --model ClimDiT-PS/2 \
    --global-batch-size 64 \
    --lr 1e-4 \
    --epochs 500 \
    --vae_path <path_to_vae_folder>

# Iberian Peninsula (ClimDiT-M/3)
accelerate launch train_with_val.py \
    --domain Iberian \
    --model ClimDiT-M/3 \
    --global-batch-size 64 \
    --lr 1e-4 \
    --epochs 500 \
    --vae_path <path_to_vae_folder>
```

### 3. Training ClimDiT-RF (Rectified Flow)
Train the Rectified Flow model with continuous-time velocity matching:
```bash
# Canary Islands (ClimDiT-PS/2)
accelerate launch train_with_val_rf.py \
    --domain Canary \
    --model ClimDiT-PS/2 \
    --global-batch-size 64 \
    --lr 1e-4 \
    --epochs 500 \
    --vae_path <path_to_vae_folder>
```

### 4. Training Baseline Models
Train deterministic (MSE), multivariate, or stochastic (STO) CNN baselines:
```bash
# UNet Multivariate Baseline
python train_benchmark.py --domain Canary --model unet --var_target multivariate --loss MSE

# DeepESD Stochastic Baseline (for tasmax)
python train_benchmark.py --domain Canary --model deepesd --var_target tasmax --loss STO

# UNet Stochastic Baseline (for precipitation)
python train_benchmark.py --domain Canary --model unet --var_target pr --loss STO
```

### 5. Sampling & Generating Ensembles
Generate downscaled predictions or multi-member ensembles:
```bash
# Sample ClimDiT (Canary Islands, ClimDiT-PS/2, 100 DDPM steps)
python sample.py \
    --domain Canary \
    --model ClimDiT-PS/2 \
    --ckpt <path_to_model.pt> \
    --vae-ckpt-folder <path_to_vae_folder> \
    --num-sampling-steps 100 \
    --num-samples 50 \
    --save-predictions-pth samples/climdi_canary.npz

# Sample ClimDiT-RF (Canary Islands, ClimDiT-PS/2, Euler integration)
python sample_rf.py \
    --domain Canary \
    --model ClimDiT-PS/2 \
    --ckpt <path_to_rf_model.pt> \
    --vae-ckpt-folder <path_to_vae_folder> \
    --num-sampling-steps 50 \
    --num-samples 50 \
    --save-predictions-pth samples/climdi_rf_canary.npz
```

### 6. Profiling Runtime & Peak VRAM
Benchmark inference runtime (seconds per batch) and peak GPU memory across models:
```bash
python evaluate_inference_time_and_vram.py --domain Canary --batch_size 32 --steps 100
```

### 7. Probabilistic & Multivariate Evaluation
Compute CRPS, Brier Scores for extreme thresholds, Energy Score, and Variogram Score across generated ensemble predictions:
```bash
# Evaluate ClimDiT generative ensembles
python final_ensemble_computation_metrics.py \
    --domain Canary \
    --samples_pattern "samples/climdi_canary_seed_*_sample*.npz" \
    --ensemble_sizes 1,20,50

# Evaluate stochastic baseline ensembles (DeepESD-STO / UNet-STO)
python compute_multivar_metrics_STOensemble.py \
    --domain Canary \
    --nmembers 20 \
    --results_dir results/benchmarks
```



## 📚 Citation

```bibtex
@Article{EsquivelGonzalez2026climdit,
author={Esquivel-Gonz{\'a}lez, Marcos and Gonz{\'a}lez, Albano and D{\'i}az, Juan Pedro and P{\'e}rez, Juan Carlos and Gonz{\'a}lez-Abad, Jose and M{\'a}rquez-Cubas, Samuel},
title={{ClimDiT}: A Generative Latent Diffusion Transformer Framework for Multivariate Climate Downscaling},
journal={Earth Syst. Environ.},
year={2026},
month={Aug},
day={03},
issn={2509-9434},
doi={10.1007/s41748-026-01326-w}
}
```

---

##  Acknowledgments & Funding

This work has been funded through the European Union INTERREG MAC 2021–2027 Program (Project 1/MAC/2/2.4/0006), the Consejería de Transición Ecológica y Energía of the Government of the Canary Islands, and the CORDEX Flagship Pilot Study *Macaronesian Archipelagos: Convection Permitting projections focused on island processes* (FPS-I-Mac).
