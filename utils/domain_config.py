"""
Domain configuration parameters and spatial helper functions for Canary and Iberian domains.
Centralizes image dimensions, conditioning dimensions, VAE latent sizes, UNet paddings, and crops.
"""
from dataclasses import dataclass
from typing import Tuple, Any
import torch

from datasets import (
    ROCIOdataset,
    ROCIOdatasetCanarias,
    ERAdataset,
    ERAdatasetCanarias,
)


@dataclass
class DomainConfig:
    name: str                               # Canonical name: 'Canary' or 'Iberian'
    image_size: Tuple[int, int]             # High-resolution spatial grid (H, W) -> (72, 192) or (216, 216)
    cond_map_size: Tuple[int, int]          # ERA5 conditioning grid (H, W) -> (32, 32) or (31, 42)
    unet_padding: Tuple[int, int, int, int] # Padding for UNet (top, bottom, left, right)
    cond_channels: int = 13                 # Number of ERA5 atmospheric channels
    target_channels: int = 3                # Variables: Tmax, Tmin, Precipitation
    pixel_size_km: float = 2.5              # Resolution in km (2.5 for Canary, 5.0 for Iberian)
    default_vae_dir: str = "model_weights_canarias/VAE_finetuned"
    default_ckpt_dir: str = "model_weights_canarias"

    @property
    def latent_size(self) -> Tuple[int, int]:
        """Spatial dimensions in VAE latent space (factor 8 reduction)."""
        return (self.image_size[0] // 8, self.image_size[1] // 8)

    @property
    def era_dataset(self) -> Any:
        return ERAdatasetCanarias if self.name == 'Canary' else ERAdataset

    @property
    def rocio_dataset(self) -> Any:
        return ROCIOdatasetCanarias if self.name == 'Canary' else ROCIOdataset

    def crop_unet(self, out: torch.Tensor) -> torch.Tensor:
        """Crop UNet output to match exact target spatial dimensions."""
        if self.name == 'Iberian':
            return out[:, :, 4:-4, 4:-4]
        return out[:, :, 28:-28, :]

    def crop_benchmark_dataset(self, ds: Any, model_type: str = 'unet') -> Any:
        """Crop xarray Dataset from benchmark baseline predictions."""
        if self.name == 'Canary':
            if 'unet' in model_type.lower():
                return ds.isel(lat=slice(-29, 27, -1))
            else:
                return ds.isel(lat=slice(None, None, -1))
        else:  # Iberian
            if 'unet' in model_type.lower():
                return ds.isel(rlat=slice(-4, 4, -1), rlon=slice(6, -2))
            else:
                return ds.isel(rlat=slice(-2, 2, -1), rlon=slice(4, None))


CANARY_CONFIG = DomainConfig(
    name='Canary',
    image_size=(72, 192),
    cond_map_size=(32, 32),
    unet_padding=(8, 8, 0, 0),
    pixel_size_km=2.5,
    default_vae_dir="model_weights_canarias/VAE_finetuned",
    default_ckpt_dir="model_weights_canarias"
)

IBERIAN_CONFIG = DomainConfig(
    name='Iberian',
    image_size=(216, 216),
    cond_map_size=(31, 42),
    unet_padding=(7, 7, 12, 13),
    pixel_size_km=5.0,
    default_vae_dir="model_weights_iberian/VAE_finetuned",
    default_ckpt_dir="model_weights_iberian"
)

DOMAIN_CONFIGS = {
    'canary': CANARY_CONFIG,
    'canarias': CANARY_CONFIG,
    'can': CANARY_CONFIG,
    'iberian': IBERIAN_CONFIG,
    'iberia': IBERIAN_CONFIG,
    'ib': IBERIAN_CONFIG,
}


def get_domain_config(domain: str) -> DomainConfig:
    """Normalize and retrieve the DomainConfig for Canary or Iberian."""
    key = str(domain).strip().lower()
    if key in DOMAIN_CONFIGS:
        return DOMAIN_CONFIGS[key]
    raise ValueError(f"Unknown domain '{domain}'. Supported domains: 'Canary' (Canarias) or 'Iberian' (Iberia).")


def crop_unet_output(out: torch.Tensor, domain: str) -> torch.Tensor:
    """Convenience helper to crop UNet output tensor."""
    return get_domain_config(domain).crop_unet(out)
