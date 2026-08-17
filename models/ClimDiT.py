# --------------------------------------------------------
# References:
# DIT: https://github.com/facebookresearch/DiT
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.jit import Final
from typing import Type, Tuple, Union
from .embedding_utils import TimestepEmbedder, get_2d_sincos_pos_embed
from timm.models.vision_transformer import PatchEmbed#, Attention

def use_fused_attn():
    # Function to check if PyTorch version supports scaled_dot_product_attention
    # This might require torch >= 2.0
    # Simple check based on existence:
    return hasattr(F, 'scaled_dot_product_attention')

# Adapted from timm library (vision_transformer.py)
class Attention(nn.Module):
    fused_attn: Final[bool]

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_bias: bool = True,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: Type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.fused_attn and not return_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

            if return_attn:
                x = x.transpose(1, 2).reshape(B, N, C)
                x = self.proj(x)
                x = self.proj_drop(x)
                return x, attn  
            

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SwiGLUFFN(nn.Module):
    """
    SwiGLU-based Feed-Forward Network.
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.SiLU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        # La dimensión oculta se divide en dos para la compuerta y el contenido
        #self.hidden_features_gated = hidden_features // 2

        self.w12 = nn.Linear(in_features, 2*hidden_features, bias=False)
        self.act = act_layer() # SiLU es la implementación de Swish en PyTorch
        self.proj = nn.Linear(hidden_features, out_features, bias = False)
        self.proj_drop = nn.Dropout(drop)

    def forward(self, x):
        # Proyecciones paralelas para la compuerta y el contenido
        gate, content = torch.chunk(self.w12(x), 2, dim=-1)        
        # Aplicar activación y gating
        x = self.act(content) * gate
        # Proyección final y dropout
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class MixedPooling(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # Capa lineal que toma la concatenación (dim*2) y la proyecta de nuevo a 'dim'
        self.proj = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, context_tokens: torch.Tensor) -> torch.Tensor:
        mean_pooled = context_tokens.mean(dim=1)
        max_pooled = context_tokens.max(dim=1).values

        concatenated = torch.cat([mean_pooled, max_pooled], dim=1)
        output = self.proj(concatenated)
        return output

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, drop_rate = 0., **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        #print(f'hidden size {hidden_size} num_heads {num_heads}')
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, proj_drop=drop_rate, attn_drop= 0.,**block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        #approx_gelu = lambda: nn.GELU(approximate="tanh")
        #self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.mlp = SwiGLUFFN(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=nn.SiLU, drop=drop_rate)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x
    
    def forward_with_hook(self, x, c, hook_fn):
        """
        Realiza el forward pass devolviendo el mapa de atención y registrando
        el hook para los gradientes, encapsulando la lógica interna del bloque.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)

        x_modulated = modulate(self.norm1(x), shift_msa, scale_msa)
        x_attn_out, attn_map = self.attn(x_modulated, return_attn=True)
        attn_map.register_hook(hook_fn)
        x = x + gate_msa.unsqueeze(1) * x_attn_out

        x_mlp_out = self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        x = x + gate_mlp.unsqueeze(1) * x_mlp_out
        
        return x, attn_map
    
class ClimDiTConditioningEncoder(nn.Module):
    """
    Codificador de condición estilo Vision Transformer (ViT).
    - Aplica padding a la entrada para hacerla divisible.
    - Usa un 'PatchEmbed' (vía Conv2d) para crear tokens.
    - Añade embeddings posicionales sinusoidales.
    - Procesa los tokens a través de varios bloques de Transformer con SwiGLU.
    """
    def __init__(
        self,
        in_channels: int = 13,
        height: int = 31,
        width: int = 42,
        patch_size: tuple = (2, 2),
        hidden_size: int = 384,
        cond_depth: int = 6, # Profundidad del encoder de condición
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.
    ):
        super().__init__()
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.input_size = (height,width)
        # 1. Capa de Patching y Proyección (PatchEmbed)
        # Implementada con una sola capa de convolución.
        self.patch_embed = nn.Conv2d(
            in_channels, hidden_size, 
            kernel_size=patch_size, stride=patch_size
        )

        # 2. Cálculo de dimensiones y Embedding Posicional
        self.pad_h = (patch_size[0] - height % patch_size[0]) % patch_size[0]
        self.pad_w = (patch_size[1] - width % patch_size[1]) % patch_size[1]
        self.use_pad = self.pad_h > 0 or self.pad_w > 0

        # Dimensiones efectivas después del padding
        padded_height = height + self.pad_h
        padded_width = width + self.pad_w
        
        # Calculamos el tamaño de la rejilla (grid size) automáticamente
        self.grid_size = (padded_height // patch_size[0], padded_width // patch_size[1])
        num_patches = self.grid_size[0] * self.grid_size[1]

        print(f"Entrada original: {height}x{width}")
        print(f"Padding calculado: +{self.pad_h} altura, +{self.pad_w} anchura")
        print(f"Entrada Padeada: {padded_height}x{padded_width} -> Grid: {self.grid_size}")
        
        # Creamos el embedding posicional para esta rejilla
        pos_embed = get_2d_sincos_pos_embed(hidden_size, self.grid_size[0], self.grid_size[1])
        self.register_buffer('pos_embed', pos_embed.float(), persistent=False)
        print(f"ViTConditioningEncoder: {num_patches} tokens. Pos embed shape: {pos_embed.shape}")

        # 3. Bloques de Transformer
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, drop_rate=dropout) for _ in range(cond_depth)
        ])
        
        # Una capa final de normalización para estabilizar la salida
        self.patch_pooling = MixedPooling(dim = hidden_size)


    def forward(self, y: torch.Tensor, t_embed: torch.tensor) -> torch.Tensor:
        """
        Args:
            y: (B, C, H, W) Mapas ERA5, e.g., (B, 13, 31, 42)
        Returns:
            ctx: (B, hidden_size) Tokens de contexto procesados
        """
        B, C, H, W = y.shape
        assert (H, W) == self.input_size, f"Input shape mismatch. Expected {self.input_size}, got {(H,W)}"

        # Aplicamos padding
        # El padding es (izquierda, derecha, arriba, abajo)
        if self.use_pad:
            y = F.pad(y, (0, self.pad_w, 0, self.pad_h), "constant", 0)

        # 1. Patching
        x = self.patch_embed(y)
        
        # 2. Aplanar a secuencia: (B, D, 16, 21) -> (B, 336, D)
        x = x.flatten(2).transpose(1, 2)
        
        # 3. Añadir embedding posicional
        x = x + self.pos_embed

        # 4. Pasar por los bloques de Transformer
        for block in self.blocks:
            x = block(x, t_embed) # (B, h2*w2, hidden_size)
            
        x = self.patch_pooling(x) #(B, hidden_size)

        return x 
    
    def forward_attentions_and_grads(self, y: torch.Tensor, t_embed: torch.tensor):
        """
        Ejecuta forward, registra hooks y ejecuta backward para TMME.
        Devuelve las atenciones y los gradientes con el mismo orden desde input hasta output
        """
        B, C, H, W = y.shape
        assert (H, W) == self.input_size, f"Input shape mismatch. Expected {self.input_size}, got {(H,W)}"
        attentions = []
        gradients = []

        # Función hook para capturar gradientes en la lista local
        def save_grad(grad):
            gradients.append(grad)

        # 1. Preparación de Inputs (Padding + Patch Embed)
        if self.use_pad:
            y = F.pad(y, (0, self.pad_w, 0, self.pad_h), "constant", 0)

        x = self.patch_embed(y)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed

        # 2. Bucle limpio delegando en DiTBlock
        for block in self.blocks:
            x, attn_map = block.forward_with_hook(x, t_embed, save_grad)
            attentions.append(attn_map)

        # 3. Pooling y Predicción
        output = self.patch_pooling(x)
        
        # 4. Backward Pass
        # Objetivo: Magnitud media del vector de condición
        score = output.mean()
        
        # Ejecutamos backward para disparar los hooks registrados en los bloques
        score.backward(retain_graph=True)
        
        gradients = gradients[::-1]
        return attentions, gradients


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class ClimDiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size =(27,27),
        patch_size=3,
        in_channels=4,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0 * (2/3), #2/3 because of swiglu usage in FFN's
        learn_sigma=True,
        cond_map_channels = 13,
        cond_map_height = 31,
        cond_map_width = 42,
        depth_cond_encoder = 6
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.input_size = input_size

        # Calcula el padding necesario. Si no hay resto, el padding es 0.
        input_size = torch.tensor(input_size)
        remainder = input_size % patch_size
        self.padding = torch.where(remainder != 0, patch_size - remainder,0)
        self.padded_input_size = (input_size + self.padding)
        self.use_pad = (self.padding > 0).any()

        self.grid_h = self.padded_input_size[0] // patch_size
        self.grid_w = self.padded_input_size[1] // patch_size

        self.x_embedder = PatchEmbed(self.padded_input_size.tolist() , patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.t_y_embedder = ClimDiTConditioningEncoder(in_channels=cond_map_channels,
            height =cond_map_height,
            width = cond_map_width,
            hidden_size=hidden_size,
            cond_depth=depth_cond_encoder,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=0.1
        )
        num_patches = self.x_embedder.num_patches
        # --- Positional Embedding for x_tokens ---
        # Fixed sinusoidal positional embedding for main latent tokens
        pos_embed = get_2d_sincos_pos_embed(hidden_size, self.grid_h, self.grid_w)
        self.register_buffer('pos_embed', pos_embed.float(), persistent=False)
        print(f"ClimDiT: Latent grid ({self.grid_h}x{self.grid_w}), Tokens={num_patches}")
        if self.use_pad:
            print(f"Input will be padded from {input_size} to {self.padded_input_size}.")
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, drop_rate=0.) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Pos_embed for x and y are registered buffers from fixed sinusoidal, no init needed

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        for block in self.t_y_embedder.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.patch_size
        #h = w = int(x.shape[1] ** 0.5)
        assert self.grid_h * self.grid_w == x.shape[1], \
            f"Mismatch de tokens. Esperado {self.grid_h*self.grid_w}, recibido {x.shape[1]}"

        x = x.reshape(shape=(x.shape[0], self.grid_h, self.grid_w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, self.grid_h * p, self.grid_w * p))
        if self.use_pad:
            imgs = imgs[:, :, :self.input_size[0], :self.input_size[1]]
        return imgs

    def forward(self, x, t, y):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,C,H,W) tensor of context maps
        """
        #print(self.pos_embed.dtype)
        if self.use_pad:
            x = F.pad(x, (0, self.padding[1], 0, self.padding[0]), "constant", 0)
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / (patch_size ** 2) (i.e. nº of patches)
        t = self.t_embedder(t)                   # (N, D)
        c = self.t_y_embedder(y,t)                   # (N, D)

        for block in self.blocks:
            x = block(x, c)                      # (N, T, D)
        x = self.final_layer(x, c)               # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)
        return x

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
    
    def compute_attentions_and_grads(self, x, t):
        """
        Interfaz principal para Interpretabilidad TMME.
        Gestiona el modo eval, zero_grad y embedding de tiempo.
        """
        self.eval()
        self.zero_grad()
        
        # Gestión de t (escalar a tensor batch)
        if not torch.is_tensor(t):
            t = torch.tensor([t], device=x.device)
        if t.dim() == 0:
            t = t.unsqueeze(0)
            
        t_emb = self.t_embedder(t)
        
        # Llamada al encoder
        return self.t_y_embedder.forward_attentions_and_grads(x, t_emb)

#################################################################################
#                         Some ClimDiT Configs                                  #
#################################################################################

def ClimDiT_PS_8(**kwargs):
    return ClimDiT(depth=10, hidden_size=64*6, patch_size=8, num_heads=6,depth_cond_encoder=6, **kwargs)

def ClimDiT_PS_2(**kwargs):
    return ClimDiT(depth=10, hidden_size=64*6, patch_size=2, num_heads=6,depth_cond_encoder=6, **kwargs)

def ClimDiT_PS_1(**kwargs):
    return ClimDiT(depth=10, hidden_size=64*6, patch_size=1, num_heads=6,depth_cond_encoder=6, **kwargs)

def ClimDiT_PS_3(**kwargs):
    return ClimDiT(depth=10, hidden_size=64*6, patch_size=3, num_heads=6,depth_cond_encoder=6, **kwargs)

def ClimDiT_T_2(**kwargs):
    return ClimDiT(depth=8, hidden_size=64*6, patch_size=2, num_heads=6,depth_cond_encoder=6, **kwargs)

def ClimDiT_M_2(**kwargs):
    return ClimDiT(depth=10, hidden_size=64*8, patch_size=2, num_heads=8,depth_cond_encoder=5, **kwargs)

def ClimDiT_M_3(**kwargs):
    return ClimDiT(depth=10, hidden_size=64*8, patch_size=3, num_heads=8,depth_cond_encoder=5, **kwargs)

def ClimDiT_PS_4(**kwargs):
    return ClimDiT(depth=10, hidden_size=64*6, patch_size=4, num_heads=6,depth_cond_encoder=6, **kwargs)

ClimDiT_models = {
    'ClimDiT-M/2': ClimDiT_M_2, 'ClimDiT-M/3': ClimDiT_M_3, 'ClimDiT-T/2': ClimDiT_T_2,
    'ClimDiT-PS/1': ClimDiT_PS_1, 'ClimDiT-PS/2': ClimDiT_PS_2,  'ClimDiT-PS/3': ClimDiT_PS_3,
    'ClimDiT-PS/4': ClimDiT_PS_4, 'ClimDiT-PS/8': ClimDiT_PS_8
}