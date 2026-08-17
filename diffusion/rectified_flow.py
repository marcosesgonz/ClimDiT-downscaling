import numpy as np
import torch
import torch.nn as nn

class RectifiedFlow:
    def __init__(self, model, num_steps=1000, boundary_type='mask'):
        """
        Implementación completa de Rectified Flow con Boundary Conditions.
        
        Args:
            model: Modelo neuronal (predice velocidad v).
            num_steps: Pasos de tiempo para embeddings (default 1000).
            boundary_type: Tipo de corrección de borde.
                - 'mask': Usa máscaras trigonométricas (Boundary RF default).
                - 'sigmoid': Tu propuesta (Smoothstep polinómico).
                - 'subtraction': Resta el error de borde (Subtraction-based RF).
                - 'none': Vanilla Rectified Flow.
        """
        self.model = model
        self.num_steps = num_steps
        self.boundary_type = boundary_type

    def get_train_tuple(self, x_1, m=0.0, s=1.0):
        """Genera tupla de entrenamiento con Logit-Normal Sampling (SD3)."""
        b = x_1.shape[0]
        device = x_1.device

        # Logit-Normal Sampling
        u = torch.randn((b,), device=device) * s + m
        t = torch.sigmoid(u)
        t_view = t.view(b, *([1] * (len(x_1.shape) - 1)))

        x_0 = torch.randn_like(x_1)
        x_t = t_view * x_1 + (1 - t_view) * x_0
        target_v = x_1 - x_0 # v = dXt/dt

        return x_t, t, target_v

    def boundary_enforced_velocity(self, x, t_tensor, model_kwargs):
        """
        Calcula la velocidad aplicando las condiciones de borde (Boundary RF).
        Forzamos: v(x, 0) = -x  y  v(x, 1) = x (asumiendo datos centrados C=0).
        """
        # Predicción cruda
        v_raw = self.model(x, t_tensor, **model_kwargs)
        
        if self.boundary_type == 'none':
            return v_raw        

        elif self.boundary_type == 'mask':
            # Objetivos de borde (asumiendo media de datos C=0)
            # v(x, 0) ideal es (X1 - X0) ~ (0 - x) = -x
            # v(x, 1) ideal es (X1 - X0) ~ (x - 0) = x
            # Mask-based: v = g(t)v_0 + f(t)v_1 + h(t)v_raw
            # g(1)=f(0)=h(0)=h(1)=0; g(0)=f(1)=1
            v_0_target = -x
            v_1_target = x
            # Normalizar t a [0, 1]
            t_norm = t_tensor / self.num_steps
            t_view = t_norm.view(-1, *([1] * (len(x.shape) - 1)))
            pi = np.pi
            g_t = torch.cos((pi / 2) * t_view)
            f_t = torch.sin((pi / 2) * t_view)
            h_t = torch.sin(pi * t_view)
            
            return g_t * v_0_target + f_t * v_1_target + h_t * v_raw
        
        elif self.boundary_type == 'sigmoid':
            # Smoothstep (Plateau)
            t_norm = t_tensor / self.num_steps
            t_view = t_norm.view(-1, *([1] * (len(x.shape) - 1)))
            S_t = 3 * t_view**2 - 2 * t_view**3
            trend = x * (2 * S_t - 1)
            raw_bell = 4 * S_t * (1 - S_t)
            sharpness = 15.0
            detail_mask = 1 - (1 - raw_bell) ** sharpness
            return trend + detail_mask * v_raw
        
        elif self.boundary_type == 'subtraction':
            # v(x, 1) ideal es (X1 - X0) ~ (x - 0) = x
            # Formula: v(x,t) = x + m(x,t) - m(x,1)
            t_ones = torch.ones_like(t_tensor) * self.num_steps
            v_at_1 = self.model(x, t_ones, **model_kwargs)
            return x + v_raw - v_at_1
        
        else:
            raise ValueError(f"Unknown boundary type: {self.boundary_type}")

    def training_losses(self, x_1, model_kwargs=None):
        if model_kwargs is None: model_kwargs = {}
        x_t, t, target_v = self.get_train_tuple(x_1)
        
        # Evaluar con Boundary Enforcement activado
        t_input = t * self.num_steps 
        pred_v = self.boundary_enforced_velocity(x_t, t_input, model_kwargs)
        
        loss = torch.mean((pred_v - target_v) ** 2)
        return {"loss": loss}

    # --- SAMPLERS ---
    @torch.no_grad()
    def sample(self, shape, method='euler', steps=100, model_kwargs=None, device='cuda', **sampler_kwargs):
        """
        Método unificado de muestreo.
        
        Args:
            shape: Dimensiones del tensor a generar (B, C, H, W).
            method: Estrategia de muestreo.
                - 'euler': Determinista, rápido.
                - 'stochastic': Stochastic Curved Euler (Mejor calidad/variedad).
                - 'overshooting': Heun-like con corrección (Útil si Euler falla).
            steps: Número de pasos de integración.
            model_kwargs: Argumentos extra para el modelo (ej. condicionamiento 'y').
            device: Dispositivo (cpu/cuda).
            **sampler_kwargs: Argumentos específicos para el sampler (ej. overshoot_param).
        """
        if method == 'euler':
            return self.sample_euler(shape, steps, model_kwargs, device)
        
        elif method == 'stochastic':
            return self.sample_stochastic(shape, steps, model_kwargs, device)
        
        elif method == 'overshooting':
            # Extraemos overshoot_param de kwargs o usamos default
            overshoot_param = sampler_kwargs.get('overshoot_param', 0.1)
            return self.sample_overshooting(shape, steps, overshoot_param, model_kwargs, device)
        
        else:
            raise ValueError(f"Unknown sampling method: {method}. Options: 'euler', 'stochastic', 'overshooting'.")
        
    @torch.no_grad()
    def sample_euler(self, shape, steps=100, model_kwargs=None, device='cuda'):
        """
        Sampler Determinista (Euler Estándar).
        Rápido y preciso para flujos rectos (rectified).
        """
        if model_kwargs is None: model_kwargs = {}
        x = torch.randn(shape, device=device)
        dt = 1.0 / steps
        
        for i in range(steps):
            t_curr = i / steps
            t_input = torch.full((shape[0],), t_curr, device=device) * self.num_steps
            
            v = self.boundary_enforced_velocity(x, t_input, model_kwargs)
            x = x + v * dt
            
        return x

    @torch.no_grad()
    def sample_overshooting(self, shape, steps=100, overshoot_param=0.1, model_kwargs=None, device='cuda'):
        """
        Overshooting Sampler (Stochastic).
        Alterna entre "simular de más" (overshoot) y "reintroducir ruido".
        Ayuda a corregir errores de truncamiento y añade variedad.
        
        Algoritmo aproximado (Heun-like Stochastic):
        1. Predecir x_{t+dt(1+gamma)} (Overshoot)
        2. Corregir hacia atrás usando interpolación de ruido.
        """
        if model_kwargs is None: model_kwargs = {}
        x = torch.randn(shape, device=device)
        timesteps = torch.linspace(0, 1, steps + 1, device=device)
        
        for i in range(steps):
            t_curr = timesteps[i]
            t_next = timesteps[i+1]
            dt = t_next - t_curr
            
            # 1. Paso Overshooting
            # Avanzamos un poco más de lo necesario (dt * (1 + gamma))
            t_input = torch.full((shape[0],), t_curr, device=device) * self.num_steps
            v = self.boundary_enforced_velocity(x, t_input, model_kwargs)
            
            # Predicción "pasada de frenada"
            x_overshot = x + v * dt * (1.0 + overshoot_param)
            
            # 2. Corrección Estocástica (Noise Re-injection)
            # Volvemos al punto t_next correcto mezclando con ruido fresco
            # Esto introduce la estocasticidad controlada
            xi = torch.randn_like(x)
            
            # Coeficiente de mezcla simple basado en el overshoot
            # Si overshoot=0, sigma=0 (Euler). Si overshoot>0, inyecta ruido.
            # Derivación simplificada de Langevin para RF:
            sigma_noise = torch.sqrt(2 * overshoot_param * dt) 
            
            # Retrocedemos desde el overshoot hacia t_next, añadiendo el ruido
            # x_next = x_overshot - corrección_determinista + ruido
            # Forma efectiva: Euler + Ruido proporcional al overshoot
            x = x + v * dt + sigma_noise * xi
            
        return x

    @torch.no_grad()
    def sample_stochastic(self, shape, steps=100, model_kwargs=None, device='cuda'):
        """
        Stochastic Curved Euler Sampler (Algoritmo 1 del Boundary Paper).
        Método matemáticamente riguroso para RF estocástico.
        """
        if model_kwargs is None: model_kwargs = {}
        x = torch.randn(shape, device=device)
        timesteps = torch.linspace(0, 1, steps + 1, device=device)
        
        for i in range(steps):
            t_curr = timesteps[i]
            t_next = timesteps[i+1]
            dt = t_next - t_curr
            t_input = torch.full((shape[0],), t_curr, device=device) * self.num_steps
            
            v_pred = self.boundary_enforced_velocity(x, t_input, model_kwargs)
            
            # Extremos (Euler simple para estabilidad)
            if i == steps - 1 or t_curr == 0:
                x = x + v_pred * dt
                continue

            # Pasos intermedios (Interpolación Estocástica)
            z_1_est = x + (1 - t_curr) * v_pred
            z_0_est = x - t_curr * v_pred
            
            ratio = (t_curr * (1 - t_next)) / (t_next * (1 - t_curr))
            alpha = 1 - ratio
            alpha = torch.clamp(alpha, 0.0, 1.0)
            
            xi = torch.randn_like(x)
            z_0_ref = (1 - alpha) * z_0_est + torch.sqrt(1 - (1 - alpha)**2) * xi
            
            x = t_next * z_1_est + (1 - t_next) * z_0_ref
            
        return x