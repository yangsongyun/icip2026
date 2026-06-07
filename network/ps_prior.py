import importlib
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.raw_utils import linear_to_srgb
from utils.ref_utils import generate_ide_fn


class ExpActivation(nn.Module):
    def __init__(self, max_light=5.0):
        super().__init__()
        self.max_light = max_light

    def forward(self, x):
        return torch.exp(torch.clamp(x, max=self.max_light))


def make_predictor(feats_dim, output_dim, weight_norm=True, activation='sigmoid', exp_max=0.0):
    if activation == 'sigmoid':
        activation = nn.Sigmoid()
    elif activation == 'exp':
        activation = ExpActivation(max_light=exp_max)
    elif activation == 'none':
        activation = nn.Identity()
    elif activation == 'relu':
        activation = nn.ReLU()
    else:
        raise NotImplementedError

    run_dim = 256
    linear = nn.utils.weight_norm if weight_norm else (lambda layer: layer)
    return nn.Sequential(
        linear(nn.Linear(feats_dim, run_dim)),
        nn.ReLU(),
        linear(nn.Linear(run_dim, run_dim)),
        nn.ReLU(),
        linear(nn.Linear(run_dim, run_dim)),
        nn.ReLU(),
        linear(nn.Linear(run_dim, output_dim)),
        activation,
    )


class EnvLightMLP(nn.Module):
    """Environment-light MLP with the same 72-dim IDE input used by NeRO."""

    def __init__(self, exp_max=0.0):
        super().__init__()
        self.sph_enc = generate_ide_fn(5)
        self.outer_light = make_predictor(72, 3, activation='exp', exp_max=exp_max)
        nn.init.constant_(self.outer_light[-2].bias, torch.log(torch.tensor(0.5)).item())

    def forward(self, directions, roughness):
        directions = F.normalize(directions, dim=-1)
        if not torch.is_tensor(roughness):
            roughness = torch.full(
                (*directions.shape[:-1], 1),
                float(roughness),
                dtype=directions.dtype,
                device=directions.device,
            )
        elif roughness.ndim == 0:
            roughness = roughness.reshape(1, 1).expand(*directions.shape[:-1], 1)
        elif roughness.shape[-1] != 1:
            roughness = roughness.unsqueeze(-1)
        return self.outer_light(self.sph_enc(directions, roughness))


class MultiIlluminationRenderer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = {
            'env_light_ckpts': [],
            'light_exp_max': 0.0,
        }
        self.cfg.update(cfg)
        self.env_lights = nn.ModuleList()
        fg_lut = torch.from_numpy(np.fromfile('assets/bsdf_256_256.bin', dtype=np.float32).reshape(1, 256, 256, 2))
        self.register_buffer('FG_LUT', fg_lut)
        for ckpt in self.cfg['env_light_ckpts']:
            light = EnvLightMLP(exp_max=self.cfg['light_exp_max'])
            state = torch.load(ckpt, map_location='cpu')
            if 'network_state_dict' in state:
                state = state['network_state_dict']
            light.load_state_dict(state)
            for param in light.parameters():
                param.requires_grad_(False)
            self.env_lights.append(light)

    @property
    def light_num(self):
        return len(self.env_lights)

    def render(self, albedo, roughness, metallic, normals, view_dirs):
        normals = F.normalize(normals, dim=-1)
        view_dirs = F.normalize(view_dirs, dim=-1)
        roughness = torch.clamp(roughness, min=0.0, max=1.0)
        metallic = torch.clamp(metallic, min=0.0, max=1.0)
        albedo = torch.clamp(albedo, min=0.0, max=1.0)

        reflections = 2.0 * torch.sum(view_dirs * normals, -1, keepdim=True) * normals - view_dirs
        no_v = torch.sum(normals * view_dirs, dim=-1, keepdim=True).clamp(0.0, 1.0)
        diffuse_albedo = albedo * (1.0 - metallic)
        specular_albedo = 0.04 * (1.0 - metallic) + metallic * albedo
        fg_uv = torch.cat([no_v, roughness], dim=-1).reshape(1, -1, 1, 2)
        fg_lookup = F.grid_sample(
            self.FG_LUT.permute(0, 3, 1, 2).to(albedo.device),
            fg_uv * 2.0 - 1.0,
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        ).reshape(2, -1).permute(1, 0)
        specular_ref = specular_albedo * fg_lookup[:, 0:1] + fg_lookup[:, 1:2]

        relit = []
        with torch.no_grad():
            for light in self.env_lights:
                diffuse_light = light(normals, torch.ones_like(roughness))
                specular_light = light(reflections, roughness)
                color = diffuse_albedo * diffuse_light + specular_ref * specular_light
                relit.append(torch.clamp(linear_to_srgb(color), 0.0, 1.0))
        return relit


class SDMUNiPSPredictor(nn.Module):
    """Thin adapter around an external frozen SDM-UniPS implementation."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = {
            'repo_path': '',
            'module': '',
            'class_name': '',
            'function_name': '',
            'checkpoint': '',
            'device': 'cuda',
            'kwargs': {},
        }
        self.cfg.update(cfg)
        self.model = None
        self.fn = None
        self._load()

    def _load(self):
        repo_path = self.cfg['repo_path']
        if repo_path:
            abs_repo = os.path.abspath(repo_path)
            if abs_repo not in sys.path:
                sys.path.insert(0, abs_repo)

        if not self.cfg['module']:
            raise ValueError('online SDM-UniPS is enabled but ps_sdm_cfg.module is empty')

        module = importlib.import_module(self.cfg['module'])
        if self.cfg['class_name']:
            cls = getattr(module, self.cfg['class_name'])
            self.model = cls(**self.cfg['kwargs'])
            if self.cfg['checkpoint']:
                state = torch.load(self.cfg['checkpoint'], map_location='cpu')
                if 'state_dict' in state:
                    state = state['state_dict']
                elif 'model' in state:
                    state = state['model']
                self.model.load_state_dict(state, strict=False)
            self.model.to(self.cfg['device'])
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad_(False)
        elif self.cfg['function_name']:
            self.fn = getattr(module, self.cfg['function_name'])
        else:
            raise ValueError('set either ps_sdm_cfg.class_name or ps_sdm_cfg.function_name')

    @torch.no_grad()
    def forward(self, image_stack):
        """image_stack: [B, K, 3, H, W], values in [0, 1]."""
        image_stack = image_stack.to(self.cfg['device'])
        if self.model is not None:
            pred = self.model(image_stack)
        else:
            pred = self.fn(image_stack, **self.cfg['kwargs'])
        if isinstance(pred, dict):
            for key in ['normal', 'normals', 'pred_normal', 'n']:
                if key in pred:
                    pred = pred[key]
                    break
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        if pred.ndim == 4 and pred.shape[1] != 3 and pred.shape[-1] == 3:
            pred = pred.permute(0, 3, 1, 2)
        finite_pred = pred[torch.isfinite(pred)]
        if finite_pred.numel() > 0 and torch.min(finite_pred) >= 0.0 and torch.max(finite_pred) <= 1.0:
            pred = pred * 2.0 - 1.0
        return F.normalize(pred, dim=1)
