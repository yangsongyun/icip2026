import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from network.ps_prior import EnvLightMLP

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from PIL import Image
except ImportError:
    Image = None


def srgb_to_linear(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def load_env(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in ['.hdr', '.exr']:
        if cv2 is None:
            raise ImportError('OpenCV is required for HDR/EXR environment maps')
        env = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if env is None:
            raise ValueError(f'failed to read environment map: {path}')
        env = cv2.cvtColor(env, cv2.COLOR_BGR2RGB)
        return env.astype(np.float32)
    if cv2 is not None:
        env = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH), cv2.COLOR_BGR2RGB)
    elif Image is not None:
        env = np.asarray(Image.open(path).convert('RGB'))
    else:
        raise ImportError('OpenCV or Pillow is required for non-HDR environment maps')
    env = env[..., :3].astype(np.float32)
    if env.max() > 1.0:
        env = env / 255.0
    return srgb_to_linear(env).astype(np.float32)


def directions_to_uv(directions, h, w):
    x, y, z = directions[:, 0], directions[:, 1], directions[:, 2]
    az = torch.atan2(x, z)
    el = torch.asin(torch.clamp(y, -1.0, 1.0))
    u = (az / (2.0 * np.pi) + 0.5) * (w - 1)
    v = (0.5 - el / np.pi) * (h - 1)
    return u, v


def sample_env(env_t, directions):
    shape = directions.shape
    directions = directions.reshape(-1, 3)
    _, _, h, w = env_t.shape
    u, v = directions_to_uv(directions, h, w)
    grid_x = (u / max(w - 1, 1)) * 2.0 - 1.0
    grid_y = (v / max(h - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([grid_x, grid_y], -1).reshape(1, -1, 1, 2)
    colors = F.grid_sample(env_t, grid, mode='bilinear', padding_mode='border', align_corners=True)
    colors = colors.squeeze(0).squeeze(-1).permute(1, 0)
    return colors.reshape(*shape[:-1], 3)


def random_directions(n, device):
    xyz = torch.randn(n, 3, device=device)
    return F.normalize(xyz, dim=-1)


def ggx_distribution(cos_theta, roughness):
    alpha = torch.clamp(roughness, min=0.02) ** 2
    alpha2 = alpha ** 2
    denom = cos_theta ** 2 * (alpha2 - 1.0) + 1.0
    return alpha2 / (np.pi * denom ** 2 + 1e-6)


def convolved_env_target(env_t, directions, roughness, sample_num, diffuse_ratio):
    if sample_num <= 1:
        return sample_env(env_t, directions)
    n = directions.shape[0]
    wi = random_directions(n * sample_num, directions.device).reshape(n, sample_num, 3)
    colors = sample_env(env_t, wi)

    cos_theta = torch.sum(wi * directions[:, None, :], dim=-1, keepdim=True).clamp_min(0.0)
    spec_weight = ggx_distribution(cos_theta, roughness[:, None, :])
    diffuse_weight = cos_theta

    if diffuse_ratio > 0:
        diffuse_mask = torch.rand(n, 1, 1, device=directions.device) < diffuse_ratio
        weights = torch.where(diffuse_mask, diffuse_weight, spec_weight)
        roughness = torch.where(diffuse_mask[:, 0], torch.ones_like(roughness), roughness)
    else:
        weights = spec_weight

    target = torch.sum(colors * weights, dim=1) / torch.sum(weights, dim=1).clamp_min(1e-6)
    return target, roughness


def train(args):
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    env = load_env(args.env)
    env_t = torch.from_numpy(env).permute(2, 0, 1).unsqueeze(0).to(device)
    model = EnvLightMLP(exp_max=args.light_exp_max).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    Path(os.path.dirname(args.output) or '.').mkdir(parents=True, exist_ok=True)
    pbar = tqdm(range(args.steps))
    for step in pbar:
        directions = random_directions(args.batch_size, device)
        if args.train_roughness:
            roughness = torch.rand(args.batch_size, 1, device=device)
        else:
            roughness = torch.zeros(args.batch_size, 1, device=device)
        target, roughness = convolved_env_target(env_t, directions, roughness, args.mc_samples, args.diffuse_ratio)
        pred = model(directions, roughness)
        loss = F.smooth_l1_loss(pred, target)
        optim.zero_grad()
        loss.backward()
        optim.step()
        if (step + 1) % args.log_interval == 0:
            pbar.set_postfix(loss=float(loss.detach().cpu()))

    torch.save(
        {
            'network_state_dict': model.state_dict(),
            'env': args.env,
            'steps': args.steps,
            'mc_samples': args.mc_samples,
            'diffuse_ratio': args.diffuse_ratio,
            'train_roughness': args.train_roughness,
        },
        args.output,
    )
    print(f'saved environment-light MLP to {args.output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', required=True, help='HDR/EXR/PNG/JPG equirectangular environment map')
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--batch_size', type=int, default=8192)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--light_exp_max', type=float, default=0.0)
    parser.add_argument('--train_roughness', action='store_true')
    parser.add_argument('--mc_samples', type=int, default=64)
    parser.add_argument('--diffuse_ratio', type=float, default=0.25)
    parser.add_argument('--log_interval', type=int, default=100)
    parser.add_argument('--cpu', action='store_true')
    train(parser.parse_args())
