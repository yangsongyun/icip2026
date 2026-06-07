import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


class OfficialSDMUNiPS(nn.Module):
    """Tensor wrapper for the official SDM-UniPS CVPR2023 inference model.

    Input:  [B, K, 3, H, W], values in [0, 1]
    Output: [B, 3, H, W], normalized normals in [-1, 1]
    """

    def __init__(
        self,
        repo_path='external/SDM-UniPS-CVPR2023',
        checkpoint_root='external/SDM-UniPS-CVPR2023/checkpoint/checkpoint',
        pixel_samples=10000,
        canonical_resolution=256,
        inference_resolution=0,
        device='cuda',
    ):
        super().__init__()
        self.repo_path = os.path.abspath(repo_path)
        self.checkpoint_root = os.path.abspath(checkpoint_root)
        self.pixel_samples = int(pixel_samples)
        self.canonical_resolution = int(canonical_resolution)
        self.inference_resolution = int(inference_resolution)
        self.device_name = device

        sdm_root = os.path.join(self.repo_path, 'sdm_unips')
        if sdm_root not in sys.path:
            sys.path.insert(0, sdm_root)

        from modules.model import model

        runtime_device = torch.device(device if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        self.runtime_device = runtime_device
        net = model.Net(self.pixel_samples, 'normal', runtime_device).to(runtime_device)
        self.net = torch.nn.DataParallel(net)
        ckpt = os.path.join(self.checkpoint_root, 'normal', 'nml.pytmodel')
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f'SDM-UniPS normal checkpoint not found: {ckpt}')
        state = torch.load(ckpt, map_location=runtime_device)
        self.net.load_state_dict(state, strict=False)
        self.net.module.no_grad()
        self.net.eval()
        for param in self.net.parameters():
            param.requires_grad_(False)

    @staticmethod
    def _normalize_input(images):
        # Official loader divides each image by its maximum grayscale intensity over the object mask.
        intensity = images.mean(dim=2, keepdim=True)
        scale = intensity.flatten(3).amax(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = scale.reshape(images.shape[0], images.shape[1], 1, 1, 1)
        return images / scale

    @torch.no_grad()
    def forward(self, image_stack):
        b, k, c, h, w = image_stack.shape
        if c != 3:
            raise ValueError(f'expected image_stack shape [B,K,3,H,W], got {tuple(image_stack.shape)}')

        images = torch.clamp(image_stack.to(self.runtime_device), 0.0, 1.0)
        images = self._normalize_input(images)

        infer_h, infer_w = h, w
        if self.inference_resolution > 0:
            infer_h = infer_w = max(self.inference_resolution, self.canonical_resolution)
            images = F.interpolate(
                images.reshape(b * k, c, h, w),
                size=(infer_h, infer_w),
                mode='bilinear',
                align_corners=False,
            ).reshape(b, k, c, infer_h, infer_w)
        elif h != w:
            side = max(h, w)
            pad_h = side - h
            pad_w = side - w
            images = F.pad(images, (0, pad_w, 0, pad_h))
            infer_h = infer_w = side
        if self.inference_resolution <= 0:
            block = max(self.canonical_resolution, 1)
            pad_h = (block - infer_h % block) % block
            pad_w = (block - infer_w % block) % block
            if pad_h > 0 or pad_w > 0:
                images = F.pad(images, (0, pad_w, 0, pad_h))
                infer_h += pad_h
                infer_w += pad_w
        images_sq = images.permute(0, 2, 3, 4, 1).contiguous()

        mask = torch.ones(b, 1, infer_h, infer_w, device=self.runtime_device, dtype=images_sq.dtype)
        n_img = torch.full((b, 1), k, device=self.runtime_device, dtype=torch.long)
        decoder_resolution = torch.full((b, 1), infer_h, device=self.runtime_device, dtype=torch.float32)
        canonical_resolution = torch.full(
            (b, 1),
            self.canonical_resolution,
            device=self.runtime_device,
            dtype=torch.float32,
        )

        normal, _, _, _ = self.net(images_sq, mask, n_img, decoder_resolution, canonical_resolution)
        normal = F.normalize(normal, dim=1)
        if self.inference_resolution > 0 and (infer_h, infer_w) != (h, w):
            normal = F.interpolate(normal, size=(h, w), mode='bilinear', align_corners=False)
        elif (infer_h, infer_w) != (h, w):
            normal = normal[:, :, :h, :w]
        normal = F.normalize(normal, dim=1)
        return normal
