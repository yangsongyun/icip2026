# Photometric Stereo Prior Boosted Sparse Multi-View Stereo

This repository is an implementation of **Photometric Stereo Prior Boosted Sparse Multi-View Stereo**.

The project builds on a NeRO-style sparse-view inverse-rendering pipeline and adds an online photometric-stereo prior. During training, the renderer synthesizes virtual multi-illumination observations from pretrained HDRI-light MLPs, feeds the original and relit images to a frozen SDM-UniPS model, and uses the predicted normals to refine the SDF geometry.

![Teaser](resources/teaser.png)

## Method Overview

The implemented training flow follows the paper:

1. Train a sparse-view NeRO reconstruction to estimate geometry and BRDF parameters.
2. Pretrain environment-light MLPs from HDRI maps with Monte Carlo supervision.
3. Render virtual multi-illumination images online during training.
4. Run frozen SDM-UniPS inference on `[original, relit_1, relit_2, relit_3, relit_4]`.
5. Optimize the SDF geometry with a photometric-stereo normal prior loss.

Core additions include:

- Online SDM-UniPS tensor inference wrapper.
- HDRI-supervised environment-light MLP pretraining.
- Virtual multi-illumination rendering using pretrained light MLPs.
- `ps_prior` loss for SDF normal refinement.

## Repository Layout

```text
configs/              Training and experiment configs
dataset/              Dataset/database loaders
network/              Neural fields, renderers, losses, SDM-UniPS wrapper
train/                Training loop and logging utilities
utils/                Geometry, camera, image and reflection utilities
resources/            Teaser and lightweight project assets
run_training.py       Main training entry point
train_env_light.py    HDRI-to-environment-MLP pretraining script
extract_mesh.py       Mesh extraction
extract_materials.py  Material extraction
```

Third-party source trees, datasets, checkpoints and generated outputs are intentionally not committed.

## Environment

Create a Python environment with CUDA-enabled PyTorch. The exact CUDA/PyTorch pair should match your GPU and system driver.

```bash
conda create -n psprior-mvs python=3.10
conda activate psprior-mvs

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Additional dependencies:

- `nvdiffrast` for differentiable rasterization.
- `raytracing` extension under `raytracing/`, compiled for your local CUDA/PyTorch environment.
- COLMAP for custom camera reconstruction.
- Blender only for optional relighting utilities.

Install `nvdiffrast` following the official NVIDIA instructions:

```bash
pip install git+https://github.com/NVlabs/nvdiffrast.git
```

Build the local raytracing extension as required by your environment:

```bash
cd raytracing
python setup.py install
cd ..
```

## SDM-UniPS

This repository uses the official SDM-UniPS model as an external dependency. Clone it locally and download the official pretrained checkpoints:

```bash
mkdir -p external
git clone https://github.com/satoshi-ikehata/SDM-UniPS-CVPR2023.git external/SDM-UniPS-CVPR2023
```

Place the normal checkpoint at:

```text
external/SDM-UniPS-CVPR2023/checkpoint/checkpoint/normal/nml.pytmodel
```

The wrapper `network/sdm_unips_official.py` accepts tensors with shape `[B, K, 3, H, W]` and returns normals with shape `[B, 3, H, W]`. It preserves the rendered resolution; when SDM-UniPS requires square/block-aligned tensors, it pads and crops rather than downsampling.

## Environment-Light MLP Pretraining

Train one light MLP per HDRI map:

```bash
python train_env_light.py \
  --env path/to/light_0.hdr \
  --output data/env_light/light_0.pth \
  --train_roughness \
  --mc_samples 64
```

Repeat this for four HDRI maps to produce:

```text
data/env_light/light_0.pth
data/env_light/light_1.pth
data/env_light/light_2.pth
data/env_light/light_3.pth
```

The script samples HDRI radiance as ground truth and supervises the MLP with Monte Carlo cosine/GGX illumination integrals.

## Training

Stage 1: train the base sparse-view inverse-rendering model.

```bash
python run_training.py --cfg configs/shape/syn/bell.yaml
```

Stage 2: train with online SDM-UniPS photometric-stereo prior.

```bash
python run_training.py --cfg configs/ps_prior/bell_shape_online_sdm.yaml
```

Relevant config fields:

```yaml
use_online_ps_prior: true
pretrained_outer_light_ckpt: data/env_light/light_0.pth
ps_prior_weight: 0.1
online_ps_downsample_ratio: 1.0
ps_relight_cfg:
  env_light_ckpts:
    - data/env_light/light_0.pth
    - data/env_light/light_1.pth
    - data/env_light/light_2.pth
    - data/env_light/light_3.pth
ps_sdm_cfg:
  module: network.sdm_unips_official
  class_name: OfficialSDMUNiPS
  kwargs:
    repo_path: external/SDM-UniPS-CVPR2023
    checkpoint_root: external/SDM-UniPS-CVPR2023/checkpoint/checkpoint
    inference_resolution: 0
```

## Notes

- Datasets, checkpoints, pretrained SDM-UniPS weights and extracted meshes are ignored by git.
- The paper PDF is not included in this repository.
- `tiny-cuda-nn` and SDM-UniPS should be installed or cloned externally as needed.

## Acknowledgements

This implementation builds on NeRO-style neural inverse rendering and uses the official SDM-UniPS model for photometric-stereo normal prediction. Please cite the relevant original works when using this code.
