<h1 align="center">BeziCast</h1>

<p align="center">
  <strong>Tikhonov-Stabilized Bezier Representation Forecasting<br>for Training-free Diffusion Acceleration</strong>
</p>

<p align="center"><strong>Accepted at NeurIPS 2026</strong></p>

<p align="center">
  Lei Zhu, Mujie Lin, Ruochong Zheng, Guangyi Wang, Hao Li, Peng Jin, Chang Liu, Jie Chen
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.16448"><img src="https://img.shields.io/badge/arXiv-2610.16448-b31b1b.svg" alt="arXiv:2610.16448"></a>
  <a href="https://arxiv.org/pdf/2610.16448"><img src="https://img.shields.io/badge/Paper-PDF-blue.svg" alt="Paper PDF"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp; <a href="#qualitative-results">Qualitative Results</a> &nbsp;·&nbsp; <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp; <a href="#model-weights">Model Weights</a> &nbsp;·&nbsp; <a href="#citation">Citation</a>
</p>

---

## Overview

Official inference code for [BeziCast](https://arxiv.org/abs/2610.16448), a training-free diffusion acceleration method. BeziCast forecasts denoising representations along Bézier trajectories fitted with Tikhonov regularization, with an optional guardrail for extrapolation.

This release supports **FLUX.1-dev** image generation and **HunyuanVideo** text-to-video generation through a shared inference entry point.

## Qualitative Results

Selected examples comparing BeziCast with the full model and TaylorSeer at similar acceleration. Each comparison uses the same prompt, seed and generation settings across methods. These examples illustrate preservation of the full model's output.

### FLUX.1-dev

![Three FLUX.1-dev examples: a green cup and blue phone, a panda making latte art, and a bicycle on a boat. Columns show the full model, TaylorSeer, and BeziCast.](assets/flux_comparison.jpg)

BeziCast uses the **fast** preset. Rows use seeds **18**, **30** and **116**, respectively; prompts are shown in the figure. Speedups are calibrated configuration-level estimates.

### HunyuanVideo

![Frames 0, 16, 32 and 48 of horses running. Rows show the full model, TaylorSeer, and BeziCast; BeziCast preserves the two-horse scene in the reference.](assets/hunyuan_video_comparison.jpg)

BeziCast uses the **quality** preset with **seed 42**. All methods are shown at the same four frame indices. Speedups come from a separate same-GPU timing set of three prompts with three repetitions each; they are configuration averages, not timings of these individual frames.

<details>
<summary><strong>Comparison settings</strong></summary>

- **FLUX.1-dev:** 1024 × 1024, 50 steps, guidance 3.5. TaylorSeer uses second-order prediction, 4 initial full steps and a refresh interval of 6. BeziCast uses the released [fast configuration](configs/flux1/fast.json).
- **HunyuanVideo:** 960 × 544, 49 frames at 24 FPS, 50 steps, embedded CFG 6 and flow shift 7. TaylorSeer uses first-order prediction, 3 initial full steps and a refresh interval of 4. BeziCast uses the released [quality configuration](configs/hunyuan-video/quality.json).
- Acceleration is approximately matched. Images and video frames are resized uniformly for display, without cropping or retouching. These are selected qualitative examples, rather than an aggregate quality evaluation.

</details>

## Quick Start

Prepare the [model weights](#model-weights), then run either example below. These examples use **fast** for FLUX.1-dev and **quality** for HunyuanVideo, with fixed seeds. If `--preset` is omitted, both models default to **quality**.

### FLUX.1-dev · Image generation

```bash
python infer.py --model flux1 --preset fast \
  --weights weights/flux1 \
  --prompt "A green cup and a blue cell phone." \
  --seed 18 \
  --output outputs/cup_and_phone.png
```

### HunyuanVideo · Video generation

```bash
python infer.py --model hunyuan-video --preset quality \
  --weights weights/hunyuan-video \
  --prompt "a horse running to join a herd of its kind" \
  --seed 42 \
  --output outputs/running_horses.mp4
```

Each output is saved with a JSON file recording the prompt, seed and effective configuration. Existing files are preserved unless `--overwrite` is passed. FLUX images retain the upstream invisible watermark; videos are saved at 24 FPS.

## Model Weights

Obtain the original weights from the model publishers. Use `--weights` to point to any local directory with the layouts below. Inference loads local resources in offline mode.

<details>
<summary><strong>FLUX.1-dev — weights and directory layout</strong></summary>

Resources: [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), [T5](https://huggingface.co/google/t5-v1_1-xxl), [CLIP](https://huggingface.co/openai/clip-vit-large-patch14).

```text
weights/flux1/
├── flux1-dev/
│   ├── flux1-dev.safetensors
│   └── ae.safetensors
├── t5-v1_1-xxl/
└── clip-vit-large-patch14/
```

Include the model, tokenizer and configuration files in both text encoder directories.

</details>

<details>
<summary><strong>HunyuanVideo — weights and directory layout</strong></summary>

Follow the upstream [checkpoint preparation instructions](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/main/ckpts/README.md), including text encoder preparation. Use the original HunyuanVideo checkpoint layout.

```text
weights/hunyuan-video/
├── hunyuan-video-t2v-720p/
│   ├── transformers/
│   │   └── mp_rank_00_model_states.pt
│   └── vae/
├── text_encoder/
└── text_encoder_2/
```

</details>

## Inference Options

Select another official preset with `--preset fast` or `--preset turbo`. Complete settings are in [FLUX.1 configs](configs/flux1) and [HunyuanVideo configs](configs/hunyuan-video).

```bash
python infer.py --model hunyuan-video --preset turbo \
  --weights weights/hunyuan-video \
  --prompt "a horse running to join a herd of its kind" \
  --seed 42 \
  --output outputs/running_horses_turbo.mp4
```

Inspect the effective configuration without loading a model:

```bash
python infer.py --model flux1 --preset fast \
  --prompt "A green cup and a blue cell phone." --seed 18 --dry-run
```

Use `--seed`, `--width`, `--height`, `--steps` and, for video, `--frames` to override generation settings. Width and height must be positive multiples of 16; video frame count must be `4k+1`. The official presets use a 50-step schedule. Run `python infer.py --help` for all options.

## Citation

If you use BeziCast in your research, please cite our [paper](https://arxiv.org/abs/2610.16448):

```bibtex
@article{zhu2026bezicast,
  title   = {Tikhonov-Stabilized Bezier Representation Forecasting for Training-free Diffusion Acceleration},
  author  = {Zhu, Lei and Lin, Mujie and Zheng, Ruochong and Wang, Guangyi and Li, Hao and Jin, Peng and Liu, Chang and Chen, Jie},
  journal = {arXiv preprint arXiv:2610.16448},
  year    = {2026},
  doi     = {10.48550/arXiv.2610.16448},
  url     = {https://arxiv.org/abs/2610.16448}
}
```

## Acknowledgements and License

Built on [FLUX](https://github.com/black-forest-labs/flux) and [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo). Powered by Tencent Hunyuan for video generation.

See [component licenses](LICENSE.md) and [third-party notices](licenses/THIRD_PARTY_NOTICES.txt) for attribution and licensing details. Model weights are obtained separately under the publishers' terms.
