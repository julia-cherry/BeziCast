<h1 align="center">BeziCast</h1>

<p align="center">
  <strong>Tikhonov-Stabilized Bezier Representation Forecasting<br>for Training-free Diffusion Acceleration</strong>
</p>

<p align="center"><strong>已被 NeurIPS 2026 接收</strong></p>

<p align="center">
  Lei Zhu, Mujie Lin, Ruochong Zheng, Guangyi Wang, Hao Li, Peng Jin, Chang Liu, Jie Chen
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.16448"><img src="https://img.shields.io/badge/arXiv-2610.16448-b31b1b.svg" alt="arXiv:2610.16448"></a>
  <a href="https://arxiv.org/pdf/2610.16448"><img src="https://img.shields.io/badge/Paper-PDF-blue.svg" alt="Paper PDF"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>

<p align="center">
  <a href="#overview">项目简介</a> &nbsp;·&nbsp; <a href="#quick-start">快速开始</a> &nbsp;·&nbsp; <a href="#model-weights">模型权重</a> &nbsp;·&nbsp; <a href="#citation">引用</a>
</p>

---

<a id="overview"></a>

## 项目简介

[BeziCast](https://arxiv.org/abs/2610.16448) 的官方推理实现。BeziCast 通过 Tikhonov 正则化拟合 Bézier 轨迹，预测去噪过程中的隐藏表示，实现无需额外训练的扩散推理加速，并提供可选的外推保护机制。

本项目通过统一入口支持 **FLUX.1-dev** 图像生成和 **HunyuanVideo** 文本生成视频。

<a id="quick-start"></a>

## 快速开始

准备好[模型权重](#model-weights)后，即可运行以下示例。两个模型均自动使用 **quality** 官方预设。

### FLUX.1-dev · 图像生成

```bash
python infer.py --model flux1 \
  --weights weights/flux1 \
  --prompt "A lighthouse on a rocky coast at sunset" \
  --output outputs/lighthouse.png
```

### HunyuanVideo · 视频生成

```bash
python infer.py --model hunyuan-video \
  --weights weights/hunyuan-video \
  --prompt "A lighthouse on a rocky coast, waves moving gently at sunset" \
  --output outputs/lighthouse.mp4
```

输出旁的 JSON 文件记录 prompt、seed 和生效配置。已有文件默认不会被覆盖，可使用 `--overwrite` 显式覆盖。FLUX 图像保留上游隐形水印，视频以 24 FPS 保存。

<a id="model-weights"></a>

## 模型权重

从模型发布方获取原始权重，按以下结构放置，通过 `--weights` 指定路径。权重可以保存在项目目录之外，推理时以离线方式加载本地文件。

<details>
<summary><strong>FLUX.1-dev — 权重来源与目录结构</strong></summary>

权重来源：[FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)、[T5](https://huggingface.co/google/t5-v1_1-xxl)、[CLIP](https://huggingface.co/openai/clip-vit-large-patch14)。

```text
weights/flux1/
├── flux1-dev/
│   ├── flux1-dev.safetensors
│   └── ae.safetensors
├── t5-v1_1-xxl/
└── clip-vit-large-patch14/
```

两个文本编码器目录均需包含模型、分词器和配置文件。

</details>

<details>
<summary><strong>HunyuanVideo — 权重来源与目录结构</strong></summary>

按照上游[权重准备说明](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/main/ckpts/README.md)准备原始 checkpoint 和文本编码器，使用以下目录结构。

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

## 推理选项

使用 `--preset fast` 或 `--preset turbo` 切换官方预设。完整参数见 [FLUX.1 配置](configs/flux1)和 [HunyuanVideo 配置](configs/hunyuan-video)。

```bash
python infer.py --model hunyuan-video --preset turbo \
  --weights weights/hunyuan-video \
  --prompt "A sailboat crossing a calm lake" \
  --output outputs/sailboat.mp4
```

无需加载模型即可查看生效配置：

```bash
python infer.py --model flux1 --prompt "A sailboat" --dry-run
```

可通过 `--seed`、`--width`、`--height`、`--steps` 以及视频专用的 `--frames` 调整生成设置。宽高须为 16 的正整数倍，视频帧数须满足 `4k+1`。官方预设使用 50 步采样；全部选项可通过 `python infer.py --help` 查看。

<a id="citation"></a>

## 引用

如果本项目对你的研究有所帮助，欢迎引用我们的[论文](https://arxiv.org/abs/2610.16448)：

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

## 致谢与许可证

本项目基于 [FLUX](https://github.com/black-forest-labs/flux) 与 [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo) 构建，视频生成功能由腾讯混元提供支持（Powered by Tencent Hunyuan）。

上游署名及许可证见[第三方声明](licenses/THIRD_PARTY_NOTICES.txt)与 [LICENSE.md](LICENSE.md)。模型权重需单独获取，并遵守各模型发布方的条款。
