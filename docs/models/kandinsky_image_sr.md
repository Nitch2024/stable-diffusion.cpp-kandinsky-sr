# Kandinsky ImageSR 2.0

[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) is a prompt-free, one-step
super-resolution model: a 4B Kandinsky 5 diffusion transformer that corrects the FLUX.1 VAE latent of a
bicubic-upscaled image in a single pass. It enhances images at native resolution (x1) or upscales them x2 or x4.
Text conditioning and timestep modulation are baked into the checkpoint, so no text encoder is needed.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| Transformer | [transformer/diffusion_pytorch_model.safetensors](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/main/transformer) (BF16, ~7.9 GB) | `--upscale-model` / `load_latent_upscaler` | Required |
| VAE | [vae/diffusion_pytorch_model.safetensors](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/main/vae) (FLUX.1 VAE) | `--vae` / `load_vae(family = "flux")` | Required |

`python GetModelWeight.py` in the repository root downloads both files into
`models/kandinsky_image_sr/`.

## Usage

### CLI

```powershell
.\bin\Release\sd-cli.exe -M upscale --upscale-model ..\models\kandinsky_image_sr\transformer.safetensors --vae ..\models\kandinsky_image_sr\vae.safetensors -i input.png -o output.png --kandinsky-scale 4 --kandinsky-creativity 4
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--kandinsky-scale` | 4 | Upscale factor: `1` enhances at native resolution, `2` or `4` upscale |
| `--kandinsky-creativity` | 4 | Calibrated level 0..8; higher values add more generated detail |
| `--upscale-repeats` | 1 | Run the model several times |

The output width and height are rounded down to a multiple of 16 pixels. The transformer runs on 1024-pixel
(128 latent cell) tiles with 25% overlap and Hanning-window blending; the VAE runs tiled.

### DGL

Bicubic-upscale the image, encode it with the FLUX.1 VAE (posterior mode), correct the latent with
`upscale_latent`, then decode:

```
model = load_latent_upscaler("transformer.safetensors")
vae = load_vae("vae.safetensors", family = "flux")
corrected = upscale_latent(model, latent, upscale_factor = 4, creativity = 4)
```

`upscale_latent` keeps the latent size. `upscale_factor` (1, 2, 4) and `creativity` (0..8) select the calibrated
timestep; `timestep` sets it directly and must be one of the 26 values baked into the checkpoint.

| Example | Description |
| --- | --- |
| [Image super-resolution](../dgl/kandinsky_image_sr/kandinsky-image-sr-upscale.dgl) | Upscale an image x4. |

## Notes and limitations

- Only the BF16 baked checkpoint (`baked_visual_modulation`) is supported.
- Tiles always use 128x128 latent cells, as the checkpoint is baked for that size; smaller images are
  replicate-padded to one tile.
- The original pipeline blends overlapping tiles in pixel space after decoding each tile; this port blends the
  transformer predictions in latent space and decodes once.
