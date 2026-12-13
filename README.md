# Image style transfer with diffusion and LoRA

[日本語](README_JA.md) · [Measurements](results/metrics.csv) · [Run the experiments](RUN.md)

**Can a diffusion model change the rendering of a scene while keeping its layout?** This undergraduate thesis compares two ways of guiding a Stable Diffusion 1.5 LoRA during training. One compares VGG19 features. The other compares estimated depth. Both are evaluated against a noise-only baseline with the same depth-conditioned ControlNet at inference.

## What changes in the image?

![Two interiors. Each block shows the input, baseline, two VGG weights and two depth weights.](assets/interiors.png)

Read each six-image block left to right. The top row shows the input, baseline and VGG at 1e-4. The bottom row shows VGG at 3e-4 and the two depth variants at 1e-4 and 3e-4. In the bedroom, follow the window frame and the edge of the bed. In the kitchen, compare the cabinet lines and the outlines of the objects in front. The examples illustrate visual differences and are not the full evaluation set.

## Results at 4,000 training steps

| Training objective | λ | CLIP ↑ | LPIPS ↓ | FID ↓ | LAION ↑ |
|:--|--:|--:|--:|--:|--:|
| Baseline | 0 | 26.1762 | 0.5962 | 311.2171 | 5.8996 |
| VGG | 1e-4 | 25.8426 | 0.5978 | **290.6783** | 5.9558 |
| VGG | 3e-4 | 26.2501 | 0.6003 | 295.5002 | 5.9697 |
| Depth | 1e-4 | 26.6707 | 0.5906 | 302.2587 | 6.0209 |
| Depth | 3e-4 | **26.8894** | **0.5897** | 301.6531 | **6.0396** |

**Depth at 3e-4** led three metrics at this checkpoint. Compared with the baseline, its CLIP logit increased by 0.7132, LPIPS decreased by 0.0065 and the aesthetic score increased by 0.1400. **VGG at 1e-4** had the lowest FID, 20.5388 below baseline. Bold values compare runs at the same step.

![CLIP, LPIPS, FID and LAION trajectories over five training checkpoints](assets/checkpoints.png)

Checkpoint choice matters. The highest CLIP value in the table was **27.1840 at step 800** for Depth at 3e-4. The lowest FID was **289.0476 at step 3,200** for VGG at 1e-4. The final checkpoint was not the peak for either metric.

### Reading the metrics

| Measure | What the evaluation code compares |
|:--|:--|
| CLIP ↑ | Image–prompt logit from CLIP ViT-L/14 for a fixed watercolor-style prompt. |
| LPIPS ↓ | AlexNet perceptual distance between each input and its stylized output. |
| FID ↓ | Inception feature distributions of the original inputs and generated outputs. The reference is the input set, not a target-style collection. |
| LAION ↑ | Aesthetic prediction from an MLP on normalized CLIP image features. |

These are descriptive results from 25 run–checkpoint pairs. The summary CSV does not record the number of test images or variability across training seeds. Lower input distance can also mean less stylization. Neither image similarity nor a learned aesthetic score establishes a human preference.

## Training and inference

1. **Baseline** — train LoRA adapters in the U-Net attention projections (query, key, value and output) using diffusion prediction MSE.
2. **Reconstruction** — estimate the clean latent from the noisy latent and the model prediction, undo the VAE scaling and decode it. Only examples at diffusion timesteps below 400 contribute to the auxiliary loss. This threshold is independent of the optimizer step.
3. **Auxiliary objective** — compare the reconstruction with the training image using either frozen VGG19 features at 256 × 256 or frozen DPT-Large depth predictions at 384 × 384. The loss is diffusion MSE plus λ times the masked mean of the auxiliary MSE. Gradients flow through the reconstructed branch.
4. **Evaluation** — use depth-conditioned ControlNet image-to-image generation for **all five configurations**, including the baseline. Inputs are center-cropped to 512 × 512. The evaluator resets the seed to 42 per image, requests 50 inference steps and uses strength 0.65.

The comparison isolates the choice of training objective under a shared inference pipeline. It does not measure the effect of removing ControlNet.

## Explore the project

| Path | Contents |
|:--|:--|
| [training](training/) | [Baseline](training/train_text_to_image_lora_baseline.py), [VGG](training/train_text_to_image_lora_vgg_final.py) and [Depth](training/train_text_to_image_lora_depth_final.py) training scripts |
| [evaluation](evaluation/evaluate_multi_image_controlnet.py) | Generation, scoring and CSV export |
| [results](results/metrics.csv) | All 25 archived measurements, with column names standardized for plotting |
| [tools](tools/plot_metrics.py) | Regenerate the figure from the CSV using only Matplotlib |
| [Run guide](RUN.md) | Environment, expected local assets, commands and limitations |

The training scripts adapt Hugging Face Diffusers examples and retain their copyright notices and [Apache 2.0 license](training/LICENSE). The release contains selected examples, code and aggregate results. It omits the training and test collections, model weights, thesis manuscript and defense slides.
