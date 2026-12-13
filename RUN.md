# Running the experiments

Run from the repository root. The charts use the archived results, so viewing or redrawing them does not require a GPU, model weights or private data.

## Redraw the figure

```bash
python -m pip install matplotlib
python tools/plot_metrics.py
```

The plotter reads [the CSV](results/metrics.csv), checks the five groups and five steps and writes [the chart](assets/checkpoints.png). Each point is one reported measurement. The CSV preserves the original run identifiers and numeric values with UTF-8, English column labels.

## Training environment

Use a Python virtual environment and a CUDA-capable GPU. Install PyTorch and torchvision appropriate to the device, then run:

```bash
python -m pip install -r requirements.txt
```

The [dependency list](requirements.txt) is based on the imports. It is not a lockfile from the training server. Optional flags for xFormers, bitsandbytes and Weights & Biases require those packages separately. Use only model files from trusted sources and check their terms before use.

### Local inputs

| Path from project root | Expected content |
|:--|:--|
| `dataset/` | ImageFolder images and a `metadata.jsonl` with a relative `file_name` and a `text` caption per line |
| `models/sd1.5/` | Stable Diffusion 1.5 in Diffusers format |
| `models/vgg19-dcbb9e9d.pth` | VGG19 state dictionary for VGG training, configurable with `VGG19_PATH` |
| `models/dpt-large/` | DPT-Large model and processor for depth training and evaluation. Training also accepts `DPT_PATH` |
| `models/control_v11f1p_sd15_depth/` | Depth ControlNet for SD 1.5 in Diffusers format |
| `models/clip-vit-large-patch14/` | CLIP ViT-L/14 model and processor |
| `models/sac+logos+ava1-l14-linearMSE.pth` | Aesthetic predictor state dictionary |
| `test_dataset/` | Test images in JPEG or PNG format directly inside the directory |

LPIPS and TorchMetrics may download pretrained feature extractors on the first run. Supply your own permitted images and weights. The examples below illustrate the code paths and naming scheme. They are not a record of every original training hyperparameter.

## Train five runs

The following Bash commands use one process and save every 800 optimizer steps. Keep each run in a different directory. The two auxiliary weights are independent of the optimizer learning rate.

```bash
set -e
train() {
  python "training/train_text_to_image_lora_$1.py" \
    --pretrained_model_name_or_path models/sd1.5 \
    --train_data_dir dataset --image_column image --caption_column text \
    --resolution 512 --train_batch_size 1 --max_train_steps 4000 \
    --checkpointing_steps 800 --output_dir "$2" "${@:3}"
}
train baseline    output_baseline_final4000
train vgg_final   output_vgg_v2_final4000   --aux_weight 1e-4
train vgg_final   output_vgg_3e-4_final4000 --aux_weight 3e-4
train depth_final output_depth_final4000    --aux_weight 1e-4
train depth_final output_depth_3e-4_final4000 --aux_weight 3e-4
```

## Evaluate

```bash
python evaluation/evaluate_multi_image_controlnet.py
```

The evaluator looks for `checkpoint-800` through `checkpoint-4000` in the five directories above. Missing checkpoints are skipped. The evaluation root defaults to the repository root. To use separate storage set `STYLE_ROOT` to a directory containing the same models, test images and run directories.

The evaluator uses FP16 diffusion weights, a fixed prompt and depth maps derived from the input images. It writes generated images, depth maps, per-image scores and the aggregate `FINAL_COMPARISON_TABLE.csv` under `thesis_eval_multi_image_controlnet/`. It does not overwrite the archived results. To plot a new complete experiment, use the same six column names and run identifiers as the archived CSV. FID is computed over a set of images, not for a single example.

## Differences from the original scripts

The public copy replaces server-specific paths, exposes both auxiliary weights as command-line arguments and stops if VGG19 weights are missing. It also handles both tensor and structured CLIP feature outputs, loads local state dictionaries as weights and guards against a zero depth range. The table and qualitative examples come from the original thesis experiments. Full training and GPU evaluation have not been repeated for this release.
