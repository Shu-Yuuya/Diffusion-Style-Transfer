import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import lpips
import os
from pathlib import Path

ROOT = Path(os.environ.get("STYLE_ROOT", Path(__file__).resolve().parents[1])).resolve()
import glob
import csv
from tqdm import tqdm
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, DPTImageProcessor, DPTForDepthEstimation
from diffusers import StableDiffusionControlNetImg2ImgPipeline, ControlNetModel
from diffusers.utils import load_image
from torchmetrics.image.fid import FrechetInceptionDistance

print(" 正在组装...")
device = "cuda" if torch.cuda.is_available() else "cpu"

# 初始化各类评测模型
# CLIP (画风)
clip_model_id = str(ROOT / "models/clip-vit-large-patch14")
clip_processor = CLIPProcessor.from_pretrained(clip_model_id)
clip_model = CLIPModel.from_pretrained(clip_model_id).to(device)

# LPIPS (结构)
lpips_loss_fn = lpips.LPIPS(net='alex').to(device)

# FID 裁判 (逼真度分布)
fid = FrechetInceptionDistance(feature=2048).to(device)

# LAION Aesthetic 裁判 (美学 MLP)
class MLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size
        self.layers = nn.Sequential(
            nn.Linear(self.input_size, 1024), nn.Dropout(0.2),
            nn.Linear(1024, 128), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.Dropout(0.1),
            nn.Linear(64, 16), nn.Linear(16, 1)
        )
    def forward(self, x):
        return self.layers(x)

aesthetic_model = MLP(768).to(device)
aesthetic_model.load_state_dict(torch.load(str(ROOT / "models/sac+logos+ava1-l14-linearMSE.pth"), map_location="cpu", weights_only=True))
aesthetic_model.eval()

# ================= 2. 初始化 ControlNet 深度特征提取器 =================
print("正在加载深度特征处理器...")
dpt_path = str(ROOT / "models/dpt-large")
depth_processor = DPTImageProcessor.from_pretrained(dpt_path)
depth_estimator = DPTForDepthEstimation.from_pretrained(dpt_path).to(device)

def get_depth_map(image):
    """将输入的 PIL Image 转换为 ControlNet 需要的深度感知图"""
    with torch.no_grad():
        pixel_values = depth_processor(images=image, return_tensors="pt").pixel_values.to(device)
        p_depth = depth_estimator(pixel_values).predicted_depth
        p_depth = F.interpolate(p_depth.unsqueeze(1), size=(512, 512), mode="bicubic", align_corners=False)
        d_min = torch.amin(p_depth, dim=[1, 2, 3], keepdim=True)
        d_max = torch.amax(p_depth, dim=[1, 2, 3], keepdim=True)
        p_depth = (p_depth - d_min) / (d_max - d_min).clamp_min(1e-8)
        depth_img = torch.cat([p_depth] * 3, dim=1)
        depth_img = depth_img.permute(0, 2, 3, 1).cpu().numpy()[0]
        depth_img = (depth_img * 255.0).clip(0, 255).astype(np.uint8)
        return Image.fromarray(depth_img)

# ================= 3. 基础数据与路径设置 =================
base_model_path = str(ROOT / "models/sd1.5")
controlnet_path = str(ROOT / "models/control_v11f1p_sd15_depth")

TEST_IMG_DIR = str(ROOT / "test_dataset")
# 新的数据输出总目录
SAVE_ROOT = str(ROOT / "thesis_eval_multi_image_controlnet")
os.makedirs(SAVE_ROOT, exist_ok=True)

GLOBAL_PROMPT = "Studio Ghibli style, extremely detailed, masterpiece, vivid colors, highly detailed, watercolor style"


# ================= 4. 算分辅助函数 =================
def compute_aesthetic_score(image):
    inputs = clip_processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)
        image_features = getattr(features, "pooler_output", features).float()
        image_features = F.normalize(image_features, p=2, dim=-1)
        score = aesthetic_model(image_features)
    return score.item()

def compute_clip_score(image, text):
    inputs = clip_processor(text=[text], images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        return clip_model(**inputs).logits_per_image.item()

def prepare_lpips(img):
    img_t = torch.tensor(np.array(img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return (img_t * 2.0 - 1.0).to(device)

def image_to_uint8_tensor(img):
    img_t = torch.tensor(np.array(img)).permute(2, 0, 1).unsqueeze(0)
    return img_t.to(torch.uint8).to(device)

def center_crop_and_resize(img, size=512):
    """学术标准的无畸变中心裁剪方案"""
    w, h = img.size
    min_dim = min(w, h)
    left = (w - min_dim) // 2
    top = (h - min_dim) // 2
    # 1. 按照图片的短边切成一个居中的正方形
    img = img.crop((left, top, left + min_dim, top + min_dim))
    # 2. 把剪好的正方形完美等比缩放为需要的尺寸
    return img.resize((size, size))

# ================= 5. 核心批量评测函数 =================
def evaluate_lora_multi_image_controlnet(lora_path, model_display_name):
    image_paths = sorted(glob.glob(os.path.join(TEST_IMG_DIR, "*.*")))
    image_paths = [p for p in image_paths if p.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_paths:
        print(f"⚠️ 警告：{TEST_IMG_DIR} 中没有图片。")
        return None, None, None, None

    print(f"\n开始测评: [ {model_display_name} + ControlNet ] | 测试集: {len(image_paths)} 张")
    if not os.path.exists(lora_path):
        print(f"找不到 LoRA: {lora_path}，跳过。")
        return None, None, None, None

    model_save_dir = os.path.join(SAVE_ROOT, model_display_name)
    os.makedirs(model_save_dir, exist_ok=True)
    csv_path = os.path.join(model_save_dir, "metrics_per_image.csv")

    # 载入带 ControlNet 的 Img2Img Pipeline
    controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.float16).to(device)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        base_model_path,
        controlnet=controlnet,
        torch_dtype=torch.float16
    ).to(device)
    pipe.safety_checker = None
    pipe.load_lora_weights(lora_path)

    clip_scores, lpips_scores, aes_scores = [], [], []
    fake_img_tensors, real_img_tensors = [], []

    with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["Original_Image", "Generated_Image", "CLIP_Score", "LPIPS", "LAION_Aesthetic"])

        for i, img_path in enumerate(tqdm(image_paths, desc="生成与评估进度")):
            img_name = os.path.basename(img_path)

            # 使用学术无畸变中心裁剪
            init_img = load_image(img_path).convert("RGB")
            init_img = center_crop_and_resize(init_img, 512)

            # 第一步：提取深度图，留作 ControlNet 控制信号
            depth_cond = get_depth_map(init_img)

            real_img_tensors.append(image_to_uint8_tensor(init_img))

            # 使用带控制信号的推断
            generator = torch.Generator(device).manual_seed(42)
            gen_img = pipe(
                prompt=GLOBAL_PROMPT,
                image=init_img,
                control_image=depth_cond,
                strength=0.65,
                num_inference_steps=50,
                generator=generator
            ).images[0]

            gen_filename = f"gen_{img_name}"
            # 同时把当时提取的深度图也保存下来（写论证需要）
            depth_cond.save(os.path.join(model_save_dir, f"depth_{img_name}"))
            gen_img.save(os.path.join(model_save_dir, gen_filename))

            # 算分
            c_score = compute_clip_score(gen_img, GLOBAL_PROMPT)
            l_score = lpips_loss_fn(prepare_lpips(init_img), prepare_lpips(gen_img)).item()
            a_score = compute_aesthetic_score(gen_img)

            clip_scores.append(c_score)
            lpips_scores.append(l_score)
            aes_scores.append(a_score)

            csv_writer.writerow([img_name, gen_filename, f"{c_score:.4f}", f"{l_score:.4f}", f"{a_score:.4f}"])
            fake_img_tensors.append(image_to_uint8_tensor(gen_img))

    # 计算全局 FID
    fid.update(torch.cat(real_img_tensors, dim=0), real=True)
    fid.update(torch.cat(fake_img_tensors, dim=0), real=False)

    final_clip, final_lpips, final_aes = np.mean(clip_scores), np.mean(lpips_scores), np.mean(aes_scores)
    final_fid = fid.compute().item()
    fid.reset()

    # 保存概要
    summary_path = os.path.join(model_save_dir, "summary.txt")
    with open(summary_path, "w", encoding='utf-8') as sf:
        sf.write(f"Model ID: {model_display_name} (ControlNet Active)\n")
        sf.write(f"Average CLIP Score (↑): {final_clip:.4f}\n")
        sf.write(f"Average LPIPS (↓):      {final_lpips:.4f}\n")
        sf.write(f"Average LAION-Aes (↑):  {final_aes:.4f}\n")
        sf.write(f"Total FID  (↓):         {final_fid:.4f}\n")

    del controlnet
    del pipe
    torch.cuda.empty_cache()

    return final_clip, final_lpips, final_fid, final_aes


# ================= 6. 主执行进程 =================
if __name__ == "__main__":
    baseline_dir = str(ROOT / "output_baseline_final4000")
    vgg_1e4_dir  = str(ROOT / "output_vgg_v2_final4000")
    vgg_3e4_dir  = str(ROOT / "output_vgg_3e-4_final4000")
    depth_1e4_dir = str(ROOT / "output_depth_final4000")
    depth_3e4_dir = str(ROOT / "output_depth_3e-4_final4000")

    # 依然评估所有的 checkpoint
    checkpoints = [800, 1600, 2400, 3200, 4000]

    model_configs = [
        (baseline_dir, "Baseline", "0"),
        (vgg_1e4_dir, "VGG", "1e-4"),
        (vgg_3e4_dir, "VGG", "3e-4"),
        (depth_1e4_dir, "Depth", "1e-4"),
        (depth_3e4_dir, "Depth", "3e-4")
    ]

    results = []

    for ckpt in checkpoints:
        for base_path, m_type, m_lambda in model_configs:
            target_path = os.path.join(base_path, f"checkpoint-{ckpt}")
            display_name = f"{m_type}_{m_lambda}_{ckpt}"

            c, l, f_val, a = evaluate_lora_multi_image_controlnet(target_path, display_name)
            if c is not None:
                results.append((display_name, ckpt, c, l, f_val, a))

    if results:
        # ======= 新增：将最终的大总表自动保存为 CSV，方便一键导入 Excel 或 Word =======
        table_save_path = os.path.join(SAVE_ROOT, "FINAL_COMPARISON_TABLE.csv")
        with open(table_save_path, "w", newline="", encoding="utf-8") as tf:
            writer = csv.writer(tf)
            writer.writerow(["模型名称 (命名规范)", "步数", "CLIP (↑)", "LPIPS (↓)", "FID (↓)", "LAION (↑)"])
            for res in results:
                m_name, ckpt, c, l, f_val, a = res
                writer.writerow([m_name, ckpt, f"{c:.4f}", f"{l:.4f}", f"{f_val:.4f}", f"{a:.4f}"])
        print(f"\n✅ 聚合对比数据表已成功以 CSV 格式保存至: {table_save_path}")

        # 终端打印表
        print("\n" + "="*105)
        print("不同 Checkpoint 量化指标 (在统一 ControlNet 后期强力约束下计算)")
        print("="*105)
        print(f"{'模型名称 (命名规范)':<22} | {'步数':<6} | {'CLIP (↑ 画风)':<14} | {'LPIPS (↓ 结构)':<14} | {'FID (↓ 逼真度)':<14} | {'LAION (↑ 美学)':<14}")
        print("-" * 105)
        for ckpt in checkpoints:
            for res in results:
                if res[1] == ckpt:
                    m_name, _, clip_val, lpips_val, fid_val, aes_val = res
                    print(f"{m_name:<24} | {ckpt:<6} | {clip_val:<14.4f} | {lpips_val:<14.4f} | {fid_val:<14.4f} | {aes_val:<14.4f}")
            print("-" * 105)
        print("="*105)
