import torch
import torch.optim as optim
from tqdm import tqdm
import os
import numpy as np

from model import VGG_Loss, gram_matrix
from utils import (
    load_image, save_image, get_video_frames, save_frames_to_video,
    calculate_optical_flow, warp_frame, device
)

# --- Hyperparameters ---
CONTENT_VIDEO = "./my_video.mp4.mov"
STYLE_IMAGE = "./my_style.jpg.jpg"
OUTPUT_DIR = "./output_frames"
OUTPUT_VIDEO = "./stylized_video.mp4"
IMAGE_SIZE = 480 # Higher resolution means more VRAM needed
FPS = 30
CONTENT_WEIGHT = 1
STYLE_WEIGHT = 1e5
TEMPORAL_WEIGHT = 1e7
OPTIMIZER_STEPS = 200 # More steps can improve quality but increases time

def main():
    # --- Setup ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Main Logic ---
    print("Using device:", device)
    style_img = load_image(STYLE_IMAGE, size=IMAGE_SIZE)

    loss_net = VGG_Loss().to(device).eval()
    for param in loss_net.parameters():
        param.requires_grad = False

    _, style_features_target = loss_net.get_features(style_img)
    style_grams_target = {layer: gram_matrix(style_features_target[layer]) for layer in style_features_target}

    content_frames = get_video_frames(CONTENT_VIDEO, size=IMAGE_SIZE)
    if not content_frames:
        print("Could not load video frames. Exiting.")
        return

    num_frames = len(content_frames)
    output_frames = [frame.clone() for frame in content_frames]

    for i in tqdm(range(num_frames), desc="Stylizing Frames"):
        content_frame = content_frames[i]
        output_frame = output_frames[i].clone().requires_grad_(True)

        content_features_target, _ = loss_net.get_features(content_frame)

        optimizer = optim.LBFGS([output_frame], max_iter=1, lr=1)

        step = [0]
        while step[0] <= OPTIMIZER_STEPS:
            def closure():
                optimizer.zero_grad()

                output_frame.data.clamp_(0, 1)

                content_features_gen, style_features_gen = loss_net.get_features(output_frame)

                content_loss = torch.nn.functional.mse_loss(
                    content_features_gen['conv5_4'], content_features_target['conv5_4']
                )

                style_loss = 0
                style_grams_gen = {layer: gram_matrix(style_features_gen[layer]) for layer in style_features_gen}
                for layer in style_grams_target:
                    style_loss += torch.nn.functional.mse_loss(
                        style_grams_gen[layer], style_grams_target[layer]
                    )

                temporal_loss = 0
                if i > 0:
                    prev_output_np = output_frames[i-1].squeeze(0).permute(1,2,0).cpu().numpy()
                    prev_content_np = content_frames[i-1].squeeze(0).permute(1,2,0).cpu().numpy()
                    current_content_np = content_frames[i].squeeze(0).permute(1,2,0).cpu().numpy()

                    flow = calculate_optical_flow(prev_content_np, current_content_np)

                    warped_prev_output = warp_frame(output_frames[i-1], flow)

                    temporal_loss = torch.nn.functional.mse_loss(output_frame, warped_prev_output.detach())

                total_loss = (CONTENT_WEIGHT * content_loss +
                              STYLE_WEIGHT * style_loss +
                              TEMPORAL_WEIGHT * temporal_loss)

                total_loss.backward()

                step[0] += 1

                return total_loss

            optimizer.step(closure)

        output_frames[i] = output_frame.detach().clamp_(0, 1)
        save_image(output_frames[i], f"{OUTPUT_DIR}/frame_{i:04d}.png")

    save_frames_to_video(output_frames, OUTPUT_VIDEO, FPS)
    print(f"✅ Video saved to {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()

