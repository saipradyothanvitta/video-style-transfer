import torch
import cv2
import numpy as np
from torchvision import transforms
from tqdm import tqdm # <--- ADD THIS LINE

# Set device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if not torch.cuda.is_available():
    print("Warning: CUDA not found. This will be extremely slow.")


def load_image(image_path, size=None):
    """Loads an image and transforms it to a tensor."""
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    transform_list = [transforms.ToTensor()]
    if size:
        # OpenCV's resize is often faster for a single image
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)

    transform = transforms.Compose(transform_list)
    image = transform(image).unsqueeze(0)
    return image.to(device)

def save_image(tensor, filename):
    """Saves a tensor as an image file."""
    image = tensor.cpu().clone().squeeze(0)
    image = transforms.ToPILImage()(image)
    image.save(filename)

def get_video_frames(video_path, size=None):
    """Extracts frames from a video and returns them as a list of tensors."""
    print("Loading video frames...")
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if size:
            frame = cv2.resize(frame, (size,size), interpolation=cv2.INTER_AREA)
        
        transform = transforms.ToTensor()
        frame_tensor = transform(frame).unsqueeze(0).to(device)
        frames.append(frame_tensor)
    cap.release()
    print(f"Loaded {len(frames)} frames.")
    return frames

def save_frames_to_video(frames, output_path, fps):
    """Saves a list of tensors back into a video file."""
    if not frames:
        print("No frames to save.")
        return

    height, width = frames[0].shape[2], frames[0].shape[3]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame_tensor in tqdm(frames, desc="Saving Video"):
        frame = frame_tensor.cpu().clone().squeeze(0).numpy()
        frame = np.transpose(frame, (1, 2, 0)) # Convert from (C, H, W) to (H, W, C)
        frame = frame * 255
        frame = frame.astype('uint8')
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame)
    out.release()

def calculate_optical_flow(prev_frame_np, current_frame_np):
    """Calculates optical flow between two numpy frames."""
    prev_gray = cv2.cvtColor(prev_frame_np, cv2.COLOR_RGB2GRAY)
    current_gray = cv2.cvtColor(current_frame_np, cv2.COLOR_RGB2GRAY)
    
    flow = cv2.calcOpticalFlowFarneback(prev_gray, current_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    return torch.from_numpy(flow).to(device)

def warp_frame(frame, flow):
    """Warps a frame using the calculated optical flow."""
    h, w = flow.shape[0], flow.shape[1]
    
    # Create a grid of coordinates
    grid_y, grid_x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    grid = torch.stack((grid_x, grid_y), 2).float()
    
    # Update the grid with the flow
    new_coords = grid + flow
    
    # Normalize coordinates to [-1, 1] for grid_sample
    new_coords_x = 2.0 * new_coords[:, :, 0] / max(w - 1, 1) - 1.0
    new_coords_y = 2.0 * new_coords[:, :, 1] / max(h - 1, 1) - 1.0
    grid = torch.stack((new_coords_x, new_coords_y), 2)
    
    warped_frame = torch.nn.functional.grid_sample(frame, grid.unsqueeze(0), align_corners=True, padding_mode="border")
    return warped_frame

