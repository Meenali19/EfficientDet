import os
import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from effdet import create_model, DetBenchPredict, get_efficientdet_config

# Import all settings from your existing config.pypython video_inference.py
from configuration import *

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 1. Load the Trained Model ---
def load_model(weights_path):
    print(f"Loading {MODEL_NAME} on device: {DEVICE}...")
    config_effdet = get_efficientdet_config(MODEL_NAME)
    config_effdet.num_classes = NUM_CLASSES
    config_effdet.image_size = [IMG_SIZE, IMG_SIZE]
    
    base_model = create_model(MODEL_NAME, num_classes=NUM_CLASSES, bench_task='predict', pretrained=False)
    state_dict = torch.load(weights_path, map_location=DEVICE)
    base_model.load_state_dict(state_dict)
    
    model = DetBenchPredict(base_model, config_effdet)
    model.to(DEVICE)
    model.eval()
    return model

# --- 2. Frame Preprocessing ---
def preprocess_frame(frame):
    h, w, _ = frame.shape
    transform = A.Compose([A.Resize(height=IMG_SIZE, width=IMG_SIZE), ToTensorV2()])
    
    # Convert BGR (OpenCV format) to RGB for the model
    transformed = transform(image=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    tensor_image = transformed['image'] / 255.0
    tensor_image = tensor_image.unsqueeze(0).to(DEVICE)
    
    return tensor_image, h, w

# --- 3. Main Video Inference Execution ---
def process_video(input_filename, output_filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = load_model(WEIGHTS_PATH)
    
    input_path = os.path.join(INPUT_DIR, input_filename)
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    # Open the video file
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video at {input_path}. Check your inputs folder!")

    # Get video properties for saving the output
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Setup the video writer (MP4 format)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Starting video processing: {total_frames} frames to process...")
    
    frame_count = 0
    with torch.no_grad():
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break # Video is finished
                
            frame_count += 1
            if frame_count % 10 == 0:
                print(f"Processing frame {frame_count}/{total_frames}...")

            # Prepare frame and run model
            tensor_img, orig_h, orig_w = preprocess_frame(frame)
            detections = model(tensor_img)
            detections = detections.cpu().numpy()[0] 
            
            # Draw bounding boxes
            for det in detections:
                score = det[4]
                if score < SCORE_THRESHOLD: 
                    continue
                    
                x_min, y_min, x_max, y_max = det[0], det[1], det[2], det[3]
                class_id = int(det[5])
                
                # Rescale back to original video dimensions
                x_min = int((x_min / IMG_SIZE) * orig_w)
                y_min = int((y_min / IMG_SIZE) * orig_h)
                x_max = int((x_max / IMG_SIZE) * orig_w)
                y_max = int((y_max / IMG_SIZE) * orig_h)
                
                label = CLASS_NAMES.get(class_id, f"Class {class_id}")
                color = CLASS_COLORS.get(class_id, (255, 255, 255))
                
                caption = f"{label}: {score*100:.1f}%"
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
                cv2.putText(frame, caption, (x_min, max(y_min - 10, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            # Write the processed frame to the new video file
            out.write(frame)

    # Clean up resources
    cap.release()
    out.release()
    print(f"✅ Video processing complete! Saved to: {output_path}")

if __name__ == '__main__':
    # The filename has been updated here for you automatically
    process_video('video/VID_20260626_132415.mp4', 'result_video/VID_20260626_132415.mp4')