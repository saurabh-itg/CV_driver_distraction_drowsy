import streamlit as st
import tempfile
import time
import cv2
import torch
import plotly.express as px

from PIL import Image
from torchvision import transforms
import torch.nn as nn
import numpy as np

# --- Model Definition ---
class YOLOTinyClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2,2),
            nn.Conv2d(16, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2,2),
            nn.Conv2d(32, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2,2),
            nn.Conv2d(64,128,3,1,1,bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2,2),
            nn.Conv2d(128,256,3,1,1,bias=False),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2,2),
            nn.Conv2d(256,512,3,1,1,bias=False),
            nn.BatchNorm2d(512), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2,2),
            nn.Conv2d(512,1024,3,1,1,bias=False),
            nn.BatchNorm2d(1024), nn.LeakyReLU(0.1, True)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)), nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# --- Sidebar / Controls ---
st.sidebar.title("Driver Monitoring")
video_file = st.sidebar.file_uploader("Upload a video", type=["mp4", "mov", "avi"])
run_button = st.sidebar.button("Run Model")

st.title("Distracted & Drowsy Detection Demo")

# --- Preprocessing Pipeline (Evaluation) ---
eval_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((240, 320)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classes = ["Drowsy", "Distracted"]

if run_button and video_file:
    # Save uploaded video
    temp_vid = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_vid.write(video_file.read())
    temp_vid.flush()
    video_path = temp_vid.name

    # Load model
    model = YOLOTinyClassifier(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load("yolo_tiny_classifier.pth", map_location=device))
    model.eval()

    # OpenCV capture
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    sec_per_frame = 1.0 / fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_col, chart_col = st.columns(2)
    frame_placeholder = video_col.empty()

    durations = {cls: 0.0 for cls in classes}
    confidences = []

    progress_bar = st.sidebar.progress(0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    processed = 0

    # Frame loop
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess and predict
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pil_im = Image.fromarray(gray)
        tensor = eval_tf(pil_im).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred = np.argmax(probs)
            conf = float(probs[pred])

        label = classes[pred]
        durations[label] += sec_per_frame
        confidences.append(conf)

        # Overlay
        text = f"{label} ({conf*100:.1f}%)"
        cv2.putText(frame, text, (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 0), 2, cv2.LINE_AA)

        # Display
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

        time.sleep(sec_per_frame)
        processed += 1
        if frame_count:
            progress_bar.progress(min(processed / frame_count, 1.0))

    cap.release()
    progress_bar.empty()

    # Show results
    fig = px.pie(
        names=list(durations.keys()),
        values=list(durations.values()),
        title="Driver State Duration (s)",
        color_discrete_map={"Drowsy": "red", "Distracted": "orange"}
    )
    chart_col.plotly_chart(fig, use_container_width=True)

    avg_conf = np.mean(confidences) if confidences else 0.0
    st.sidebar.write(f"**Average Confidence:** {avg_conf*100:.1f}%")

else:
    st.info("Upload a video and click **Run Model** to start detection.")
