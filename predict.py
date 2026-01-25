import cv2
import torch
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
from PIL import Image
import librosa
import numpy as np
import matplotlib.pyplot as plt
import os

# ================= MODEL =================
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(
    torch.load("model/cnn_deepfake_model.pth", map_location="cpu")
)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ================= LABEL LOGIC =================
# IMPORTANT:
# class 0 = FAKE
# class 1 = REAL

def interpret(pred, probs):
    if pred == 0:
        return "FAKE ❌", probs[0].item() * 100
    else:
        return "REAL ✅", probs[1].item() * 100

# ================= IMAGE =================
def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        out = model(img)
        probs = torch.softmax(out, dim=1)[0]
        pred = torch.argmax(probs).item()

    return interpret(pred, probs)

# ================= VIDEO =================
def predict_video(video_path, frame_skip=10):
    cap = cv2.VideoCapture(video_path)

    fake_votes, real_votes = 0, 0
    fake_scores, real_scores = [], []

    frame_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % frame_skip == 0:
            img = Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            img = transform(img).unsqueeze(0)

            with torch.no_grad():
                out = model(img)
                probs = torch.softmax(out, dim=1)[0]
                pred = torch.argmax(probs).item()

            if pred == 0:
                fake_votes += 1
                fake_scores.append(probs[0].item())
            else:
                real_votes += 1
                real_scores.append(probs[1].item())

        frame_id += 1

    cap.release()

    if fake_votes > real_votes:
        return "FAKE ❌", (np.mean(fake_scores) * 100 if fake_scores else 50.0)
    else:
        return "REAL ✅", (np.mean(real_scores) * 100 if real_scores else 50.0)

# ================= AUDIO =================
def predict_audio(audio_path):
    y, sr = librosa.load(audio_path, sr=None)

    spec = librosa.feature.melspectrogram(y=y, sr=sr)
    spec_db = librosa.power_to_db(spec, ref=np.max)

    temp_img = "temp_spec.png"
    plt.imsave(temp_img, spec_db, cmap="magma")

    result, confidence = predict_image(temp_img)
    os.remove(temp_img)

    return result, confidence

# ================= ROUTER =================
def predict(input_path):
    ext = input_path.lower().split(".")[-1]

    if ext in ["jpg", "jpeg", "png"]:
        return predict_image(input_path)

    if ext in ["mp4", "avi", "mov"]:
        return predict_video(input_path)

    if ext in ["wav", "mp3"]:
        return predict_audio(input_path)

    raise ValueError("Unsupported file type")
