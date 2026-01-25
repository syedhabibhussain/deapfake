import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ---- Config ----
DATASET_DIR = "dataset"
MODEL_PATH = "model/cnn_deepfake_model.pth"
BATCH_SIZE = 16
EPOCHS = 5
DEVICE = "cpu"

# ---- Transforms ----
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# ---- Dataset ----
dataset = datasets.ImageFolder(DATASET_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ---- Model ----
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(DEVICE)

# ---- Training ----
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

for epoch in range(EPOCHS):
    correct = 0
    total = 0
    loss_sum = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    acc = correct / total
    print(f"Epoch {epoch+1}: Loss={loss_sum:.3f}, Accuracy={acc:.2f}")

# ---- Save Model ----
os.makedirs("model", exist_ok=True)
torch.save(model.state_dict(), MODEL_PATH)
print("✅ Model saved:", MODEL_PATH)
