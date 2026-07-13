# ============================================================
# AI Dermatology – HAM10000 (FINAL FIXED VERSION)
# ============================================================

# %% Imports
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.metrics import accuracy_score
from tqdm import tqdm

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# %% Device
device = torch.device("cpu")
print("Device:", device)

# %% Config
DATA_ROOT = "ham10000/split"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
CKPT_PATH = "best_ham10000.pth"

# %% Transforms
train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.Normalize(),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(),
    ToTensorV2(),
])

# %% Dataset wrapper
class AlbumentationsWrapper(ImageFolder):
    def __init__(self, root, transform):
        super().__init__(root)
        self.alb_transform = transform

    def __getitem__(self, index):
        path, label = self.samples[index]
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.alb_transform(image=img)["image"]
        return img, label

# %% Load data
train_ds = AlbumentationsWrapper(f"{DATA_ROOT}/train", train_transform)
val_ds   = AlbumentationsWrapper(f"{DATA_ROOT}/val", val_transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

label_to_idx = train_ds.class_to_idx
idx_to_label = {v: k for k, v in label_to_idx.items()}
num_classes = len(label_to_idx)

print("Classes:", label_to_idx)

# %% Class weights
class_counts = np.zeros(num_classes)
for _, label in train_ds.samples:
    class_counts[label] += 1

class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * num_classes
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

# %% Model
model = timm.create_model(
    "tf_efficientnet_b0",
    pretrained=True,
    num_classes=num_classes
).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# %% Train
def train_one_epoch(model, loader):
    model.train()
    total_loss = 0

    for x, y in tqdm(loader, desc="train"):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)

# %% Validate
def validate(model, loader):
    model.eval()
    preds, gts = [], []

    with torch.no_grad():
        for x, y in tqdm(loader, desc="val"):
            x = x.to(device)
            out = model(x)
            preds.extend(out.argmax(1).cpu().numpy())
            gts.extend(y.numpy())

    return accuracy_score(gts, preds)

# %% Training loop
best_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    loss = train_one_epoch(model, train_loader)
    acc = validate(model, val_loader)

    print(f"Epoch {epoch} | Loss: {loss:.4f} | Acc: {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), CKPT_PATH)
        print("✅ Saved best model")

print("Best accuracy:", best_acc)

# ============================================================
# 🔥 LOAD MODEL PROPERLY AFTER TRAINING / RESTART
# ============================================================

assert os.path.exists(CKPT_PATH), "Model file not found!"

model = timm.create_model(
    "tf_efficientnet_b0",
    pretrained=False,   # IMPORTANT
    num_classes=num_classes
).to(device)

model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
model.eval()

# ============================================================
# Grad-CAM setup
# ============================================================

target_layers = [model.conv_head]
cam = GradCAM(model=model, target_layers=target_layers)

# %% Grad-CAM Visualization
shown_classes = set()

for img_t, lbl in val_ds:
    class_name = idx_to_label[lbl]

    if class_name in shown_classes:
        continue

    shown_classes.add(class_name)

    input_tensor = img_t.unsqueeze(0).to(device)

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=[ClassifierOutputTarget(lbl)]
    )[0]

    img_disp = img_t.cpu().numpy().transpose(1, 2, 0)

    vis = show_cam_on_image(
        np.clip(img_disp, 0, 1),
        grayscale_cam,
        use_rgb=True
    )

    plt.imshow(vis)
    plt.title(class_name)
    plt.axis("off")
    plt.show()

    if len(shown_classes) == num_classes:
        break

# ============================================================
# Prediction + Grad-CAM (FIXED)
# ============================================================

def predict_on_image(img_path):

    model = timm.create_model(
        "tf_efficientnet_b0",
        pretrained=False,
        num_classes=num_classes
    ).to(device)

    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    model.eval()

    transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(),
        ToTensorV2()
    ])

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_t = transform(image=img)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(img_t)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()

    pred_idx = int(probs.argmax())
    pred_label = idx_to_label[pred_idx]

    cam_local = GradCAM(model=model, target_layers=[model.conv_head])

    grayscale_cam = cam_local(
        input_tensor=img_t,
        targets=[ClassifierOutputTarget(pred_idx)]
    )[0]

    img_disp = img_t.squeeze().cpu().numpy().transpose(1, 2, 0)

    vis = show_cam_on_image(
        np.clip(img_disp, 0, 1),
        grayscale_cam,
        use_rgb=True
    )

    return pred_label, probs, vis

# %% Test
pred, probs, vis = predict_on_image("melenoma.jpg")

print("Prediction:", pred)
print("Probabilities:", probs)

plt.imshow(vis)
plt.title(pred)
plt.axis("off")
plt.show()
# %%
