# train.py
import os
import random
from pathlib import Path
import numpy as np
from tqdm import tqdm

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import timm

# ========== CONFIG ==========
DATA_DIR = "../data"            # adjust if needed
MODEL_OUT = "./best_model.pth"
BATCH = 16
EPOCHS = 12
IMG = 384
LR = 2e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4
SEED = 42
# ============================

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

# Transforms
train_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.RandomRotation(8),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# Datasets
train_dir = os.path.join(DATA_DIR, "train")
val_dir   = os.path.join(DATA_DIR, "val")

train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
val_ds   = datasets.ImageFolder(val_dir, transform=val_tf)
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS)

num_classes = len(train_ds.classes)
print("Classes:", train_ds.classes)

# Model
model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=num_classes)
model.to(DEVICE)

# Loss + optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=2)

scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

best_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    pbar = tqdm(train_loader, desc=f"Train {epoch+1}/{EPOCHS}")
    for imgs, labels in pbar:
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad()
        if scaler:
            with torch.cuda.amp.autocast():
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        pbar.set_postfix({"loss": f"{running_loss/((pbar.n+1)*BATCH):.4f}"})

    # Validation
    model.eval()
    correct = 0
    total = 0
    probs = []
    true = []
    with torch.no_grad():
        for imgs, labels in tqdm(val_loader, desc="Validating"):
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1)
            correct += (preds==labels).sum().item()
            total += labels.size(0)
            probs.extend(torch.softmax(outputs, dim=1)[:,1].cpu().numpy().tolist() if num_classes==2 else torch.softmax(outputs, dim=1).cpu().numpy().tolist())
            true.extend(labels.cpu().numpy().tolist())
    acc = correct/total
    print(f"Epoch {epoch+1} VAL acc: {acc:.4f}")
    scheduler.step(acc)
    if acc > best_acc:
        best_acc = acc
        torch.save({
            'model_state': model.state_dict(),
            'classes': train_ds.classes
        }, MODEL_OUT)
        print("Saved best model:", MODEL_OUT)

print("Training done. Best val acc:", best_acc)