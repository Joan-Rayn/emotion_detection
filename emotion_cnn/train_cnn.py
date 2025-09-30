#code 1
"""
train_cnn.py
Entraîne un CNN (ResNet18 pretrained) sur data/train, valide sur data/val et évalue sur data/test.
Sauvegarde le meilleur modèle (meilleure accuracy sur validation).
"""

import os
import json
import time
from tqdm import tqdm

import numpy as np
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models

from sklearn.metrics import classification_report, confusion_matrix


def main():
    # -----------------------------
    # Config
    # -----------------------------
    # Chemin relatif depuis src/

    DATA_DIR = os.path.join("../data/affectnet")
    TRAIN_DIR = os.path.join(DATA_DIR, "Train")
    VAL_DIR = os.path.join(DATA_DIR, "val")
    TEST_DIR = os.path.join(DATA_DIR, "Test")
    OUTPUT_DIR = os.path.join(DATA_DIR, "models/cnn")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Hyperparamètres
    IMG_SIZE = 224           # input size pour ResNet
    BATCH_SIZE = 64
    NUM_EPOCHS = 30
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = 0          # Set to 0 for Windows to avoid multiprocessing issues
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Early stopping patience (stop si pas d'amélioration val_acc après p epochs)
    PATIENCE = 5

    print(f"Using device: {DEVICE}")

    # -----------------------------
    # Transforms
    # -----------------------------
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],   # ImageNet stats (compatible avec ResNet)
                             std=[0.229, 0.224, 0.225])
    ])

    val_test_transforms = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # -----------------------------
    # Datasets & DataLoaders
    # -----------------------------
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transforms)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_test_transforms)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=val_test_transforms)

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print("Classes:", class_names)

    # Weighted sampler pour traiter le déséquilibre
    train_targets = [y for (_, y) in train_dataset.samples]  # indices de classes
    class_counts = Counter(train_targets)
    print("Train class counts:", class_counts)

    # poids par classe inversement proportionnels à la fréquence
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = [class_weights[target] for target in train_targets]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS)

    # -----------------------------
    # Modèle (ResNet18 finetune)
    # -----------------------------
    # Use weights parameter instead of deprecated pretrained
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Remplacer la dernière couche fully-connected
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    model = model.to(DEVICE)

    # Critère + optimizer
    # On peut appliquer class_weights dans la loss si désiré; on a déjà un sampler pondéré.
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # -----------------------------
    # Training loop avec validation
    # -----------------------------
    best_val_acc = 0.0
    best_epoch = -1
    no_improve_epochs = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()
        # --- Train ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS} - train", unit="batch")
        for imgs, labels in pbar:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(loss=loss.item())

        train_loss = running_loss / total
        train_acc = correct / total

        # --- Validation ---
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_running_loss / val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch} | time: {epoch_time:.1f}s | train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} | val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}")

        # Checkpoint best model on val_acc
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve_epochs = 0
            best_path = os.path.join(OUTPUT_DIR, "best_emotion_resnet18.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "class_names": class_names
            }, best_path)
            print(f"--> Nouveau meilleur modèle sauvegardé ({best_path})")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= PATIENCE:
                print(f"Early stopping: plus d'amélioration depuis {PATIENCE} epochs (dernier meilleur epoch {best_epoch})")
                break

    # Sauvegarde de l'historique d'entraînement
    hist_path = os.path.join(OUTPUT_DIR, "history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f)
    print(f"Historique sauvegardé dans {hist_path}")
    print(f"Meilleure val_acc: {best_val_acc:.4f} (epoch {best_epoch})")

    # -----------------------------
    # Évaluation finale sur test set (avec le meilleur modèle)
    # -----------------------------
    print("Évaluation finale sur le test set...")
    checkpoint = torch.load(os.path.join(OUTPUT_DIR, "best_emotion_resnet18.pth"), map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Test set"):
            imgs = imgs.to(DEVICE)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())

    print("Classification report :")
    print(classification_report(all_targets, all_preds, target_names=class_names, digits=4))

    # Optionnel : sauvegarder la matrice de confusion
    cm = confusion_matrix(all_targets, all_preds)
    np.save(os.path.join(OUTPUT_DIR, "confusion_matrix.npy"), cm)
    print("Matrice de confusion sauvegardée.")


if __name__ == '__main__':
    main()


