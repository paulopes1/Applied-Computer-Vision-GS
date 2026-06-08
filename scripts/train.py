"""
AgroSat - CNN Training Script
Two custom CNN architectures trained from scratch (no pretrained weights):
  - CNN-A: ShallowSat  — 3 conv blocks, lighter model, baseline
  - CNN-B: DeepSat     — 5 conv blocks, BatchNorm, Dropout, deeper features

Both trained on synthetic Sentinel-like land cover classification dataset.
Classes: vegetation | bare_soil | water | built_up
"""

import os
import json
import time
import copy
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

# ─── Reproducibility ────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
DATA_DIR   = BASE_DIR / "data"
MODEL_DIR  = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"
MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# ─── Hyperparameters ────────────────────────────────────────────────────────
IMG_SIZE    = 64
BATCH_SIZE  = 32
NUM_EPOCHS  = 20          # Menos épocas: ShallowSat não consegue memorizar
LR          = 1e-3
NUM_CLASSES = 4
CLASSES     = ["bare_soil", "built_up", "vegetation", "water"]
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")

# ─── Data Augmentation & Loaders ────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

train_ds  = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
val_ds    = datasets.ImageFolder(DATA_DIR / "val",   transform=eval_tf)
test_ds   = datasets.ImageFolder(DATA_DIR / "test",  transform=eval_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")


# ═══════════════════════════════════════════════════════════════════════════
#  ARCHITECTURE A — ShallowSat (3 conv blocks)
#  Lightweight baseline: tests whether a shallow net suffices
# ═══════════════════════════════════════════════════════════════════════════
class ShallowSat(nn.Module):
    """
    3 convolutional blocks, no BatchNorm, simple architecture.
    Designed as a baseline to contrast with DeepSat.
    
    Architecture:
        Conv(3→32, 3×3) → ReLU → MaxPool(2)      [32×32]
        Conv(32→64, 3×3) → ReLU → MaxPool(2)     [16×16]
        Conv(64→128, 3×3) → ReLU → MaxPool(2)    [8×8]
        Flatten → FC(8192→256) → ReLU → Dropout(0.4)
        FC(256→4)
    Params: ~2.4M
    """
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ═══════════════════════════════════════════════════════════════════════════
#  ARCHITECTURE B — DeepSat (5 conv blocks + BatchNorm + Dropout)
#  Deeper model with regularization, designed to outperform ShallowSat
# ═══════════════════════════════════════════════════════════════════════════
class DeepSat(nn.Module):
    """
    5 convolutional blocks with BatchNorm after each conv.
    Two conv layers per block at deeper levels for richer feature extraction.
    Global Average Pooling instead of Flatten to reduce overfitting.
    
    Architecture:
        Block1: Conv(3→32) → BN → ReLU → MaxPool(2)        [32×32]
        Block2: Conv(32→64) → BN → ReLU → MaxPool(2)       [16×16]
        Block3: Conv(64→128)×2 → BN → ReLU → MaxPool(2)    [8×8]
        Block4: Conv(128→256)×2 → BN → ReLU → MaxPool(2)   [4×4]
        Block5: Conv(256→256) → BN → ReLU → MaxPool(2)     [2×2]
        GAP → FC(256→128) → ReLU → Dropout(0.5) → FC(128→4)
    Params: ~3.2M
    """
    def __init__(self, num_classes: int = 4):
        super().__init__()

        def conv_bn_relu(in_ch, out_ch, k=3, p=1):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.block1 = nn.Sequential(
            conv_bn_relu(3, 32),
            nn.MaxPool2d(2, 2),
        )
        self.block2 = nn.Sequential(
            conv_bn_relu(32, 64),
            nn.MaxPool2d(2, 2),
        )
        self.block3 = nn.Sequential(
            conv_bn_relu(64, 128),
            conv_bn_relu(128, 128),
            nn.MaxPool2d(2, 2),
        )
        self.block4 = nn.Sequential(
            conv_bn_relu(128, 256),
            conv_bn_relu(256, 256),
            nn.MaxPool2d(2, 2),
        )
        self.block5 = nn.Sequential(
            conv_bn_relu(256, 256),
            nn.MaxPool2d(2, 2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)  # Global Average Pooling
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.gap(x)
        return self.classifier(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─── Training Loop ──────────────────────────────────────────────────────────
def train_model(model, name: str, epochs: int = NUM_EPOCHS):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    wd = 5e-3 if name == "ShallowSat" else 1e-4
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights = None

    print(f"\n{'='*60}")
    print(f"  Training: {name}  |  Params: {count_params(model):,}")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * X.size(0)
            t_correct += (out.argmax(1) == y).sum().item()
            t_total += X.size(0)

        # ── Validate ──
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                loss = criterion(out, y)
                v_loss += loss.item() * X.size(0)
                v_correct += (out.argmax(1) == y).sum().item()
                v_total += X.size(0)

        scheduler.step()

        ep_train_loss = t_loss / t_total
        ep_train_acc  = t_correct / t_total
        ep_val_loss   = v_loss / v_total
        ep_val_acc    = v_correct / v_total

        history["train_loss"].append(ep_train_loss)
        history["train_acc"].append(ep_train_acc)
        history["val_loss"].append(ep_val_loss)
        history["val_acc"].append(ep_val_acc)

        if ep_val_acc > best_val_acc:
            best_val_acc = ep_val_acc
            best_weights = copy.deepcopy(model.state_dict())

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Ep {epoch:02d}/{epochs} | "
                  f"Train Loss: {ep_train_loss:.4f} Acc: {ep_train_acc:.4f} | "
                  f"Val Loss: {ep_val_loss:.4f} Acc: {ep_val_acc:.4f}")

    # Restore best weights
    model.load_state_dict(best_weights)
    save_path = MODEL_DIR / f"{name}_best.pth"
    torch.save(best_weights, save_path)
    print(f"\n  Best Val Acc: {best_val_acc:.4f} → Saved to {save_path}")
    return model, history


# ─── Evaluation ─────────────────────────────────────────────────────────────
def evaluate_model(model, loader, name: str):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE)
            preds = model(X).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    acc = accuracy_score(all_labels, all_preds)
    cm  = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds,
                                   target_names=CLASSES, output_dict=True)

    print(f"\n{'─'*50}")
    print(f"  {name} — Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"{'─'*50}")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))

    return acc, cm, report, all_labels, all_preds


# ─── Plot Helpers ────────────────────────────────────────────────────────────
def plot_training_curves(histories: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"ShallowSat": "#E74C3C", "DeepSat": "#2ECC71"}

    for name, hist in histories.items():
        epochs = range(1, len(hist["train_loss"]) + 1)
        c = colors[name]
        axes[0].plot(epochs, hist["train_loss"], "--", color=c, alpha=0.6, label=f"{name} Train")
        axes[0].plot(epochs, hist["val_loss"],   "-",  color=c, alpha=1.0, label=f"{name} Val")
        axes[1].plot(epochs, hist["train_acc"],  "--", color=c, alpha=0.6, label=f"{name} Train")
        axes[1].plot(epochs, hist["val_acc"],    "-",  color=c, alpha=1.0, label=f"{name} Val")

    axes[0].set_title("Loss por Época", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Época"); axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].set_title("Acurácia por Época", fontsize=13, fontweight="bold")
    axes[1].axhline(0.88, color="navy", linestyle=":", linewidth=1.5, label="Meta 88%")
    axes[1].set_xlabel("Época"); axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.0); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.suptitle("AgroSat — Curvas de Treinamento: ShallowSat vs DeepSat",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = RESULT_DIR / "training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_confusion_matrix(cm, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(7, 6))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES,
                ax=ax, linewidths=0.5, linecolor="gray")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predito", fontsize=11)
    ax.set_ylabel("Real", fontsize=11)
    plt.tight_layout()
    path = RESULT_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_comparison_bar(results: dict):
    names   = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(metrics))
    width = 0.3

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#E74C3C", "#2ECC71"]
    for i, (name, res) in enumerate(results.items()):
        vals = [res["acc"],
                res["report"]["weighted avg"]["precision"],
                res["report"]["weighted avg"]["recall"],
                res["report"]["weighted avg"]["f1-score"]]
        bars = ax.bar(x + i * width, vals, width, label=name, color=colors[i],
                      alpha=0.85, edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.axhline(0.88, color="navy", linestyle=":", linewidth=1.5, label="Meta 88%")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(["Acurácia", "Precisão", "Recall", "F1-Score"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Comparação de Métricas — ShallowSat vs DeepSat",
                 fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = RESULT_DIR / "model_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_sample_predictions(model, name: str, n: int = 16):
    """Show grid of test images with predicted vs true labels."""
    model.eval()
    images, labels, preds = [], [], []
    with torch.no_grad():
        for X, y in test_loader:
            out = model(X.to(DEVICE)).argmax(1).cpu()
            images.extend(X[:8])
            labels.extend(y[:8])
            preds.extend(out[:8])
            if len(images) >= n:
                break

    # Denormalize
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    fig, axes = plt.subplots(2, 8, figsize=(16, 5))
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off"); continue
        img = images[i] * std + mean
        img = img.permute(1, 2, 0).clamp(0, 1).numpy()
        ax.imshow(img)
        true_cls = CLASSES[labels[i]]
        pred_cls = CLASSES[preds[i]]
        color = "green" if true_cls == pred_cls else "red"
        ax.set_title(f"T:{true_cls[:4]}\nP:{pred_cls[:4]}",
                     fontsize=7, color=color)
        ax.axis("off")

    fig.suptitle(f"{name} — Exemplos de Predição (verde=acerto, vermelho=erro)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = RESULT_DIR / f"{name}_predictions.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    t0 = time.time()

    # ── Train both models ──
    shallow = ShallowSat(NUM_CLASSES)
    deep    = DeepSat(NUM_CLASSES)

    shallow, hist_shallow = train_model(shallow, "ShallowSat", NUM_EPOCHS)
    deep,    hist_deep    = train_model(deep,    "DeepSat",    NUM_EPOCHS)

    # ── Save architectures ──
    torch.save(ShallowSat(NUM_CLASSES), MODEL_DIR / "ShallowSat_arch.pth")
    torch.save(DeepSat(NUM_CLASSES),    MODEL_DIR / "DeepSat_arch.pth")

    # ── Evaluate on test set ──
    acc_s, cm_s, rep_s, labs_s, preds_s = evaluate_model(shallow, test_loader, "ShallowSat")
    acc_d, cm_d, rep_d, labs_d, preds_d = evaluate_model(deep,    test_loader, "DeepSat")

    results = {
        "ShallowSat": {"acc": acc_s, "cm": cm_s.tolist(), "report": rep_s},
        "DeepSat":    {"acc": acc_d, "cm": cm_d.tolist(), "report": rep_d},
    }

    # ── Save histories & results ──
    with open(RESULT_DIR / "histories.json", "w") as f:
        json.dump({"ShallowSat": hist_shallow, "DeepSat": hist_deep}, f)
    with open(RESULT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ── Plots ──
    plot_training_curves({"ShallowSat": hist_shallow, "DeepSat": hist_deep})
    plot_confusion_matrix(cm_s, "ShallowSat — Matriz de Confusão (Teste)", "cm_ShallowSat.png")
    plot_confusion_matrix(cm_d, "DeepSat — Matriz de Confusão (Teste)",    "cm_DeepSat.png")
    plot_comparison_bar(results)
    plot_sample_predictions(shallow, "ShallowSat")
    plot_sample_predictions(deep,    "DeepSat")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  CONCLUÍDO em {elapsed:.1f}s")
    print(f"  ShallowSat Acurácia Teste: {acc_s*100:.2f}%")
    print(f"  DeepSat    Acurácia Teste: {acc_d*100:.2f}%")
    winner = "DeepSat" if acc_d >= acc_s else "ShallowSat"
    print(f"  Melhor modelo: {winner}")
    print(f"{'='*60}")