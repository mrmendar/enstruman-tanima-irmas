"""
IRMAS Polifonik Enstrüman Tanıma — Karşılaştırmalı Model Eğitimi (RTX 3050 Ti / 4 GB VRAM).

Modeller:
  1) Model 1 (Klasik / Baseline): MFCC (3 kanal) + EfficientNet-B0 (pretrained=True, Dropout=0.4)
  2) Model 2 (Modern / Güçlü)   : Log-Mel Spektrogram + ConvNeXt-Tiny (timm, pretrained=True, Dropout=0.4)

Eğitim Ayarları:
  - Mixed Precision (AMP)
  - CosineAnnealingLR
  - Early Stopping (Val Macro F1 bazlı)
  - Class Weights (Yalnızca Train kümesinden hesaplanır)
  - batch_size = 16

Çıktılar (results/, 300 DPI):
  - model_comparison.csv
  - model_comparison.png (Val Acc, Test Acc, Macro F1)
  - <model_key>_confusion_matrix.png
  - <model_key>_training_curves.png
  - <model_key>_classification_report.csv
"""

from __future__ import annotations

import argparse
import gc
import random
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import timm
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm

from features import CACHE_DIR, FeatureType, IRMASFeatureDataset, build_feature_cache
from prepare_data import IRMAS_CLASSES

# ---------------------------------------------------------------------------
# Sabitler ve Dizinler
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    timm_name: str
    feature_type: FeatureType
    in_chans: int
    lr: float
    drop_rate: float = 0.4


MODEL_SPECS: dict[str, ModelSpec] = {
    "mfcc_efficientnet_b0": ModelSpec(
        key="mfcc_efficientnet_b0",
        display_name="MFCC + EfficientNet-B0",
        timm_name="efficientnet_b0",
        feature_type="mfcc",
        in_chans=3,
        lr=3e-4,
        drop_rate=0.4,
    ),
    "logmel_convnext_tiny": ModelSpec(
        key="logmel_convnext_tiny",
        display_name="Log-Mel + ConvNeXt-Tiny",
        timm_name="convnext_tiny",
        feature_type="logmel",
        in_chans=1,
        lr=1.5e-4,
        drop_rate=0.4,
    ),
}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_model(spec: ModelSpec, num_classes: int = len(IRMAS_CLASSES)) -> nn.Module:
    return timm.create_model(
        spec.timm_name,
        pretrained=True,
        in_chans=spec.in_chans,
        num_classes=num_classes,
        drop_rate=spec.drop_rate,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            bs = y.size(0)
            total_loss += loss.item() * bs
            total_samples += bs
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(y.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    avg_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, y_true, y_pred


# ---------------------------------------------------------------------------
# Grafikler (300 DPI)
# ---------------------------------------------------------------------------
def save_training_curves(history: dict, spec: ModelSpec, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    # Sol: Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2, color="#3b82f6")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2, color="#ef4444")
    axes[0].set_title(f"{spec.display_name} — Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Sağ: Val Acc & Val Macro F1
    axes[1].plot(
        epochs,
        [v * 100 for v in history["val_acc"]],
        label="Val Accuracy (%)",
        linewidth=2,
        color="#10b981",
    )
    axes[1].plot(
        epochs,
        [v * 100 for v in history["val_macro_f1"]],
        label="Val Macro F1 (%)",
        linewidth=2,
        color="#8b5cf6",
    )
    axes[1].set_title(f"{spec.display_name} — Validation Metrikleri", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Skor (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, spec: ModelSpec, out_path: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(IRMAS_CLASSES))))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})"

    fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=IRMAS_CLASSES,
        yticklabels=IRMAS_CLASSES,
        cbar_kws={"label": "Normalize Oran"},
        ax=ax,
    )
    ax.set_title(
        f"{spec.display_name} — Test Confusion Matrix",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Tahmin Edilen Enstrüman", fontsize=11)
    ax.set_ylabel("Gerçek Enstrüman", fontsize=11)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_model_comparison_plot(comp_df: pd.DataFrame, out_path: Path) -> None:
    metrics = ["val_acc", "test_acc", "test_macro_f1"]
    metric_labels = ["Val Accuracy", "Test Accuracy", "Test Macro F1"]
    colors = ["#3b82f6", "#10b981", "#8b5cf6"]

    x = np.arange(len(comp_df))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for i, (m, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        vals = comp_df[m].to_numpy() * 100.0
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label, color=color, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.8,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["model_name"], fontsize=11, fontweight="bold")
    ax.set_ylabel("Skor (%)", fontsize=11)
    ax.set_ylim(0, min(105, float(comp_df[metrics].max().max()) * 100.0 + 12))
    ax.set_title(
        "IRMAS Polifonik Enstrüman Tanıma — Model Karşılaştırması",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tek Model Eğitim Döngüsü
# ---------------------------------------------------------------------------
def train_single_model(
    spec: ModelSpec,
    epochs: int,
    batch_size: int,
    patience: int,
    num_workers: int,
    device: torch.device,
) -> dict:
    print("\n" + "=" * 78)
    print(f"EĞİTİM BAŞLIYOR: {spec.display_name} ({spec.timm_name}, feature={spec.feature_type})")
    print("=" * 78)

    use_amp = device.type == "cuda"

    train_ds = IRMASFeatureDataset(spec.feature_type, "train", CACHE_DIR, apply_spec_augment=True)
    val_ds = IRMASFeatureDataset(spec.feature_type, "val", CACHE_DIR, apply_spec_augment=False)
    test_ds = IRMASFeatureDataset(spec.feature_type, "test", CACHE_DIR, apply_spec_augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_amp,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
    )

    # Sınıf ağırlıkları YALNIZCA Train kümesinden hesaplanır
    train_labels = train_ds.labels
    cls_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(IRMAS_CLASSES)),
        y=train_labels,
    )
    cls_weights_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)

    model = build_model(spec, num_classes=len(IRMAS_CLASSES)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Toplam parametre: {total_params:,} | Device: {device} | AMP: {use_amp}")

    criterion = nn.CrossEntropyLoss(weight=cls_weights_tensor, label_smoothing=0.05)
    eval_criterion = nn.CrossEntropyLoss(weight=cls_weights_tensor)

    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    ckpt_path = MODELS_DIR / f"{spec.key}_best.pth"

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        pbar = tqdm(
            train_loader,
            desc=f"[{spec.key}] Epoch {epoch:02d}/{epochs:02d}",
            leave=False,
        )
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            bs = y.size(0)
            running_loss += loss.item() * bs
            seen += bs
            pbar.set_postfix(loss=f"{running_loss / max(1, seen):.4f}")

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, eval_criterion, device, use_amp)
        cur_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["lr"].append(cur_lr)

        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc*100:.2f}% | Val Macro F1: {val_f1*100:.2f}% | "
            f"LR: {cur_lr:.2e}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_key": spec.key,
                    "display_name": spec.display_name,
                    "timm_name": spec.timm_name,
                    "feature_type": spec.feature_type,
                    "in_chans": spec.in_chans,
                    "drop_rate": spec.drop_rate,
                    "classes": IRMAS_CLASSES,
                    "best_epoch": best_epoch,
                    "val_acc": best_val_acc,
                    "val_macro_f1": best_val_f1,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"  [Early Stopping] {patience} epoch boyunca Val Macro F1 iyileşmedi. "
                    f"En iyi epoch: {best_epoch}."
                )
                break

    elapsed_min = (time.time() - t0) / 60.0
    print(f"[INFO] Eğitim tamamlandı ({elapsed_min:.1f} dk). En iyi checkpoint test ediliyor...")

    # En iyi checkpoint'i yükleyip Test setinde değerlendir
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_acc, test_f1, y_true, y_pred = evaluate(
        model, test_loader, eval_criterion, device, use_amp
    )
    print(
        f"  [TEST] {spec.display_name} -> "
        f"Test Acc: {test_acc*100:.2f}% | Test Macro F1: {test_f1*100:.2f}% | Test Loss: {test_loss:.4f}"
    )

    # Checkpoint'e test metriklerini de ekle
    ckpt["test_acc"] = test_acc
    ckpt["test_macro_f1"] = test_f1
    torch.save(ckpt, ckpt_path)

    # Grafikler ve Classification Report (300 DPI)
    save_training_curves(history, spec, RESULTS_DIR / f"{spec.key}_training_curves.png")
    save_confusion_matrix(y_true, y_pred, spec, RESULTS_DIR / f"{spec.key}_confusion_matrix.png")

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=IRMAS_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        RESULTS_DIR / f"{spec.key}_classification_report.csv"
    )

    # RTX 3050 Ti (4 GB VRAM) için bellek temizliği
    del model, optimizer, scheduler, scaler, train_loader, val_loader, test_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_key": spec.key,
        "model_name": spec.display_name,
        "feature_type": spec.feature_type,
        "timm_backbone": spec.timm_name,
        "params": int(total_params),
        "best_epoch": int(best_epoch),
        "val_acc": round(best_val_acc, 4),
        "val_macro_f1": round(best_val_f1, 4),
        "test_acc": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "train_minutes": round(elapsed_min, 2),
    }


# ---------------------------------------------------------------------------
# Ana Akış
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="IRMAS için MFCC+EfficientNet-B0 ve Log-Mel+ConvNeXt-Tiny karşılaştırmalı eğitim."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_SPECS.keys()),
        default=list(MODEL_SPECS.keys()),
        help="Eğitilecek model anahtarları (varsayılan: her ikisi).",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Maksimum epoch (varsayılan: 40).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch boyutu (varsayılan: 16).")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping sabrı (varsayılan: 8).")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker sayısı.")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu.")
    args = parser.parse_args()

    seed_everything(args.seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Önbellek yoksa önce özellikleri çıkar
    build_feature_cache()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[INFO] GPU Algılandı: {gpu_name} ({vram_gb:.2f} GB VRAM)")
    else:
        print("[UYARI] CUDA bulunamadı, CPU üzerinde çalışılacak!")

    results_rows = []
    for key in args.models:
        row = train_single_model(
            spec=MODEL_SPECS[key],
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            num_workers=args.num_workers,
            device=device,
        )
        results_rows.append(row)

    comp_df = pd.DataFrame(results_rows)
    comp_csv = RESULTS_DIR / "model_comparison.csv"
    comp_png = RESULTS_DIR / "model_comparison.png"

    comp_df.to_csv(comp_csv, index=False)
    save_model_comparison_plot(comp_df, comp_png)

    print("\n" + "=" * 78)
    print("MODEL KARŞILAŞTIRMA ÖZETİ")
    print("=" * 78)
    print(comp_df[["model_name", "val_acc", "test_acc", "test_macro_f1", "best_epoch"]].to_string(index=False))
    print(f"\n[OK] Karşılaştırma CSV : {comp_csv}")
    print(f"[OK] Karşılaştırma PNG : {comp_png}")


if __name__ == "__main__":
    main()
