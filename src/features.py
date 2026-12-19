"""
IRMAS Özellik Çıkarımı, Diske Önbellekleme, Train-Only Normalizasyon ve SpecAugment.

Özellikler:
  - Örnekleme hızı: 22050 Hz, Süre: 3.0 saniye (66.150 örnek)
  - Temsil A (MFCC): MFCC (40) + Delta + Delta-Delta -> (3, 40, 130)
  - Temsil B (Log-Mel): Log-Mel Spektrogram (n_mels=128) -> (1, 128, 130)
  - Normalizasyon istatistikleri (mean, std) YALNIZCA Train kümesinden hesaplanır
    ve Val/Test kümelerine aynı istatistikler uygulanır (Sıfır Data Leakage).
  - SpecAugment (frekans + zaman maskeleme) YALNIZCA eğitim (train) sırasında uygulanır.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_CSV = DATA_DIR / "irmas_splits.csv"
CACHE_DIR = DATA_DIR / "cache"
NORM_STATS_PATH = CACHE_DIR / "norm_stats.json"

SR = 22050
DURATION = 3.0
TARGET_SAMPLES = int(SR * DURATION)  # 66150
N_FFT = 2048
HOP_LENGTH = 512
N_MFCC = 40
N_MELS = 128
EXPECTED_FRAMES = 1 + TARGET_SAMPLES // HOP_LENGTH  # 130

FeatureType = Literal["mfcc", "logmel"]


# ---------------------------------------------------------------------------
# Ses Yükleme ve Özellik Çıkarımı (Demo ve Eğitimde Ortak Kullanılır)
# ---------------------------------------------------------------------------
def pad_or_trim(y: np.ndarray, target_samples: int = TARGET_SAMPLES) -> np.ndarray:
    """Ses sinyalini tam olarak target_samples uzunluğuna sabitler."""
    if len(y) > target_samples:
        return y[:target_samples]
    if len(y) < target_samples:
        pad_width = target_samples - len(y)
        return np.pad(y, (0, pad_width), mode="constant")
    return y


def load_audio_3s(filepath: str | Path, sr: int = SR) -> np.ndarray:
    """Ses dosyasını mono 22050 Hz olarak yükler ve tam 3.0 saniyeye sabitler."""
    y, _ = librosa.load(str(filepath), sr=sr, mono=True, duration=DURATION)
    return pad_or_trim(y.astype(np.float32), TARGET_SAMPLES)


def _fix_frames(feat: np.ndarray, target_frames: int = EXPECTED_FRAMES) -> np.ndarray:
    """Zaman eksenini (son eksen) tam olarak target_frames uzunluğuna sabitler."""
    t = feat.shape[-1]
    if t > target_frames:
        return feat[..., :target_frames]
    if t < target_frames:
        pad_cfg = [(0, 0)] * (feat.ndim - 1) + [(0, target_frames - t)]
        return np.pad(feat, pad_cfg, mode="edge")
    return feat


def extract_mfcc_3ch(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Temsil A: MFCC (40) + Delta + Delta-Delta -> (3, 40, 130) float32
    """
    y = pad_or_trim(y, TARGET_SAMPLES)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    delta1 = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)
    stacked = np.stack([mfcc, delta1, delta2], axis=0).astype(np.float32)
    return _fix_frames(stacked, EXPECTED_FRAMES)


def extract_logmel(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Temsil B: Log-Mel Spektrogram (n_mels=128) -> (1, 128, 130) float32
    """
    y = pad_or_trim(y, TARGET_SAMPLES)
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    log_mel = _fix_frames(log_mel, EXPECTED_FRAMES)
    return log_mel[np.newaxis, :, :]  # (1, 128, 130)


def _extract_both_worker(rel_filepath: str) -> tuple[np.ndarray, np.ndarray]:
    full_path = PROJECT_ROOT / rel_filepath
    y = load_audio_3s(full_path, sr=SR)
    return extract_mfcc_3ch(y, sr=SR), extract_logmel(y, sr=SR)


# ---------------------------------------------------------------------------
# Önbellekleme (Disk Cache) ve Yalnızca Train Normalizasyon İstatistikleri
# ---------------------------------------------------------------------------
def build_feature_cache(
    splits_csv: Path = SPLITS_CSV,
    cache_dir: Path = CACHE_DIR,
    num_workers: int | None = None,
    force: bool = False,
) -> dict:
    """
    Tüm Train/Val/Test klipleri için MFCC (3ch) ve Log-Mel (1ch) özelliklerini
    çıkarıp .npy olarak diske önbellekler. Normalizasyon istatistiklerini
    YALNIZCA Train kümesinden hesaplayıp norm_stats.json dosyasına yazar.
    """
    if not splits_csv.exists():
        raise FileNotFoundError(
            f"Split dosyası bulunamadı: {splits_csv}. Önce 'python src/prepare_data.py' çalıştırın."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    required_files = [
        cache_dir / f"{feat}_{split}.npy"
        for feat in ("mfcc", "logmel")
        for split in ("train", "val", "test")
    ] + [cache_dir / f"labels_{split}.npy" for split in ("train", "val", "test")] + [NORM_STATS_PATH]

    if not force and all(p.exists() for p in required_files):
        print(f"[INFO] Özellik önbelleği zaten hazır: {cache_dir}")
        with open(NORM_STATS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    df = pd.read_csv(splits_csv)
    if num_workers is None:
        num_workers = max(1, min(8, (os.cpu_count() or 4) - 1))

    print(f"[INFO] Özellik çıkarımı başlıyor (workers={num_workers}, toplam={len(df)} klip)...")

    norm_stats: dict = {}

    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name].reset_index(drop=True)
        filepaths = sub["filepath"].tolist()
        labels = sub["class_idx"].to_numpy(dtype=np.int64)
        n = len(filepaths)

        mfcc_arr = np.empty((n, 3, N_MFCC, EXPECTED_FRAMES), dtype=np.float32)
        logmel_arr = np.empty((n, 1, N_MELS, EXPECTED_FRAMES), dtype=np.float32)

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            results = executor.map(_extract_both_worker, filepaths, chunksize=16)
            for idx, (m_feat, l_feat) in enumerate(
                tqdm(results, total=n, desc=f"Extract [{split_name:>5}]")
            ):
                mfcc_arr[idx] = m_feat
                logmel_arr[idx] = l_feat

        np.save(cache_dir / f"mfcc_{split_name}.npy", mfcc_arr)
        np.save(cache_dir / f"logmel_{split_name}.npy", logmel_arr)
        np.save(cache_dir / f"labels_{split_name}.npy", labels)

        # KRİTİK: Normalizasyon istatistikleri YALNIZCA TRAIN kümesinden hesaplanır!
        if split_name == "train":
            # Kanal bazında (C,) ortalama ve standart sapma
            mfcc_mean = mfcc_arr.mean(axis=(0, 2, 3), dtype=np.float64).tolist()
            mfcc_std = (mfcc_arr.std(axis=(0, 2, 3), dtype=np.float64) + 1e-6).tolist()

            logmel_mean = logmel_arr.mean(axis=(0, 2, 3), dtype=np.float64).tolist()
            logmel_std = (logmel_arr.std(axis=(0, 2, 3), dtype=np.float64) + 1e-6).tolist()

            norm_stats = {
                "computed_on": "train_only",
                "train_samples": int(n),
                "mfcc": {"mean": mfcc_mean, "std": mfcc_std},
                "logmel": {"mean": logmel_mean, "std": logmel_std},
            }

        del mfcc_arr, logmel_arr

    with open(NORM_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2)

    print(f"[OK] Tüm özellikler önbelleklendi: {cache_dir}")
    print(f"[OK] Train-only normalizasyon istatistikleri kaydedildi: {NORM_STATS_PATH}")
    return norm_stats


# ---------------------------------------------------------------------------
# SpecAugment (Yalnızca Eğitim Sırasında Uygulanır)
# ---------------------------------------------------------------------------
class SpecAugment:
    """
    Frekans ve zaman maskeleme (SpecAugment).
    Normalizasyon sonrası çağrıldığı için maske değeri 0.0 (ortalama) kullanılır.
    """

    def __init__(
        self,
        freq_mask_param: int = 16,
        time_mask_param: int = 20,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        p: float = 0.8,
    ) -> None:
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.p = p

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        """spec: (C, F, T) tensörü."""
        if torch.rand(1).item() > self.p:
            return spec

        spec = spec.clone()
        _, num_freqs, num_times = spec.shape

        # Frekans maskeleme
        max_f = min(self.freq_mask_param, max(1, num_freqs // 4))
        for _ in range(self.num_freq_masks):
            f = int(torch.randint(0, max_f + 1, (1,)).item())
            if f > 0 and num_freqs - f > 0:
                f0 = int(torch.randint(0, num_freqs - f, (1,)).item())
                spec[:, f0 : f0 + f, :] = 0.0

        # Zaman maskeleme
        max_t = min(self.time_mask_param, max(1, num_times // 4))
        for _ in range(self.num_time_masks):
            t = int(torch.randint(0, max_t + 1, (1,)).item())
            if t > 0 and num_times - t > 0:
                t0 = int(torch.randint(0, num_times - t, (1,)).item())
                spec[:, :, t0 : t0 + t] = 0.0

        return spec


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------
class IRMASFeatureDataset(Dataset):
    """
    Önbelleklenmiş MFCC veya Log-Mel özelliklerini yükler.
    - Train kümesinde hesaplanan mean/std ile normalizasyon yapar.
    - SpecAugment YALNIZCA split == 'train' olduğunda uygulanır.
    """

    def __init__(
        self,
        feature_type: FeatureType,
        split: Literal["train", "val", "test"],
        cache_dir: Path = CACHE_DIR,
        apply_spec_augment: bool = True,
    ) -> None:
        self.feature_type = feature_type
        self.split = split
        self.data = np.load(cache_dir / f"{feature_type}_{split}.npy", mmap_mode="r")
        self.labels = np.load(cache_dir / f"labels_{split}.npy")

        with open(cache_dir / "norm_stats.json", "r", encoding="utf-8") as f:
            stats = json.load(f)[feature_type]

        self.mean = torch.tensor(stats["mean"], dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(stats["std"], dtype=torch.float32).view(-1, 1, 1)

        # SpecAugment YALNIZCA eğitim (train) setinde aktif olabilir
        if split == "train" and apply_spec_augment:
            freq_param = 8 if feature_type == "mfcc" else 20
            time_param = 20
            self.spec_augment: SpecAugment | None = SpecAugment(
                freq_mask_param=freq_param,
                time_mask_param=time_param,
                num_freq_masks=2,
                num_time_masks=2,
                p=0.8,
            )
        else:
            self.spec_augment = None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(np.array(self.data[idx], copy=True))  # (C, F, T)
        x = (x - self.mean) / self.std
        if self.spec_augment is not None:
            x = self.spec_augment(x)
        y = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return x, y


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="IRMAS ses kliplerinden MFCC ve Log-Mel özelliklerini çıkarıp önbellekler."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Paralel işlemci çekirdeği sayısı.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mevcut önbelleğin üzerine yeniden yaz.",
    )
    args = parser.parse_args()
    build_feature_cache(num_workers=args.workers, force=args.force)


if __name__ == "__main__":
    main()
