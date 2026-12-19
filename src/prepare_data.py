"""
IRMAS-TrainingData indirme, çıkarma ve SIFIR DATA LEAKAGE garantili
Train (%75) / Val (%15) / Test (%10) bölme scripti.

Resmi Kaynak:
  IRMAS: a dataset for instrument recognition in musical audio signals (Zenodo)
  https://zenodo.org/records/1290750
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IRMAS_DIR = DATA_DIR / "IRMAS-TrainingData"
ZIP_PATH = DATA_DIR / "IRMAS-TrainingData.zip"
SPLITS_CSV = DATA_DIR / "irmas_splits.csv"
SUMMARY_JSON = DATA_DIR / "split_summary.json"

ZENODO_RECORD_URL = "https://zenodo.org/records/1290750"
IRMAS_DOWNLOAD_URLS = [
    "https://zenodo.org/records/1290750/files/IRMAS-TrainingData.zip?download=1",
    "https://zenodo.org/record/1290750/files/IRMAS-TrainingData.zip?download=1",
]

IRMAS_CLASSES = [
    "cel",  # Cello
    "cla",  # Clarinet
    "flu",  # Flute
    "gac",  # Acoustic Guitar
    "gel",  # Electric Guitar
    "org",  # Organ
    "pia",  # Piano
    "sax",  # Saxophone
    "tru",  # Trumpet
    "vio",  # Violin
    "voi",  # Human Singing Voice
]
CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(IRMAS_CLASSES)}


# ---------------------------------------------------------------------------
# İndirme ve Çıkarma Yardımcıları
# ---------------------------------------------------------------------------
def _print_manual_download_instructions() -> None:
    print("\n" + "=" * 78)
    print("OTOMATİK İNDİRME BAŞARISIZ OLDU — MANUEL İNDİRME TALİMATI")
    print("=" * 78)
    print("Resmi Kaynak : Zenodo — IRMAS Dataset (UPF MTG)")
    print(f"Sayfa Linki  : {ZENODO_RECORD_URL}")
    print("İndirilecek  : IRMAS-TrainingData.zip (~2.2 GB)")
    print(f"Hedef Klasör : {IRMAS_DIR}")
    print("\nYapmanız gerekenler:")
    print("  1) Yukarıdaki Zenodo sayfasından 'IRMAS-TrainingData.zip' dosyasını indirin.")
    print(f"  2) Dosyayı '{ZIP_PATH}' konumuna koyup bu scripti tekrar çalıştırın")
    print(f"     VEYA doğrudan '{IRMAS_DIR}' klasörüne çıkartın.")
    print(f"     İçinde 11 sınıf klasörü olmalı: {', '.join(IRMAS_CLASSES)}")
    print("=" * 78 + "\n")


def _resolve_irmas_dir() -> Path | None:
    """11 sınıf klasörünü doğrudan data/ veya data/IRMAS-TrainingData/ altında arar."""
    for candidate in (DATA_DIR, IRMAS_DIR):
        if _dataset_already_extracted(candidate):
            return candidate
    return None


def _dataset_already_extracted(irmas_dir: Path) -> bool:
    if not irmas_dir.is_dir():
        return False
    present = [c for c in IRMAS_CLASSES if (irmas_dir / c).is_dir()]
    if len(present) != len(IRMAS_CLASSES):
        return False
    wav_count = sum(len(list((irmas_dir / c).glob("*.wav"))) for c in IRMAS_CLASSES)
    return wav_count > 0


def download_irmas_zip(dest_path: Path) -> bool:
    """IRMAS-TrainingData.zip dosyasını resmi Zenodo adresinden indirir."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(".zip.part")

    for url in IRMAS_DOWNLOAD_URLS:
        print(f"[INFO] İndirme deneniyor: {url}")
        try:
            existing_bytes = part_path.stat().st_size if part_path.exists() else 0
            headers = {"User-Agent": "Mozilla/5.0 (IRMAS-Downloader)"}
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"
                print(f"[INFO] Yarım kalan indirme devam ettiriliyor ({existing_bytes / (1024**2):.1f} MB)...")

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status == 200 and existing_bytes > 0:
                    # Sunucu Range desteklemiyorsa baştan başla
                    existing_bytes = 0
                    mode = "wb"
                elif status == 206:
                    mode = "ab"
                else:
                    mode = "wb"

                content_length = resp.headers.get("Content-Length")
                total_size = (
                    int(content_length) + existing_bytes
                    if content_length is not None
                    else None
                )

                downloaded = existing_bytes
                chunk_size = 1024 * 1024  # 1 MB
                last_pct = -1

                with open(part_path, mode) as f:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size:
                            pct = int(downloaded * 100 / total_size)
                            if pct != last_pct and (pct % 5 == 0 or pct == 100):
                                mb_done = downloaded / (1024**2)
                                mb_tot = total_size / (1024**2)
                                print(f"  -> %{pct:3d} ({mb_done:6.1f} / {mb_tot:6.1f} MB)")
                                last_pct = pct

            part_path.rename(dest_path)
            print(f"[OK] İndirme tamamlandı: {dest_path}")
            return True

        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            print(f"[UYARI] İndirme başarısız ({url}): {exc}")

    return False


def extract_irmas_zip(zip_path: Path, data_dir: Path, irmas_dir: Path) -> None:
    """IRMAS-TrainingData.zip arşivini data/IRMAS-TrainingData/ altına çıkarır."""
    print(f"[INFO] Arşiv çıkarılıyor: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        has_top_folder = any(name.startswith("IRMAS-TrainingData/") for name in names)
        target_dir = data_dir if has_top_folder else irmas_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        zf.extractall(target_dir)
    print(f"[OK] Arşiv başarıyla çıkarıldı: {irmas_dir}")


# ---------------------------------------------------------------------------
# Şarkı Kimliği (Base Track ID) Çıkarımı — DATA LEAKAGE ÖNLEME
# ---------------------------------------------------------------------------
def extract_base_track_id(filename: str) -> str:
    """
    IRMAS dosya adından benzersiz şarkı/parça kimliğini (base track ID) çıkarır.

    Örnek dosya adları:
      - '[cel][cla]0001__1.wav'            -> '[cel][cla]0001'
      - '[cel][cla]0001__2.wav'            -> '[cel][cla]0001'
      - '008__[cel][nod][cla]0058__1.wav'  -> '[cel][cla]0058'
      - '118__[cel][nod][cla]0058__2.wav'  -> '[cel][cla]0058'
      - '[gac][jaz_blu]0563__3.wav'        -> '[gac][jaz_blu]0563'

    Kurallar:
      1) '.wav' uzantısını at.
      2) Sonundaki kesit ekini ('__1', '__2', '__3' vb.) at.
      3) Varsa başındaki sayısal klip/ön ekini ('008__', '118__' vb.) at.
      4) Aynı şarkının davullu/davulsuz kesitlerinin ayrılmaması için '[dru]' / '[nod]'
         etiketini normalize et.
    """
    stem = Path(filename).stem
    # 1) Sonundaki __1, __2 gibi kesit ekini kaldır
    base = re.sub(r"__\d+$", "", stem)
    # 2) Başındaki 008__, 118__ gibi sayısal ön eki kaldır
    base = re.sub(r"^\d+__", "", base)
    # 3) Aynı parçanın farklı bölümlerinde davul durumu değişebileceğinden [dru]/[nod] at
    base = base.replace("[dru]", "").replace("[nod]", "")
    return base.strip()


# ---------------------------------------------------------------------------
# Veri Tarama ve StratifiedGroupKFold (%75 / %15 / %10) Bölme
# ---------------------------------------------------------------------------
def build_metadata_dataframe(irmas_dir: Path) -> pd.DataFrame:
    records = []
    for cls_name in IRMAS_CLASSES:
        cls_dir = irmas_dir / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Sınıf klasörü bulunamadı: {cls_dir}")
        for wav_path in sorted(cls_dir.glob("*.wav")):
            track_id = extract_base_track_id(wav_path.name)
            records.append(
                {
                    "filepath": str(wav_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "filename": wav_path.name,
                    "label": cls_name,
                    "class_idx": CLASS_TO_IDX[cls_name],
                    "track_id": track_id,
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"Hiç .wav dosyası bulunamadı: {irmas_dir}")
    return df


def split_dataset_zero_leakage(
    df: pd.DataFrame, seed: int = 42
) -> pd.DataFrame:
    """
    Şarkı ID (track_id) bazında StratifiedGroupKFold ile %75 / %15 / %10 bölme yapar.

    Aşama 1: 10 katlı StratifiedGroupKFold -> %10 Test, %90 Train+Val
    Aşama 2: Train+Val üzerinde 6 katlı StratifiedGroupKFold -> %15 Val (90/6), %75 Train (90*5/6)
    """
    df = df.copy().reset_index(drop=True)
    df["split"] = ""

    # Aşama 1: Test (%10) vs Train+Val (%90)
    sgkf_test = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(
        sgkf_test.split(df, df["class_idx"], groups=df["track_id"])
    )
    df.loc[test_idx, "split"] = "test"

    # Aşama 2: Train (%75) vs Val (%15) -> 90%'ın 1/6'sı = %15, 5/6'sı = %75
    df_train_val = df.iloc[train_val_idx].reset_index(drop=False)
    sgkf_val = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    rel_train_idx, rel_val_idx = next(
        sgkf_val.split(
            df_train_val,
            df_train_val["class_idx"],
            groups=df_train_val["track_id"],
        )
    )

    orig_train_idx = df_train_val.loc[rel_train_idx, "index"].to_numpy()
    orig_val_idx = df_train_val.loc[rel_val_idx, "index"].to_numpy()

    df.loc[orig_train_idx, "split"] = "train"
    df.loc[orig_val_idx, "split"] = "val"

    assert (df["split"] != "").all(), "Atanmamış örnek kaldı!"

    # -----------------------------------------------------------------------
    # KRİTİK DOĞRULAMA: SIFIR DATA LEAKAGE ASSERT KONTROLLERİ
    # -----------------------------------------------------------------------
    train_tracks = set(df.loc[df["split"] == "train", "track_id"])
    val_tracks = set(df.loc[df["split"] == "val", "track_id"])
    test_tracks = set(df.loc[df["split"] == "test", "track_id"])

    inter_train_val = train_tracks & val_tracks
    inter_train_test = train_tracks & test_tracks
    inter_val_test = val_tracks & test_tracks

    print("\n" + "=" * 72)
    print("SIFIR DATA LEAKAGE DOĞRULAMA (ŞARKI / TRACK ID KESİŞİMLERİ)")
    print("=" * 72)
    print(f"  len(train_tracks & val_tracks)  = {len(inter_train_val)}")
    print(f"  len(train_tracks & test_tracks) = {len(inter_train_test)}")
    print(f"  len(val_tracks   & test_tracks) = {len(inter_val_test)}")

    assert len(inter_train_val) == 0, f"DATA LEAKAGE! Train & Val kesişimi: {inter_train_val}"
    assert len(inter_train_test) == 0, f"DATA LEAKAGE! Train & Test kesişimi: {inter_train_test}"
    assert len(inter_val_test) == 0, f"DATA LEAKAGE! Val & Test kesişimi: {inter_val_test}"
    print("  [PASS] Tüm kesişimler 0! SIFIR DATA LEAKAGE doğrulandı.")
    print("=" * 72)

    return df


def print_and_save_summary(df: pd.DataFrame) -> None:
    total_clips = len(df)
    total_tracks = df["track_id"].nunique()

    print(f"\nToplam Ses Klibi : {total_clips}")
    print(f"Toplam Benzersiz Şarkı (track_id): {total_tracks}\n")

    summary = {
        "total_clips": int(total_clips),
        "total_unique_tracks": int(total_tracks),
        "splits": {},
        "leakage_checks": {
            "train_val_intersection": 0,
            "train_test_intersection": 0,
            "val_test_intersection": 0,
        },
    }

    print(f"{'Küme':<8} {'Klip Sayısı':>12} {'Oran (%)':>10} {'Benzersiz Şarkı':>17}")
    print("-" * 52)
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        n_clips = len(sub)
        pct = 100.0 * n_clips / total_clips
        n_tracks = sub["track_id"].nunique()
        print(f"{split_name:<8} {n_clips:>12} {pct:>9.2f}% {n_tracks:>17}")
        summary["splits"][split_name] = {
            "clips": int(n_clips),
            "ratio_pct": round(pct, 2),
            "unique_tracks": int(n_tracks),
            "class_counts": {
                c: int((sub["label"] == c).sum()) for c in IRMAS_CLASSES
            },
        }

    print("\nÖrnek 5 Şarkı (Base Track ID) ve Temizlenen Orijinal Dosyaları:")
    print("-" * 72)
    sample_tracks = (
        df.groupby("track_id")["filename"]
        .apply(list)
        .loc[lambda s: s.map(len) >= 2]
        .head(5)
    )
    for track_id, files in sample_tracks.items():
        split_val = df.loc[df["track_id"] == track_id, "split"].iloc[0]
        print(f"  Track ID: {track_id:<28} [küme: {split_val}]")
        for fn in files:
            print(f"      <- {fn}")

    print("\nSınıf Dağılımı (Train / Val / Test):")
    dist_table = pd.crosstab(df["label"], df["split"])[["train", "val", "test"]]
    dist_table["total"] = dist_table.sum(axis=1)
    print(dist_table.to_string())

    df.to_csv(SPLITS_CSV, index=False)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Split tablosu kaydedildi : {SPLITS_CSV}")
    print(f"[OK] Özet JSON kaydedildi     : {SUMMARY_JSON}")


# ---------------------------------------------------------------------------
# Ana Akış
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="IRMAS-TrainingData indirme ve sıfır leakage split scripti."
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="İndirmeyi atla, sadece mevcut data/IRMAS-TrainingData klasörünü böl.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="StratifiedGroupKFold rastgelelik tohumu (varsayılan: 42).",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    resolved_dir = _resolve_irmas_dir()
    if resolved_dir is None:
        if ZIP_PATH.exists():
            print(f"[INFO] Mevcut arşiv bulundu: {ZIP_PATH}")
            extract_irmas_zip(ZIP_PATH, DATA_DIR, IRMAS_DIR)
            resolved_dir = _resolve_irmas_dir()
        elif not args.skip_download:
            ok = download_irmas_zip(ZIP_PATH)
            if not ok:
                _print_manual_download_instructions()
                sys.exit(1)
            extract_irmas_zip(ZIP_PATH, DATA_DIR, IRMAS_DIR)
            resolved_dir = _resolve_irmas_dir()
        else:
            print(f"[HATA] Veri seti bulunamadı: {DATA_DIR} veya {IRMAS_DIR}")
            _print_manual_download_instructions()
            sys.exit(1)
    else:
        print(f"[INFO] IRMAS-TrainingData hazır bulundu: {resolved_dir}")

    assert resolved_dir is not None, "IRMAS klasörü çözümlenemedi!"
    df = build_metadata_dataframe(resolved_dir)
    df = split_dataset_zero_leakage(df, seed=args.seed)
    print_and_save_summary(df)


if __name__ == "__main__":
    main()
