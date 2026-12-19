"""
IRMAS Polifonik Enstrüman Tanıma — Çoklu Pencere (Multi-Window) Destekli Gradio Demo.

Özellikler:
  - Koyu / modern arayüz
  - İki model arasında anlık geçiş:
      * Log-Mel + ConvNeXt-Tiny (Modern / Güçlü)
      * MFCC + EfficientNet-B0 (Klasik / Baseline)
  - Uzun .wav / .mp3 şarkılarda sessiz başlangıçları atlama (trim) +
    3.0 sn kayan pencerelerle (multi-window) olasılık ortalaması
  - En güçlü ilk 3 enstrüman için güven çubukları
  - Dalga formu (Waveform) ve Log-Mel Spektrogram grafiği
  - İkinci sekmede librosa.pyin ile temel frekans (F0) nota tespiti (Tuner)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch

# src/ modüllerini içe aktar
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import (
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    NORM_STATS_PATH,
    SR,
    TARGET_SAMPLES,
    extract_logmel,
    extract_mfcc_3ch,
    pad_or_trim,
)
from prepare_data import IRMAS_CLASSES

# ---------------------------------------------------------------------------
# Sabitler ve Etiket İsimleri
# ---------------------------------------------------------------------------
MODELS_DIR = PROJECT_ROOT / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INSTRUMENT_LABELS_TR = {
    "cel": "Çello (cel)",
    "cla": "Klarnet (cla)",
    "flu": "Flüt (flu)",
    "gac": "Akustik Gitar (gac)",
    "gel": "Elektro Gitar (gel)",
    "org": "Org (org)",
    "pia": "Piyano (pia)",
    "sax": "Saksafon (sax)",
    "tru": "Trompet (tru)",
    "vio": "Keman (vio)",
    "voi": "İnsan Sesi / Vokal (voi)",
}

MODEL_CHOICES = {
    "Log-Mel + ConvNeXt-Tiny (Modern / Güçlü)": "logmel_convnext_tiny",
    "MFCC + EfficientNet-B0 (Klasik / Baseline)": "mfcc_efficientnet_b0",
}

_MODEL_CACHE: dict[str, tuple[torch.nn.Module, dict]] = {}
_NORM_STATS: dict | None = None


# ---------------------------------------------------------------------------
# Model ve İstatistik Yükleme
# ---------------------------------------------------------------------------
def _load_norm_stats() -> dict:
    global _NORM_STATS
    if _NORM_STATS is None:
        if not NORM_STATS_PATH.exists():
            raise FileNotFoundError(
                f"Normalizasyon istatistikleri bulunamadı: {NORM_STATS_PATH}. "
                "Önce 'python src/features.py' ve 'python src/train.py' çalıştırın."
            )
        with open(NORM_STATS_PATH, "r", encoding="utf-8") as f:
            _NORM_STATS = json.load(f)
    return _NORM_STATS


def _get_model(model_key: str) -> tuple[torch.nn.Module, dict]:
    if model_key in _MODEL_CACHE:
        return _MODEL_CACHE[model_key]

    ckpt_path = MODELS_DIR / f"{model_key}_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Eğitilmiş model ağırlığı bulunamadı: {ckpt_path}\n"
            "Lütfen önce 'python src/train.py' ile modelleri eğitin."
        )

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = timm.create_model(
        ckpt["timm_name"],
        pretrained=False,
        in_chans=ckpt["in_chans"],
        num_classes=len(ckpt["classes"]),
        drop_rate=ckpt.get("drop_rate", 0.4),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    _MODEL_CACHE[model_key] = (model, ckpt)
    return model, ckpt


# ---------------------------------------------------------------------------
# Çoklu Pencere (Multi-Window) Enstrüman Tahmini
# ---------------------------------------------------------------------------
def _slice_sliding_windows(
    y: np.ndarray,
    window_samples: int = TARGET_SAMPLES,
    hop_sec: float = 1.5,
    max_windows: int = 60,
) -> list[np.ndarray]:
    """Sessiz başlangıç/bitişi atıp 3.0 sn kayan pencereler üretir."""
    y_trimmed, _ = librosa.effects.trim(y, top_db=30)
    if len(y_trimmed) < int(0.5 * SR):
        y_trimmed = y

    if len(y_trimmed) <= window_samples:
        return [pad_or_trim(y_trimmed, window_samples)]

    hop_samples = max(int(hop_sec * SR), SR // 2)
    windows: list[np.ndarray] = []
    start = 0
    while start + window_samples <= len(y_trimmed) and len(windows) < max_windows:
        windows.append(y_trimmed[start : start + window_samples])
        start += hop_samples

    # Son kalan kısım yeterince uzunsa (>= 1.0 sn) son 3 saniyeyi de ekle
    if len(windows) < max_windows and (len(y_trimmed) - start) >= SR:
        windows.append(pad_or_trim(y_trimmed[-window_samples:], window_samples))

    return windows


def _plot_waveform_and_logmel(y: np.ndarray, sr: int = SR):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")

    # 1) Dalga Formu
    ax0 = axes[0]
    ax0.set_facecolor("#1e293b")
    librosa.display.waveshow(y, sr=sr, ax=ax0, color="#38bdf8", alpha=0.9)
    ax0.set_title("Ses Dalga Formu (Waveform)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax0.set_xlabel("Zaman (sn)", color="#cbd5e1")
    ax0.set_ylabel("Genlik", color="#cbd5e1")
    ax0.grid(True, alpha=0.2, color="#94a3b8")

    # 2) Log-Mel Spektrogram
    ax1 = axes[1]
    ax1.set_facecolor("#1e293b")
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(
        log_mel,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=ax1,
    )
    ax1.set_title("Log-Mel Spektrogramı (n_mels=128)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.set_xlabel("Zaman (sn)", color="#cbd5e1")
    ax1.set_ylabel("Frekans (Hz)", color="#cbd5e1")
    cbar = fig.colorbar(img, ax=ax1, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")

    fig.tight_layout()
    return fig


def predict_instrument(audio_path: str | None, model_choice: str, hop_sec: float):
    if not audio_path:
        return None, None, "⚠️ Lütfen bir `.wav` veya `.mp3` ses dosyası yükleyin."

    model_key = MODEL_CHOICES[model_choice]
    try:
        model, ckpt = _get_model(model_key)
        norm_stats = _load_norm_stats()
    except FileNotFoundError as exc:
        return None, None, f"❌ {exc}"

    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    duration_sec = len(y) / SR
    windows = _slice_sliding_windows(y, window_samples=TARGET_SAMPLES, hop_sec=hop_sec)

    feature_type = ckpt["feature_type"]
    mean = torch.tensor(norm_stats[feature_type]["mean"], dtype=torch.float32).view(1, -1, 1, 1)
    std = torch.tensor(norm_stats[feature_type]["std"], dtype=torch.float32).view(1, -1, 1, 1)

    feats = [
        extract_mfcc_3ch(w, sr=SR) if feature_type == "mfcc" else extract_logmel(w, sr=SR)
        for w in windows
    ]
    batch = torch.from_numpy(np.stack(feats, axis=0))  # (W, C, F, T)
    batch = (batch - mean) / std

    probs_list: list[np.ndarray] = []
    use_amp = DEVICE.type == "cuda"
    with torch.no_grad():
        for i in range(0, len(batch), 16):
            xb = batch[i : i + 16].to(DEVICE)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                probs = torch.softmax(logits, dim=1)
            probs_list.append(probs.cpu().numpy())

    mean_probs = np.concatenate(probs_list, axis=0).mean(axis=0)
    classes = ckpt.get("classes", IRMAS_CLASSES)
    top3_indices = np.argsort(mean_probs)[::-1][:3]

    top3_dict = {
        INSTRUMENT_LABELS_TR.get(classes[idx], classes[idx]): float(mean_probs[idx])
        for idx in top3_indices
    }

    fig = _plot_waveform_and_logmel(y, sr=SR)
    test_acc = ckpt.get("test_acc")
    test_f1 = ckpt.get("test_macro_f1")
    metrics_str = (
        f" | Model Test Acc: **{test_acc*100:.2f}%**, Macro F1: **{test_f1*100:.2f}%**"
        if test_acc is not None and test_f1 is not None
        else ""
    )
    info_md = (
        f"### Analiz Özeti\n"
        f"- **Seçilen Model:** {model_choice}{metrics_str}\n"
        f"- **Toplam Ses Süresi:** `{duration_sec:.2f} sn`\n"
        f"- **Analiz Edilen 3 sn Pencere Sayısı:** `{len(windows)}` (Adım: `{hop_sec:.1f} sn`, sessiz başlangıçlar atlandı)\n"
        f"- **En Güçlü Tahmin:** **{INSTRUMENT_LABELS_TR.get(classes[top3_indices[0]], classes[top3_indices[0]])}** "
        f"(`%{mean_probs[top3_indices[0]]*100:.1f}`)"
    )

    return top3_dict, fig, info_md


# ---------------------------------------------------------------------------
# Sekme 2: librosa.pyin ile Temel Frekans (F0) Nota Tespiti (Tuner)
# ---------------------------------------------------------------------------
def analyze_pitch_tuner(audio_path: str | None):
    if not audio_path:
        return "⚠️ Lütfen akort / nota tespiti için bir ses dosyası yükleyin veya mikrofonla kayıt yapın.", None

    # Tuner için en fazla ilk 15 saniyeyi analiz et (hızlı yanıt)
    y, _ = librosa.load(audio_path, sr=SR, mono=True, duration=15.0)
    y_trim, _ = librosa.effects.trim(y, top_db=30)
    if len(y_trim) >= int(0.3 * SR):
        y = y_trim

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=SR,
        frame_length=2048,
        hop_length=HOP_LENGTH,
    )
    times = librosa.times_like(f0, sr=SR, hop_length=HOP_LENGTH)

    valid_mask = voiced_flag & ~np.isnan(f0) & (voiced_probs > 0.5)
    if not np.any(valid_mask):
        valid_mask = ~np.isnan(f0)

    if not np.any(valid_mask):
        return "❌ Ses kaydında kararlı bir temel frekans (F0) tespit edilemedi.", None

    valid_f0 = f0[valid_mask]
    median_f0 = float(np.median(valid_f0))
    midi_exact = float(librosa.hz_to_midi(median_f0))
    midi_nearest = int(round(midi_exact))
    note_name = librosa.midi_to_note(midi_nearest)
    target_hz = float(librosa.midi_to_hz(midi_nearest))
    cents_diff = (midi_exact - midi_nearest) * 100.0

    if abs(cents_diff) <= 10.0:
        tuning_status = "✅ Tam Akortlu"
    elif cents_diff > 10.0:
        tuning_status = f"🔼 Tiz (+{cents_diff:.1f} cent — biraz gevşetin)"
    else:
        tuning_status = f"🔽 Pes ({cents_diff:.1f} cent — biraz gerin)"

    summary_md = (
        f"### 🎵 Nota Tespiti (F0 Tuner — `librosa.pyin`)\n"
        f"| Ölçüm | Değer |\n"
        f"|---|---|\n"
        f"| **Tespit Edilen Nota** | **`{note_name}`** |\n"
        f"| **Medyan Temel Frekans (F0)** | `{median_f0:.2f} Hz` |\n"
        f"| **Hedef Nota Frekansı** | `{target_hz:.2f} Hz` |\n"
        f"| **Sent Sapması** | `{cents_diff:+.1f} cent` |\n"
        f"| **Akort Durumu** | {tuning_status} |\n"
    )

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    ax.plot(times, f0, color="#38bdf8", linewidth=2.0, label="Tahmin Edilen F0 (Hz)")
    ax.axhline(
        target_hz,
        color="#10b981",
        linestyle="--",
        linewidth=1.5,
        label=f"Hedef Nota: {note_name} ({target_hz:.1f} Hz)",
    )
    ax.set_title(
        f"Temel Frekans (F0) Konturu — Baskın Nota: {note_name}",
        fontsize=11,
        fontweight="bold",
        color="#f8fafc",
    )
    ax.set_xlabel("Zaman (sn)", color="#cbd5e1")
    ax.set_ylabel("Frekans (Hz)", color="#cbd5e1")
    ax.grid(True, alpha=0.25, color="#94a3b8")
    ax.legend(loc="upper right")
    fig.tight_layout()

    return summary_md, fig


# ---------------------------------------------------------------------------
# Gradio Arayüzü (Koyu / Modern Tema)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
body, .gradio-container {
    background-color: #0b1120 !important;
    color: #e2e8f0 !important;
}
.header-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 12px;
}
"""


def build_app() -> gr.Blocks:
    theme = gr.themes.Soft(
        primary_hue="sky",
        secondary_hue="violet",
        neutral_hue="slate",
    )

    with gr.Blocks(title="IRMAS Polifonik Enstrüman Tanıma & F0 Tuner") as demo:
        gr.HTML(
            """
            <div class="header-card">
                <h1 style="margin:0; color:#f8fafc; font-size:1.7rem;">
                    🎼 Polifonik Enstrüman Tanıma &amp; Akort (F0 Tuner)
                </h1>
                <p style="margin:6px 0 0 0; color:#94a3b8; font-size:0.95rem;">
                    IRMAS veri seti • Sıfır Data Leakage • Çoklu Pencere (Multi-Window) Analizi •
                    MFCC+EfficientNet-B0 vs. Log-Mel+ConvNeXt-Tiny
                </p>
            </div>
            """
        )

        with gr.Tabs():
            # ---------------------------------------------------------------
            # Sekme 1: Enstrüman Tanıma (Multi-Window)
            # ---------------------------------------------------------------
            with gr.TabItem("🎸 Polifonik Enstrüman Tanıma"):
                with gr.Row():
                    with gr.Column(scale=1):
                        audio_input = gr.Audio(
                            sources=["upload", "microphone"],
                            type="filepath",
                            label="Ses Dosyası Yükle (.wav / .mp3) veya Mikrofon",
                        )
                        model_radio = gr.Radio(
                            choices=list(MODEL_CHOICES.keys()),
                            value=list(MODEL_CHOICES.keys())[0],
                            label="Model Seçimi",
                        )
                        hop_slider = gr.Slider(
                            minimum=0.5,
                            maximum=3.0,
                            step=0.5,
                            value=1.5,
                            label="Kayan Pencere Adımı (sn) — 3.0 sn pencereler",
                        )
                        analyze_btn = gr.Button(
                            "🔍 Enstrümanları Analiz Et",
                            variant="primary",
                            size="lg",
                        )

                    with gr.Column(scale=1):
                        top3_label = gr.Label(
                            num_top_classes=3,
                            label="En Güçlü İlk 3 Enstrüman (Çoklu Pencere Ortalaması)",
                        )
                        summary_md = gr.Markdown(
                            value="Bir ses dosyası yükleyip **Enstrümanları Analiz Et** butonuna tıklayın."
                        )

                spec_plot = gr.Plot(label="Dalga Formu & Log-Mel Spektrogramı")

                analyze_btn.click(
                    fn=predict_instrument,
                    inputs=[audio_input, model_radio, hop_slider],
                    outputs=[top3_label, spec_plot, summary_md],
                )

            # ---------------------------------------------------------------
            # Sekme 2: F0 Nota Tespiti / Tuner (librosa.pyin)
            # ---------------------------------------------------------------
            with gr.TabItem("🎵 Nota Tespiti / Tuner (F0 - pYIN)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        tuner_audio = gr.Audio(
                            sources=["upload", "microphone"],
                            type="filepath",
                            label="Tekil Enstrüman / Nota Kaydı (.wav / .mp3 / Mikrofon)",
                        )
                        tuner_btn = gr.Button(
                            "🎯 Nota & Frekans (F0) Tespit Et",
                            variant="primary",
                            size="lg",
                        )
                    with gr.Column(scale=1):
                        tuner_md = gr.Markdown(
                            value="Ses kaydı yükleyip **Nota & Frekans (F0) Tespit Et** butonuna tıklayın."
                        )

                tuner_plot = gr.Plot(label="Temel Frekans (F0) Zaman Konturu")

                tuner_btn.click(
                    fn=analyze_pitch_tuner,
                    inputs=[tuner_audio],
                    outputs=[tuner_md, tuner_plot],
                )

    return demo


if __name__ == "__main__":
    import os
    import socket

    env_port = os.environ.get("GRADIO_SERVER_PORT")
    if env_port:
        port = int(env_port)
    else:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        inbrowser=True,
        css=CUSTOM_CSS,
    )
