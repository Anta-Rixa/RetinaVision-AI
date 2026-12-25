import json
from pathlib import Path
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models

from gradcam import GradCAM, overlay_heatmap
from utils import CLASS_NAMES as DEFAULT_CLASS_NAMES, eval_transform

# ==============================================================================
# KONFIGURASI PATH & DEVICE
# ==============================================================================
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_CONFIGS = {
    "EfficientNet-B0": {
        "key": "efficientnet_b0",
        "model_path": MODELS_DIR / "best_model.pth",
        "metrics_path": OUT_DIR / "metrics.json",
        "cm_path": OUT_DIR / "confusion_matrix.png",
    },
    "ResNet-18": {
        "key": "resnet18",
        "model_path": MODELS_DIR / "best_resnet18.pth",
        "metrics_path": OUT_DIR / "metrics_resnet18.json",
        "cm_path": OUT_DIR / "confusion_matrix_resnet18.png",
    },
}

ICDR_LABELS = {
    "0": "0 - No DR",
    "1": "1 - Mild NPDR",
    "2": "2 - Moderate NPDR",
    "3": "3 - Severe NPDR",
    "4": "4 - Proliferative DR",
}

CLASS_INFO = {
    0: {
        "short": "No DR",
        "color": "#10b981",
        "bg": "#ecfdf5",
        "level": "Normal",
        "desc": "Tidak terdeteksi tanda-tanda retinopati diabetik pada citra fundus retina.",
    },
    1: {
        "short": "Mild NPDR",
        "color": "#84cc16",
        "bg": "#f7fee7",
        "level": "Ringan",
        "desc": "Tahap awal NPDR yang umumnya ditandai mikroaneurisma kecil pada pembuluh darah retina.",
    },
    2: {
        "short": "Moderate NPDR",
        "color": "#eab308",
        "bg": "#fefce8",
        "level": "Sedang",
        "desc": "Pembuluh darah retina mulai membengkak atau tersumbat sebagian, melebihi tahap ringan.",
    },
    3: {
        "short": "Severe NPDR",
        "color": "#f97316",
        "bg": "#fff7ed",
        "level": "Berat",
        "desc": "Banyak pembuluh darah tersumbat sehingga sebagian area retina kekurangan aliran darah.",
    },
    4: {
        "short": "Proliferative DR",
        "color": "#ef4444",
        "bg": "#fef2f2",
        "level": "Proliferatif",
        "desc": "PDR: mulai tumbuh pembuluh darah baru yang rapuh dan rentan mengalami perdarahan atau komplikasi lanjut.",
    },
}


def format_class_label(name: str) -> str:
    key = str(name).strip()
    return ICDR_LABELS.get(key, key)


# ==============================================================================
# KONFIGURASI HALAMAN & CUSTOM CSS
# ==============================================================================
st.set_page_config(
    page_title="RetinaVision AI — Klasifikasi DR",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1200px;
}
.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #0e7490 60%, #0284c7 100%);
    color: #ffffff;
    padding: 1.75rem 2rem;
    border-radius: 18px;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 25px -5px rgba(2, 132, 199, 0.25);
}
.hero-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #e0f2fe;
    padding: 0.2rem 0.75rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    margin-bottom: 0.65rem;
}
.hero-title {
    font-size: 2rem;
    font-weight: 800;
    margin: 0;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 0.98rem;
    color: #e0f2fe;
    margin-top: 0.45rem;
    margin-bottom: 0;
}
.ui-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    margin-bottom: 0.9rem;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.45rem;
    font-weight: 750;
    color: #0f172a;
    line-height: 1.25;
}
.kpi-sub {
    font-size: 0.82rem;
    color: #64748b;
    margin-top: 0.25rem;
}
.severity-badge {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    margin-top: 0.3rem;
}
.section-head {
    font-size: 1.05rem;
    font-weight: 700;
    color: inherit;
    margin-bottom: 0.5rem;
    margin-top: 0.25rem;
}
.prob-row {
    margin-bottom: 0.55rem;
}
.prob-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.86rem;
    margin-bottom: 0.2rem;
}
.prob-track {
    width: 100%;
    height: 9px;
    background: #f1f5f9;
    border-radius: 999px;
    overflow: hidden;
}
.prob-fill {
    height: 100%;
    border-radius: 999px;
}
.sidebar-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    font-size: 0.85rem;
    color: #334155;
}
.disclaimer-box {
    background: #fffbeb;
    border-left: 4px solid #f59e0b;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.84rem;
    color: #78350f;
    margin-bottom: 1rem;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 0.25rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 0.55rem 1.1rem;
    font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# FUNGSI LOAD MODEL & METRIK
# ==============================================================================
def _get_qwk(metrics: dict) -> float:
    if not metrics:
        return 0.0
    val = metrics.get("qwk")
    if val is None:
        val = metrics.get("quadratic_weighted_kappa", 0.0)
    return float(val or 0.0)


def _get_val_size(metrics: dict):
    if not metrics:
        return "-"
    return metrics.get("val_size", metrics.get("validation_size", "-"))


def _get_train_size(metrics: dict):
    if not metrics:
        return "-"
    if "train_size" in metrics:
        return metrics["train_size"]
    total = metrics.get("total_images_used")
    val = metrics.get("val_size", metrics.get("validation_size"))
    if isinstance(total, int) and isinstance(val, int):
        return total - val
    return "-"


def _get_total_images(metrics: dict):
    if not metrics:
        return "-"
    if "total_images_used" in metrics:
        return metrics["total_images_used"]
    tr = metrics.get("train_size")
    va = metrics.get("val_size", metrics.get("validation_size"))
    if isinstance(tr, int) and isinstance(va, int):
        return tr + va
    return "-"


@st.cache_resource
def load_model(model_label: str, cache_bust: str = ""):
    del cache_bust
    cfg = MODEL_CONFIGS[model_label]
    path = cfg["model_path"]
    if not path.exists():
        return None, None

    ckpt = torch.load(path, map_location=DEVICE)
    if isinstance(ckpt, dict):
        state_dict = (
            ckpt.get("state_dict")
            or ckpt.get("model_state_dict")
            or ckpt
        )
        names = ckpt.get("class_names") or DEFAULT_CLASS_NAMES
    else:
        state_dict = ckpt
        names = DEFAULT_CLASS_NAMES

    if isinstance(state_dict, dict) and any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    if cfg["key"] == "efficientnet_b0":
        num_classes = (
            state_dict["classifier.1.weight"].shape[0]
            if isinstance(state_dict, dict) and "classifier.1.weight" in state_dict
            else len(names)
        )
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        num_classes = (
            state_dict["fc.weight"].shape[0]
            if isinstance(state_dict, dict) and "fc.weight" in state_dict
            else len(names)
        )
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    names = list(names)[:num_classes]
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE).eval()
    return model, names


def get_target_layer(model, model_label: str):
    if MODEL_CONFIGS[model_label]["key"] == "efficientnet_b0":
        return model.features[-1]
    return model.layer4[-1]


def load_metrics(model_label: str):
    path = MODEL_CONFIGS[model_label]["metrics_path"]
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


available_labels = [
    label for label, cfg in MODEL_CONFIGS.items() if cfg["model_path"].exists()
]
all_metrics = {label: load_metrics(label) for label in MODEL_CONFIGS}

# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("### 👁️ RetinaVision AI")
    st.caption("Klasifikasi Tingkat Keparahan Diabetic Retinopathy")
    st.divider()

    selected_model = st.selectbox(
        "Pilih Model Prediksi",
        options=available_labels if available_labels else list(MODEL_CONFIGS.keys()),
        index=0,
    )

    ckpt_path = MODEL_CONFIGS[selected_model]["model_path"]
    cache_bust = str(ckpt_path.stat().st_mtime) if ckpt_path.exists() else ""
    model, names = load_model(selected_model, cache_bust=cache_bust)
    active_metrics = all_metrics.get(selected_model)

    display_names = names if names else DEFAULT_CLASS_NAMES
    display_labels = [format_class_label(n) for n in display_names]
    status_text = "🟢 Model Siap" if model is not None else "🔴 Model Belum Ada"
    device_label = "GPU (CUDA)" if DEVICE.type == "cuda" else "CPU"
    total_img = _get_total_images(active_metrics)
    train_img = _get_train_size(active_metrics)
    val_img = _get_val_size(active_metrics)

    st.markdown(
        f'<div class="sidebar-box">'
        f'<b>Status Sistem:</b> {status_text}<br>'
        f'<b>Arsitektur Aktif:</b> {selected_model}<br>'
        f'<b>Komputasi:</b> {device_label}<br>'
        f'<b>Jumlah Kelas:</b> {len(display_names)} Kategori DR (ICDR)<br>'
        f'<b>Dataset Stratified:</b> {total_img} citra (Train: {train_img} · Val: {val_img})'
        f'</div>',
        unsafe_allow_html=True,
    )

    if active_metrics:
        st.markdown(f"**Metrik {selected_model}**")
        s1, s2 = st.columns(2)
        s1.metric("Accuracy", f"{active_metrics.get('accuracy', 0) * 100:.1f}%")
        s2.metric("QWK", f"{_get_qwk(active_metrics):.3f}")
        s3, s4 = st.columns(2)
        s3.metric("Macro-F1", f"{active_metrics.get('macro_f1', 0):.3f}")
        s4.metric("Val Size", f"{val_img}")
        st.divider()

    st.markdown(
        '<div class="sidebar-box">'
        '<b>Catatan Akademik</b><br>'
        'Dibuat untuk UAP Pembelajaran Mesin. Hasil prediksi bersifat eksperimental dan bukan pengganti diagnosis dokter spesialis mata.'
        '</div>',
        unsafe_allow_html=True,
    )

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.markdown(
    '<div class="hero-card">'
    '<div class="hero-pill">DEEP LEARNING · EFFICIENTNET-B0 vs RESNET-18 · GRAD-CAM</div>'
    '<h1 class="hero-title">RetinaVision AI</h1>'
    '<p class="hero-subtitle">Sistem klasifikasi tingkat keparahan <b>Diabetic Retinopathy</b> (5 kelas standar ICDR) berbasis citra fundus retina dengan perbandingan dua arsitektur Deep Learning dan visualisasi Grad-CAM.</p>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="disclaimer-box">'
    '<b>Peringatan:</b> Prototipe akademik ini <b>bukan alat diagnosis medis</b>. Skor probabilitas model bukan kepastian klinis. Konsultasikan hasil pemeriksaan mata kepada tenaga kesehatan profesional.'
    '</div>',
    unsafe_allow_html=True,
)

if model is None:
    st.error("Model belum tersedia. Pastikan `models/best_model.pth` dan `models/best_resnet18.pth` sudah ada.")
    st.stop()

# ==============================================================================
# TAB NAVIGASI UTAMA
# ==============================================================================
tab_analyze, tab_eval, tab_info = st.tabs(
    ["🔬 Analisis Citra Retina", "📊 Perbandingan & Evaluasi Model", "📚 Panduan 5 Kategori DR"]
)

# ------------------------------------------------------------------------------
# TAB 1: ANALISIS CITRA RETINA
# ------------------------------------------------------------------------------
with tab_analyze:
    st.markdown('<div class="section-head">Unggah Foto Fundus Retina</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Pilih file gambar retina (JPG, JPEG, atau PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if not uploaded:
        st.markdown(
            '<div class="ui-card" style="text-align:center; padding: 2.2rem 1.5rem; border-style: dashed; border-color: #94a3b8; background: #f8fafc;">'
            '<div style="font-size: 2.2rem; margin-bottom: 0.4rem;">📷</div>'
            '<div style="font-weight: 700; font-size: 1.05rem; color: #0f172a;">Belum ada citra retina yang diunggah</div>'
            f'<div style="color: #64748b; font-size: 0.9rem; margin-top: 0.25rem;">Tarik &amp; lepas file JPG/PNG ke kotak di atas untuk dianalisis dengan <b>{selected_model}</b>.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        image = Image.open(uploaded).convert("RGB")
        x = eval_transform()(image).unsqueeze(0).to(DEVICE)

        with st.spinner(f"Menganalisis citra retina dengan {selected_model}..."):
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()

        pred = int(probs.argmax())
        pred_label = display_labels[pred]
        conf = float(probs[pred] * 100)
        info = CLASS_INFO.get(
            pred,
            {"color": "#0284c7", "bg": "#f0f9ff", "level": "Terdeteksi", "desc": "-"},
        )

        k1, k2, k3 = st.columns([1.4, 1, 1])
        with k1:
            st.markdown(
                f'<div class="ui-card" style="border-top: 4px solid {info["color"]};">'
                f'<div class="kpi-label">Kelas Terprediksi</div>'
                f'<div class="kpi-value">{pred_label}</div>'
                f'<div class="kpi-sub">Arsitektur: {selected_model}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                '<div class="ui-card" style="border-top: 4px solid #0284c7;">'
                '<div class="kpi-label">Skor Probabilitas Model</div>'
                f'<div class="kpi-value">{conf:.1f}%</div>'
                '<div class="kpi-sub">Bukan kepastian diagnosis klinis</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f'<div class="ui-card" style="border-top: 4px solid {info["color"]};">'
                f'<div class="kpi-label">Tingkat Keparahan</div>'
                f'<div class="severity-badge" style="color: {info["color"]}; background: {info["bg"]}; border: 1px solid {info["color"]}40;">{info["level"]}</div>'
                f'<div class="kpi-sub">Standar ICDR (5 kelas)</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            f'<div class="ui-card" style="background: {info["bg"]}; border-color: {info["color"]}40;">'
            f'<b style="color:{info["color"]};">Interpretasi Singkat — {pred_label}</b><br>'
            f'<span style="color:#1e293b; font-size:0.92rem;">{info["desc"]}</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        col_img, col_cam = st.columns(2, gap="medium")
        with col_img:
            st.markdown('<div class="section-head">🖼️ Citra Fundus Asli</div>', unsafe_allow_html=True)
            st.image(image, width="stretch")
            st.caption(f"File: {uploaded.name} · Ukuran: {image.size[0]}×{image.size[1]} px")

        with col_cam:
            st.markdown('<div class="section-head">🔥 Visualisasi Grad-CAM</div>', unsafe_allow_html=True)
            try:
                target_layer = get_target_layer(model, selected_model)
                cam = GradCAM(model, target_layer).generate(x, pred)
                overlay = overlay_heatmap(image, cam)
                st.image(overlay, width="stretch")
                st.caption("Area berwarna hangat menunjukkan fokus utama perhatian model (bukan penanda pasti lesi medis).")
            except Exception as e:
                st.info(f"Grad-CAM gagal dibuat: {e}")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-head">📈 Distribusi Probabilitas 5 Kelas</div>', unsafe_allow_html=True)

        prob_col, chart_col = st.columns([1.2, 1], gap="medium")
        with prob_col:
            bars_html = ['<div class="ui-card">']
            for idx, label in enumerate(display_labels):
                pct = float(probs[idx] * 100)
                c_info = CLASS_INFO.get(idx, {"color": "#0284c7"})
                bar_color = c_info["color"] if idx == pred else "#94a3b8"
                weight = "700" if idx == pred else "500"
                label_color = "#0f172a" if idx == pred else "#475569"
                bars_html.append(
                    '<div class="prob-row">'
                    '<div class="prob-header">'
                    f'<span style="font-weight:{weight}; color:{label_color};">{label}</span>'
                    f'<span style="font-weight:{weight}; color:{label_color};">{pct:.2f}%</span>'
                    '</div>'
                    '<div class="prob-track">'
                    f'<div class="prob-fill" style="width:{max(pct, 0.8):.2f}%; background:{bar_color};"></div>'
                    '</div>'
                    '</div>'
                )
            bars_html.append('</div>')
            st.markdown("".join(bars_html), unsafe_allow_html=True)

        with chart_col:
            df_probs = pd.DataFrame(
                {"Probabilitas (%)": [round(float(p * 100), 2) for p in probs]},
                index=display_labels,
            )
            st.bar_chart(df_probs, width="stretch", height=295)

# ------------------------------------------------------------------------------
# TAB 2: PERBANDINGAN & EVALUASI MODEL
# ------------------------------------------------------------------------------
with tab_eval:
    st.markdown('<div class="section-head">⚖️ Perbandingan Performa Model (Split Validasi Sama)</div>', unsafe_allow_html=True)
    comp_rows = []
    chart_data = {}
    for label, m in all_metrics.items():
        if m:
            report = m.get("classification_report", {})
            weighted_f1 = report.get("weighted avg", {}).get("f1-score", 0.0)
            qwk_val = _get_qwk(m)
            comp_rows.append(
                {
                    "Model": label,
                    "Accuracy (%)": round(m.get("accuracy", 0) * 100, 2),
                    "QWK (Kappa)": round(qwk_val, 4),
                    "Macro-F1": round(m.get("macro_f1", 0), 4),
                    "Weighted-F1": round(weighted_f1, 4),
                    "Balanced Acc. (%)": round(m.get("balanced_accuracy", 0) * 100, 2),
                    "Total Citra": _get_total_images(m),
                    "Train Size": _get_train_size(m),
                    "Val Size": _get_val_size(m),
                }
            )
            chart_data[label] = {
                "Accuracy": m.get("accuracy", 0),
                "QWK": qwk_val,
                "Macro-F1": m.get("macro_f1", 0),
                "Weighted-F1": weighted_f1,
                "Balanced Acc.": m.get("balanced_accuracy", 0),
            }

    if comp_rows:
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
        if len(chart_data) > 1:
            st.bar_chart(
                pd.DataFrame(chart_data),
                width="stretch",
                height=280,
                stack=False,
            )
        st.caption(
            "Catatan analisis: Dataset mentah tidak disertakan di repository; bobot model sudah dilatih pada split stratified (80% train / 20% val) di Google Colab."
        )
    else:
        st.info("Belum ada file metrik (`outputs/metrics.json` atau `outputs/metrics_resnet18.json`).")

    st.divider()

    eval_choice = st.radio(
        "Lihat detail evaluasi model:",
        options=[k for k, v in all_metrics.items() if v is not None] or list(MODEL_CONFIGS.keys()),
        horizontal=True,
    )
    m_detail = all_metrics.get(eval_choice)
    cm_path = MODEL_CONFIGS[eval_choice]["cm_path"]

    if m_detail:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{m_detail.get('accuracy', 0) * 100:.2f}%")
        m2.metric("QWK (Kappa)", f"{_get_qwk(m_detail):.4f}")
        m3.metric("Macro-F1", f"{m_detail.get('macro_f1', 0):.4f}")
        m4.metric("Balanced Acc.", f"{m_detail.get('balanced_accuracy', 0) * 100:.2f}%")

        d1, d2, d3 = st.columns(3)
        d1.caption(f"Total Citra Stratified: **{_get_total_images(m_detail)}**")
        d2.caption(f"Data Train (80%): **{_get_train_size(m_detail)}**")
        d3.caption(f"Data Validasi (20%): **{_get_val_size(m_detail)}**")

        st.markdown("<br>", unsafe_allow_html=True)
        ev_left, ev_right = st.columns([1.15, 1], gap="medium")

        with ev_left:
            st.markdown(f'<div class="section-head">📋 Laporan Klasifikasi — {eval_choice}</div>', unsafe_allow_html=True)
            report = m_detail.get("classification_report", {})
            rows = []
            for cname in m_detail.get("classes", DEFAULT_CLASS_NAMES):
                item = report.get(cname)
                if item:
                    rows.append(
                        {
                            "Kelas": format_class_label(cname),
                            "Precision": round(item["precision"], 3),
                            "Recall": round(item["recall"], 3),
                            "F1-Score": round(item["f1-score"], 3),
                            "Data Val": int(item["support"]),
                        }
                    )
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        with ev_right:
            st.markdown(f'<div class="section-head">🧩 Confusion Matrix — {eval_choice}</div>', unsafe_allow_html=True)
            if cm_path.exists():
                st.image(str(cm_path), width="stretch")
            else:
                st.info(f"Gambar `{cm_path.name}` belum tersedia.")

        history = m_detail.get("history", [])
        if history:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f'<div class="section-head">📈 Progres Training per Epoch — {eval_choice}</div>', unsafe_allow_html=True)
            df_hist = pd.DataFrame(history).copy()
            if "qwk" not in df_hist.columns and "quadratic_weighted_kappa" in df_hist.columns:
                df_hist["qwk"] = df_hist["quadratic_weighted_kappa"]
            df_hist = df_hist.set_index("epoch")
            h1, h2 = st.columns(2)
            with h1:
                st.caption("Validation Accuracy & QWK")
                cols_metric = [c for c in ["accuracy", "qwk"] if c in df_hist.columns]
                st.line_chart(df_hist[cols_metric], width="stretch")
            with h2:
                st.caption("Training Loss")
                if "train_loss" in df_hist.columns:
                    st.line_chart(df_hist[["train_loss"]], width="stretch")

# ------------------------------------------------------------------------------
# TAB 3: PANDUAN 5 KATEGORI DR
# ------------------------------------------------------------------------------
with tab_info:
    st.markdown('<div class="section-head">Klasifikasi 5 Tingkat Keparahan Diabetic Retinopathy (ICDR)</div>', unsafe_allow_html=True)
    st.caption("Kategori ini mengikuti standar 5 kelas yang digunakan dalam pelatihan model RetinaVision AI.")

    cols = st.columns(2)
    for i, cname in enumerate(display_names):
        c_info = CLASS_INFO.get(
            i, {"color": "#0284c7", "bg": "#f0f9ff", "level": "-", "desc": "-"}
        )
        label_text = format_class_label(cname)
        with cols[i % 2]:
            st.markdown(
                f'<div class="ui-card" style="border-left: 5px solid {c_info["color"]};">'
                f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                f'<span style="font-weight:750; font-size:0.98rem; color:#0f172a;">{label_text}</span>'
                f'<span class="severity-badge" style="color:{c_info["color"]}; background:{c_info["bg"]}; margin-top:0; font-size:0.74rem;">{c_info["level"]}</span>'
                f'</div>'
                f'<div style="color:#475569; font-size:0.86rem; margin-top:0.4rem;">{c_info["desc"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )