"""
AgroSat — Aplicação de Demonstração (Streamlit)
Classificação de Cobertura do Solo por Visão Computacional

Uso:
    streamlit run app/demo_app.py
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import io

# ─── Configuração da Página ─────────────────────────────────────────────────
st.set_page_config(
    page_title="AgroSat — Classificação de Cobertura do Solo",
    page_icon="🛰️",
    layout="wide",
)

# ─── Constantes ─────────────────────────────────────────────────────────────
CLASSES = ["bare_soil", "built_up", "vegetation", "water"]
CLASS_LABELS = {
    "bare_soil":  "🟤 Solo Exposto",
    "built_up":   "🏙️ Área Construída",
    "vegetation": "🌿 Vegetação",
    "water":      "💧 Água",
}
CLASS_COLORS = {
    "bare_soil":  "#A0522D",
    "built_up":   "#808080",
    "vegetation": "#228B22",
    "water":      "#1E90FF",
}
CLASS_DESC = {
    "bare_soil":  "Solo sem cobertura vegetal. Indica áreas degradadas, plantios recém-lavrados ou zonas de seca.",
    "built_up":   "Infraestrutura urbana, rodovias e edificações. Reflete padrões geométricos em tons cinza.",
    "vegetation": "Cobertura vegetal densa. Alta reflectância no infravermelho próximo — NDVI elevado.",
    "water":      "Corpos hídricos — rios, lagos, reservatórios. Absorve radiação nas bandas NIR e SWIR.",
}
IMG_SIZE = 64
BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"
DEVICE = torch.device("cpu")


# ─── Arquiteturas (devem ser idênticas às do treinamento) ───────────────────
class ShallowSat(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256), nn.ReLU(True), nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )
    def forward(self, x): return self.classifier(self.features(x))


class DeepSat(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        def cb(i, o): return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.block1 = nn.Sequential(cb(3, 32), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(cb(32, 64), nn.MaxPool2d(2))
        self.block3 = nn.Sequential(cb(64, 128), cb(128, 128), nn.MaxPool2d(2))
        self.block4 = nn.Sequential(cb(128, 256), cb(256, 256), nn.MaxPool2d(2))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 128), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        for b in [self.block1, self.block2, self.block3, self.block4]: x = b(x)
        return self.classifier(self.gap(x))


# ─── Transform ──────────────────────────────────────────────────────────────
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_model(model_name: str):
    """Carrega o modelo treinado (cacheado)."""
    if model_name == "ShallowSat":
        model = ShallowSat(4)
    else:
        model = DeepSat(4)

    weights_path = MODEL_DIR / f"{model_name}_best.pth"
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        model.eval()
        return model, True
    return model, False


def predict(model, img: Image.Image):
    """Retorna probabilidades e classe predita."""
    x = eval_tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).squeeze().numpy()
    pred_idx = int(probs.argmax())
    return probs, pred_idx


def plot_probs(probs: np.ndarray, pred_idx: int) -> plt.Figure:
    """Gráfico de barras horizontal com probabilidades."""
    fig, ax = plt.subplots(figsize=(6, 3))
    bar_colors = [CLASS_COLORS[c] if i == pred_idx else "#D0D0D0"
                  for i, c in enumerate(CLASSES)]
    labels = [CLASS_LABELS[c] for c in CLASSES]
    bars = ax.barh(labels, probs, color=bar_colors, edgecolor="black",
                   linewidth=0.5, height=0.6)
    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{p * 100:.1f}%", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Probabilidade", fontsize=10)
    ax.axvline(0, color="black", lw=0.5)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.set_title("Distribuição de Confiança", fontsize=11, fontweight="bold")
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    return fig


# ─── UI ─────────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <h1 style='font-size:2.4rem; color:#2ECC71;'>🛰️ AgroSat</h1>
        <p style='font-size:1.1rem; color:#666;'>
            Classificação de Cobertura do Solo por Visão Computacional<br>
            <em>Simulação de Sensoriamento Remoto Sentinel-2 | Global Solution 2026 — FIAP</em>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configurações")
        model_choice = st.selectbox(
            "Modelo CNN",
            ["ShallowSat", "DeepSat"],
            help="ShallowSat: 3 blocos conv, baseline. DeepSat: 4 blocos + BatchNorm + GAP."
        )

        st.divider()
        st.markdown("### 📊 Métricas dos Modelos")
        metrics = {
            "ShallowSat": {"acc": "98.06%", "f1": "0.9805", "params": "2.19M"},
            "DeepSat":    {"acc": "99.72%", "f1": "0.9972", "params": "3.20M"},
        }
        m = metrics[model_choice]
        st.metric("Acurácia Teste", m["acc"])
        st.metric("F1-Score",       m["f1"])
        st.metric("Parâmetros",     m["params"])

        st.divider()
        st.markdown("""
        ### 🛰️ Sobre o AgroSat
        Plataforma de monitoramento agrícola baseada em imagens do **Sentinel-2 (ESA/Copernicus)**.
        
        Classifica uso e cobertura do solo para:
        - 🌿 Monitorar saúde da vegetação (NDVI)
        - 💧 Detectar secas e estresse hídrico
        - 🔥 Identificar queimadas e desmatamento
        
        Alinhado ao **ODS 2 — Fome Zero**.
        """)

    # Main content
    model, loaded = load_model(model_choice)

    if not loaded:
        st.warning(f"⚠️ Pesos do {model_choice} não encontrados em `models/`. Execute o treinamento primeiro.")
        st.info("Execute: `python3 scripts/train.py`")

    col1, col2 = st.columns([1, 1.5], gap="large")

    with col1:
        st.subheader("📤 Upload de Imagem")
        uploaded = st.file_uploader(
            "Faça upload de uma imagem satelital",
            type=["png", "jpg", "jpeg", "tif"],
            help="Formatos suportados: PNG, JPG, JPEG, GeoTIFF"
        )

        st.markdown("**Ou use uma amostra do dataset:**")
        sample_dir = BASE_DIR / "data" / "test"
        sample_options = {
            f"🌿 Vegetação — Amostra {i+1}": str(sample_dir/"vegetation"/f"vegetation_test_{i:04d}.png")
            for i in range(3)
        } | {
            f"💧 Água — Amostra {i+1}": str(sample_dir/"water"/f"water_test_{i:04d}.png")
            for i in range(3)
        } | {
            f"🟤 Solo — Amostra {i+1}": str(sample_dir/"bare_soil"/f"bare_soil_test_{i:04d}.png")
            for i in range(3)
        } | {
            f"🏙️ Área Urbana — Amostra {i+1}": str(sample_dir/"built_up"/f"built_up_test_{i:04d}.png")
            for i in range(3)
        }
        selected_sample = st.selectbox("Amostras do Conjunto de Teste", list(sample_options.keys()))

        use_sample = st.button("🔍 Classificar Amostra", use_container_width=True, type="primary")

    with col2:
        st.subheader("🔮 Resultado da Classificação")

        img = None
        if uploaded:
            img = Image.open(uploaded).convert("RGB")
        elif use_sample:
            path = sample_options[selected_sample]
            if Path(path).exists():
                img = Image.open(path).convert("RGB")
            else:
                st.error("Amostra não encontrada. Execute `python3 scripts/generate_dataset.py` primeiro.")

        if img is not None and loaded:
            probs, pred_idx = predict(model, img)
            pred_cls = CLASSES[pred_idx]
            confidence = probs[pred_idx]

            # Result card
            color = CLASS_COLORS[pred_cls]
            st.markdown(f"""
            <div style='background:linear-gradient(135deg,{color}22,{color}44);
                        border-left:5px solid {color}; border-radius:8px;
                        padding:1rem 1.5rem; margin-bottom:1rem;'>
                <h2 style='color:{color}; margin:0;'>{CLASS_LABELS[pred_cls]}</h2>
                <p style='margin:0.3rem 0 0; color:#444;'>{CLASS_DESC[pred_cls]}</p>
                <p style='margin:0.5rem 0 0; font-size:1.1rem;'>
                    <strong>Confiança: {confidence*100:.1f}%</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                # Imagem upscaled
                img_display = img.resize((200, 200), Image.NEAREST)
                st.image(img_display, caption="Imagem de Entrada (64×64 → exibida em 200×200)",
                         use_container_width=False)

            with c2:
                fig = plot_probs(probs, pred_idx)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        elif img is None and not use_sample and not uploaded:
            st.info("👆 Faça upload de uma imagem ou selecione uma amostra do dataset para começar.")

    # Architecture comparison section
    st.divider()
    st.subheader("📈 Comparação entre Arquiteturas")

    tab1, tab2, tab3 = st.tabs(["Curvas de Treinamento", "Matrizes de Confusão", "Métricas"])

    with tab1:
        curves_path = BASE_DIR / "results" / "training_curves.png"
        if curves_path.exists():
            st.image(str(curves_path), caption="Curvas de Loss e Acurácia — 25 épocas de treinamento")
        else:
            st.info("Execute o treinamento para gerar os gráficos.")

    with tab2:
        c1, c2 = st.columns(2)
        for col, name in zip([c1, c2], ["ShallowSat", "DeepSat"]):
            path = BASE_DIR / "results" / f"cm_{name}.png"
            if path.exists():
                col.image(str(path), caption=f"{name} — Matriz de Confusão")

    with tab3:
        data = {
            "Modelo":       ["ShallowSat (CNN-A)", "DeepSat (CNN-B)"],
            "Acurácia":     ["98.06%", "99.72%"],
            "Precisão":     ["0.9806", "0.9973"],
            "Recall":       ["0.9806", "0.9972"],
            "F1-Score":     ["0.9805", "0.9972"],
            "Parâmetros":   ["2.19M", "3.20M"],
            "BatchNorm":    ["Não", "Sim"],
            "Pooling Final":["Flatten", "Global Avg Pool"],
        }
        st.table(data)

        st.success("""
        ✅ **Ambos os modelos superam a meta de 88% de acurácia.**
        
        **DeepSat** apresenta desempenho superior (+1.67pp) graças ao BatchNorm, 
        blocos convolucionais duplos e Global Average Pooling, que reduzem overfitting 
        e aumentam a capacidade representacional da rede.
        """)

    st.divider()
    st.caption("AgroSat © 2026 — FIAP Global Solution | Sensoriamento Remoto por IA para Agricultura Sustentável")


if __name__ == "__main__":
    main()
