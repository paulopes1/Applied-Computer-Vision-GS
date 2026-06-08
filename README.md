# 🛰️ AgroSat — Classificação de Cobertura do Solo por Sensoriamento Remoto

> **Global Solution 2026 — Visão Computacional Aplicada à Indústria Espacial**  
> Disciplina: Big Data Architecture & Data Integration (BDDI) — FIAP

---

## 🌍 Sobre o Projeto

O **AgroSat** é uma plataforma de monitoramento agrícola baseada em **Visão Computacional** e **Redes Neurais Convolucionais** treinadas do zero, inspirada no pipeline de classificação de imagens satelitais do **Sentinel-2 (ESA/Copernicus)**.

O sistema classifica imagens em **4 classes de uso e cobertura do solo**:

| Classe | Descrição | Aplicação Real |
|--------|-----------|---------------|
| 🌿 `vegetation` | Vegetação densa | Monitoramento NDVI, detecção de desmatamento |
| 🟤 `bare_soil` | Solo exposto | Detecção de secas, áreas degradadas |
| 💧 `water` | Corpos d'água | Gestão hídrica, monitoramento de reservatórios |
| 🏙️ `built_up` | Área construída | Expansão urbana, impermeabilização do solo |

**Conexão com a Indústria Espacial:** Em produção, o AgroSat processaria tiles de 10m/pixel do Sentinel-2 para classificação em escala regional, apoiando o **ODS 2 — Fome Zero e Agricultura Sustentável**.

---

## 🧠 Arquiteturas CNN

### CNN-A: ShallowSat (Baseline)
```
Input(3×64×64)
  → Conv(3→32, 3×3) → ReLU → MaxPool(2)    [32×32×32]
  → Conv(32→64, 3×3) → ReLU → MaxPool(2)   [64×16×16]
  → Conv(64→128, 3×3) → ReLU → MaxPool(2)  [128×8×8]
  → Flatten → FC(8192→256) → Dropout(0.4)
  → FC(256→4)
Parâmetros: 2.19M
```

### CNN-B: DeepSat (Aprimorado)
```
Input(3×64×64)
  → Block1: Conv(3→32)+BN+ReLU + MaxPool(2)          [32×32×32]
  → Block2: Conv(32→64)+BN+ReLU + MaxPool(2)         [64×16×16]
  → Block3: [Conv(64→128)+BN+ReLU]×2 + MaxPool(2)   [128×8×8]
  → Block4: [Conv(128→256)+BN+ReLU]×2 + MaxPool(2)  [256×4×4]
  → Global Average Pooling                            [256×1×1]
  → FC(256→128) → Dropout(0.5) → FC(128→4)
Parâmetros: 3.20M
```

**Diferenças chave:**  
- `BatchNorm` após cada convolução → gradientes mais estáveis  
- Blocos duplos de conv → features mais ricas  
- `Global Average Pooling` → menos overfitting que Flatten  

---

## 📊 Resultados

| Modelo | Acurácia Teste | F1-Score | Params |
|--------|---------------|----------|--------|
| ShallowSat | **98.06%** | 0.9805 | 2.19M |
| DeepSat | **99.72%** | 0.9972 | 3.20M |

✅ **Ambos superam a meta de 88%** de acurácia no conjunto de teste.

---

## 📁 Estrutura do Repositório

```
agrosat-cv/
├── data/
│   ├── train/          # 1680 imagens (420/classe)
│   ├── val/            # 360 imagens (90/classe)
│   └── test/           # 360 imagens (90/classe)
│       ├── bare_soil/
│       ├── built_up/
│       ├── vegetation/
│       └── water/
├── models/
│   ├── ShallowSat_best.pth   # Pesos do melhor ShallowSat
│   └── DeepSat_best.pth      # Pesos do melhor DeepSat
├── notebooks/
│   └── AgroSat_CNN_Training.ipynb   # Notebook completo
├── scripts/
│   ├── generate_dataset.py   # Geração do dataset sintético
│   └── train.py              # Loop de treinamento completo
├── results/
│   ├── training_curves.png   # Curvas de loss e acurácia
│   ├── cm_ShallowSat.png     # Matriz de confusão ShallowSat
│   ├── cm_DeepSat.png        # Matriz de confusão DeepSat
│   ├── model_comparison.png  # Comparação de métricas
│   ├── histories.json        # Histórico de treino serializado
│   └── results.json          # Métricas finais serializadas
├── app/
│   └── demo_app.py           # Aplicação Streamlit de demonstração
├── requirements.txt
└── README.md
```

---

## 🚀 Como Executar

### 1. Instalar dependências
```bash
pip install -r requirements.txt
```

### 2. Gerar o Dataset
```bash
python3 scripts/generate_dataset.py
```
> Gera 2400 imagens sintéticas Sentinel-like (600 por classe), divididas em 70/15/15.

### 3. Treinar os Modelos
```bash
python3 scripts/train.py
```
> Treina ShallowSat e DeepSat por 40 épocas. Salva pesos, histórico e todos os gráficos em `results/`.

### 4. Executar o Notebook (interativo)
```bash
jupyter lab notebooks/AgroSat_CNN_Training.ipynb
```

### 5. Rodar a Aplicação de Demonstração
```bash
streamlit run app/demo_app.py
```
> Abre em `http://localhost:8501`. Faça upload de imagens ou use amostras do dataset para classificar.

---

## 📐 Dataset

- **Origem:** Sintético — gerado proceduralmente simulando características espectrais do Sentinel-2 (bandas B2/B3/B4)
- **Resolução:** 64×64 pixels RGB
- **Total:** 2.400 imagens | 4 classes | 600 imagens/classe
- **Divisão:** 70% treino (420/cls) | 15% validação (90/cls) | 15% teste (90/cls)
- **Balanceamento:** Perfeitamente balanceado (distribuição uniforme)
- **Augmentation (treino):** RandomHorizontalFlip, RandomVerticalFlip, RandomRotation(±15°), ColorJitter(bri=0.2, con=0.2, sat=0.15)
- **Normalização:** ImageNet stats (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])

---

## 🔧 Configurações de Treinamento

| Parâmetro | Valor |
|-----------|-------|
| Épocas | 40 |
| Batch Size | 32 |
| Learning Rate | 1e-3 |
| Otimizador | Adam (weight_decay=1e-4) |
| Scheduler | CosineAnnealingLR |
| Critério | CrossEntropyLoss |
| Regularização | Dropout + L2 (weight_decay) |

---

## 👥 Integrantes do Grupo

| Nome | RM |
|------|-----|
| Paulo Lopes| RM 551137 |
| Gustavo Melo | RM 98809 |
| Lucas Bandeira | RM 98640 |
| Carlos Ganzerli| RM 99840 |

---

## 📚 Referências

- Sentinel-2 User Handbook, ESA/Copernicus (2023)
- LeCun, Y. et al. — Gradient-based learning applied to document recognition (1998)
- Ioffe, S. & Szegedy, C. — Batch Normalization (ICML 2015)
- Lin, M. et al. — Network in Network / Global Average Pooling (ICLR 2014)
- PyTorch Documentation: https://pytorch.org/docs/
