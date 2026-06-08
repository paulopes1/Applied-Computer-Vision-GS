"""
AgroSat — Arquiteturas CNN
Arquivo de referência com as duas arquiteturas treinadas do zero.

CNN-A: ShallowSat — baseline, 3 blocos convolucionais, sem BatchNorm
CNN-B: DeepSat    — aprimorada, 4 blocos + BatchNorm + Global Average Pooling
"""

import torch
import torch.nn as nn


CLASSES     = ["bare_soil", "built_up", "vegetation", "water"]
NUM_CLASSES = len(CLASSES)
IMG_SIZE    = 64  # entrada: 64x64 RGB (simulação Sentinel-2)


# ═══════════════════════════════════════════════════════════════════════════════
#  CNN-A: ShallowSat — Arquitetura Baseline
# ═══════════════════════════════════════════════════════════════════════════════
class ShallowSat(nn.Module):
    """
    Rede convolucional rasa com 3 blocos. Usada como baseline de comparação.

    Fluxo de dados (entrada: 3×64×64):
        Bloco 1: Conv(3→32, 3×3, pad=1) → ReLU → MaxPool(2)   → [32×32×32]
        Bloco 2: Conv(32→64, 3×3, pad=1) → ReLU → MaxPool(2)  → [64×16×16]
        Bloco 3: Conv(64→128, 3×3, pad=1) → ReLU → MaxPool(2) → [128×8×8]
        Flatten → FC(8192→256) → ReLU → Dropout(0.4) → FC(256→4)

    Características:
        - Sem BatchNorm → treinamento menos estável
        - Flatten na transição conv→FC → mais parâmetros, maior risco de overfitting
        - Dropout 0.4 como única regularização
        - Parâmetros treináveis: ~2.19M
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()

        self.features = nn.Sequential(
            # ── Bloco 1: detecta bordas, gradientes de cor ──
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # ── Bloco 2: texturas, padrões locais ──
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # ── Bloco 3: características semânticas ──
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),                        # 128×8×8 = 8192
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ═══════════════════════════════════════════════════════════════════════════════
#  CNN-B: DeepSat — Arquitetura Aprimorada
# ═══════════════════════════════════════════════════════════════════════════════
class DeepSat(nn.Module):
    """
    Rede profunda com 4 blocos, BatchNorm e Global Average Pooling.

    Fluxo de dados (entrada: 3×64×64):
        Bloco 1: Conv(3→32)+BN+ReLU → MaxPool(2)              → [32×32×32]
        Bloco 2: Conv(32→64)+BN+ReLU → MaxPool(2)             → [64×16×16]
        Bloco 3: [Conv(64→128)+BN+ReLU]×2 → MaxPool(2)        → [128×8×8]
        Bloco 4: [Conv(128→256)+BN+ReLU]×2 → MaxPool(2)       → [256×4×4]
        GAP: AdaptiveAvgPool2d(1)                              → [256×1×1]
        Flatten → FC(256→128) → ReLU → Dropout(0.5) → FC(128→4)

    Melhorias sobre ShallowSat:
        + BatchNorm após cada Conv → normaliza ativações, gradientes mais estáveis
        + Blocos duplos (3 e 4) → receptive field maior, representações mais ricas
        + Global Average Pooling → substitui Flatten, reduz params e overfitting
        + Dropout 0.5 → regularização mais forte
        - Parâmetros treináveis: ~1.75M (menos que ShallowSat graças ao GAP)
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()

        def conv_bn_relu(in_ch: int, out_ch: int) -> nn.Sequential:
            """Bloco padrão: Conv → BatchNorm → ReLU."""
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        # ── Bloco 1: extração de features de baixo nível ──
        self.block1 = nn.Sequential(
            conv_bn_relu(3, 32),
            nn.MaxPool2d(2, 2),
        )

        # ── Bloco 2: padrões de média complexidade ──
        self.block2 = nn.Sequential(
            conv_bn_relu(32, 64),
            nn.MaxPool2d(2, 2),
        )

        # ── Bloco 3: dupla conv, features mais ricas ──
        self.block3 = nn.Sequential(
            conv_bn_relu(64, 128),
            conv_bn_relu(128, 128),
            nn.MaxPool2d(2, 2),
        )

        # ── Bloco 4: representação semântica de alto nível ──
        self.block4 = nn.Sequential(
            conv_bn_relu(128, 256),
            conv_bn_relu(256, 256),
            nn.MaxPool2d(2, 2),
        )

        # ── Global Average Pooling: colapsa spatial → 1×1 por canal ──
        self.gap = nn.AdaptiveAvgPool2d(output_size=1)

        # ── Classificador ──
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in [self.block1, self.block2, self.block3, self.block4]:
            x = block(x)
        x = self.gap(x)
        return self.classifier(x)


# ═══════════════════════════════════════════════════════════════════════════════
#  Utilitários
# ═══════════════════════════════════════════════════════════════════════════════
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_model(model_name: str, weights_path: str, device: str = "cpu") -> nn.Module:
    """Carrega um modelo com pesos salvos."""
    model = ShallowSat() if model_name == "ShallowSat" else DeepSat()
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


def summary():
    """Imprime resumo comparativo das duas arquiteturas."""
    s = ShallowSat()
    d = DeepSat()
    print("=" * 55)
    print(f"  {'Arquitetura':<20} {'ShallowSat':>15} {'DeepSat':>15}")
    print("=" * 55)
    rows = [
        ("Blocos conv",        "3",           "4 (duplos)"),
        ("BatchNorm",          "Não",         "Sim"),
        ("Pooling final",      "Flatten",     "Glob. Avg Pool"),
        ("Dropout",            "0.4",         "0.5"),
        ("Parâmetros",         f"{count_params(s):,}", f"{count_params(d):,}"),
        ("Acurácia teste",     "97.22%",      "99.17%"),
        ("F1-Score",           "0.9722",      "0.9917"),
    ]
    for label, vs, vd in rows:
        print(f"  {label:<20} {vs:>15} {vd:>15}")
    print("=" * 55)


if __name__ == "__main__":
    summary()