"""Model registry for Milestone 2. Build any classifier from a config dict.

To add a model (EfficientNet, ViT, ...), write a builder and decorate it
with @register("name"). Builders receive the `model` section of the config.
All models take float images in [0, 1], shape (N, 3, 64, 64).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from classification_models import FineTunedClassifier, SupervisedBaseline
from vae import VAE

MODELS = {}


def register(name):
    def wrap(fn):
        MODELS[name] = fn
        return fn
    return wrap


class BasicBlock(nn.Module):
    """Two 3x3 convolutions plus a skip connection."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = nn.Identity()
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.skip(x))


class SmallResNet(nn.Module):
    """3x3 stem, four stages (size halves, channels double), GAP, linear."""

    def __init__(self, width=32, blocks=2, num_classes=10, dropout=0.0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        layers, cin = [], width
        for stage in range(4):
            cout = width * 2 ** stage
            for b in range(blocks):
                stride = 2 if (stage > 0 and b == 0) else 1
                layers.append(BasicBlock(cin, cout, stride))
                cin = cout
        self.stages = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        h = self.stages(self.stem(x))
        h = h.mean(dim=(2, 3))
        return self.fc(self.drop(h))


@register("resnet_small")
def _resnet_small(cfg):
    return SmallResNet(
        width=cfg.get("width", 32),
        blocks=cfg.get("blocks", 2),
        num_classes=cfg.get("num_classes", 10),
        dropout=cfg.get("dropout", 0.0),
    )


@register("supervised_baseline")
def _supervised_baseline(cfg):
    return SupervisedBaseline(cfg.get("latent", 256),
                              cfg.get("num_classes", 10))


@register("finetuned_encoder")
def _finetuned_encoder(cfg):
    vae = VAE(cfg.get("latent", 256))
    # cfg["vae_ckpt"] is None when we rebuild the model only to evaluate it
    if cfg.get("vae_ckpt"):
        state = torch.load(cfg["vae_ckpt"], map_location="cpu",
                           weights_only=False)
        vae.load_state_dict(state["model"])
    return FineTunedClassifier(vae, cfg.get("num_classes", 10))


def build_model(cfg):
    name = cfg["name"]
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}', have {sorted(MODELS)}")
    return MODELS[name](cfg)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
