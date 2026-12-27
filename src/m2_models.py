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


# Small MobileNetV2 for 64x64 image classification
class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size,
                stride, padding, groups=groups, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()

        hidden_channels = int(in_channels * expand_ratio)
        layers = []

        if expand_ratio != 1:
            layers.append(
                ConvBNReLU(in_channels, hidden_channels, kernel_size=1)
            )

        layers.extend([
            ConvBNReLU(
                hidden_channels,
                hidden_channels,
                stride=stride,
                groups=hidden_channels,
            ),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])

        self.block = nn.Sequential(*layers)
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x):
        if self.use_residual:
            return x + self.block(x)
        return self.block(x)


class SmallMobileNetV2(nn.Module):
    def __init__(self, num_classes=10, width_mult=0.5, dropout=0.2):
        super().__init__()

        def channels(c):
            return max(8, int(c * width_mult))

        self.stem = ConvBNReLU(3, channels(32), stride=1)

        settings = [
            # expand_ratio, output_channels, repeats, first_stride
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 2, 2),
            (6, 64, 2, 2),
            (6, 96, 1, 1),
        ]

        layers = []
        in_channels = channels(32)

        for expand_ratio, c, repeats, first_stride in settings:
            out_channels = channels(c)

            for i in range(repeats):
                stride = first_stride if i == 0 else 1
                layers.append(
                    InvertedResidual(
                        in_channels,
                        out_channels,
                        stride,
                        expand_ratio,
                    )
                )
                in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.head = ConvBNReLU(in_channels, channels(1280), kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels(1280), num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.head(x)
        x = x.mean(dim=(2, 3))
        x = self.dropout(x)
        return self.classifier(x)


@register("mobilenet_v2_small")
def _mobilenet_v2_small(cfg):
    return SmallMobileNetV2(
        num_classes=cfg.get("num_classes", 10),
        width_mult=cfg.get("width_mult", 0.5),
        dropout=cfg.get("dropout", 0.2),
    )


class SmallViT(nn.Module):
    """ViT from scratch: patches, class token, learned positions, encoder."""

    def __init__(self, patch=8, dim=192, depth=6, heads=3, mlp_ratio=4,
                 dropout=0.1, num_classes=10, image_size=64):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        n = (image_size // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * mlp_ratio, dropout, activation="gelu",
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(
            layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        h = self.patch_embed((x - 0.5) / 0.5)    # (N, dim, 8, 8)
        h = h.flatten(2).transpose(1, 2)         # (N, 64, dim)
        h = torch.cat([self.cls.expand(len(x), -1, -1), h], dim=1)
        h = self.encoder(h + self.pos)
        return self.fc(self.norm(h[:, 0]))       # class token only


@register("vit_small")
def _vit_small(cfg):
    keys = ("patch", "dim", "depth", "heads", "mlp_ratio", "dropout",
            "num_classes")
    return SmallViT(**{k: cfg[k] for k in keys if k in cfg})
