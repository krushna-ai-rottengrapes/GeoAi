"""VistaFlow's own model: one DINOv3 backbone, one decoder for buildings and one for roads.

    image -> DINOv3 ViT (features from 4 layers, 1/16 of the image size)
          -> simple feature pyramid (1/4, 1/8, 1/16, 1/32)
          -> buildings: UperNet decoder -> 3 maps: building, building edge, distance to edge
          -> roads:     UperNet decoder -> dilated centre (D-LinkNet idea) -> road

Buildings and roads get separate decoders because they are different shapes: buildings are
separate objects (the edge and distance maps help split touching roofs), roads are one long
network (the dilated centre sees far along a road, so it is not broken under a tree).
Training: worker/train.py. Running: models.VistaFlowDinov3.
"""

import torch
import torch.nn.functional as F
from torch import nn

from worker import config


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, dilation: int = 1):
        pad = dilation * (k - 1) // 2
        super().__init__(nn.Conv2d(cin, cout, k, padding=pad, dilation=dilation, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SimplePyramid(nn.Module):
    """Four ViT feature maps, all at 1/16 scale, -> 1/4, 1/8, 1/16 and 1/32 (as in ViTDet)."""

    def __init__(self, dim: int, channels: int):
        super().__init__()
        self.scales = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(dim, dim // 2, 2, 2), nn.GELU(),
                          nn.ConvTranspose2d(dim // 2, dim // 4, 2, 2)),
            nn.ConvTranspose2d(dim, dim // 2, 2, 2),
            nn.Identity(),
            nn.MaxPool2d(2),
        ])
        dims = (dim // 4, dim // 2, dim, dim)
        self.project = nn.ModuleList([ConvBNReLU(d, channels, 1) for d in dims])

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        return [p(s(f)) for f, s, p in zip(feats, self.scales, self.project)]


class UperDecoder(nn.Module):
    """Pyramid pooling on the coarsest level, top-down FPN, all levels fused at 1/4 scale."""

    def __init__(self, channels: int, pool_sizes=(1, 2, 3, 6)):
        super().__init__()
        self.pools = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(s), ConvBNReLU(channels, channels, 1))
            for s in pool_sizes])
        self.ppm_out = ConvBNReLU(channels * (len(pool_sizes) + 1), channels)
        self.smooth = nn.ModuleList([ConvBNReLU(channels, channels) for _ in range(3)])
        self.fuse = ConvBNReLU(channels * 4, channels)

    def forward(self, levels: list[torch.Tensor]) -> torch.Tensor:
        top = levels[-1]
        pooled = [F.interpolate(p(top), size=top.shape[-2:], mode="bilinear", align_corners=False)
                  for p in self.pools]
        outs = [self.ppm_out(torch.cat([top, *pooled], 1))]
        for level, smooth in zip(reversed(levels[:-1]), reversed(self.smooth)):
            up = F.interpolate(outs[0], size=level.shape[-2:], mode="bilinear", align_corners=False)
            outs.insert(0, smooth(level + up))
        size = outs[0].shape[-2:]
        outs = [outs[0], *(F.interpolate(o, size=size, mode="bilinear", align_corners=False)
                           for o in outs[1:])]
        return self.fuse(torch.cat(outs, 1))


class DilatedCentre(nn.Module):
    """D-LinkNet's centre: dilated convolutions 1, 2, 4, 8 in a chain, all outputs summed."""

    def __init__(self, channels: int, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.convs = nn.ModuleList([ConvBNReLU(channels, channels, 3, d) for d in dilations])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, step = x, x
        for conv in self.convs:
            step = conv(step)
            out = out + step
        return out


class Dinov3SegNet(nn.Module):
    """Output: {"building": (B, 3, H, W) logits [building, edge, distance], "roads": (B, 1, H, W)}.

    The distance channel is trained through tanh, so tanh(logit) is the signed distance to the
    nearest building edge, scaled to -1..1.
    """

    def __init__(self, backbone: nn.Module, layers: tuple[int, ...], channels: int = 256,
                 freeze_backbone: bool = True):
        super().__init__()
        self.backbone, self.layers = backbone, tuple(layers)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad = False
        cfg = backbone.config
        self.patch = cfg.patch_size
        self.skip = 1 + getattr(cfg, "num_register_tokens", 0)  # class token + register tokens
        self.pyramid = SimplePyramid(cfg.hidden_size, channels)
        self.building_decoder = UperDecoder(channels)
        self.building_out = nn.Conv2d(channels, 3, 1)
        self.road_decoder = UperDecoder(channels)
        self.road_centre = DilatedCentre(channels)
        self.road_out = nn.Conv2d(channels, 1, 1)

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        b, _, h, w = x.shape
        if h % self.patch or w % self.patch:
            raise ValueError(f"Input {h}x{w} must be a multiple of the patch size {self.patch}")
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            hidden = self.backbone(pixel_values=x, output_hidden_states=True).hidden_states
        gh, gw = h // self.patch, w // self.patch
        return [hidden[i][:, self.skip:].transpose(1, 2).reshape(b, -1, gh, gw)
                for i in self.layers]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        levels = self.pyramid(self.features(x))
        size = x.shape[-2:]
        up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=False)  # noqa: E731
        building = self.building_out(self.building_decoder(levels))
        road = self.road_out(self.road_centre(self.road_decoder(levels)))
        return {"building": up(building), "roads": up(road)}

    def trainable_state(self) -> dict:
        """Weights to save: everything except a frozen backbone (that is downloaded again)."""
        return {k: v for k, v in self.state_dict().items()
                if not (self.freeze_backbone and k.startswith("backbone."))}


def default_layers(depth: int) -> tuple[int, ...]:
    """Hidden-state indices for the 4 pyramid levels: evenly spaced, ending at the last layer."""
    return tuple(round(depth * k / 4) for k in (1, 2, 3, 4))


def load_backbone(name: str = config.DINOV3_BACKBONE, revision: str | None = None) -> nn.Module:
    """Gated on Hugging Face: HF_TOKEN must belong to an account that accepted the DINOv3 License."""
    from transformers import AutoModel

    return AutoModel.from_pretrained(name, revision=revision)


def image_stats(name: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The backbone's own normalisation (the satellite DINOv3 uses different values)."""
    from transformers import AutoImageProcessor

    try:
        proc = AutoImageProcessor.from_pretrained(name)
        return tuple(proc.image_mean), tuple(proc.image_std)
    except (OSError, ValueError, AttributeError):
        return config.DINOV3_FALLBACK_MEAN, config.DINOV3_FALLBACK_STD


# --- Losses ---
def dice_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits) * weight
    t = target * weight
    return 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)


def _soft_erode(x):
    return -torch.maximum(F.max_pool2d(-x, (3, 1), 1, (1, 0)), F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def _soft_skeleton(x: torch.Tensor, iterations: int) -> torch.Tensor:
    """Differentiable skeleton (Shit et al., clDice, CVPR 2021)."""
    dilate = lambda t: F.max_pool2d(t, 3, 1, 1)  # noqa: E731
    skel = F.relu(x - dilate(_soft_erode(x)))
    for _ in range(iterations):
        x = _soft_erode(x)
        delta = F.relu(x - dilate(_soft_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(logits, target, weight, iterations: int = 10) -> torch.Tensor:
    """Rewards unbroken roads: the predicted centreline must lie on road, and vice versa."""
    p = torch.sigmoid(logits) * weight
    t = target * weight
    skel_p, skel_t = _soft_skeleton(p, iterations), _soft_skeleton(t, iterations)
    precision = ((skel_p * t).sum() + 1) / (skel_p.sum() + 1)
    recall = ((skel_t * p).sum() + 1) / (skel_t.sum() + 1)
    return 1 - 2 * precision * recall / (precision + recall)


def _bce(logits, target, weight, pos_weight=None) -> torch.Tensor:
    per_pixel = F.binary_cross_entropy_with_logits(logits, target, reduction="none",
                                                   pos_weight=pos_weight)
    return (per_pixel * weight).sum() / weight.sum().clamp(min=1)


def loss(out: dict, batch: dict) -> tuple[torch.Tensor, dict]:
    """batch: building, edge, distance, roads targets and valid_building, valid_roads weights,
    all (B, 1, H, W).

    A weight is 0 outside the hand-labelled area, and for a class an image has no labels
    for, so unlabelled roofs or roads are never taught as "nothing here".
    """
    wb, wr = batch["valid_building"], batch["valid_roads"]
    b, r = out["building"], out["roads"]
    edge_weight = torch.tensor(config.TRAIN_EDGE_POS_WEIGHT, device=b.device)
    parts = {
        "building": _bce(b[:, :1], batch["building"], wb) + dice_loss(b[:, :1], batch["building"], wb),
        "edge": _bce(b[:, 1:2], batch["edge"], wb, edge_weight),
        "distance": ((torch.tanh(b[:, 2:3]) - batch["distance"]).abs() * wb).sum()
                    / wb.sum().clamp(min=1),
        "roads": _bce(r, batch["roads"], wr) + dice_loss(r, batch["roads"], wr),
        "road_connectivity": cldice_loss(r, batch["roads"], wr),
    }
    for name, weight in (("building", wb), ("edge", wb), ("distance", wb), ("roads", wr),
                         ("road_connectivity", wr)):
        if not weight.any():  # no labels of this class in the batch
            parts[name] = parts[name] * 0
    total = sum(config.TRAIN_LOSS_WEIGHTS[k] * v for k, v in parts.items())
    return total, {k: float(v) for k, v in parts.items()}
