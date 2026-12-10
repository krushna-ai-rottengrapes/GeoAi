"""Model adapters used by worker.predict.

Each adapter has `predict(tile, classes)`: an (S, S, 3) uint8 RGB tile in, a dict of
(S, S) float32 probabilities (0..1) per requested class out. Settings, resolutions and
licenses are in config.MODELS. Each loader imports only the packages it needs, because
SAM-Road runs in its own interpreter without the other packages.
"""

import hashlib
import pickle
import sys
import types
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from worker import config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

M2F_REPO = "tomascanivari/mask2former-swin-large-coco-instance-finetuned-buildings"

# model -> files to fetch from its Hugging Face repo; None fetches the whole repo.
HF_FILES = {
    "whu_unetpp": ["model.pth", "config.json"],
    "geoai_maskrcnn": ["building_footprints_usa.pth"],
    "oem_upernet": None,
    "yolov8m_building": ["best.pt"],
    "fair_unet_roads": ["unet-roads.pt"],
    "changestar_vitb": ["onnx/model.onnx"],
    "changestar_vitb_030": ["onnx/model.onnx"],
    "mask2former_swinl_building": ["model.safetensors", "config.json"],
    "mask2former_swinl_building_060": ["model.safetensors", "config.json"],
    "dinov3s_building": ["model.onnx"],
}
HF_REPOS = {
    "whu_unetpp": "giswqs/whu-building-unetplusplus-efficientnet-b4",
    "geoai_maskrcnn": "giswqs/geoai",
    "oem_upernet": "kishan4444/upernet-swin-openearthmap-road-segmentation",
    "yolov8m_building": "keremberke/yolov8m-building-segmentation",
    "fair_unet_roads": "Rafael990/unet-roads",
    "changestar_vitb": "geobase/changestar-building-segmentation-vitb",
    "changestar_vitb_030": "geobase/changestar-building-segmentation-vitb",
    "mask2former_swinl_building": M2F_REPO,
    "mask2former_swinl_building_060": M2F_REPO,
    "dinov3s_building": "hotosm/dinov3s-buildings",
}
# hotosm/dinov3s-buildings training-set statistics (its model card), applied to 0..1 RGB.
HOT_MEAN = (0.4297, 0.4002, 0.3433)
HOT_STD = (0.2056, 0.1674, 0.1599)


# --- Weights ---
def _download(url: str, target: Path, sha256: str, member: str | None = None) -> None:
    """Fetch one file and keep it only if its checksum matches.

    With `member`, the URL serves a zip and the checksum is that of the one file inside.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    source = part.with_name(part.name + ".zip") if member else part
    with urllib.request.urlopen(url, timeout=120) as response, source.open("wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    try:
        if member:
            with zipfile.ZipFile(source) as archive, archive.open(member) as inner, part.open("wb") as f:
                while chunk := inner.read(1 << 20):
                    f.write(chunk)
        digest = hashlib.sha256()
        with part.open("rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
        if digest.hexdigest() != sha256:
            raise OSError(f"Checksum mismatch for {url}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
        if member:
            source.unlink(missing_ok=True)


def fetch(name: str) -> Path:
    """Download a model's weights if missing. Returns the folder holding them."""
    if name == "sam3":
        from huggingface_hub import hf_hub_download

        local = config.MODEL_DIR / config.MODEL_CHECKPOINT_FILE
        if not local.exists():  # gated repo: needs HF_TOKEN with approved access
            hf_hub_download(config.MODEL_REPO_ID, config.MODEL_CHECKPOINT_FILE,
                            revision=config.MODEL_REVISION, local_dir=config.MODEL_DIR)
        return config.MODEL_DIR
    if name in config.SAM_ROAD_FILES:
        root = Path(config.SAM_ROAD_DIR)
        needed = [*config.SAM_ROAD_FILES[name], config.SAM_ROAD_SAM_CHECKPOINT]
        missing = [p for p in needed if not (root / p).exists()]
        if missing:
            raise FileNotFoundError(f"SAM-Road files missing under {root}: {', '.join(missing)}")
        return root
    if name in config.TRAINED_FILES:  # made by worker.train on this machine, not downloaded
        path = config.TRAINED_DIR / config.TRAINED_FILES[name]
        if not path.exists():
            raise FileNotFoundError(f"{name} is not trained yet ({path} missing). Train it with "
                                    "python -m worker.train --data <labelled folder>")
        return path.parent
    if name in config.URL_FILES:
        folder = config.MODEL_DIR / name
        for url, filename, sha256, *member in config.URL_FILES[name]:
            if not (folder / filename).exists():
                _download(url, folder / filename, sha256, member[0] if member else None)
        return folder

    from huggingface_hub import hf_hub_download, snapshot_download

    folder = config.MODEL_DIR / name
    revision = config.MODELS[name].revision
    files = HF_FILES[name]
    if files is None:
        snapshot_download(HF_REPOS[name], revision=revision, local_dir=folder)
    else:
        for filename in files:
            if not (folder / filename).exists():
                hf_hub_download(HF_REPOS[name], filename, revision=revision, local_dir=folder)
    return folder


def _state_dict(obj) -> dict:
    """Unwrap common checkpoint layouts and strip wrapper prefixes."""
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            obj = obj[key]
    for prefix in ("module.", "model."):
        if obj and all(k.startswith(prefix) for k in obj):
            obj = {k[len(prefix):]: v for k, v in obj.items()}
    return obj


def _device():
    import torch

    if config.DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this machine")
    return torch.device(config.DEVICE)


def _to_tensor(tile: np.ndarray, device, normalize: bool = False):
    """(S, S, 3) uint8 -> (3, S, S) float tensor in 0..1, optionally ImageNet-normalised."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(tile)).to(device).permute(2, 0, 1).float() / 255
    if normalize:
        mean = torch.tensor(IMAGENET_MEAN, device=device)[:, None, None]
        std = torch.tensor(IMAGENET_STD, device=device)[:, None, None]
        x = (x - mean) / std
    return x


def _instance_map(masks, scores, shape) -> np.ndarray:
    """Instance masks (N, H, W) and scores (N,) -> per-pixel best score.

    Each mask is eroded by one pixel first, so touching buildings stay separate objects.
    """
    import torch
    import torch.nn.functional as F

    best = torch.zeros(shape, device=masks.device)
    for start in range(0, masks.shape[0], 64):  # bounded memory for dense tiles
        m = masks[start:start + 64].float()[:, None]
        eroded = 1 - F.max_pool2d(1 - m, 3, stride=1, padding=1)
        weighted = eroded[:, 0] * scores[start:start + 64].float()[:, None, None]
        best = torch.maximum(best, weighted.amax(0))
    return best.cpu().numpy()


# --- Adapters ---
class Sam3Model:
    """Zero-shot text prompts. The score map keeps each object's confidence."""

    def __init__(self, prompts: dict[str, tuple[str, ...]] | None = None):
        self.prompts = prompts or {}  # class -> prompts; default is CLASS_CONFIG
        import torch

        from worker.sam3_client import Sam3Segmenter

        fetch("sam3")
        self.torch = torch
        self.processor = Sam3Segmenter().processor
        self.processor.set_confidence_threshold(config.SAM3_SCORE_FLOOR)

    def predict(self, tile, classes):
        from PIL import Image

        torch, result = self.torch, {}
        with torch.inference_mode(), torch.autocast(config.DEVICE, dtype=torch.bfloat16):
            state = self.processor.set_image(Image.fromarray(tile))
            for class_key in classes:
                score = torch.zeros(tile.shape[:2], device=config.DEVICE)
                for prompt in self.prompts.get(class_key) or config.CLASS_CONFIG[class_key].prompts:
                    out = self.processor.set_text_prompt(prompt=prompt, state=state)
                    masks, scores = out["masks"][:, 0], out["scores"]
                    if len(scores):
                        weighted = masks.float() * scores.float()[:, None, None]
                        score = torch.maximum(score, weighted.amax(0))
                result[class_key] = score.float().cpu().numpy()
        return result


class WhuUnetPlusPlus:
    def __init__(self):
        import segmentation_models_pytorch as smp
        import torch

        folder = fetch("whu_unetpp")
        self.torch, self.device = torch, _device()
        model = smp.UnetPlusPlus(encoder_name="efficientnet-b4", encoder_weights=None,
                                 in_channels=3, classes=2)
        state = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(_state_dict(state))
        self.model = model.to(self.device).eval()

    def predict(self, tile, classes):
        x = _to_tensor(tile, self.device)[None]  # trained on 0..1 input, no mean/std
        with self.torch.inference_mode():
            prob = self.model(x).softmax(1)[0, 1]
        return {"building": prob.cpu().numpy()}


class GeoaiMaskRcnn:
    def __init__(self):
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn

        folder = fetch("geoai_maskrcnn")
        self.torch, self.device = torch, _device()
        model = maskrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=2,
            image_mean=list(IMAGENET_MEAN), image_std=list(IMAGENET_STD),
            box_detections_per_img=500, box_score_thresh=config.INSTANCE_SCORE_FLOOR,
        )
        state = torch.load(folder / "building_footprints_usa.pth", map_location="cpu",
                           weights_only=True)
        model.load_state_dict(_state_dict(state))
        self.model = model.to(self.device).eval()

    def predict(self, tile, classes):
        with self.torch.inference_mode():
            out = self.model([_to_tensor(tile, self.device)])[0]
        return {"building": _instance_map(out["masks"][:, 0] > 0.5, out["scores"], tile.shape[:2])}


class OemUperNet:
    def __init__(self):
        import torch
        from transformers import UperNetForSemanticSegmentation

        folder = fetch("oem_upernet")
        self.torch, self.device = torch, _device()
        self.model = UperNetForSemanticSegmentation.from_pretrained(folder).to(self.device).eval()
        labels = {name: int(i) for i, name in self.model.config.id2label.items()}
        self.index = {"building": labels["building"], "roads": labels["road"]}

    def predict(self, tile, classes):
        x = _to_tensor(tile, self.device, normalize=True)[None]
        with self.torch.inference_mode():
            prob = self.model(pixel_values=x).logits.softmax(1)[0]
        return {c: prob[self.index[c]].cpu().numpy() for c in classes}


class YoloBuilding:
    def __init__(self):
        from ultralytics import YOLO

        self.model = YOLO(str(fetch("yolov8m_building") / "best.pt"))
        self.tile_size = config.MODELS["yolov8m_building"].tile_size

    def predict(self, tile, classes):
        import torch

        result = self.model.predict(
            np.ascontiguousarray(tile[:, :, ::-1]),  # Ultralytics reads arrays as BGR
            imgsz=self.tile_size, conf=config.INSTANCE_SCORE_FLOOR, max_det=1000,
            retina_masks=True, verbose=False, device=config.DEVICE,
        )[0]
        if result.masks is None:
            return {"building": np.zeros(tile.shape[:2], np.float32)}
        masks = result.masks.data > 0.5
        scores = result.boxes.conf.to(masks.device)
        if masks.shape[-2:] != tile.shape[:2]:
            masks = torch.nn.functional.interpolate(
                masks[:, None].float(), size=tile.shape[:2], mode="nearest")[:, 0] > 0.5
        return {"building": _instance_map(masks, scores, tile.shape[:2])}


class SamRoad:
    """Road probability from SAM-Road's mask head. Runs in the SAM-Road venv."""

    def __init__(self, name: str):
        import torch

        root = fetch(name)
        sys.path.insert(0, str(root))
        from model import SAMRoad  # noqa: E402  (SAM-Road checkout)
        from utils import load_config  # noqa: E402

        config_file, checkpoint = config.SAM_ROAD_FILES[name]
        cfg = load_config(str(root / config_file))
        cfg.SAM_CKPT_PATH = str(root / config.SAM_ROAD_SAM_CHECKPOINT)
        if cfg.PATCH_SIZE != config.MODELS[name].tile_size:
            raise ValueError(f"{name}: config PATCH_SIZE {cfg.PATCH_SIZE} does not match "
                             f"tile_size {config.MODELS[name].tile_size}")
        self.torch, self.device = torch, _device()
        net = SAMRoad(cfg)
        # Lightning checkpoint from the local SAM-Road folder; needs full unpickling.
        state = torch.load(str(root / checkpoint), map_location="cpu", weights_only=False)
        net.load_state_dict(state["state_dict"], strict=True)
        self.net = net.to(self.device).eval()

    def predict(self, tile, classes):
        x = self.torch.from_numpy(np.ascontiguousarray(tile)).float()[None].to(self.device)
        with self.torch.inference_mode():
            scores, _ = self.net.infer_masks_and_img_features(x)  # (1, S, S, [keypoint, road])
        return {"roads": scores[0, :, :, 1].float().cpu().numpy()}


def _restricted_pickle(classes: dict):
    """A pickle module for torch.load that can build only the listed globals."""

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in classes:
                return classes[(module, name)]
            allowed = (
                (module == "collections" and name == "OrderedDict")
                or (module == "torch" and name in ("FloatStorage", "LongStorage"))
                or (module == "torch._utils" and name.startswith("_rebuild_"))
                or (module.startswith("torch.nn.modules.") and name[:1].isupper())
            )
            if not allowed:
                raise pickle.UnpicklingError(f"Checkpoint asks for {module}.{name}; refused")
            return super().find_class(module, name)

    return types.SimpleNamespace(
        __name__="restricted_pickle", Unpickler=Unpickler,
        load=lambda f, **kwargs: Unpickler(f, **kwargs).load(),
    )


class SpaceNet5ResNet34:
    """CRESI baseline: U-Net on ResNet34, 8 output bands; band 7 is "any road"."""

    def __init__(self):
        import torch
        from torch import nn
        from torchvision.models import resnet34

        path = fetch("spacenet5_resnet34") / "fold0_best.pth"
        # The file is a pickled model object. Stand-in classes let us read its weights
        # without CRESI's code, and nothing else in the pickle may run.
        stubs = {
            (f"pytorch_zoo.{module}", name): type(name, (nn.Module,), {})
            for module, name in (("unet", "Resnet34_upsample"), ("resnet", "BasicBlock"),
                                 ("abstract_model", "ConvBottleneck"),
                                 ("abstract_model", "UnetDecoderBlock"))
        }
        saved = torch.load(path, map_location="cpu", weights_only=False,
                           pickle_module=_restricted_pickle(stubs))

        def block(inputs, outputs):
            return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU())

        def up(inputs, outputs):
            return nn.ModuleDict({"layer": nn.Sequential(
                nn.Upsample(scale_factor=2), *block(inputs, outputs))})

        base, filters = resnet34(weights=None), (64, 64, 128, 256, 512)
        net = nn.ModuleDict({
            "bottlenecks": nn.ModuleList(
                nn.ModuleDict({"seq": block(f * 2, f)}) for f in reversed(filters[:-1])),
            "decoder_stages": nn.ModuleList(
                up(filters[i], filters[i - 1]) for i in range(1, len(filters))),
            "last_upsample": up(filters[0], filters[0] // 2),
            "final": nn.Sequential(nn.Conv2d(filters[0] // 2, 8, 3, padding=1)),
            "encoder_stages": nn.ModuleList([
                nn.Sequential(base.conv1, base.bn1, base.relu),
                nn.Sequential(base.maxpool, base.layer1),
                base.layer2, base.layer3, base.layer4,
            ]),
        })
        net.load_state_dict(saved.state_dict(), strict=True)
        self.torch, self.device = torch, _device()
        self.net = net.to(self.device).eval()

    def predict(self, tile, classes):
        torch, net = self.torch, self.net
        x = _to_tensor(tile, self.device)[None]  # RGB in 0..1
        with torch.inference_mode():
            skips = []
            for i, stage in enumerate(net["encoder_stages"]):
                x = stage(x)
                if i < 4:
                    skips.append(x)
            for i, bottleneck in enumerate(net["bottlenecks"]):
                x = net["decoder_stages"][-(i + 1)]["layer"](x)
                x = bottleneck["seq"](torch.cat([x, skips[-(i + 1)]], dim=1))
            prob = net["final"](net["last_upsample"]["layer"](x))[0, 7].sigmoid()
        return {"roads": prob.cpu().numpy()}


class DLinkNet34:
    """D-LinkNet34 (DeepGlobe 2018 winner): ResNet34 encoder, dilated centre, one road channel.

    The original code reads images with OpenCV, so it was trained on BGR channels.
    """

    def __init__(self):
        import torch
        from torch import nn
        from torchvision.models import resnet34

        class Dblock(nn.Module):
            def __init__(self, channel):
                super().__init__()
                for i, d in enumerate((1, 2, 4, 8), 1):
                    setattr(self, f"dilate{i}", nn.Conv2d(channel, channel, 3, dilation=d, padding=d))

            def forward(self, x):
                out, total = x, x
                for i in range(1, 5):
                    out = torch.relu(getattr(self, f"dilate{i}")(out))
                    total = total + out
                return total

        class Decoder(nn.Module):
            def __init__(self, inputs, outputs):
                super().__init__()
                mid = inputs // 4
                self.conv1, self.norm1 = nn.Conv2d(inputs, mid, 1), nn.BatchNorm2d(mid)
                self.deconv2 = nn.ConvTranspose2d(mid, mid, 3, stride=2, padding=1, output_padding=1)
                self.norm2 = nn.BatchNorm2d(mid)
                self.conv3, self.norm3 = nn.Conv2d(mid, outputs, 1), nn.BatchNorm2d(outputs)

            def forward(self, x):
                x = torch.relu(self.norm1(self.conv1(x)))
                x = torch.relu(self.norm2(self.deconv2(x)))
                return torch.relu(self.norm3(self.conv3(x)))

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                base = resnet34(weights=None)
                self.firstconv, self.firstbn, self.firstmaxpool = base.conv1, base.bn1, base.maxpool
                self.encoder1, self.encoder2 = base.layer1, base.layer2
                self.encoder3, self.encoder4 = base.layer3, base.layer4
                self.dblock = Dblock(512)
                self.decoder4, self.decoder3 = Decoder(512, 256), Decoder(256, 128)
                self.decoder2, self.decoder1 = Decoder(128, 64), Decoder(64, 64)
                self.finaldeconv1 = nn.ConvTranspose2d(64, 32, 4, 2, 1)
                self.finalconv2 = nn.Conv2d(32, 32, 3, padding=1)
                self.finalconv3 = nn.Conv2d(32, 1, 3, padding=1)

            def forward(self, x):
                x = self.firstmaxpool(torch.relu(self.firstbn(self.firstconv(x))))
                e1 = self.encoder1(x)
                e2 = self.encoder2(e1)
                e3 = self.encoder3(e2)
                e4 = self.dblock(self.encoder4(e3))
                d4 = self.decoder4(e4) + e3
                d3 = self.decoder3(d4) + e2
                d2 = self.decoder2(d3) + e1
                d1 = self.decoder1(d2)
                out = torch.relu(self.finaldeconv1(d1))
                return torch.sigmoid(self.finalconv3(torch.relu(self.finalconv2(out))))

        path = fetch("dlinknet34_deepglobe") / "log01_dink34.th"
        # A 2018 PyTorch file: tensors in an ordered dict, read without running anything else.
        state = _state_dict(torch.load(path, map_location="cpu", weights_only=False,
                                       pickle_module=_restricted_pickle({})))  # saved from DataParallel
        net = Net()
        # Old files lack BatchNorm's batch counters; every real weight must still be present.
        result = net.load_state_dict(state, strict=False)
        missing = [k for k in result.missing_keys if not k.endswith("num_batches_tracked")]
        if missing or result.unexpected_keys:
            raise ValueError(f"D-LinkNet34 weights do not fit: missing {missing[:3]}, "
                             f"unexpected {result.unexpected_keys[:3]}")
        self.torch, self.device = torch, _device()
        self.net = net.to(self.device).eval()

    def predict(self, tile, classes):
        x = _to_tensor(tile[..., ::-1], self.device)[None] * 3.2 - 1.6  # BGR, as trained
        with self.torch.inference_mode():
            prob = self.net(x)[0, 0]
        return {"roads": prob.cpu().numpy()}


class FairUnetRoads:
    def __init__(self):
        import segmentation_models_pytorch as smp
        import torch

        saved = torch.load(fetch("fair_unet_roads") / "unet-roads.pt", map_location="cpu",
                           weights_only=True)
        model = smp.Unet(encoder_name=saved["encoder_name"], encoder_weights=None,
                         in_channels=3, classes=1)
        model.load_state_dict(_state_dict(saved))
        self.torch, self.device = torch, _device()
        self.model = model.to(self.device).eval()

    def predict(self, tile, classes):
        x = _to_tensor(tile, self.device)[None]
        with self.torch.inference_mode():
            prob = self.model(x)[0, 0].sigmoid()
        return {"roads": prob.cpu().numpy()}


class ChangeStarBuilding:
    """ONNX export; its output is already a building probability."""

    def __init__(self, name: str):
        self.session = _onnx_session(fetch(name) / "onnx" / "model.onnx")
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, tile, classes):
        x = (tile.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        prob = self.session.run(None, {self.input_name: x})[0].squeeze()
        if prob.shape != tile.shape[:2] or prob.min() < 0 or prob.max() > 1:
            raise ValueError(f"Unexpected ChangeStar output: shape {prob.shape}, "
                             f"range {prob.min():.2f}..{prob.max():.2f}")
        return {"building": prob}


def _onnx_session(path: Path):
    import onnxruntime as ort
    import torch  # noqa: F401  (loads the CUDA libraries ONNX Runtime needs)

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    session = ort.InferenceSession(
        str(path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(f"  ONNX Runtime providers: {session.get_providers()}", flush=True)
    return session


class Dinov3Building:
    """HOT fAIr DINOv3 ViT-S/16 + UperNet (ONNX). Input (1, 3, 256, 256) normalised RGB; output
    logits (1, 3, 256, 256): channel 0 building mask, 1 boundary ring, 2 signed distance."""

    def __init__(self):
        self.session = _onnx_session(fetch("dinov3s_building") / "model.onnx")
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, tile, classes):
        x = (tile.astype(np.float32) / 255 - HOT_MEAN) / HOT_STD
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        logits = self.session.run(None, {self.input_name: x})[0]
        if logits.shape != (1, 3, *tile.shape[:2]):
            raise ValueError(f"Unexpected DINOv3 output shape {logits.shape}")
        return {"building": (1 / (1 + np.exp(-logits[0, 0]))).astype(np.float32)}


class VistaFlowDinov3:
    """Our own model (worker/dinov3_net.py), trained by worker.train. Buildings and roads."""

    def __init__(self):
        import torch

        from worker import dinov3_net

        saved = torch.load(fetch("dinov3_vistaflow") / "model.pt", map_location="cpu",
                           weights_only=True)
        meta = saved["meta"]
        backbone = dinov3_net.load_backbone(meta["backbone"])
        net = dinov3_net.Dinov3SegNet(backbone, tuple(meta["layers"]), meta["channels"],
                                      freeze_backbone=meta["frozen"])
        missing, unexpected = net.load_state_dict(saved["state"], strict=False)
        missing = [k for k in missing if not (meta["frozen"] and k.startswith("backbone."))]
        if missing or unexpected:
            raise ValueError(f"dinov3_vistaflow weights do not fit: missing {missing[:3]}, "
                             f"unexpected {unexpected[:3]}")
        self.torch, self.device = torch, _device()
        self.net = net.to(self.device).eval()
        self.mean = np.asarray(meta["mean"], np.float32)
        self.std = np.asarray(meta["std"], np.float32)
        print(f"  dinov3_vistaflow: trained {meta.get('epoch')} epochs on {meta.get('data')}, "
              f"held-out scores {meta.get('check')}", flush=True)

    def predict(self, tile, classes):
        torch = self.torch
        x = ((tile.astype(np.float32) / 255 - self.mean) / self.std).transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(x))[None].to(self.device)
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16,
                                                    enabled=self.device.type == "cuda"):
            out = self.net(x)
        return {"building": out["building"][0, 0].float().sigmoid().cpu().numpy(),
                "roads": out["roads"][0, 0].float().sigmoid().cpu().numpy()}


class Mask2FormerBuilding:
    """Mask2Former instance segmentation (safetensors). One building class plus no-object."""

    def __init__(self, name: str):
        import torch
        from transformers import Mask2FormerForUniversalSegmentation

        folder = fetch(name)
        self.torch, self.device = torch, _device()
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(folder)
        self.model = self.model.to(self.device).eval()

    def predict(self, tile, classes):
        import torch.nn.functional as F

        torch = self.torch
        x = _to_tensor(tile, self.device, normalize=True)[None]
        with torch.inference_mode():
            out = self.model(pixel_values=x)
            cls = out.class_queries_logits.softmax(-1)[0, :, 0]  # building vs no-object
            masks = F.interpolate(out.masks_queries_logits, size=tile.shape[:2],
                                  mode="bilinear", align_corners=False)[0].sigmoid()
            keep = cls > config.INSTANCE_SCORE_FLOOR
            if not keep.any():
                return {"building": np.zeros(tile.shape[:2], np.float32)}
            masks, cls = masks[keep], cls[keep]
            binary = masks > 0.5
            area = binary.flatten(1).sum(1).clamp(min=1)
            # standard Mask2Former instance score: class confidence x mask confidence
            score = cls * (masks * binary).flatten(1).sum(1) / area
        return {"building": _instance_map(binary, score, tile.shape[:2])}


class RampBuilding:
    """TensorFlow SavedModel; runs in the RAMP venv. Classes: ground, building, edge, contact."""

    def __init__(self):
        import tensorflow as tf

        self.tf = tf
        self.model = tf.saved_model.load(str(fetch("ramp_effunet") / "checkpoint.tf"))
        self.serve = self.model.signatures["serving_default"]
        (self.input_name,) = self.serve.structured_input_signature[1]

    def predict(self, tile, classes):
        x = tile.astype(np.float32) / max(int(tile.max()), 1)  # as in RAMP's own script
        out = next(iter(self.serve(**{self.input_name: self.tf.constant(x[None])}).values()))
        out = out.numpy()[0]
        if not np.allclose(out.sum(-1), 1, atol=1e-3):  # logits rather than probabilities
            out = self.tf.nn.softmax(out).numpy()
        return {"building": out[..., 1]}


LOADERS = {
    "sam3": Sam3Model,
    "whu_unetpp": WhuUnetPlusPlus,
    "geoai_maskrcnn": GeoaiMaskRcnn,
    "oem_upernet": OemUperNet,
    "yolov8m_building": YoloBuilding,
    "sam_road_spacenet": lambda: SamRoad("sam_road_spacenet"),
    "sam_road_cityscale": lambda: SamRoad("sam_road_cityscale"),
    "spacenet5_resnet34": SpaceNet5ResNet34,
    "sam3_unpaved": lambda: Sam3Model({"roads": config.SAM3_UNPAVED_PROMPTS}),
    "dlinknet34_deepglobe": DLinkNet34,
    "fair_unet_roads": FairUnetRoads,
    "changestar_vitb": lambda: ChangeStarBuilding("changestar_vitb"),
    "changestar_vitb_030": lambda: ChangeStarBuilding("changestar_vitb_030"),
    "mask2former_swinl_building": lambda: Mask2FormerBuilding("mask2former_swinl_building"),
    "mask2former_swinl_building_060": lambda: Mask2FormerBuilding("mask2former_swinl_building_060"),
    "ramp_effunet": RampBuilding,
    "dinov3s_building": Dinov3Building,
    "dinov3_vistaflow": VistaFlowDinov3,
}
assert set(LOADERS) == set(config.MODELS), "every model in config.MODELS needs a loader"


def load(name: str):
    return LOADERS[name]()
