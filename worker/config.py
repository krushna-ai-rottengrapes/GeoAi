"""Model, tiling and class settings. Used by the GPU worker, and read by the host API."""

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# --- Model ---
MODEL_DIR = ROOT_DIR / "models"
MODEL_REPO_ID = "facebook/sam3"
MODEL_CHECKPOINT_FILE = "sam3.pt"
MODEL_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
DEVICE = "cuda"

# --- Tiling ---
TILE_SIZE = 1008  # SAM 3 resizes every input to a 1008 x 1008 square.
TILE_OVERLAP = 128  # Model pixels. Only the centre of each tile is kept.
MAX_UPSCALE = 2.0  # Coarse imagery is enlarged at most this much.
MAX_TILES = 50_000  # Stops runaway jobs. RAMP (256 px tiles at 0.3 m) needs 23,680 for a 79 km2 image.

# --- Input normalisation (non 8-bit imagery) ---
STRETCH_PERCENTILES = (2.0, 98.0)
STRETCH_SAMPLE_SIZE = 2048

# --- Metadata ---
METADATA_STATS_SAMPLE_SIZE = 1024  # Longest side read for band statistics.

# --- Confidence ---
MIN_CONFIDENCE = 0.05
MAX_CONFIDENCE = 0.95

# --- Outputs ---
MASK_NODATA = 255
MASK_BLOCK_SIZE = 512
OVERLAY_MAX_SIZE = 4096
OVERLAY_ALPHA = 0.45


# --- Classes and prompts ---
@dataclass(frozen=True)
class ClassConfig:
    label: str
    prompts: tuple[str, ...]  # One short noun phrase each; their masks are merged.
    confidence: float  # Default when a request does not send one.
    target_gsd: float  # Metres per pixel shown to the model.
    color: tuple[int, int, int]  # Overlay RGB.


# Prompts, thresholds and resolutions are untuned starting values.
CLASS_CONFIG: dict[str, ClassConfig] = {
    "building": ClassConfig("Building", ("building",), 0.5, 0.2, (255, 87, 34)),
    "forest": ClassConfig("Forest / Trees", ("forest", "tree"), 0.5, 0.3, (46, 160, 67)),
    "roads": ClassConfig("Roads", ("road", "paved road", "asphalt road", "concrete road", "unpaved road", "dirt road", "gravel road", "highway", "street", "alley"), 0.5, 0.3, (255, 214, 0)),
    "water": ClassConfig("Water Bodies", ("water", "river", "lake"), 0.5, 0.5, (30, 136, 229)),
}


SAM3_UNPAVED_PROMPTS = ("dirt road", "unpaved road", "gravel road", "mud track",
                        "farm track", "dirt track")

# --- Models compared by `python -m worker.compare` ---
SAM_ROAD_DIR = "E:/Projects/sam_road"  # Existing SAM-Road checkout with its own venv.
SAM_ROAD_PYTHON = f"{SAM_ROAD_DIR}/.venv/Scripts/python.exe"
RAMP_PYTHON = str(ROOT_DIR / "ramp_venv" / "Scripts" / "python.exe")  # TensorFlow; deploy.py setup-ramp


@dataclass(frozen=True)
class ModelSpec:
    label: str
    classes: dict[str, float]  # Class key -> metres per pixel shown to the model.
    tile_size: int  # Model input, in pixels.
    weights: str  # Where the weights come from.
    license: str  # Weights/code terms as far as verified. Check before commercial use.
    threshold: float = 0.5  # Default probability cut-off, 0..1.
    revision: str | None = None  # Hugging Face commit, for repeatable downloads.
    python: str | None = None  # Another interpreter; None means this worker's venv.
    cwd: str | None = None  # Working folder for that interpreter.
    notes: str = ""
    split_buildings: bool = False  # Cut touching buildings apart (postprocess.split_touching).


# Resolutions are each model's training resolution where known; others are guesses.
MODELS: dict[str, ModelSpec] = {
    "sam3": ModelSpec(
        "SAM 3 text prompts (zero-shot)", {"building": 0.2, "roads": 0.3}, 1008,
        "facebook/sam3 (gated)", "SAM License (commercial use allowed with conditions)",
        notes="Prompts from CLASS_CONFIG. Not trained on our imagery.",
    ),
    "whu_unetpp": ModelSpec(
        "UNet++ EfficientNet-B4, WHU aerial", {"building": 0.3}, 512,
        "giswqs/whu-building-unetplusplus-efficientnet-b4", "Apache-2.0 (weights)",
        revision="09df9efd323bbd3d56b98b4857129eb9b5baa2d3",
        notes="Trained on WHU aerial, 0.3 m, Christchurch NZ. Reported test IoU 0.905.",
    ),
    "geoai_maskrcnn": ModelSpec(
        "Mask R-CNN R50-FPN, US NAIP", {"building": 0.6}, 512,
        "giswqs/geoai building_footprints_usa.pth", "MIT (weights repo)",
        revision="aa2b25d27b2c78f0e92c7b6a4813a571f9bc2288",
        notes="Instance model trained on US NAIP imagery (about 0.6 m).",
    ),
    "oem_upernet": ModelSpec(
        "UperNet Swin-T, OpenEarthMap 8 classes", {"building": 0.3, "roads": 0.3}, 512,
        "kishan4444/upernet-swin-openearthmap-road-segmentation",
        "No license stated; OpenEarthMap data is non-commercial. Research only.",
        revision="e004e478b6fdb024500c77d005023022af5f994f",
        notes="OpenEarthMap is 0.25-0.5 m, global. Preprocessing assumed (ImageNet mean/std).",
    ),
    "yolov8m_building": ModelSpec(
        "YOLOv8m-seg, satellite buildings", {"building": 0.5}, 640,
        "keremberke/yolov8m-building-segmentation", "AGPL-3.0 (Ultralytics)",
        revision="fb54d50d0d8d9b16e389f30bd20c32d99750414f",
        notes="Training resolution unknown; 0.5 m is a guess. Reported mask mAP50 0.61.",
    ),
    "sam_road_spacenet": ModelSpec(
        "SAM-Road ViT-B, SpaceNet", {"roads": 1.0}, 256,
        f"{SAM_ROAD_DIR}/sam_ckpts/spacenet_vitb_256_e10.ckpt (congrui/sam_road)", "MIT",
        python=SAM_ROAD_PYTHON, cwd=SAM_ROAD_DIR,
        notes="Trained on SpaceNet resampled to 1.0 m. Road mask head only.",
    ),
    "sam_road_cityscale": ModelSpec(
        "SAM-Road ViT-B, City-scale", {"roads": 1.0}, 512,
        f"{SAM_ROAD_DIR}/sam_ckpts/cityscale_vitb_512_e10.ckpt (congrui/sam_road)", "MIT",
        python=SAM_ROAD_PYTHON, cwd=SAM_ROAD_DIR,
        notes="Trained on 1.0 m US city imagery. Road mask head only.",
    ),
    "spacenet5_resnet34": ModelSpec(
        "U-Net ResNet34, SpaceNet 3+5 (CRESI baseline)", {"roads": 0.3}, 1344,
        "s3://spacenet-dataset/spacenet-model-weights/spacenet-5/baseline", "CC BY-SA 4.0 (SpaceNet)",
        threshold=0.3,
        notes="Trained at 0.3 m on SpaceNet 3+5 cities, including Mumbai.",
    ),
    "fair_unet_roads": ModelSpec(
        "U-Net ResNet34, HOT fAIr roads", {"roads": 0.3}, 256,
        "Rafael990/unet-roads", "CC BY-SA 4.0",
        revision="fe1bed259c13ad8558775abf026af29287299743",
        notes="SpaceNet 3 and OpenAerialMap drone imagery, about 0.3 m. No Indian training data.",
    ),
    "changestar_vitb": ModelSpec(
        "ChangeStar ViT-B buildings, shown 0.5 m", {"building": 0.5}, 1024,
        "geobase/changestar-building-segmentation-vitb", "No license stated. Research only.",
        revision="8a6d7676d2fc9ea787b8786f2f05a65989c2606c",
        notes="Training resolution not stated; compared at 0.5 m and 0.3 m. Draws rows of "
              "touching houses as one block, so blocks are split (split_buildings).",
        split_buildings=True,
    ),
    "changestar_vitb_030": ModelSpec(
        "ChangeStar ViT-B buildings, shown 0.3 m", {"building": 0.3}, 1024,
        "geobase/changestar-building-segmentation-vitb", "No license stated. Research only.",
        revision="8a6d7676d2fc9ea787b8786f2f05a65989c2606c",
        notes="Same weights as changestar_vitb.",
        split_buildings=True,
    ),
    "mask2former_swinl_building": ModelSpec(
        "Mask2Former Swin-L buildings, shown 0.3 m", {"building": 0.3}, 512,
        "tomascanivari/mask2former-swin-large-coco-instance-finetuned-buildings",
        "No license stated (base model Mask2Former is MIT). Research only.",
        revision="073a53c7300d07df40f2d5c7fb291b18ea539c6f",
        notes="Fine-tuned on the Kaggle Building Extraction Generalization 2024 images, "
              "resized to 512 px. Resolution not stated; compared at 0.3 m and 0.6 m. "
              "Author reports object F1 about 0.60 on that Kaggle test set.",
    ),
    "mask2former_swinl_building_060": ModelSpec(
        "Mask2Former Swin-L buildings, shown 0.6 m", {"building": 0.6}, 512,
        "tomascanivari/mask2former-swin-large-coco-instance-finetuned-buildings",
        "No license stated (base model Mask2Former is MIT). Research only.",
        revision="073a53c7300d07df40f2d5c7fb291b18ea539c6f",
        notes="Same weights as mask2former_swinl_building.",
    ),
    "dinov3s_building": ModelSpec(
        "DINOv3 ViT-S/16 + UperNet buildings (HOT fAIr)", {"building": 0.3}, 256,
        "hotosm/dinov3s-buildings (model.onnx)",
        "CC BY 4.0 (head) + DINOv3 License (backbone): commercial use allowed with "
        "attribution and \"Built with DINOv3\"; no military use.",
        revision="f7254545dfbbf10a40594d5a5fb62136902000ae",
        notes="Trained on hotosm/vhr-building-segmentation: OpenAerialMap ~0.3 m, 21 countries, "
              "none in South Asia. Author's default threshold 0.4371. Only the ONNX file is used; "
              "HOT's fAIr code is AGPL.",
    ),
    "dinov3_vistaflow": ModelSpec(
        "Our DINOv3 + building / road decoders (trained by worker.train)",
        {"building": 0.3, "roads": 0.3}, 512,
        "trained/dinov3_vistaflow/model.pt (python -m worker.train)",
        "Ours; the DINOv3 backbone follows the DINOv3 License (no military use; show "
        "\"Built with DINOv3\"). Training labels must be our own or commercially licensed.",
        split_buildings=True,
        notes="Runs only after training on hand-labelled images (see worker/train.py).",
    ),
    "sam3_unpaved": ModelSpec(
        "SAM 3, unpaved-road prompts only", {"roads": 0.3}, 1008,
        "facebook/sam3 (gated)", "SAM License (commercial use allowed with conditions)",
        notes="Same SAM 3 weights, but only dirt/gravel/track prompts. Runs at 0.3 m like `sam3` "
              "roads: 0.15 m only enlarged 0.25-0.3 m images (4x the tiles, no extra detail). "
              "Prompts: SAM3_UNPAVED_PROMPTS.",
    ),
    "dlinknet34_deepglobe": ModelSpec(
        "D-LinkNet34, DeepGlobe roads", {"roads": 0.5}, 1024,
        "zlckanata/DeepGlobe-Road-Extraction-Challenge (log01_dink34.th)",
        "Code MIT. Trained on DeepGlobe data, whose terms were not verified: research use only.",
        notes="DeepGlobe: 0.5 m satellite images of India, Thailand and Indonesia, paved and "
              "unpaved roads in one mask. 2018 challenge winner. Expects BGR input.",
    ),
    "ramp_effunet": ModelSpec(
        "RAMP Eff-UNet buildings", {"building": 0.3}, 256,
        "github.com/radiantearth/model_ramp_baseline", "CC BY-NC 4.0 (non-commercial)",
        python=RAMP_PYTHON,
        notes="Training data includes Karnataka, India. Made for 0.5 m or sharper imagery.",
    ),
}
_CRESI_URL = "https://spacenet-dataset.s3.amazonaws.com/spacenet-model-weights/spacenet-5/baseline"
_RAMP_URL = ("https://media.githubusercontent.com/media/radiantearth/model_ramp_baseline/main/"
             "data/input/checkpoint.tf")
# Weights fetched by URL: model -> (url, file name in the model folder, sha256).
_SURFACE_URL = ("https://raw.githubusercontent.com/GIScience/Road-surface-classification-for-FAIR/"
                "f1d2547f812063a95dc72dcf2dd56236f7c29716/data/weights")
# (url, file name, sha256) or (url, file name, sha256 of the member, zip member name)
URL_FILES = {
    "dlinknet34_deepglobe": (
        ("https://www.dropbox.com/sh/h62vr320eiy57tt/AAB5Tm43-efmtYzW_GFyUCfma?dl=1",
         "log01_dink34.th",
         "99b5bcc53fda2d432f7552ec57d2032c554b184c47287a4be20187b38192f404", "log01_dink34.th"),
    ),
    "susformer": (
        (f"{_SURFACE_URL}/dinov3s_road_surface.onnx", "dinov3s_road_surface.onnx",
         "b7010cbefc76c9ad169f6df4d6612a68df5cc69769f00456a1e951f759969607"),
        (f"{_SURFACE_URL}/LICENSE-DINOv3.md", "LICENSE-DINOv3.md",
         "d827eb962db09a5de39b493f661bb369fc6365c55e12b8d40976df961c1a4013"),
    ),
    "spacenet5_resnet34": (
        (f"{_CRESI_URL}/weights/fold0_best.pth", "fold0_best.pth",
         "595cec581fd735d13250f528a0c3122625743ce9a44fa56d0d0efbfe91ecdc1b"),
    ),
    "ramp_effunet": tuple(
        (f"{_RAMP_URL}/{path}", f"checkpoint.tf/{path}", sha)
        for path, sha in (
            ("saved_model.pb", "6f0cd7b2b726da6a48045ac91e62b63bcae685531c4ed2610da609eea97cb57a"),
            ("keras_metadata.pb", "3f59bc11b8336a31bd1373d4af0ef7dd0e81c5fcd99223932046ce8cf09f4f94"),
            ("variables/variables.data-00000-of-00001",
             "db6c1a7bc50e52de38b9871120942087784cfa8057017a4962a4855bf568336b"),
            ("variables/variables.index",
             "9a4d06cd4c186bc103c4d1b711122294af847c5d9e8a144048674ee224a15032"),
        )
    ),
}
SAM_ROAD_FILES = {  # model -> (config, checkpoint), relative to SAM_ROAD_DIR
    "sam_road_spacenet": ("config/toponet_vitb_256_spacenet.yaml",
                          "sam_ckpts/spacenet_vitb_256_e10.ckpt"),
    "sam_road_cityscale": ("config/toponet_vitb_512_cityscale.yaml",
                           "sam_ckpts/cityscale_vitb_512_e10.ckpt"),
}
SAM_ROAD_SAM_CHECKPOINT = "sam_ckpts/sam_vit_b_01ec64.pth"
SAM3_SCORE_FLOOR = 0.1  # SAM 3 objects below this score are not written to the map.
INSTANCE_SCORE_FLOOR = 0.05  # Same, for Mask R-CNN and YOLO.

# --- Probability rasters written by worker.predict ---
PROB_NODATA = 255  # Values 0..100 are percent.

# --- Vectors ---
POSTPROCESS_GSD_M = 0.3  # Finer imagery is averaged to about this before cleaning and vectors:
# the models see 0.3 m or coarser, and gap closing on a 3 cm grid would take hours.
VECTOR_CLASSES = ("building", "roads")  # Classes that also get vectors.geojson.
BUILDING_MIN_AREA_M2 = 15.0
BUILDING_SIMPLIFY_PX = 1.0  # Douglas-Peucker tolerance, in pixels.
# Touching buildings are cut apart where the block narrows: a building's centre must be at
# least this much farther from the block edge than the neck that joins it to the next one.
# Untuned starting value; larger cuts less often.
SPLIT_MIN_DEPTH_M = 1.5
ROAD_CLOSE_M = 1.0  # Gaps narrower than this are closed before thinning.
ROAD_MIN_AREA_M2 = 50.0  # Smaller road blobs are dropped.
ROAD_MIN_SPUR_M = 12.0  # Dead-end branches shorter than this are removed.
ROAD_MIN_LENGTH_M = 20.0  # Isolated lines shorter than this are removed.
ROAD_SIMPLIFY_PX = 1.0

# --- Combined buildings (worker/fuse.py) ---
# Only these models are combined, whichever others are also run. Best first when nothing is scored.
BUILDING_FUSE_MODELS = ("mask2former_swinl_building", "changestar_vitb_030", "sam3")
# Two models drew the same building when their footprints overlap by at least this IoU.
BUILDING_FUSE_IOU = 0.35
BUILDING_FUSE_MIN_AGREE = 2  # A footprint is kept when at least this many of those models drew it.

# --- Combined roads (worker/fuse.py): one network from all road models ---
# Measured 2026-12-03 on a 26 km² Maharashtra image (0.25 m, 8 road models) against OSM:
# road seen by one model alone matched OSM 12% of the time, by 3 models 50%, by 7 models 86%.
# Base model + road that >= 3 others agree on covered 73% of OSM roads (base alone 67%).
FUSE_GSD_M = 0.5  # Fusion grid; roads are several pixels wide at this size.
FUSE_TOLERANCE_M = 3.0  # Two models agree when their road pixels are this close.
FUSE_MIN_AGREE = 3  # Road missing from the base is added when this many other models agree.
# Base when nothing was scored: best OSM F1 first, from the measurement above.
FUSE_BASE_ORDER = ("spacenet5_resnet34", "dlinknet34_deepglobe", "fair_unet_roads", "oem_upernet",
                   "sam3", "sam_road_spacenet", "sam_road_cityscale")
# Not used as base or voter: 53% of its lines were found by no other model, and 1% of those
# matched OSM.
FUSE_EXCLUDE = ("sam3_unpaved",)
# Water removal with NDWI. Band 4 is near-infrared on 4-band imagery (R, G, B, NIR): over the
# sea it gave NDWI +0.11..+0.15, over land, roads and clouds -0.16..+0.01. Above 0.07 the
# water mask held 20 m of OSM road out of 963 lines (0.05: 236 m, mostly shore roads).
NIR_BAND = 4
WATER_NDWI_MIN = 0.07
WATER_MIN_WIDTH_M = 10.0  # Narrower "water" is speckle, not a water body.
WATER_SHORE_M = 3.0  # The mask is shrunk by this, so roads along a shore are kept.
WATER_MIN_AREA_M2 = 2000.0

# --- Paved / unpaved labels for road lines (SUSformer: GIScience/Road-surface-classification-for-FAIR) ---
# MIT code; the weights follow the DINOv3 License (see LICENSE-DINOv3.md next to them).
SURFACE_PATCH_M = 15.0  # Ground size of one square patch, the road running up its middle.
SURFACE_PATCH_PX = 256  # Patch size the ONNX file was exported with.
SURFACE_MIN_PATCHES = 2
SURFACE_MAX_PATCHES = 4  # The ONNX file accepts at most 4 patches per road.
SURFACE_METERS_PER_PATCH = 20.0  # One patch per this length of road, within the limits above.
SURFACE_END_MARGIN = 0.1  # Patches stay off this fraction of the line at either end.
SURFACE_MAX_NODATA = 0.1  # A patch with more blank (black or white) pixels than this is skipped.
SURFACE_COLORS = {"unpaved": "#d97706", "paved": "#2563eb", "unknown": "#9ca3af"}

# --- Evaluation against reference vectors ---
EVAL_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
# Fewer reference features than this cannot rank models, so the class is not scored.
MIN_REFERENCE_FEATURES = {"building": 20, "roads": 5}
EVAL_INSTANCE_IOU = 0.5  # A predicted building matches a reference one above this IoU.
ROAD_TOLERANCE_M = 3.0  # Relaxed completeness/correctness buffer.
ROAD_REF_HALF_WIDTH_M = 3.0  # Reference centrelines are widened by this for pixel IoU.
EVAL_MAX_PIXELS = 100_000_000  # Larger images must be clipped before evaluation.
COMPARE_PREVIEW_SIZE = 900  # Longest side of each panel in comparison images.

# --- Our own model: DINOv3 backbone + building and road decoders (dinov3_net.py, train.py) ---
# Gated on Hugging Face: accept the DINOv3 License with the account behind HF_TOKEN. The
# satellite version (SAT-493M, Maxar imagery) suits aerial work; the smaller web-image
# ViT-S/16 ("facebook/dinov3-vits16-pretrain-lvd1689m") fits a weaker GPU.
DINOV3_BACKBONE = "facebook/dinov3-vitl16-pretrain-sat493m"
# Used only when the backbone's image processor cannot be read (ImageNet statistics).
DINOV3_FALLBACK_MEAN = (0.485, 0.456, 0.406)
DINOV3_FALLBACK_STD = (0.229, 0.224, 0.225)
TRAINED_DIR = ROOT_DIR / "trained"  # Checkpoints written by worker.train, on the GPU server.
TRAINED_FILES = {"dinov3_vistaflow": "dinov3_vistaflow/model.pt"}  # relative to TRAINED_DIR

# Training data: a folder per image with <stem>.tif, <stem>.area.geojson (where labelling is
# complete), <stem>.building.geojson (footprints) and/or <stem>.roads.geojson (centrelines).
TRAIN_GSD_M = 0.3  # Every image is resampled to this before training and when running.
TRAIN_TILE_PX = 512  # Multiple of the 16-pixel ViT patch.
TRAIN_ROAD_WIDTH_M = 5.0  # Road centrelines are drawn this wide as road pixels.
TRAIN_EDGE_PX = 2  # Width of the building-edge ring, each side of the outline.
TRAIN_DISTANCE_CLIP_PX = 15  # Signed distance to a building edge is clipped here, then scaled.
TRAIN_MIN_LABELLED = 0.3  # A training tile must be at least this share inside the labelled area.
TRAIN_EDGE_POS_WEIGHT = 5.0  # Edge pixels are rare; weight them up.
TRAIN_LOSS_WEIGHTS = {"building": 1.0, "edge": 0.5, "distance": 0.5, "roads": 1.0,
                      "road_connectivity": 0.5}
TRAIN_VAL_EVERY = 5  # Every 5th labelled area is held back to check the model, never trained on.
