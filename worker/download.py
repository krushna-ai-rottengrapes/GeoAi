"""Download the weights of every compared model (or the named ones), then report sizes.

    python -m worker.download [model ...]

SAM 3 is gated: HF_TOKEN must belong to an account with approved access.
SAM-Road weights are not downloaded; their files must already exist in SAM_ROAD_DIR.
"""

import sys

from worker import config, models


def main() -> None:
    # Our own trained models are made by worker.train, not downloaded.
    names = sys.argv[1:] or [m for m in config.MODELS if m not in config.TRAINED_FILES]
    failed = []
    for name in names:
        try:
            folder = models.fetch(name)
        except Exception as exc:
            failed.append(name)
            print(f"{name}: FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        files = [folder / config.MODEL_CHECKPOINT_FILE] if name == "sam3" else \
            [p for p in folder.rglob("*") if p.is_file() and ".cache" not in p.parts]
        if name in config.SAM_ROAD_FILES:
            files = [folder / p for p in (*config.SAM_ROAD_FILES[name], config.SAM_ROAD_SAM_CHECKPOINT)]
        size = sum(p.stat().st_size for p in files) / 1024**2
        print(f"{name}: ready, {size:,.0f} MB in {folder}", flush=True)
    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
