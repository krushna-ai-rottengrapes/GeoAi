"""Manage the GPU server.

    python deploy.py setup               create the uv venv, install packages, upload code
    python deploy.py code                upload worker code only
    python deploy.py setup-ramp          create the TensorFlow venv for the RAMP model
    python deploy.py check               verify CUDA, SAM 3, the worker and SAM-Road imports
    python deploy.py download [model..]  download model weights on the server
    python deploy.py compare ARGS...     upload code, then run worker.compare on the server
                                         (ARGS as for `python -m worker.compare`)
"""

import sys

from app import config, gpu
from worker import config as worker_config

PYTHON = config.REMOTE_PYTHON
RAMP_PACKAGES = 'tensorflow==2.15.1 "numpy<2" rasterio pillow scipy scikit-image shapely'


def run(client, command: str) -> None:
    print(f"> {command}", flush=True)
    channel = client.get_transport().open_session()
    channel.set_combine_stderr(True)
    channel.exec_command(gpu.in_remote_dir(command))
    for line in channel.makefile("rb"):
        text = line.decode(errors="replace").rstrip()
        print(text.encode("ascii", "replace").decode())
    status = channel.recv_exit_status()
    if status:
        raise SystemExit(f"Command failed with exit code {status}")


def upload_code(client) -> None:
    sent = gpu.sync_code(client.open_sftp())
    print(f"Uploaded to {config.REMOTE_DIR}/worker: {', '.join(sent)}")


def setup(client) -> None:
    upload_code(client)
    run(client, f"if not exist {PYTHON} uv venv --python {config.REMOTE_PYTHON_VERSION} .venv")
    pip = f"uv pip install --python {PYTHON}"
    run(client, f"{pip} {config.TORCH_PACKAGES} --index-url {config.TORCH_INDEX_URL}")
    sam3 = config.SAM3_DIR
    marker = sam3.replace("/", "\\") + "\\.git"
    run(client, f"if not exist {marker} git clone {config.SAM3_GIT_URL} {sam3}")
    if config.SAM3_COMMIT:
        run(client, f"git -C {sam3} checkout {config.SAM3_COMMIT}")
    run(client, f"git -C {sam3} rev-parse HEAD")
    run(client, f"{pip} -e ./{sam3} -r worker/requirements.txt {config.SAM3_EXTRA_PACKAGES}")
    check(client)


def setup_ramp(client) -> None:
    upload_code(client)
    python = r"ramp_venv\Scripts\python.exe"
    run(client, f"if not exist {python} uv venv --python 3.11 ramp_venv")
    run(client, f"uv pip install --python {python} {RAMP_PACKAGES}")
    run(client, f'{python} -c "import worker.predict, tensorflow as tf; print(tf.__version__)"')


def check(client) -> None:
    run(client, f'{PYTHON} -c "import torch; print(torch.__version__, '
                'torch.cuda.is_available(), torch.cuda.get_device_name(0))"')
    run(client, f'{PYTHON} -c "import worker.main, worker.cli, worker.sam3_client; print(\'imports ok\')"')
    run(client, f'{PYTHON} -c "import worker.compare, segmentation_models_pytorch, transformers, '
                f'ultralytics; print(\'comparison imports ok\')"')
    sam_road = worker_config.SAM_ROAD_PYTHON.replace("/", "\\")
    run(client, f'{sam_road} -c "import torch, rasterio, PIL; print(\'SAM-Road venv ok\', '
                f'torch.__version__, torch.cuda.is_available())"')


def quote(arg: str) -> str:
    """Quote one argument for cmd.exe."""
    if any(ch in arg for ch in '"&|<>^%'):
        raise SystemExit(f"Unsupported character in argument: {arg}")
    return f'"{arg}"'


def download(client, *models: str) -> None:
    upload_code(client)
    run(client, f"{PYTHON} -m worker.download {' '.join(quote(m) for m in models)}")


def compare(client, *args: str) -> None:
    upload_code(client)
    run(client, f"{PYTHON} -u -m worker.compare {' '.join(quote(a) for a in args)}")


def main() -> None:
    actions = {"setup": setup, "code": upload_code, "check": check, "setup-ramp": setup_ramp,
               "download": download, "compare": compare}
    takes_args = ("download", "compare")
    if len(sys.argv) < 2 or sys.argv[1] not in actions or (
            len(sys.argv) > 2 and sys.argv[1] not in takes_args):
        raise SystemExit(__doc__)
    client = gpu.connect()
    try:
        actions[sys.argv[1]](client, *sys.argv[2:])
    finally:
        client.close()


if __name__ == "__main__":
    main()
