"""Manage the GPU server.

    python deploy.py setup   create the uv venv, install packages, upload worker code
    python deploy.py code    upload worker code only
    python deploy.py check   verify CUDA, SAM 3 and the worker imports
"""

import sys

from app import config, gpu

PYTHON = config.REMOTE_PYTHON


def run(client, command: str) -> None:
    print(f"> {command}", flush=True)
    channel = client.get_transport().open_session()
    channel.set_combine_stderr(True)
    remote_cmd = (
        command
        if config.REMOTE_OS == "windows"
        else f'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/snap/bin:$PATH" && {command}'
    )
    channel.exec_command(gpu.in_remote_dir(remote_cmd))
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
    if config.REMOTE_OS == "windows":
        run(client, f"if not exist {PYTHON} uv venv --python {config.REMOTE_PYTHON_VERSION} .venv")
    else:
        run(client, f"test -f {PYTHON} || uv venv --python {config.REMOTE_PYTHON_VERSION} .venv")
    pip = f"uv pip install --python {PYTHON}"
    run(client, f"{pip} {config.TORCH_PACKAGES} --index-url {config.TORCH_INDEX_URL}")
    sam3 = config.SAM3_DIR
    if config.REMOTE_OS == "windows":
        marker = sam3.replace("/", "\\") + "\\.git"
        run(client, f"if not exist {marker} git clone {config.SAM3_GIT_URL} {sam3}")
    else:
        run(client, f"test -d {sam3}/.git || git clone {config.SAM3_GIT_URL} {sam3}")
    if config.SAM3_COMMIT:
        run(client, f"git -C {sam3} checkout {config.SAM3_COMMIT}")
    run(client, f"git -C {sam3} rev-parse HEAD")
    run(client, f"{pip} -e ./{sam3} -r worker/requirements.txt {config.SAM3_EXTRA_PACKAGES}")
    check(client)


def check(client) -> None:
    run(client, f'{PYTHON} -c "import torch; print(torch.__version__, '
                'torch.cuda.is_available(), torch.cuda.get_device_name(0))"')
    run(client, f'{PYTHON} -c "import worker.main, worker.cli, worker.sam3_client; print(\'imports ok\')"')


def main() -> None:
    actions = {"setup": setup, "code": upload_code, "check": check}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        raise SystemExit(__doc__)
    client = gpu.connect()
    try:
        actions[sys.argv[1]](client)
    finally:
        client.close()


if __name__ == "__main__":
    main()
