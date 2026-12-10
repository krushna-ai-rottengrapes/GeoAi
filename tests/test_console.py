import logging

from app.gpu import echo_remote_line
from app.main import hide_successful_get


def lines_logged(caplog, *remote_lines):
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="gpu"):
        for line in remote_lines:
            echo_remote_line(line)
    return [r.getMessage() for r in caplog.records if r.name == "gpu"]


def test_progress_and_model_messages_are_readable(caplog):
    assert lines_logged(
        caplog,
        'PROGRESS {"done": 3, "total": 16, "stage": "running sam3: tile 120 of 900, about 4 min left"}',
        "  SAM 3 text prompts (zero-shot) @ 0.3 m: tile 120/900",  # repeated by PROGRESS
        'MODEL_DONE {"model": "sam3", "seconds": 412.6, "classes": {}}',
        "MODEL_FAILED not json",
        "Loading weights:  41%|####| 126/309\rLoading weights: 100%|#####| 309/309",
        "",
        "  oem_upernet: running",
    ) == [
        "[3/16] running sam3: tile 120 of 900, about 4 min left",
        "MODEL_DONE sam3 (413 s)",
        "MODEL_FAILED ?",
        "Loading weights: 100%|#####| 309/309",
        "oem_upernet: running",
    ]


def test_long_lines_are_cut(caplog):
    (message,) = lines_logged(caplog, "x" * 1000)
    assert message.endswith(" ...") and len(message) < 400


def access(method, status):
    return logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                             ("127.0.0.1:1", method, "/api/projects/x", "1.1", status), None)


def test_only_successful_gets_are_hidden():
    assert not hide_successful_get(access("GET", 200))
    assert not hide_successful_get(access("GET", 304))
    assert hide_successful_get(access("GET", 404))
    assert hide_successful_get(access("GET", 500))
    assert hide_successful_get(access("POST", 200))
