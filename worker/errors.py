"""Name the step that failed, so an error says where the code broke."""

import errno
from contextlib import contextmanager


class StepError(RuntimeError):
    """A failure with the name of the step it happened in."""


def describe(exc: BaseException) -> str:
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return f"the disk is full ({exc})"
    text = str(exc)
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


@contextmanager
def step(name: str):
    try:
        yield
    except StepError:
        raise  # The innermost step name is the most precise.
    except Exception as exc:
        raise StepError(f"{name} failed: {describe(exc)}") from exc
