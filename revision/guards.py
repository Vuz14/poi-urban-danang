"""Process-local audit guard. Run stages in separate processes; not an OS sandbox."""
import contextlib
import threading
import os
import sys
from pathlib import Path

_guard_stack = []
_lock = threading.RLock()

def _audit(event, args):
    if not _guard_stack:
        return
    if event in {"subprocess.Popen", "os.system", "os.fork", "os.posix_spawn"}:
        raise PermissionError("Stage 1 prohibits child processes")
    if event not in {"open", "os.listdir", "os.scandir"} or not args:
        return
    path = args[0]
    if isinstance(path, int):
        raise PermissionError("Stage 1 prohibits opening pre-existing file descriptors")
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    resolved = str(Path(os.fsdecode(path)).resolve()).casefold()
    if "foody" in resolved or any(resolved == p or resolved.startswith(p + os.sep) for roots in _guard_stack for p in roots):
        raise PermissionError("Stage 1 cannot access target data: " + resolved)

sys.addaudithook(_audit)

@contextlib.contextmanager
def source_only(target_paths=()):
    roots = tuple(str(Path(p).resolve()).casefold() for p in target_paths)
    with _lock:
        _guard_stack.append(roots)
    try:
        yield
    finally:
        with _lock:
            _guard_stack.remove(roots)
