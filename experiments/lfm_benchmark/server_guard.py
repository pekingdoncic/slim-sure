"""Entrypoint guard. Import only the standard library before checking the host."""
import os
import platform
import socket
import subprocess
from pathlib import Path

BASE = Path(__file__).absolute().parent

def check_identity(system, short_host, release, expected):
    if system != "Linux" or short_host != expected or any(x in release.lower() for x in ("wsl", "microsoft")):
        raise PermissionError("BLOCKED_WRONG_HOST")

def require_server():
    try:
        check_identity(platform.system(), socket.gethostname().split(".")[0], platform.release(),
                       os.environ.get("LFM_EXPECTED_HOST", "ai-px"))
        if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
            raise PermissionError("BLOCKED_WRONG_HOST: container provenance unavailable")
        root = Path(subprocess.check_output(["git", "-C", str(BASE), "rev-parse", "--show-toplevel"],
                                            text=True).strip()).resolve()
        if BASE != BASE.resolve() or BASE != root / "experiments/lfm_benchmark" or not (root / "src/slim.py").is_file():
            raise PermissionError("BLOCKED_WRONG_HOST: repository identity")
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        return root
    except PermissionError as exc:
        import sys
        print(str(exc),file=sys.stderr)
        raise SystemExit(73) from exc

if __name__ == "__main__":
    print(require_server())
