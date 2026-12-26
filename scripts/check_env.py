"""Report whether this machine can build the project. Exit 1 if a required tool is missing."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *cmd[1:]], check=False, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def version(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in text.lstrip("v").split(".")[:2])


def main() -> int:
    ok = True

    def report(name: str, good: bool, detail: str, required: bool = True) -> None:
        nonlocal ok
        print(f"[{'OK' if good else 'FAIL' if required else 'WARN'}] {name}: {detail}")
        ok = ok and (good or not required)

    node = run(["node", "--version"])
    report("node >= 22.12", bool(node) and version(node) >= (22, 12), node or "not found")
    py = sys.version_info
    report("python 3.12", py[:2] == (3, 12), sys.version.split()[0], required=False)
    for tool in ("pnpm", "git"):
        found = run([tool, "--version"])
        report(tool, bool(found), found or "not found")
    uv = run(["uv", "--version"])
    report("uv", bool(uv), uv or "not found (pip also works)", required=False)
    gpu = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    report("NVIDIA GPU", bool(gpu), gpu or "none detected; training will be slow", required=False)
    report(".env", (ROOT / ".env").exists(), "present" if (ROOT / ".env").exists() else "copy .env.example")
    free = shutil.disk_usage(ROOT).free / 1e9
    report("disk >= 80 GB (full INCLUDE)", free >= 80, f"{free:.0f} GB free", required=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
