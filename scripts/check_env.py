"""Report whether this machine can develop the project."""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
print(f"python {sys.version.split()[0]} (3.12 required)")
for tool in ("uv", "git", "node", "npm", "nvidia-smi"):
    print(f"{tool}: {shutil.which(tool) or 'not found'}")
print(f"free disk: {shutil.disk_usage(ROOT).free / 1e9:.0f} GB")
sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)
