import subprocess
import sys
from pathlib import Path


SCRIPTS_ROOT = Path(__file__).resolve().parents[1]


def run_script(name: str, arguments: list[str], dry_run: bool = False) -> None:
    command = [sys.executable, str(SCRIPTS_ROOT / name), *arguments]
    if dry_run:
        print("DRY-RUN:", subprocess.list2cmdline(command))
        return
    subprocess.run(command, check=True)
