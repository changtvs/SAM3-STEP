"""Initialize git submodules and apply local patches required by SAM3-STEP."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAM3_SUBMODULE = ROOT / "submodules" / "sam3"
PATCH_DIR = ROOT / "sam3_patch"


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> int:
    """Execute a command and optionally exit on non-zero return codes."""
    print("+", " ".join(map(str, cmd)))
    result = subprocess.run(list(map(str, cmd)), cwd=str(cwd) if cwd else None)
    if check and result.returncode != 0:
        sys.exit(result.returncode)
    return result.returncode


def main() -> None:
    """Initialize submodules and idempotently apply all patches in `sam3_patch/`."""
    run(["git", "submodule", "update", "--init", "--recursive"], cwd=ROOT)

    if not SAM3_SUBMODULE.exists():
        raise SystemExit(f"Submodule path not found: {SAM3_SUBMODULE}")

    patches = sorted(PATCH_DIR.glob("*.patch"))
    if not patches:
        print(f"No patches found in {PATCH_DIR}")
        return

    for patch_path in patches:
        # Check if the patch has already been applied
        rc = run(
            ["git", "apply", "--reverse", "--check", str(patch_path)],
            cwd=SAM3_SUBMODULE,
            check=False,
        )
        if rc == 0:
            print(f"  - {patch_path.name} already applied, skipping")
            continue

        # Apply with 3-way merge to handle minor upstream changes gracefully
        run(
            ["git", "apply", "--3way", "--ignore-whitespace", str(patch_path)],
            cwd=SAM3_SUBMODULE,
        )
        print(f"  - applied {patch_path.name}")

    print("Done. SAM3 patches applied successfully.")


if __name__ == "__main__":
    main()
