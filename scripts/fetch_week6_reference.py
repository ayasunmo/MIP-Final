"""Download immutable Week 6 team evidence from the svm branch snapshot.

Run from the repository root:
    python scripts/fetch_week6_reference.py

The commit SHA pins the evidence so later changes to the svm branch do not
silently change the inputs to this audit.
"""
from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = ROOT / "outputs" / "team_week6_reference"
SOURCE_COMMIT = "9a9d559a8e0e27447c39c1093ba8751ee3aff2e1"
BASE_URL = (
    "https://raw.githubusercontent.com/ayasunmo/MIP-Final/"
    f"{SOURCE_COMMIT}/"
)
FILES = (
    "outputs/results/week6/unified_metrics.csv",
    "outputs/results/week6/audit.json",
    "outputs/results/week6/predictions.csv",
)


def main() -> None:
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    for repository_path in FILES:
        url = BASE_URL + repository_path
        destination = REFERENCE_DIR / Path(repository_path).name
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "MIP-Week6-Evaluation-Audit/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                content = response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            raise SystemExit(f"Could not download {url}: {exc}") from exc

        if not content:
            raise SystemExit(f"Downloaded an empty file: {url}")
        destination.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        print(f"Downloaded {destination.relative_to(ROOT)} ({len(content):,} bytes)")
        print(f"  SHA-256: {digest}")

    print("\nWeek 6 reference evidence is ready.")
    print(f"Pinned source commit: {SOURCE_COMMIT}")


if __name__ == "__main__":
    main()
