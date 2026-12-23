"""Fail when documented final-paper reproduction gaps remain unresolved."""

import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    status = json.loads((root / "docs/paper_reproduction_status.json").read_text())
    unresolved = [item for item in status["components"] if item["status"] != "verified"]
    for item in unresolved:
        print(f"{item['status'].upper()}: {item['component']}: {item['missing']}")
    if unresolved:
        print(f"{len(unresolved)} final-paper reproduction components remain unresolved.")
        return 1
    print("All documented final-paper reproduction components are verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
