"""Compatibility entry point for the authoritative V2 release builder."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v2.verify_release import main


if __name__ == "__main__":
    main()
