"""Entry point for `python -m trajgauge`."""

from __future__ import annotations

import sys


def _main() -> int:
    from trajgauge.cli import main

    return main()


if __name__ == "__main__":
    sys.exit(_main())
