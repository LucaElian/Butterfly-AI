from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .observer import ObservationError, save_capture


def parser():
    p = argparse.ArgumentParser(description="ButterflyAI Computer Use: read-only observation")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("monitors", help="List physical monitors")
    sub.add_parser("windows", help="List visible top-level windows")
    inspect = sub.add_parser("inspect", help="Inspect one window's accessibility tree")
    inspect.add_argument("--hwnd", type=lambda s: int(s, 0), required=True)
    inspect.add_argument("--max-depth", type=int, default=3)
    inspect.add_argument("--max-nodes", type=int, default=80)
    capture = sub.add_parser("capture", help="Explicitly save a monitor screenshot locally")
    capture.add_argument("--monitor", type=int, required=True)
    capture.add_argument("--output", type=Path, required=True)
    return p


def main(argv=None, *, observer=None):
    args = parser().parse_args(argv)
    try:
        if observer is None:
            from .backends.windows import WindowsObserver
            observer = WindowsObserver()
        if args.command == "monitors":
            result = [asdict(m) for m in observer.monitors()]
        elif args.command == "windows":
            result = [asdict(w) for w in observer.windows()]
        elif args.command == "inspect":
            if args.hwnd <= 0:
                raise ObservationError("A positive window handle is required")
            result = observer.inspect(args.hwnd, max_depth=args.max_depth, max_nodes=args.max_nodes)
        else:
            result = {"saved": str(save_capture(observer, args.monitor, args.output))}
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 0
    except (ObservationError, OSError) as exc:
        print(f"Observation error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
