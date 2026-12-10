"""Command-line interface for multi-channel routing.

Usage::

    python -B -m cuelattice.routing request.json
    cat request.json | python -B -m cuelattice.routing

The JSON request/response schema is documented in ``cuelattice/routing/jsonio.py``.
Failure reports are emitted as ``{"ok": false, ...}`` on stdout with exit code 2
and never include gradients.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .errors import ChannelsNotReady, RoutingBatchError, RoutingError
from .jsonio import run_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cuelattice.routing",
        description="Multi-channel route compliance CTC analysis and batch gradients",
    )
    parser.add_argument("request_file", nargs="?", help="JSON request file (default: stdin)")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation (default 2)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.request_file:
            with open(args.request_file, "r", encoding="utf-8") as handle:
                payload = handle.read()
        else:
            payload = sys.stdin.read()
        result = run_payload(payload)
    except RoutingBatchError as error:
        report = {
            "ok": False,
            "error_type": "RoutingBatchError",
            "failures": [failure.to_dict() for failure in error.failures],
        }
        json.dump(report, sys.stdout, ensure_ascii=False, allow_nan=False, indent=args.indent)
        sys.stdout.write("\n")
        return 2
    except RoutingError as error:
        report = {"ok": False, "error_type": type(error).__name__, "error": str(error),
                  "kind": getattr(error, "kind", "routing")}
        if isinstance(error, ChannelsNotReady):
            report["missing"] = [ref.to_dict() for ref in error.missing]
        json.dump(report, sys.stdout, ensure_ascii=False, allow_nan=False, indent=args.indent)
        sys.stdout.write("\n")
        return 2
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        json.dump({"ok": False, "error_type": type(error).__name__, "error": str(error)},
                  sys.stdout, ensure_ascii=False, allow_nan=False, indent=args.indent)
        sys.stdout.write("\n")
        return 2

    json.dump(result.to_dict(), sys.stdout, ensure_ascii=False, allow_nan=False,
              indent=args.indent)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
