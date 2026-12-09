"""A separate source-bound synthesis mode; PV remains the default controller."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.source_first_device_extraction import SourceError
from .pipeline import extract_to_directory
from .schema import PACK_PATH


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--run-local", action="store_true")
    mode.add_argument("--responses-json", type=Path)
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--domain-pack", type=Path, default=PACK_PATH)
    parser.add_argument("--max-model-calls", type=int, default=16)
    parser.add_argument("--sqlite", type=Path, help="Optional NEW synthesis-only SQLite file.")
    args = parser.parse_args(argv)
    try:
        summary = extract_to_directory(args.source_manifest.resolve(), args.out_dir.resolve(),
                                       mode="prepare" if args.prepare_only else "local" if args.run_local else "responses",
                                       responses_path=args.responses_json, model=args.model, max_model_calls=args.max_model_calls,
                                       pack_path=args.domain_pack, sqlite_path=args.sqlite)
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] in {"prepared_only", "complete_for_review"} else 3
    except (SourceError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "stopped", "error": str(exc), "approved_additions": 0}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
