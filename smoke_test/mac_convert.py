"""Convert the merged model, or the base model it is compared with, to MLX format on the Mac.

python mac_convert.py RUN_DIR/merged models/smoke-1-8bit --bits 8
python mac_convert.py models/base models/base-8bit --bits 8 --base
"""

import argparse
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merged", type=Path, help="merged folder downloaded from Drive")
    parser.add_argument("output", type=Path, help="new folder for the MLX model")
    parser.add_argument("--bits", type=int, choices=[4, 8, 16], default=8, help="16 keeps bfloat16")
    parser.add_argument("--base", action="store_true", help="the folder is the untouched base model")
    args = parser.parse_args()

    if not args.base and not (args.merged / "MERGE_COMPLETE").exists():
        sys.exit(f"{args.merged} is not a finished merge, or the download is incomplete.")
    if args.output.exists():
        sys.exit(f"{args.output} already exists.")
    weights = sum(f.stat().st_size for f in args.merged.glob("*.safetensors"))
    if not weights:
        sys.exit(f"{args.merged} has no model weights.")
    index = args.merged / "model.safetensors.index.json"
    if index.exists():
        expected = set(json.loads(index.read_text())["weight_map"].values())
        missing = sorted(n for n in expected if not (args.merged / n).exists())
        if missing:
            sys.exit(f"Missing weight files, download again: {', '.join(missing)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    needed = weights * args.bits / 16 * 1.1
    if shutil.disk_usage(args.output.parent).free < needed:
        sys.exit(f"Not enough disk space: about {needed / 1e9:.1f} GB is needed.")

    from mlx_lm import convert

    quantize = {"quantize": True, "q_bits": args.bits} if args.bits < 16 else {}
    convert(str(args.merged), mlx_path=str(args.output), **quantize)
    (args.output / "conversion.json").write_text(
        json.dumps(
            {"source": str(args.merged), "bits": args.bits}
            | {p: version(p) for p in ("mlx", "mlx-lm", "transformers")},
            indent=2,
        )
    )
    print(f"MLX model saved to {args.output}")


if __name__ == "__main__":
    main()
