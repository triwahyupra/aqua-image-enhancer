"""Enhance a folder of underwater images from the command line.

    python cli.py photos/ enhanced/ --preset deep-blue --format jpg --csv metrics.csv

Useful for large batches that are too big to upload in the browser.
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

from enhancer import IMAGE_EXTS, PRESETS, WB_METHODS, batch_metrics_df, enhance_batch

PRESET_KEYS = {name.lower().replace(" ", "-"): name for name in PRESETS}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Enhance underwater images.")
    p.add_argument("input", help="an image file or a folder of images")
    p.add_argument("output", help="folder for the enhanced images")
    p.add_argument("--preset", choices=sorted(PRESET_KEYS), default="balanced")
    p.add_argument("--wb", choices=WB_METHODS, help="color correction method")
    p.add_argument("--wb-strength", type=float)
    p.add_argument("--clip", type=float, help="CLAHE clip limit (0 = off)")
    p.add_argument("--tile", type=int, help="CLAHE tile size")
    p.add_argument("--gamma", type=float)
    p.add_argument("--format", choices=["png", "jpg"], default="png")
    p.add_argument("--csv", help="write before/after metrics to this CSV file")
    args = p.parse_args(argv)

    src = Path(args.input)
    if src.is_dir():
        paths = sorted(f for f in src.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    elif src.is_file():
        paths = [src]
    else:
        print(f"Error: not found: {src}", file=sys.stderr)
        return 2
    if not paths:
        print(f"Error: no images found in {src}", file=sys.stderr)
        return 2

    params = PRESETS[PRESET_KEYS[args.preset]]
    overrides = {"wb_method": args.wb, "wb_strength": args.wb_strength,
                 "clip_limit": args.clip, "tile_size": args.tile, "gamma": args.gamma}
    params = replace(params, **{k: v for k, v in overrides.items() if v is not None})

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = enhance_batch([(f.name, f.read_bytes()) for f in paths], params, args.format,
                          progress=lambda i, n: print(f"\r{i}/{n}", end="", flush=True))
    print()
    failed = 0
    for item in items:
        if item.error:
            failed += 1
            print(f"FAILED  {item.name}: {item.error}")
        else:
            (out_dir / item.output_name).write_bytes(item.data)
            print(f"ok      {item.name} -> {item.output_name}")
    if args.csv:
        batch_metrics_df(items).to_csv(args.csv, index=False)
        print(f"Metrics written to {args.csv}")
    print(f"{len(items) - failed} of {len(items)} images enhanced.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
