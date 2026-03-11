"""
RxVision CLI

Usage:
  rxvision scan                      # live camera demo
  rxvision scan --camera 1           # use specific camera
  rxvision scan --provider openai    # override provider
  rxvision extract image.jpg         # single image
  rxvision batch ./images/           # batch process a folder
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path


def _setup_logging(level: str = "INFO", fmt: str = "text", log_file: str = None) -> None:
    handlers = [logging.StreamHandler()]
    if log_file:
        from logging.handlers import RotatingFileHandler
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(log_file, maxBytes=5_242_880, backupCount=3, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        handlers=handlers,
        format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    )
    for noisy in ("httpx", "httpcore", "google.auth", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _build_pipeline(provider_override: str = None):
    from rxvision.core.config import get_config, get_secrets
    from rxvision.core.pipeline import ExtractionPipeline
    from rxvision.core.providers import build_provider

    cfg     = get_config()
    secrets = get_secrets()

    if provider_override:
        cfg.provider.primary = provider_override

    provider = build_provider(cfg, secrets)
    return ExtractionPipeline(provider, cfg), cfg


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_scan(args) -> None:
    """Live camera demo mode."""
    from rxvision.demo.scanner import LiveScanner
    pipeline, cfg = _build_pipeline(args.provider)
    scanner = LiveScanner(pipeline, cfg, camera_index=args.camera)
    scanner.run()


def cmd_extract(args) -> None:
    """Extract metadata from a single image file."""
    pipeline, _ = _build_pipeline(args.provider)
    result = asyncio.run(pipeline.process_file(args.image))

    if args.json:
        print(json.dumps({
            "id": result.id,
            "status": result.status,
            "provider": result.provider,
            "model": result.model,
            "data": result.data.as_dict(),
            "processing_time_ms": result.processing_time_ms,
        }, indent=2))
    else:
        d = result.data
        print(f"\nResult [{result.status.upper()}]  {result.processing_time_ms:.0f}ms  ({result.provider}/{result.model})")
        print(f"  Medicine     : {d.medicine_name or '—'}")
        print(f"  Manufacturer : {d.manufacturer  or '—'}")
        print(f"  Batch        : {d.batch_number  or '—'}")
        print(f"  MRP          : {'₹' + str(d.mrp) if d.mrp else '—'}")
        print(f"  Mfg Date     : {d.mfg_date    or '—'}")
        print(f"  Expiry Date  : {d.expiry_date or '—'}")


def cmd_batch(args) -> None:
    """Process all images in a directory."""
    import csv
    from datetime import datetime, timezone

    folder = Path(args.folder)
    images = sorted([
        p for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp")
        for p in folder.glob(ext)
    ])

    if not images:
        print(f"No images found in {folder}")
        sys.exit(1)

    pipeline, _ = _build_pipeline(args.provider)
    out_path = Path(args.output) if args.output else folder / f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"

    print(f"Processing {len(images)} images → {out_path}\n")

    fields = ["file", "status", "medicine_name", "manufacturer", "batch_number", "mrp", "mfg_date", "expiry_date", "time_ms"]
    rows = []

    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img_path.name} ... ", end="", flush=True)
        try:
            result = asyncio.run(pipeline.process_file(img_path))
            d = result.data
            rows.append({
                "file": img_path.name,
                "status": result.status,
                "medicine_name": d.medicine_name,
                "manufacturer": d.manufacturer,
                "batch_number": d.batch_number,
                "mrp": d.mrp,
                "mfg_date": d.mfg_date,
                "expiry_date": d.expiry_date,
                "time_ms": result.processing_time_ms,
            })
            print(f"{result.status} ({result.processing_time_ms:.0f}ms)")
        except Exception as exc:
            print(f"ERROR: {exc}")
            rows.append({"file": img_path.name, "status": "error"})

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    success = sum(1 for r in rows if r["status"] == "success")
    print(f"\nDone: {success}/{len(images)} successful  →  {out_path}")


# ── Parser ────────────────────────────────────────────────────────────────────

def main() -> None:
    from rxvision.core.config import get_config

    cfg = get_config()
    _setup_logging(cfg.logging.level, cfg.logging.format, cfg.logging.file)

    parser = argparse.ArgumentParser(
        prog="rxvision",
        description="RxVision — OCR + LLM pharmaceutical metadata extractor",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # rxvision scan
    p_scan = sub.add_parser("scan", help="Live camera demo mode")
    p_scan.add_argument("--camera",   type=int, default=None, help="Camera index (default: interactive)")
    p_scan.add_argument("--provider", type=str, default=None, help="Override provider (google|openai|anthropic|ollama)")
    p_scan.set_defaults(func=cmd_scan)

    # rxvision extract
    p_ext = sub.add_parser("extract", help="Extract from a single image file")
    p_ext.add_argument("image",       help="Path to image file")
    p_ext.add_argument("--provider",  type=str, default=None)
    p_ext.add_argument("--json",      action="store_true", help="Output JSON")
    p_ext.set_defaults(func=cmd_extract)

    # rxvision batch
    p_bat = sub.add_parser("batch", help="Batch process a folder of images")
    p_bat.add_argument("folder",      help="Directory containing images")
    p_bat.add_argument("--provider",  type=str, default=None)
    p_bat.add_argument("--output",    type=str, default=None, help="Output CSV path")
    p_bat.set_defaults(func=cmd_batch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
