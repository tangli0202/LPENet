"""Structured channel pruning of a trained MobileNetV4 / LPENet backbone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lpenet.data import build_transform, load_source
from lpenet.pruning import prune_model, verification_error
from lpenet.utils import (count_macs, count_parameters, get_logger,
                          load_checkpoint, save_checkpoint, save_json,
                          resolve_device, set_seed)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="checkpoint of the dense backbone")
    p.add_argument("--ratio", type=float, default=0.2, help="global channel pruning ratio")
    p.add_argument("--scope", default="expand", choices=["expand", "all"],
                   help="'expand' prunes block-internal channels only (paper budget); "
                        "'all' also prunes stem / stage widths")
    p.add_argument("--min-keep", type=float, default=0.5,
                   help="minimum fraction of channels kept inside any single group")
    p.add_argument("--output", default="runs/prune/pruned.pt")
    p.add_argument("--report", default=None, help="JSON report path")
    p.add_argument("--data-dir", default=None, help="optional images used to verify logits")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    logger = get_logger("prune")

    state = load_checkpoint(args.checkpoint)
    class_names = state["meta"]["class_names"]
    cfg = dict(state["meta"]["model_cfg"])

    from lpenet.models import build_model
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    model.eval()

    before_params = count_parameters(model)
    before_macs = count_macs(model, (1, 3, args.img_size, args.img_size), torch.device("cpu"))
    logger.info(f"dense: {before_params / 1e6:.3f} M params, {before_macs / 1e9:.3f} G MACs")
    model.to(device)

    compact, stats = prune_model(model, args.ratio, args.min_keep,
                                 scope=args.scope, seed=args.seed)
    compact.cpu().eval()
    after_params = count_parameters(compact)
    after_macs = count_macs(compact, (1, 3, args.img_size, args.img_size), torch.device("cpu"))
    compact.to(device).eval()
    logger.info(f"pruned: {after_params / 1e6:.3f} M params, {after_macs / 1e9:.3f} G MACs "
                f"({stats.pruned_channels}/{stats.total_channels} channels, "
                f"real ratio {stats.ratio * 100:.2f}%)")

    verification = None
    if args.data_dir:
        samples, _ = load_source(args.data_dir, class_names)
        tf = build_transform(args.img_size, train=False, normalize=True)
        batch = torch.stack([
            tf(Image.open(s.path).convert("RGB")) for s in samples[:8]
        ]).to(device)
        verification = verification_error(model, compact, batch)
        logger.info(f"logit verification: {json.dumps(verification, indent=2)}")

    save_checkpoint(args.output, compact, class_names=class_names,
                    img_size=args.img_size,
                    normalization=state["meta"].get("normalization"),
                    extra={"pruning": {"ratio": args.ratio, "min_keep": args.min_keep,
                                       "stats": stats.__dict__,
                                       "verification": verification,
                                       "source": str(args.checkpoint)}})
    logger.info(f"compact checkpoint saved to {args.output}")

    report_path = args.report or str(Path(args.output).with_suffix(".json"))
    save_json(report_path, {
        "before": {"params": before_params, "macs": before_macs},
        "after": {"params": after_params, "macs": after_macs},
        "stats": stats.__dict__,
        "verification": verification,
    })

    print(f"{'group':<24}{'channels':>10}{'kept':>8}{'pruned':>8}")
    for group in stats.groups:
        print(f"{group['name']:<24}{group['channels']:>10}{group['kept']:>8}{group['pruned']:>8}")


if __name__ == "__main__":
    main()
