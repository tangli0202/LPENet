"""Train LPENet (dense / sparsity-aware / pruned-fine-tuning)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lpenet.data import IMAGENET_MEAN, IMAGENET_STD, build_loaders, build_transform
from lpenet.engine import build_optimizer, build_scheduler, evaluate, fit
from lpenet.losses import LPENetLoss
from lpenet.models import build_model, enhance_model
from lpenet.utils import (count_macs, count_parameters, format_report, get_logger,
                          load_checkpoint, parse_args_with_config,
                          plot_confusion_matrix, resolve_device, save_json, set_seed)


def parse_int_list(text: str) -> List[int]:
    if not text:
        return []
    return [int(x) for x in text.replace(" ", "").split(",") if x]


def parse_float_pair(text: str):
    values = [float(x) for x in text.replace(" ", "").split(",") if x]
    if len(values) != 2:
        raise ValueError(f"Expected two floats, got '{text}'")
    return values[0], values[1]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None)

    # data
    p.add_argument("--train-dir", default=None,
                   help="train dir or manifest .csv (required unless given in --config)")
    p.add_argument("--val-dir", default=None)
    p.add_argument("--test-dir", default=None)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--balanced", action="store_true", help="class-balanced sampler")
    p.add_argument("--color-jitter", type=float, default=0.2)
    p.add_argument("--no-normalize", action="store_true")

    # model
    p.add_argument("--arch", default="mnv4_conv_s")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--act", default="relu",
                   choices=["relu", "leakyrelu", "silu", "hardswish", "dyrelu"])
    p.add_argument("--ela-stages", default="", help="e.g. '1,2' (empty = disabled)")
    p.add_argument("--ela-kernel", type=int, default=5)
    p.add_argument("--dropblock-stages", default="", help="e.g. '1,2' (empty = disabled)")
    p.add_argument("--dropblock-size", type=int, default=7)
    p.add_argument("--dropblock-keep", default="0.9,0.7",
                   help="linear annealing from start to end keep probability")
    p.add_argument("--init", default=None, help="initial weights (e.g. pruned checkpoint)")
    p.add_argument("--resume", default=None, help="resume full training state")

    # optimisation
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--optimizer", default="nadam",
                   choices=["nadam", "adamw", "adam", "sgd"])
    p.add_argument("--warmup-epochs", type=int, default=0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--sparsity", type=float, default=0.0, help="lambda for BN gamma L1")
    p.add_argument("--max-grad-norm", type=float, default=0.0)

    # bookkeeping
    p.add_argument("--output", default="runs/lpenet")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--monitor", default="accuracy", choices=["accuracy", "macro_f1"])
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--no-amp", action="store_true")
    return p


def main() -> None:
    args = parse_args_with_config(build_parser())
    if not args.train_dir:
        raise SystemExit("--train-dir is required (CLI or config key 'train_dir')")
    set_seed(args.seed, deterministic=False)
    device = resolve_device(args.device)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("lpenet", str(output_dir / "train.log"))
    logger.info(f"device={device}  output={output_dir}")

    normalize = not args.no_normalize
    train_tf = build_transform(args.img_size, train=True, normalize=normalize,
                               color_jitter=args.color_jitter)
    eval_tf = build_transform(args.img_size, train=False, normalize=normalize)
    loaders, class_names = build_loaders(args.train_dir, args.val_dir, args.test_dir,
                                         train_tf, eval_tf, args.batch_size,
                                         args.workers, balanced=args.balanced)
    num_classes = len(class_names)
    logger.info(f"classes ({num_classes}): {class_names}")

    # ------------------------------------------------------------------ #
    # Model
    # ------------------------------------------------------------------ #
    if args.init:
        state = load_checkpoint(args.init)
        cfg = dict(state["meta"]["model_cfg"])
        cfg["num_classes"] = num_classes
        model = build_model(cfg)
        incompatible = model.load_state_dict(state["model"], strict=False)
        logger.info(f"initialised from {args.init}: "
                    f"missing={len(incompatible.missing_keys)} unexpected={len(incompatible.unexpected_keys)}")
        saved_classes = state["meta"].get("class_names")
        if saved_classes and list(saved_classes) != list(class_names):
            raise ValueError(f"Class order mismatch: checkpoint {saved_classes} vs data {class_names}")
        img_size = args.img_size
        normalization = {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)} if normalize else {}
    else:
        model = build_model({"arch": args.arch, "num_classes": num_classes,
                             "dropout": args.dropout})
        img_size = args.img_size
        normalization = {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)} if normalize else {}

    # add the post-pruning modules only when they are not already present
    ela_stages = parse_int_list(args.ela_stages)
    dropblock_stages = parse_int_list(args.dropblock_stages)
    if args.act == "dyrelu" and model.act_name != "dyrelu":
        model.enable_dyrelu()
    if ela_stages and not model.ela_stages:
        model.enable_ela(ela_stages, args.ela_kernel)
    if dropblock_stages and not model.dropblock_stages:
        model.enable_dropblock(dropblock_stages, args.dropblock_size,
                               parse_float_pair(args.dropblock_keep)[1])

    n_params = count_parameters(model)
    macs = count_macs(model, (1, 3, img_size, img_size), device=torch.device("cpu"))
    model.to(device)
    logger.info(f"model: {n_params / 1e6:.2f} M parameters, {macs / 1e9:.3f} G MACs "
                f"({macs * 2 / 1e9:.3f} G FLOPs)")

    # ------------------------------------------------------------------ #
    # Optimisation
    # ------------------------------------------------------------------ #
    criterion = LPENetLoss(label_smoothing=args.label_smoothing, sparsity=args.sparsity)
    optimizer = build_optimizer(model, args.optimizer, args.lr, args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs, args.min_lr, args.warmup_epochs)

    start_epoch = 0
    if args.resume:
        state = load_checkpoint(args.resume)
        model.load_state_dict(state["model"])
        if state.get("optimizer"):
            optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state.get("epoch", 0))
        logger.info(f"resumed from {args.resume} at epoch {start_epoch}")

    amp = (not args.no_amp) and device.type == "cuda"
    dropblock_schedule = parse_float_pair(args.dropblock_keep) if dropblock_stages else None

    result = fit(
        model, loaders["train"], loaders["val"],
        epochs=args.epochs, optimizer=optimizer, scheduler=scheduler,
        criterion=criterion, device=device, output_dir=str(output_dir),
        class_names=class_names, img_size=img_size, normalization=normalization,
        amp=amp, start_epoch=start_epoch, monitor=args.monitor,
        dropblock_schedule=dropblock_schedule,
        log_interval=args.log_interval, max_grad_norm=args.max_grad_norm,
        logger=logger,
    )
    logger.info(f"training finished: best {result['best']}")

    # ------------------------------------------------------------------ #
    # Final test evaluation
    # ------------------------------------------------------------------ #
    if loaders["test"] is not None:
        best_path = output_dir / "best.pt"
        eval_path = best_path if best_path.exists() else output_dir / "last.pt"
        ckpt = load_checkpoint(str(eval_path))
        model.load_state_dict(ckpt["model"])
        metrics, _ = evaluate(model, loaders["test"], device, num_classes, amp=amp)
        report = format_report(metrics, class_names)
        logger.info("test results:\n" + report)
        (output_dir / "test_report.txt").write_text(report, encoding="utf-8")
        save_json(str(output_dir / "test_metrics.json"), metrics)
        plot_confusion_matrix(metrics["confusion_matrix"], class_names,
                              str(output_dir / "confusion_matrix.png"),
                              title="LPENet - test set")
        metrics_plot = {k: metrics[k] for k in
                        ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
        logger.info(f"test metrics: {json.dumps(metrics_plot, indent=2)}")


if __name__ == "__main__":
    main()
