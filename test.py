"""Evaluate a trained LPENet checkpoint on a test set."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lpenet.data import KernelDataset, build_dataloader, build_transform, load_source
from lpenet.engine import evaluate
from lpenet.utils import (GradCAM, count_macs, count_parameters, format_report,
                          get_logger, measure_latency, model_from_checkpoint,
                          parse_args_with_config, plot_confusion_matrix,
                          resolve_device, save_gradcam, save_json)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", required=True, help="test dir or manifest .csv")
    p.add_argument("--output-dir", default="runs/lpenet_test")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--grad-cam", type=int, default=0, help="number of Grad-CAM samples to save")
    p.add_argument("--latency", action="store_true", help="measure latency / throughput")
    p.add_argument("--save-preds", action="store_true")
    return p


def main() -> None:
    args = parse_args_with_config(build_parser())
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("lpenet_test", str(output_dir / "test.log"))

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    class_names = ckpt["meta"]["class_names"]
    normalization = ckpt["meta"].get("normalization") or {}
    img_size = int(ckpt["meta"].get("img_size", args.img_size))

    model = model_from_checkpoint(args.checkpoint, device=device)
    model.eval()
    n_params = count_parameters(model)
    macs = count_macs(model, (1, 3, img_size, img_size), device=device)
    logger.info(f"{Path(args.checkpoint).name}: {n_params / 1e6:.2f} M params, "
                f"{macs / 1e9:.3f} G MACs ({macs * 2 / 1e9:.3f} G FLOPs)")

    samples, data_classes = load_source(args.data_dir, class_names)
    if list(data_classes) != list(class_names):
        raise ValueError(f"Test classes {data_classes} != checkpoint classes {class_names}")
    logger.info(f"test set: {len(samples)} images, classes={class_names}")

    tf = build_transform(img_size, train=False, normalize=bool(normalization),
                         mean=normalization.get("mean", (0.485, 0.456, 0.406)),
                         std=normalization.get("std", (0.229, 0.224, 0.225)))
    dataset = KernelDataset(samples, tf, return_path=True)
    loader = build_dataloader(dataset, args.batch_size, False, args.workers)

    amp = (not args.no_amp) and device.type == "cuda"
    metrics, _ = evaluate(model, loader, device, len(class_names), amp=amp)
    report = format_report(metrics, class_names)
    print(report)
    (output_dir / "test_report.txt").write_text(report, encoding="utf-8")
    save_json(str(output_dir / "test_metrics.json"), metrics)
    plot_confusion_matrix(metrics["confusion_matrix"], class_names,
                          str(output_dir / "confusion_matrix.png"),
                          title=f"{Path(args.checkpoint).stem} - test set")

    if args.save_preds:
        rows = []
        with torch.no_grad():
            for images, targets, paths in loader:
                images = images.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    logits = model(images)
                probs = logits.softmax(dim=1)
                conf, preds = probs.max(dim=1)
                for path, target, pred, prob in zip(paths, targets.tolist(),
                                                    preds.cpu().tolist(), conf.cpu().tolist()):
                    rows.append(dict(path=path, true=class_names[target],
                                     pred=class_names[pred], confidence=round(prob, 6),
                                     correct=int(target == pred)))
        with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"predictions saved to {output_dir / 'predictions.csv'}")

    if args.grad_cam > 0:
        cam_dir = output_dir / "gradcam"
        cam_dir.mkdir(parents=True, exist_ok=True)
        target_layer = model.stages[-1]
        cam = GradCAM(model, target_layer)
        for i in range(min(args.grad_cam, len(dataset))):
            image, label, path = dataset[i]
            input_tensor = image.unsqueeze(0).to(device)
            heat = cam(input_tensor, class_idx=None)
            save_gradcam(image, heat, str(cam_dir / f"{i:03d}_{class_names[label]}.png"))
        cam.remove()
        logger.info(f"Grad-CAM heatmaps saved to {cam_dir}")

    if args.latency:
        latency = measure_latency(model, (1, 3, img_size, img_size), device=device,
                                  use_amp=amp)
        logger.info(f"latency: {latency}")
        save_json(str(output_dir / "latency.json"), latency)


if __name__ == "__main__":
    main()
