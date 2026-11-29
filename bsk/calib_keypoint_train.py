"""训练球场 16 关键点热图头，复用现有线分割骨干。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bsk.calib_keypoint import (HALF_KEYPOINT_NAMES, KEYPOINT_NAMES, CourtKeypointDataset,
                                decode_heatmaps, world_half_keypoints, world_keypoints)
from bsk.calib_seg_net import CourtLineSegNet
from bsk.calib_seg_train import compute_class_weights
from bsk.court import COURTS


def heatmap_targets(points: torch.Tensor, visible: torch.Tensor, h: int, w: int,
                    sigma: float = 2.5) -> torch.Tensor:
    b, k, _ = points.shape
    points = torch.nan_to_num(points, nan=0.0, posinf=float(w - 1), neginf=0.0)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=points.device, dtype=points.dtype),
        torch.arange(w, device=points.device, dtype=points.dtype),
        indexing="ij",
    )
    x = points[:, :, 0].clamp(0, w - 1)[:, :, None, None]
    y = points[:, :, 1].clamp(0, h - 1)[:, :, None, None]
    target = torch.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return target * visible[:, :, None, None].to(target.dtype)


def run_epoch(model, loader, criterion, optimizer, device, train: bool, sigma: float = 2.5,
              loss_weights: dict[str, float] | None = None, world=None):
    weights = loss_weights or {"seg": 0.1, "kpt": 1.0, "coord": 1.0, "vis": 0.5}
    model.train(train)
    total = pixels = hits = visible_n = detected_n = ransac_ok = 0
    ransac_reproj: list[float] = []
    t0 = time.time()
    for images, masks, points, visible in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        points = points.to(device, non_blocking=True)
        visible = visible.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            seg_logits, kpt_logits, coords, vis_logits = model(images)
            target = heatmap_targets(points, visible, images.shape[2], images.shape[3], sigma)
            normalized = points.clone()
            normalized[..., 0] = 2.0 * normalized[..., 0] / max(images.shape[3] - 1, 1) - 1.0
            normalized[..., 1] = 2.0 * normalized[..., 1] / max(images.shape[2] - 1, 1) - 1.0
            normalized = torch.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=-1.0)
            coord_loss = F.smooth_l1_loss(coords, normalized, reduction="none")
            coord_loss = (coord_loss * visible[..., None]).sum() / (visible.sum() * 2).clamp_min(1)
            vis_loss = F.binary_cross_entropy_with_logits(vis_logits, visible.float())
            target_flat = target.flatten(2)
            target_flat = target_flat / target_flat.sum(-1, keepdim=True).clamp_min(1e-6)
            log_probs = F.log_softmax(kpt_logits.flatten(2), dim=-1)
            kpt_loss = -(target_flat * log_probs).sum(-1)
            kpt_loss = (kpt_loss * visible).sum() / visible.sum().clamp_min(1)
            seg_loss = criterion(seg_logits, masks)
            loss = (weights["seg"] * seg_loss + weights["kpt"] * kpt_loss
                    + weights["coord"] * coord_loss + weights["vis"] * vis_loss)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        total += float(loss.detach()) * len(images)
        with torch.no_grad():
            pred_coords, _heat_visible, _heat_response = decode_heatmaps(kpt_logits, threshold=-1e9)
            pred_visible = torch.sigmoid(vis_logits.detach()).cpu().numpy() >= 0.5
            gt = points.cpu().numpy()
            gt_visible = visible.cpu().numpy()
            error = np.linalg.norm(pred_coords - gt, axis=2)
            mask = gt_visible & pred_visible
            visible_n += int(gt_visible.sum())
            detected_n += int(mask.sum())
            pixels += float(error[mask].sum()) if mask.any() else 0.0
            hits += int((error[mask] <= 5.0).sum()) if mask.any() else 0
            if world is not None and not train:
                for sample_index in range(len(pred_coords)):
                    use = gt_visible[sample_index] & pred_visible[sample_index]
                    if int(use.sum()) < 4:
                        continue
                    H, inliers = cv2.findHomography(
                        world[use], pred_coords[sample_index][use], cv2.RANSAC, 4.0)
                    if H is None or inliers is None:
                        continue
                    ransac_ok += 1
                    src = np.column_stack([world[use], np.ones(int(use.sum()))]) @ H.T
                    projected = src[:, :2] / src[:, 2:3]
                    ransac_reproj.append(float(np.mean(np.linalg.norm(
                        projected - pred_coords[sample_index][use], axis=1))))
    return {
        "loss": total / max(len(loader.dataset), 1),
        "pixel_error_px": pixels / max(visible_n, 1),
        "pck5": hits / max(visible_n, 1),
        "visibility_recall": detected_n / max(visible_n, 1),
        "ransac_coverage": ransac_ok / max(len(loader.dataset), 1),
        "ransac_reproj_px": float(np.mean(ransac_reproj)) if ransac_reproj else None,
        "seconds": time.time() - t0,
    }


def export_onnx(model, checkpoint: dict, save_dir: Path, size: tuple[int, int],
                court_model: str, court_mode: str = "full") -> dict:
    import copy
    import onnxruntime as ort

    h, w = size
    device = next(model.parameters()).device
    dummy = torch.zeros(1, 3, h, w, dtype=torch.float32, device=device)
    onnx_path = save_dir / "best.onnx"
    model.eval()
    export_model = copy.deepcopy(model).eval()
    in_h, in_w = (h + 3) // 4, (w + 3) // 4
    pool = (max(1, (in_h + 3) // 4), max(1, (in_w + 6) // 7))
    stride = (max(1, (in_h - pool[0]) // 3), max(1, (in_w - pool[1]) // 6))
    export_model.coord_fc[0] = torch.nn.AvgPool2d(pool, stride=stride, ceil_mode=False)

    class ExportModel(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            seg, heatmaps, _coords, visibility = self.inner(x)
            return seg, heatmaps, visibility

    torch.onnx.export(
        ExportModel(export_model), dummy, onnx_path,
        input_names=["input"],
        output_names=["seg_logits", "kpt_heatmap", "visibility"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {"input": dummy.cpu().numpy()})
    meta = {
        "architecture": "CourtLineSegNet+KeypointHeads",
        "license": "Apache-2.0 project, BSD-3-Clause torchvision backbone",
        "court_model": court_model,
        "court_mode": court_mode,
        "input_hw": [h, w],
        "num_classes": 6,
        "class_names": ["background", "boundary", "three_point", "paint",
                        "center_line", "center_circle"],
        "keypoint_names": list(checkpoint.get("keypoint_names", KEYPOINT_NAMES)),
        "coord_space": "normalized_-1_1",
        "heatmap_space": "input_pixels",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "visibility_threshold": 0.5,
        "validation": checkpoint.get("val", {}),
        "onnx_outputs": {item.name: list(item.shape) for item in session.get_outputs()},
        "onnx_verified_shapes": [list(np.asarray(value).shape) for value in outputs],
    }
    (save_dir / "best.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    return {"onnx": str(onnx_path), "sidecar": str(save_dir / "best.json"),
            "output_shapes": meta["onnx_verified_shapes"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--size", default="540x960")
    parser.add_argument("--init-weights", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seg-loss-weight", type=float, default=0.1)
    parser.add_argument("--kpt-loss-weight", type=float, default=1.0)
    parser.add_argument("--coord-loss-weight", type=float, default=1.0)
    parser.add_argument("--vis-loss-weight", type=float, default=0.5)
    parser.add_argument("--augment", action="store_true",
                        help="仅当关键点语义翻转映射正确时启用")
    parser.add_argument("--real-augment", action="store_true",
                        help="训练集加入转播光照、模糊、压缩和计分条增强")
    parser.add_argument("--half", action="store_true", help="训练半场 16 关键点标定模型")
    parser.add_argument("--head-only", action="store_true", help="冻结骨干与共享关键点特征，只训练输出头")
    parser.add_argument("--export-onnx", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    h, w = (int(v) for v in args.size.lower().split("x"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = CourtKeypointDataset(args.data, (h, w), augment=args.augment,
                                    real_augment=args.real_augment, half=args.half)
    val_ds = CourtKeypointDataset(args.val_data, (h, w), augment=False, half=args.half)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=4,
                            pin_memory=True)
    keypoint_names = HALF_KEYPOINT_NAMES if args.half else KEYPOINT_NAMES
    model = CourtLineSegNet(num_keypoints=len(keypoint_names), pretrained=not args.no_pretrained).to(device)
    if args.init_weights:
        checkpoint = torch.load(args.init_weights, map_location=device, weights_only=False)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model_state = model.state_dict()
        if args.half and state["kpt.3.weight"].shape[0] == len(KEYPOINT_NAMES):
            source_rows = [0, 1, 6, 7, 10, 11, 14, 4, 5]
            if len(keypoint_names) > len(source_rows):
                source_rows += [10, 11, 6, 6, 7, 0, 1][:len(keypoint_names) - len(source_rows)]
            source_coord = [row for index in source_rows for row in (2 * index, 2 * index + 1)]
            for name, rows, source in (("kpt.3.weight", source_rows, source_rows),
                                        ("kpt.3.bias", source_rows, source_rows),
                                        ("vis_out.weight", source_rows, source_rows),
                                        ("vis_out.bias", source_rows, source_rows),
                                        ("coord_out.weight", source_coord, source_coord),
                                        ("coord_out.bias", source_coord, source_coord)):
                mapped = model_state[name].clone()
                mapped[rows] = state[name][source]
                state[name] = mapped
        compatible = {name: value for name, value in state.items()
                      if name in model_state and value.shape == model_state[name].shape}
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        print(f"init weights: missing={len(missing)} unexpected={len(unexpected)} "
              f"compatible={len(compatible)}")
    class_weights = compute_class_weights(args.data).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    if args.head_only:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith(("kpt.3.", "coord_out.", "vis_out."))
    backbone_params = [p for name, p in model.named_parameters()
                       if p.requires_grad and not name.startswith(("kpt.", "coord_", "vis_"))]
    keypoint_params = [p for name, p in model.named_parameters()
                       if p.requires_grad and name.startswith(("kpt.", "coord_", "vis_"))]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": keypoint_params, "lr": args.lr * 5.0},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    court_model = meta[0]["court_model"]
    world = world_half_keypoints(COURTS[court_model]) if args.half else world_keypoints(COURTS[court_model])
    args.save_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.save_dir / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        else:
            scheduler.last_epoch = start_epoch - 1
        print(f"resumed {args.resume} at epoch {start_epoch}")
    best_score = min((row["val"]["pixel_error_px"] + 200.0 * (1.0 - row["val"]["pck5"])
                      + 50.0 * (1.0 - row["val"]["visibility_recall"])
                      + 100.0 * (1.0 - row["val"].get("ransac_coverage", 0.0))
                      for row in history), default=float("inf"))
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} court={court_model}")
    loss_weights = {"seg": args.seg_loss_weight, "kpt": args.kpt_loss_weight,
                    "coord": args.coord_loss_weight, "vis": args.vis_loss_weight}
    for epoch in range(start_epoch, args.epochs):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, True,
                                  loss_weights=loss_weights, world=world)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, False,
                                loss_weights=loss_weights, world=world)
        scheduler.step()
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics, "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(json.dumps(row), flush=True)
        score = (val_metrics["pixel_error_px"] + 200.0 * (1.0 - val_metrics["pck5"])
                 + 50.0 * (1.0 - val_metrics["visibility_recall"])
                 + 100.0 * (1.0 - val_metrics["ransac_coverage"]))
        if score < best_score:
            best_score = score
            torch.save({
                "model": model.state_dict(), "epoch": epoch, "court_model": court_model,
                "keypoint_names": keypoint_names, "court_mode": "half" if args.half else "full",
                "input_size": [h, w],
                "val": val_metrics,
            }, args.save_dir / "best.pt")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "court_model": court_model, "keypoint_names": keypoint_names, "court_mode": "half" if args.half else "full",
                "input_size": [h, w],
        }, args.save_dir / "last.pt")
        (args.save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if args.export_onnx:
        best_path = args.save_dir / "best.pt"
        if best_path.exists():
            checkpoint = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            report = export_onnx(model, checkpoint, args.save_dir, (h, w), court_model,
                             "half" if args.half else "full")
            (args.save_dir / "export.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(report, ensure_ascii=False))
    print(f"saved {args.save_dir}")


if __name__ == "__main__":
    main()
