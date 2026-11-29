"""微调并导出 RF-DETR-S 职业比赛 10 类检测模型。"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

DEFAULT_DATA = Path("data/rfdetr_pro_v1")
DEFAULT_OUTPUT = Path("output/rfdetr_small_pro_10class_v1")
DEFAULT_PRETRAIN = Path("data/models/rfdetr_small_nba_10class.pth")


def train(data: Path = DEFAULT_DATA, output: Path = DEFAULT_OUTPUT,
          epochs: int = 30, batch_size: int = 8, resolution: int = 512,
          device: str = "cuda", workers: int = 2,
          pretrain_weights: str | Path = DEFAULT_PRETRAIN,
          resume: Path | None = None, lr: float | None = None,
          lr_encoder: float | None = None, early_stopping: int = 0,
          model_name: str = "rfdetr_small_pro_10class",
          head_rows: tuple[int, ...] | None = None) -> dict:
    from rfdetr import RFDETRSmall

    metadata = yaml.safe_load((data / "data.yaml").read_text(encoding="utf-8")) or {}
    names = metadata.get("names", [])
    if len(names) != 10:
        raise ValueError(f"需要 10 类数据，实际为 {len(names)} 类: {data}")
    for split in ("train", "valid", "test"):
        if not (data / split / "images").exists() or not (data / split / "labels").exists():
            raise FileNotFoundError(f"缺少 {split}/images 或 {split}/labels")

    output.mkdir(parents=True, exist_ok=True)
    model = RFDETRSmall(pretrain_weights=pretrain_weights, resolution=resolution,
                        num_classes=len(names), device=device)
    notes = {
        "dataset": str(data.resolve()),
        "classes": names,
        "source": "Roboflow NBA 10-class + FIBA U18 + NBA ball datasets (CC BY 4.0/MIT)",
        "architecture": "RF-DETR-S (Apache-2.0)",
    }
    train_kwargs = dict(
        dataset_dir=str(data.resolve()),
        output_dir=str(output.resolve()),
        epochs=epochs,
        batch_size=batch_size,
        device=device,
        num_workers=workers,
        tensorboard=False,
        wandb=False,
        run_test=True,
        notes=notes,
        seed=0,
        resume=str(resume.resolve()) if resume else None,
    )
    if lr is not None:
        train_kwargs["lr"] = lr
    if lr_encoder is not None:
        train_kwargs["lr_encoder"] = lr_encoder
    if early_stopping:
        train_kwargs["early_stopping"] = True
        train_kwargs["early_stopping_patience"] = int(early_stopping)
    if head_rows:
        train_kwargs["weight_decay"] = 0.0
    if head_rows:
        import torch
        from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

        config_kwargs = dict(train_kwargs)
        config_kwargs.pop("device", None)
        config_kwargs.pop("resolution", None)
        config = model.get_train_config(**config_kwargs)
        module = RFDETRModelModule(model.model_config, config)
        for parameter in module.model.parameters():
            parameter.requires_grad_(False)
        head = module.model.class_embed
        head.weight.requires_grad_(True)
        head.bias.requires_grad_(True)
        row_mask = torch.zeros(head.bias.numel(), dtype=head.weight.dtype)
        row_mask[list(head_rows)] = 1.0
        head.weight.register_hook(lambda grad: grad * row_mask.to(grad.device)[:, None])
        head.bias.register_hook(lambda grad: grad * row_mask.to(grad.device))
        datamodule = RFDETRDataModule(model.model_config, config)
        trainer = build_trainer(config, model.model_config,
                                accelerator="gpu" if str(device).startswith("cuda") else "cpu",
                                devices=1 if str(device).startswith("cuda") else None)
        trainer.fit(module, datamodule)
        model.model.model = module.model
    else:
        model.train(**train_kwargs)
    best = output / "checkpoint_best_total.pth"
    if not best.exists():
        candidates = sorted(output.glob("checkpoint_best_*.pth"))
        if not candidates:
            raise FileNotFoundError(f"训练结束但没有最佳权重: {output}")
        best = candidates[0]
    best_model = RFDETRSmall.from_checkpoint(str(best))
    onnx = best_model.export(output_dir=str(output.resolve()), format="onnx",
                             batch_size=1, dynamic_batch=False, fp16=False, notes=notes)
    model_dir = Path("data/models")
    model_dir.mkdir(parents=True, exist_ok=True)
    copied = model_dir / f"{model_name}.pth"
    shutil.copy2(best, copied)
    onnx_copy = model_dir / f"{model_name}.onnx"
    shutil.copy2(onnx, onnx_copy)
    (model_dir / f"{model_name}.json").write_text(json.dumps({
        "input_size": resolution,
        "class_names": names,
        "label_offset": 0,
        "mean": model.means,
        "std": model.stds,
        "architecture": "RF-DETR-S",
        "license": "Apache-2.0",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "data": str(data.resolve()), "output": str(output.resolve()),
        "best_checkpoint": str(best), "copied_to": str(copied),
        "onnx": str(onnx), "onnx_copy": str(onnx_copy),
        "epochs": epochs, "batch_size": batch_size,
        "resolution": resolution, "classes": names,
        "resume": str(resume.resolve()) if resume else None,
        "lr": lr, "lr_encoder": lr_encoder, "model_name": model_name,
        "head_rows": list(head_rows) if head_rows else None,
    }
    (output / "train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pretrain-weights", type=Path, default=DEFAULT_PRETRAIN)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-encoder", type=float, default=None)
    parser.add_argument("--early-stopping", type=int, default=0,
                        help="早停耐心轮数，0 表示关闭")
    parser.add_argument("--model-name", default="rfdetr_small_pro_10class")
    parser.add_argument("--head-rows", nargs="+", type=int, default=None,
                        help="只训练分类头指定类别行，其余权重保持冻结")
    args = parser.parse_args(argv)
    print(json.dumps(train(args.data, args.output, args.epochs, args.batch_size,
                           args.resolution, args.device, args.workers,
                           args.pretrain_weights, args.resume, args.lr,
                           args.lr_encoder, args.early_stopping,
                           args.model_name, tuple(args.head_rows) if args.head_rows else None),
                          ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())