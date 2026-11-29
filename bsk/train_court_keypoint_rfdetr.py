"""按 Roboflow 官方方案训练 RF-DETR Keypoint 球场关键点模型。"""

from __future__ import annotations

import argparse
from pathlib import Path

from rfdetr import RFDETRKeypointPreview
from rfdetr.config import KeypointTrainConfig, MultiScale
from rfdetr.datasets._keypoint_schema import infer_coco_keypoint_schema
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path("data/external/basketball_court_keypoints_v22"))
    parser.add_argument("--output", type=Path,
                        default=Path("checkpoints/rfdetr_court_keypoint_nba_v1"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, default=576)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    schema = infer_coco_keypoint_schema(args.data / "train" / "_annotations.coco.json")
    variant = RFDETRKeypointPreview(
        num_classes=len(schema.class_names),
        num_keypoints_per_class=schema.num_keypoints_per_class,
        resolution=args.resolution,
    )
    config = KeypointTrainConfig(
        dataset_file="roboflow",
        dataset_dir=str(args.data),
        output_dir=str(args.output),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        lr_encoder=args.lr,
        class_names=schema.class_names,
        keypoint_oks_sigmas=schema.keypoint_oks_sigmas,
        keypoint_flip_pairs=[],
        num_workers=args.num_workers,
        best_model_metric="map",
        skip_best_epochs=0,
        multi_scale=MultiScale.OFF,
        expanded_scales=False,
        resume=str(args.resume) if args.resume else None,
    )
    datamodule = RFDETRDataModule(variant.model_config, config)
    model_module = RFDETRModelModule(variant.model_config, config)
    trainer = build_trainer(config, variant.model_config)
    trainer.fit(model_module, datamodule=datamodule)


if __name__ == "__main__":
    main()
