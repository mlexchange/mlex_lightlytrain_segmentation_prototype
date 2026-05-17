import logging
import os
import random as _random
import tempfile
from pathlib import Path

import lightly_train
import mlflow
import numpy as np
from PIL import Image
from tiled.client import from_uri

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

_SHUFFLE_SEED = 42


def _build_dvc_report_from_log(log_path: Path, dvc_dir: Path) -> bool:
    """
    Reads lightly_train's train.log output and writes a dvclive HTML report.
    lightly_train writes lines like:
        Train Step 70/100 | Train Loss: 34.3055 | Train mIoU: 0.0883
        Val Step 1/1 | Val Loss: 35.7555 | Val mIoU: 0.0558

    Returns True if report was written successfully, False otherwise.
    """
    import re

    if not log_path.exists():
        logging.warning(f"train.log not found at {log_path}, skipping DVC report")
        return False

    try:
        from dvclive import Live

        dvc_dir.mkdir(parents=True, exist_ok=True)
        dvclive = Live(str(dvc_dir), report="html", save_dvc_exp=False)

        train_pattern = re.compile(
            r"Train Step (\d+)/\d+ \| Train Loss: ([\d.]+) \| Train mIoU: ([\d.]+)"
        )
        val_pattern = re.compile(
            r"Val Step \d+/\d+ \| Val Loss: ([\d.]+) \| Val mIoU: ([\d.]+)"
        )

        last_train_step = None
        last_val_key    = None
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                train_match = train_pattern.search(line)
                val_match   = val_pattern.search(line)
                if train_match:
                    step = int(train_match.group(1))
                    if step == last_train_step:
                        continue   # skip duplicate line
                    last_train_step = step
                    dvclive.log_metric("train/loss", float(train_match.group(2)))
                    dvclive.log_metric("train/miou", float(train_match.group(3)))
                    dvclive.next_step()
                elif val_match:
                    val_key = (val_match.group(1), val_match.group(2))
                    if val_key == last_val_key:
                        continue   # skip duplicate line
                    last_val_key = val_key
                    dvclive.log_metric("val/loss", float(val_match.group(1)))
                    dvclive.log_metric("val/miou", float(val_match.group(2)))

        dvclive.make_report()
        logging.info(f"DVC HTML report written to {dvc_dir}")
        return True

    except Exception as e:
        logging.warning(f"Could not build DVC report: {e}")
        return False


def save_split(pairs, img_dir: Path, msk_dir: Path, data_client, mask_array) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    for data_idx, mask_pos in pairs:
        fname = f"{data_idx:05d}.png"
        # Image: percentile-normalise to uint8 RGB
        img = np.array(data_client[data_idx]).squeeze().astype(np.float32)
        lo, hi = np.percentile(img, 1), np.percentile(img, 99)
        img = np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)
        img = (img * 255).astype(np.uint8)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)   # (H, W) -> (H, W, 3)
        Image.fromarray(img).save(img_dir / fname)
        # Mask: remap Seg App's -1 (unlabeled) -> 255 (lightly ignore)
        msk = mask_array[mask_pos].astype(np.int16)
        msk = np.where(msk == -1, 255, msk).astype(np.uint8)
        Image.fromarray(msk).save(msk_dir / fname)


def run_train(
    io_parameters,
    model_parameters,
    model_dir: str,
):
    """
    Run lightly_train finetuning for DINOv3 EoMT models.
    Input:
        io_parameters: IOParameters pydantic instance
        model_parameters: LightlyParameters pydantic instance
        model_dir: str, temporary directory for intermediate outputs
    """
    base_model = model_parameters.network
    logging.info(f"lightly_train base model: {base_model}")

    # Point lightly/torch caches into model_dir so nothing escapes the container
    os.environ["LIGHTLY_TRAIN_CACHE_DIR"]       = model_dir
    os.environ["LIGHTLY_TRAIN_MODEL_CACHE_DIR"] = model_dir
    os.environ["TORCH_HOME"]                    = model_dir

    # Connect to Tiled
    data_client = from_uri(
        io_parameters.data_tiled_uri, api_key=io_parameters.data_tiled_api_key
    )
    mask_container = from_uri(
        io_parameters.mask_tiled_uri, api_key=io_parameters.mask_tiled_api_key
    )

    if "mask_idx" not in mask_container.metadata:
        raise KeyError("Mask container is missing required 'mask_idx' metadata.")
    if "mask" not in mask_container.keys():
        raise KeyError("Mask container is missing required 'mask' array.")

    selected_indices = mask_container.metadata["mask_idx"]   # list of data slice ints
    mask_array = mask_container["mask"][:]                   # (N_annotated, H, W) int8

    # Build classes dict from annotation class metadata stored on the mask container.
    # DLSIA stores: {"0": {"label": "Class 1", "color": "#FFA200"}, ...}
    # lightly_train expects: {int: str}
    classes_meta = mask_container.metadata.get("classes", {})
    classes = {int(k): v["label"] for k, v in classes_meta.items()}
    classes[255] = "unknown"   # lightly_train ignore class

    logging.info(f"Classes: {classes}")
    logging.info(f"Annotated slices: {selected_indices}")

    with tempfile.TemporaryDirectory(prefix="lightly_data_") as tmp_dir:
        tmp_root = Path(tmp_dir)

        # Build and shuffle (data_idx, mask_idx) pairs
        all_pairs = list(zip(selected_indices, range(len(selected_indices))))
        _random.Random(_SHUFFLE_SEED).shuffle(all_pairs)

        val_n       = max(1, int(0.2 * len(all_pairs)))
        train_pairs = all_pairs[val_n:] if len(all_pairs) > val_n else all_pairs
        val_pairs   = all_pairs[:val_n]
        logging.info(f"Split: {len(train_pairs)} train, {len(val_pairs)} val pairs")

        save_split(train_pairs, tmp_root / "train" / "images", tmp_root / "train" / "masks", data_client, mask_array)
        save_split(val_pairs,   tmp_root / "val"   / "images", tmp_root / "val"   / "masks",   data_client, mask_array)

        # Resolve out_dir inside tmp_root so no external mount is needed
        safe_base = base_model.replace("/", "_")
        out_dir = str(tmp_root / "lightly_out" / safe_base)

        logging.info("Starting lightly_train.train_semantic_segmentation ...")
        lightly_train.train_semantic_segmentation(
            out=out_dir,
            model=base_model,
            overwrite=model_parameters.overwrite,
            resume_interrupted=model_parameters.resume_interrupted,
            steps=model_parameters.steps,
            devices=model_parameters.devices,
            num_nodes=model_parameters.num_nodes,
            num_workers=0,
            batch_size=model_parameters.batch_size_train,
            data={
                "train": {
                    "images": str(tmp_root / "train" / "images"),
                    "masks":  str(tmp_root / "train" / "masks"),
                },
                "val": {
                    "images": str(tmp_root / "val" / "images"),
                    "masks":  str(tmp_root / "val" / "masks"),
                },
                "classes":        classes,
                "ignore_classes": [255],
            },
            logger_args={
                "log_every_num_steps":     model_parameters.log_every_num_steps,
                "val_every_num_steps":     model_parameters.val_every_num_steps,
                "val_log_every_num_steps": model_parameters.val_log_every_num_steps,
            },
            save_checkpoint_args={
                "save_every_num_steps": model_parameters.save_every_num_steps,
                "save_last":            model_parameters.save_last,
                "save_best":            model_parameters.save_best,
            },
        )
        logging.info("lightly_train finetuning complete.")

        exported_dir = Path(out_dir) / "exported_models"
        logging.info(f"Exported models dir: {list(exported_dir.glob('*')) if exported_dir.exists() else 'not found'}")
        best_ckpt = exported_dir / "exported_best.pt"
        if not best_ckpt.exists():
            best_ckpt = exported_dir / "exported_last.pt"
            logging.warning("exported_best.pt not found, falling back to exported_last.pt")
            if not best_ckpt.exists():
                raise FileNotFoundError(
                    f"Neither exported_best.pt nor exported_last.pt found in {exported_dir}"
                )

        train_log = Path(out_dir) / "train.log"
        logging.info(f"train.log exists: {train_log.exists()}")
        dvc_dir = Path(model_dir) / "dvc_metrics"
        _build_dvc_report_from_log(train_log, dvc_dir)
        logging.info(f"DVC dir exists: {dvc_dir.exists()}, contents: {list(dvc_dir.glob('*')) if dvc_dir.exists() else []}")

        # Register model and upload artifacts to MLflow
        mlflow.set_tracking_uri(io_parameters.mlflow_uri)
        mlflow.set_experiment(io_parameters.uid_save)

        with mlflow.start_run(
            run_name=f"lightly_register_{io_parameters.uid_save}"
        ) as run:
            logging.info(f"MLflow Run ID: {run.info.run_id}")

            # Log hyperparameters
            mlflow.log_params({
                "network":          model_parameters.network,
                "base_model":       base_model,
                "num_classes":      model_parameters.num_classes,
                "steps":            model_parameters.steps,
                "batch_size_train": model_parameters.batch_size_train,
                "batch_size_val":   model_parameters.batch_size_val,
            })

            # Log DVC metrics to MLflow — always upload if dir exists (same as DLSIA)
            if dvc_dir.exists():
                mlflow.log_artifacts(str(dvc_dir), artifact_path="dvc_metrics")
                logging.info(f"DVC metrics logged to MLflow from {dvc_dir}")
            else:
                logging.warning(f"DVC dir not found at {dvc_dir}, skipping")

            # Log model to MLflow
            from mlex_lightly.wrapper import LightlySegWrapper

            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=LightlySegWrapper(),
                artifacts={"checkpoint": str(best_ckpt)},
                registered_model_name=io_parameters.uid_save,
                pip_requirements=[
                    "lightly-train==0.13.2",
                    "torch==2.9.1",
                    "torchvision==0.24.1",
                    "pytorch-lightning==2.6.0",
                    "Pillow",
                    "mlflow==2.22.0",
                ],
                code_path=["mlex_lightly/wrapper.py"],
            )
            logging.info(f"Model logged to MLflow with name: {io_parameters.uid_save}")