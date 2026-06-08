import logging

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def run_inference(data_client, selected_indices, model, seg_client, n_frames):
    """
    Run inference using a lightly_train pyfunc model loaded from MLflow.

    Follows DLSIA-style: data_client, seg_client, and model are all prepared
    by main.py and passed in. This function only runs inference and writes results.

    model.predict() contract (from LightlySegWrapper):
        input : uint8 numpy array, shape (H, W, 3)
        output: int32 numpy array, shape (H, W)

    Input:
        data_client: Tiled array client for reading raw frames
        selected_indices: list of int or None, annotated slice indices
        model: loaded mlflow.pyfunc model
        seg_client: Tiled array client for writing segmentation results
        n_frames: int, total number of frames to infer
    """
    logging.info(f"Starting lightly inference on {n_frames} frames")

    for idx in range(n_frames):
        # Resolve the actual data slice index.
        # selected_indices is set when inference runs on annotated slices only
        # (partial inference after training). For full-dataset inference it is None.
        data_idx = selected_indices[idx] if selected_indices is not None else idx

        # Read raw frame and normalise to uint8
        raw = np.array(data_client[data_idx]).squeeze().astype(np.float32)
        lo, hi = np.percentile(raw, 1), np.percentile(raw, 99)
        img = np.clip((raw - lo) / (hi - lo + 1e-8), 0, 1)
        img = (img * 255).astype(np.uint8)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)   # (H, W) -> (H, W, 3)

        # lightly_train predict returns (H, W) int32
        result = model.predict(img).astype(np.int8)

        # write_block expects (1, H, W) because seg_client was allocated with
        # shape (N, H, W) and chunks of (1, H, W)
        seg_client.write_block(result[np.newaxis], block=(idx, 0, 0))
        logging.info(f"Frame {idx+1}/{n_frames} lightly result saved to Tiled")