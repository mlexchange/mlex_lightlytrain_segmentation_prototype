"""
wrapper.py
==========
MLflow pyfunc wrapper for a lightly_train semantic segmentation model.

predict() contract
------------------
  input : uint8 numpy array, shape (H, W, 3)   — single image, no batch dim
  output: int32 numpy array, shape (H, W)       — class index per pixel,
          resized back to the original input resolution
"""

from __future__ import annotations

import logging

import mlflow.pyfunc
import numpy as np

logger = logging.getLogger(__name__)


class LightlySegWrapper(mlflow.pyfunc.PythonModel):
    """
    mlflow.pyfunc.PythonModel wrapper for a lightly_train task model.

    Artifacts expected in the MLflow context:
        "checkpoint"  →  path to the .pt file produced by lightly_train
    """

    # Populated by load_context()
    task_model      = None
    device          = None
    image_normalize = None

    # ------------------------------------------------------------------
    # mlflow.pyfunc interface
    # ------------------------------------------------------------------

    def load_context(self, context) -> None:
        if context is None or not hasattr(context, "artifacts"):
            return

        import os
        ckpt_path = context.artifacts.get("checkpoint")
        if not ckpt_path or not os.path.exists(ckpt_path):
            logger.warning(
                f"Checkpoint not found at '{ckpt_path}' — "
                "skipping load_context (registration environment)"
            )
            return

        import torch
        import lightly_train

        logger.info(f"Loading lightly_train checkpoint: {ckpt_path}")

        self.task_model = lightly_train.load_model(ckpt_path)
        self.task_model.eval()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.task_model = self.task_model.to(self.device)

        self.image_normalize = self.task_model.image_normalize   # {mean, std}
        self.image_size      = tuple(self.task_model.image_size)      # (H, W)

        logger.info(f"Model ready — image_size={self.image_size}, device={self.device}")

    def predict(self, context, model_input: np.ndarray) -> np.ndarray:
        """
        Run inference on a single RGB image.

        Follows the official lightly_train inference approach:
        - Normalize only (no resize) before forward pass
        - Use _forward_logits + F.interpolate to get logits at original resolution
        - Apply internal_class_to_class mapping for correct class indices

        Args:
            context    : MLflow PythonModelContext (unused at inference time).
            model_input: uint8 numpy array, shape (H, W, 3).

        Returns:
            int32 numpy array, shape (H, W), with predicted class indices
            at the original input resolution.
        """
        if not isinstance(model_input, np.ndarray):
            raise ValueError(f"Expected numpy array, got {type(model_input)}")
        if model_input.ndim != 3 or model_input.shape[2] != 3:
            raise ValueError(
                f"Expected (H, W, 3) array, got shape {model_input.shape}"
            )

        import torch
        import torch.nn.functional as F

        original_h, original_w = model_input.shape[:2]

        # Normalize only — do NOT resize, _forward_logits handles sizing internally
        tensor = self._preprocess(model_input)   # (1, 3, H, W)

        with torch.no_grad():
            # Get raw logits at model's internal resolution
            logits = self.task_model._forward_logits(tensor)  # (1, K+1, H', W')
            logits = logits[:, :-1]                           # drop background logit → (1, K, H', W')

            # Resize logits back to original input resolution
            logits = F.interpolate(
                logits, size=(original_h, original_w), mode="bilinear"
            )  # (1, K, H, W)

            masks = logits.argmax(dim=1)   # (1, H, W)

            # Map internal class indices to actual class IDs
            masks = self.task_model.internal_class_to_class[masks]  # (1, H, W)

        return masks[0].cpu().numpy().astype(np.int32)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _preprocess(self, img: np.ndarray):
        """Convert a uint8 HWC numpy image to a normalised, resized NCHW tensor.
        Resizes short side to crop_size = min(image_size) matching the official
        lightly_train inference approach, before passing to _forward_logits."""
        import torch
        from torchvision import transforms

        crop_size = min(self.image_size)
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.image_normalize["mean"],
                std=self.image_normalize["std"],
            ),
            transforms.Resize(crop_size),   # resize short side, matching official code
        ])
        return transform(img).unsqueeze(0).to(self.device)   # (1, 3, H', W')