import argparse
import logging
import os
import tempfile

import mlflow
import numpy as np
import yaml
from tiled.client import from_uri

from mlex_lightly.inference import run_inference
from mlex_lightly.train import run_train
from mlex_lightly.utils.params_validation import validate_parameters
from mlex_lightly.utils.tiled import prepare_tiled_containers

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("yaml_path", type=str, help="path of yaml file for parameters")
    parser.add_argument("--train", action="store_true", help="train the model")

    # Load parameters
    args = parser.parse_args()
    with open(args.yaml_path, "r") as file:
        parameters = yaml.safe_load(file)
    logging.info("Parameters loaded from yaml file.")

    io_parameters, model_parameters = validate_parameters(
        parameters, is_training=args.train
    )
    logging.info("Parameters validated successfully.")

    # Setup MLflow
    os.environ["MLFLOW_TRACKING_USERNAME"] = io_parameters.mlflow_tracking_username
    os.environ["MLFLOW_TRACKING_PASSWORD"] = io_parameters.mlflow_tracking_password
    mlflow.set_tracking_uri(io_parameters.mlflow_uri)
    logging.info(f"Setting MLflow tracking uri: {io_parameters.mlflow_uri}")

    # Always use temporary directory for DVC metrics
    model_dir = tempfile.mkdtemp(prefix=f"{io_parameters.uid_save}_")
    logging.info(f"Using temporary directory: {model_dir}")

    if args.train:
        run_train(io_parameters, model_parameters, model_dir)
        logging.info("Training completed successfully.")
    else:
        # Connect to Tiled data
        data_client = from_uri(
            io_parameters.data_tiled_uri, api_key=io_parameters.data_tiled_api_key
        )

        # Resolve selected indices
        selected_indices = None
        if io_parameters.mask_tiled_uri:
            mask_container = from_uri(
                io_parameters.mask_tiled_uri, api_key=io_parameters.mask_tiled_api_key
            )
            selected_indices = mask_container.metadata.get("mask_idx")

        n_frames = (
            len(selected_indices) if selected_indices is not None else data_client.shape[0]
        )

        # Load model to get its output image_size, which may differ from raw data shape
        # since lightly_train resizes internally
        if io_parameters.mlflow_model:
            model_name = io_parameters.mlflow_model
        elif io_parameters.uid_retrieve:
            model_name = io_parameters.uid_retrieve
        else:
            raise ValueError(
                "Either mlflow_model or uid_retrieve must be provided for inference mode"
            )
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/latest")
        logging.info("Model loaded for shape resolution.")

        # Get output H/W from the underlying task model's image_size
        image_size = model._model_impl.python_model.image_size   # (H, W)
        out_h, out_w = image_size
        dataset_shape = (n_frames, out_h, out_w)
        logging.info(f"Output shape: {dataset_shape}")

        seg_client = prepare_tiled_containers(
            io_parameters,
            data_client,
            dataset_shape,
            selected_indices,
            model_parameters.network,
        )

        run_inference(data_client, selected_indices, model, seg_client, n_frames)
        logging.info("Inference completed successfully.")