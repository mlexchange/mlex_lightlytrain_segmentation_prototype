from typing import Optional

from pydantic import BaseModel, Field


# ===========================================I/O Related Parameters===========================================#
class IOParameters(BaseModel):
    data_tiled_uri: str = Field(description="tiled uri for image data")
    data_tiled_api_key: str = Field(description="tiled api key for data client")
    mask_tiled_uri: Optional[str] = Field(
        default=None, description="tiled uri for masks"
    )
    mask_tiled_api_key: Optional[str] = Field(
        default=None, description="tiled api key for masks"
    )
    seg_tiled_uri: Optional[str] = Field(
        default=None, description="tiled uri for segmenation results"
    )
    seg_tiled_api_key: Optional[str] = Field(
        default=None, description="tiled api key for segmentation results"
    )
    uid_save: str = Field(description="uid to save models, metrics and etc")
    job_name: str = Field(description="segmentation job name")
    uid_retrieve: Optional[str] = Field(
        default=None, description="optional, uid to retrieve models for inference"
    )
    models_dir: Optional[str] = Field(
        default=None, description="directory to save model results"
    )
    mlflow_uri: Optional[str] = Field(
        default="http://mlflow:5000", description="MLflow tracking uri (optional)"
    )
    mlflow_tracking_username: Optional[str] = Field(
        default="admin", description="MLflow tracking username (optional)"
    )
    mlflow_tracking_password: Optional[str] = Field(
        default="passwd", description="MLflow tracking password (optional)"
    )
    mlflow_model: Optional[str] = Field(
        default=None, description="MLflow model name (optional)"
    )


# ===========================================Lightly Parameters===========================================#
class LightlyParameters(BaseModel):
    network: str = Field(description="type of lightly_train network used")
    num_classes: int = Field(description="number of classes as output channel")
    steps: int = Field(default=100, description="number of finetuning steps")
    batch_size_train: Optional[int] = Field(
        default=1, description="batch size of train set"
    )
    batch_size_val: Optional[int] = Field(
        default=1, description="batch size of validation set"
    )
    batch_size_inference: Optional[int] = Field(
        default=1, description="batch size for inference"
    )
    # Fixed training settings not exposed in UI
    num_nodes: int = Field(default=1)
    devices: str = Field(default="auto")
    out_dir: str = Field(default="")
    overwrite: bool = Field(default=True)
    resume_interrupted: bool = Field(default=False)
    save_last: bool = Field(default=True)
    save_best: bool = Field(default=True)

    @property
    def log_every_num_steps(self) -> int:
        return max(1, self.steps // 10)

    @property
    def val_every_num_steps(self) -> int:
        return max(1, self.steps // 10)

    @property
    def val_log_every_num_steps(self) -> int:
        return max(1, self.steps // 10)

    @property
    def save_every_num_steps(self) -> int:
        return max(1, self.steps // 10)