import numpy as np
import pytest
import yaml
from tiled.catalog import from_uri
from tiled.client import Context, from_context
from tiled.server.app import build_app
from tiled.structures.array import ArrayStructure
from tiled.structures.core import StructureFamily
from tiled.structures.data_source import DataSource


@pytest.fixture
def catalog(tmpdir):
    adapter = from_uri(
        f"sqlite+aiosqlite:///{tmpdir}/catalog.db",
        writable_storage=str(tmpdir),
        init_if_not_exists=True,
    )
    yield adapter


@pytest.fixture
def app(catalog):
    app = build_app(catalog)
    yield app


@pytest.fixture
def context(app):
    with Context.from_app(app) as context:
        yield context


@pytest.fixture
def client(context):
    client = from_context(context)

    # Raw image data: 5 frames of 12x12
    recons_container = client.create_container("reconstructions")
    recons_container.write_array(
        np.random.randint(0, 256, size=(5, 12, 12), dtype=np.uint8), key="recon1"
    )

    # Mask container: 2 annotated slices (indices 1 and 3)
    classes_meta = {
        "0": {"label": "Background", "color": "#000000"},
        "1": {"label": "Foreground", "color": "#FF0000"},
    }
    masks_container = client.create_container(
        "uid0001",
        metadata={
            "mask_idx": [1, 3],
            "classes": classes_meta,
        },
    )
    # 2 annotated slices, values in {0, 1, -1 (unlabeled)}
    mask_data = np.ones((2, 12, 12), dtype=np.int8)
    mask_data[0, :3, :3] = -1   # some unlabeled pixels
    masks_container.write_array(mask_data, key="mask")

    yield client


@pytest.fixture
def seg_client(client):
    """Pre-allocated segmentation result array matching 2 annotated frames."""
    n_frames, height, width = 2, 12, 12
    array_shape = (n_frames, height, width)
    structure = ArrayStructure.from_array(np.zeros(array_shape, dtype=np.int8))
    structure.chunks = ((1,) * n_frames, (height,), (width,))

    array_client = client.new(
        key="seg_result",
        structure_family=StructureFamily.array,
        data_sources=[
            DataSource(
                structure=structure,
                structure_family=StructureFamily.array,
            )
        ],
        metadata={"test": "inference"},
    )
    yield array_client


@pytest.fixture
def example_yaml_path(tmp_path):
    params = {
        "io_parameters": {
            "data_tiled_uri": "http://data/tiled/uri",
            "data_tiled_api_key": "a1b2c3",
            "mask_tiled_uri": "http://mask/tiled/uri",
            "mask_tiled_api_key": "d4e5f6",
            "seg_tiled_uri": "http://seg/tiled/uri",
            "seg_tiled_api_key": "g7h8i9",
            "uid_save": "pytest_lightly",
            "job_name": "lightly_test",
            "mlflow_uri": "http://mlflow:5000",
            "mlflow_tracking_username": "user",
            "mlflow_tracking_password": "passwd",
        },
        "model_parameters": {
            "network": "dinov3/vits16-eomt",
            "num_classes": 2,
            "steps": 10,
            "batch_size_train": 1,
            "batch_size_val": 1,
        },
    }
    yaml_path = tmp_path / "example_lightly.yaml"
    yaml_path.write_text(yaml.dump(params))
    yield str(yaml_path)
