import logging
from urllib.parse import urlparse, urlunparse

import numpy as np
from tiled.client import from_uri
from tiled.structures.array import ArrayStructure
from tiled.structures.core import StructureFamily
from tiled.structures.data_source import DataSource

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def ensure_parent_containers(tiled_uri, tiled_api_key=None):
    """
    This function ensures that all parent containers exist for a given Tiled uri.
    If any parent container in the URI path does not exist, it is created.
    Input:
        tiled_uri: str, The URI of the Tiled resource.
        tiled_api_key: str (optional), The API key for authentication. Default is None.
    Output:
        last_container: The final container in the uri path after ensuring all parent containers exist.
    """
    parsed_url = urlparse(tiled_uri)
    path = parsed_url.path

    path_parts = path.split("/")[1:]

    root_path = "/".join(path_parts[:3])

    tiled_root = urlunparse(
        (
            parsed_url.scheme,
            parsed_url.netloc,
            root_path,
            parsed_url.params,
            parsed_url.query,
            parsed_url.fragment,
        )
    )

    if tiled_api_key is not None:
        last_container = from_uri(tiled_root, api_key=tiled_api_key)
    else:
        last_container = from_uri(tiled_root)

    container_parts = path_parts[3:]
    for part in container_parts:
        if part in last_container.keys():
            last_container = last_container[part]
        else:
            last_container = last_container.create_container(key=part)
    return last_container


def allocate_array_space(tiled_dataset_shape, data_client, last_container, uid, model_name, array_name, selected_indices=None):
    """
    Allocates an array space in Tiled to save segmentation results.
    Input:
        tiled_dataset_shape: tuple, shape of the dataset (N, H, W)
        data_client: Tiled data client, used to copy access tags
        last_container: parent tiled client container for array saving
        uid: str, uid for saving
        model_name: str, name of the model used for inference
        array_name: str, result name
        selected_indices: list or None, annotated slice indices
    Output:
        array_client: tiled client for result saving
    """
    assert (
        uid not in last_container.keys()
    ), f"uid_save: {uid} already existed in Tiled Server"

    last_container = last_container.create_container(key=uid)

    array_shape = tiled_dataset_shape
    if len(array_shape) == 2:
        array_shape = (1,) + array_shape
    structure = ArrayStructure.from_array(np.zeros(array_shape, dtype=np.int8))
    structure.chunks = ((1,) * array_shape[0], (array_shape[1],), (array_shape[2],))

    metadata = {
        "data_uri": data_client.uri,
        "mask_uri": None,
        "mask_idx": selected_indices,
        "uid": uid,
        "model": model_name,
    }

    array_client = last_container.new(
        structure_family=StructureFamily.array,
        data_sources=[
            DataSource(
                structure=structure,
                structure_family=StructureFamily.array,
            )
        ],
        metadata=metadata,
        key=array_name,
    )
    copy_tiled_access_info(data_client, last_container)
    copy_tiled_access_info(data_client, array_client)

    logging.info(
        f"Result space allocated in Tiled and segmentation will be \n"
        f"saved in {array_client.uri} with access_tags {array_client.access_blob.get('tags')}."
    )
    return array_client


def prepare_tiled_containers(io_parameters, data_client, dataset_shape, selected_indices, network_name):
    """
    Prepares the Tiled containers for saving segmentation results.
    Input:
        io_parameters: IOParameters pydantic instance
        data_client: Tiled data client
        dataset_shape: tuple, shape of the dataset (N, H, W)
        selected_indices: list or None, annotated slice indices
        network_name: str, name of the model
    Output:
        seg_client: Tiled array client for writing segmentation results
    """
    last_container = ensure_parent_containers(
        io_parameters.seg_tiled_uri, io_parameters.seg_tiled_api_key
    )
    seg_client = allocate_array_space(
        tiled_dataset_shape=dataset_shape,
        data_client=data_client,
        last_container=last_container,
        uid=io_parameters.uid_save,
        model_name=network_name,
        array_name="seg_result",
        selected_indices=selected_indices,
    )
    logging.info("Tiled segmentation result space allocated successfully.")
    return seg_client


def copy_tiled_access_info(source_client, target_client):
    """
    This function copies the access information from a source Tiled URI to a target Tiled client.
    Input:
        source_uri: str, The URI of the source Tiled resource.
        target_client: Tiled client object, The target Tiled client to copy access info to.
    Output:
        None
    """
    access_blob = source_client.access_blob
    if access_blob and access_blob.get("tags") is not None:
        target_client.replace_metadata(access_tags=access_blob["tags"])
    logging.info(
        f"Tiled access information copied successfully {source_client.access_blob}."
    )