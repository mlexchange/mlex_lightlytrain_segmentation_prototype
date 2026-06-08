"""
Tests for mlex_lightly/utils/params_validation.py and mlex_lightly/utils/tiled.py
"""
import numpy as np
import pytest
import yaml

from mlex_lightly.utils.params_validation import validate_parameters


# ---------------------------------------------------------------------------
# validate_parameters
# ---------------------------------------------------------------------------

def _base_params(**overrides):
    params = {
        "io_parameters": {
            "data_tiled_uri": "http://data/tiled/uri",
            "data_tiled_api_key": "abc",
            "uid_save": "test_uid",
            "job_name": "test_job",
        },
        "model_parameters": {
            "network": "dinov3/vits16-eomt",
            "num_classes": 2,
            "steps": 10,
        },
    }
    params.update(overrides)
    return params


def test_validate_parameters_returns_correct_types():
    io_params, model_params = validate_parameters(_base_params())
    from mlex_lightly.parameters import IOParameters, LightlyParameters
    assert isinstance(io_params, IOParameters)
    assert isinstance(model_params, LightlyParameters)


def test_validate_parameters_defaults():
    _, model_params = validate_parameters(_base_params())
    assert model_params.batch_size_train == 1
    assert model_params.batch_size_val == 1
    assert model_params.num_nodes == 1
    assert model_params.overwrite is True


@pytest.mark.parametrize("network", [
    "dinov3/vits16-eomt",
    "dinov3/vits16-eomt-cityscapes",
    "dinov3/vits16-eomt-coco",
])
def test_validate_parameters_all_networks(network):
    params = _base_params()
    params["model_parameters"]["network"] = network
    _, model_params = validate_parameters(params)
    assert model_params.network == network


def test_validate_parameters_training_requires_mask_uri():
    params = _base_params()
    # mask_tiled_uri not set — should fail assertion
    with pytest.raises(AssertionError, match="Mask URI"):
        validate_parameters(params, is_training=True)


def test_validate_parameters_training_passes_with_mask_uri():
    params = _base_params()
    params["io_parameters"]["mask_tiled_uri"] = "http://mask/tiled/uri"
    params["io_parameters"]["mask_tiled_api_key"] = "def"
    io_params, _ = validate_parameters(params, is_training=True)
    assert io_params.mask_tiled_uri == "http://mask/tiled/uri"


def test_validate_parameters_log_every_num_steps():
    """log_every_num_steps must be at least 1."""
    params = _base_params()
    params["model_parameters"]["steps"] = 1
    _, model_params = validate_parameters(params)
    assert model_params.log_every_num_steps == 1


def test_validate_parameters_bad_num_classes():
    params = _base_params()
    params["model_parameters"]["num_classes"] = "not_an_int"
    with pytest.raises(Exception):
        validate_parameters(params)
