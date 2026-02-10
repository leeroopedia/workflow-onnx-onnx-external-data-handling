"""Convert ONNX model tensors between inline and external data formats.

This module wraps the ONNX external data conversion API, providing a
clean interface for transforming tensor data storage between embedded
(inline in the protobuf) and external (separate binary files) formats.

Source reference: onnx/external_data_helper.py
(convert_model_to_external_data, convert_model_from_external_data)
"""

from __future__ import annotations

import logging

import onnx
from onnx.external_data_helper import (
    convert_model_from_external_data,
    convert_model_to_external_data,
)

logger = logging.getLogger(__name__)


def convert_to_external_data(
    model: onnx.ModelProto,
    all_tensors_to_one_file: bool = True,
    location: str | None = None,
    size_threshold: int = 1024,
    convert_attribute: bool = False,
) -> onnx.ModelProto:
    """Convert in-memory tensor data to external data references.

    Modifies the model's TensorProto entries in-place to reference
    external files instead of containing raw data inline. Tensors with
    data below the size_threshold remain embedded.

    Args:
        model: The ModelProto whose tensors should be externalized.
            Modified in-place.
        all_tensors_to_one_file: If True, all externalized tensors
            reference a single file. If False, each tensor gets its own
            file named after the tensor.
        location: Filename for the external data file (relative path).
            Only used when all_tensors_to_one_file is True. If None, a
            UUID-based name is generated.
        size_threshold: Minimum tensor size in bytes to externalize.
            Set to 0 to externalize all tensors with raw data.
        convert_attribute: If True, also externalize tensors stored as
            node attributes (e.g., Constant op values).

    Returns:
        The same ModelProto (modified in-place) with tensors marked
        for external storage.
    """
    logger.info(
        "Converting tensors to external data "
        "(all_to_one_file=%s, location=%s, threshold=%d bytes, attributes=%s)",
        all_tensors_to_one_file,
        location,
        size_threshold,
        convert_attribute,
    )

    convert_model_to_external_data(
        model,
        all_tensors_to_one_file=all_tensors_to_one_file,
        location=location,
        size_threshold=size_threshold,
        convert_attribute=convert_attribute,
    )

    external_count = sum(
        1 for t in model.graph.initializer
        if t.HasField("data_location") and t.data_location == onnx.TensorProto.EXTERNAL
    )
    logger.info("Marked %d tensors for external storage", external_count)

    return model


def convert_from_external_data(model: onnx.ModelProto) -> onnx.ModelProto:
    """Convert external data references back to inline tensor data.

    After calling this function and saving the model, all tensor data
    will be embedded in the model file. The model must have its
    raw_data already loaded (e.g., via load_external_data_for_model).

    Args:
        model: The ModelProto whose external data references should be
            converted back to inline. Modified in-place.

    Returns:
        The same ModelProto with all tensors using inline storage.
    """
    logger.info("Converting external data references back to inline storage")

    convert_model_from_external_data(model)

    logger.info("All tensors converted to inline storage")

    return model
