"""Save ONNX models with external data to disk.

This module provides functions for persisting ONNX models that use
external data storage. It handles both the conversion-then-save workflow
(using onnx.save_model with save_as_external_data=True) and the
explicit two-step workflow (convert_model_to_external_data followed by
write_external_data_tensors).

Source reference: onnx/__init__.py (save_model),
onnx/external_data_helper.py (write_external_data_tensors)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import onnx

logger = logging.getLogger(__name__)


def save_model_with_external_data(
    model: onnx.ModelProto,
    output_path: str | os.PathLike,
    all_tensors_to_one_file: bool = True,
    location: str | None = None,
    size_threshold: int = 1024,
    convert_attribute: bool = False,
) -> Path:
    """Save a model with its tensor data stored in external files.

    This is the high-level save function that combines conversion and
    writing in a single call. It uses onnx.save_model with
    save_as_external_data=True, which internally calls
    convert_model_to_external_data and write_external_data_tensors.

    Args:
        model: The ModelProto to save.
        output_path: Path for the output .onnx model file. External
            data files are written to the same directory.
        all_tensors_to_one_file: If True, all tensors go into a single
            external file. If False, each tensor gets its own file.
        location: Name of the external data file (relative to the model
            file's directory). If None, a UUID-based name is generated.
        size_threshold: Minimum tensor size in bytes to externalize.
        convert_attribute: If True, also externalize attribute tensors.

    Returns:
        The Path to the saved model file.

    Raises:
        OSError: If the output directory cannot be created.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Saving model with external data to %s", output_path)

    onnx.save_model(
        model,
        str(output_path),
        save_as_external_data=True,
        all_tensors_to_one_file=all_tensors_to_one_file,
        location=location,
        size_threshold=size_threshold,
        convert_attribute=convert_attribute,
    )

    # Report saved files
    output_dir = output_path.parent
    data_files = [
        f for f in output_dir.iterdir()
        if f.suffix == ".data" or (f != output_path and f.suffix != ".onnx")
    ]
    logger.info(
        "Model saved: %s (+ %d external data file(s))",
        output_path.name,
        len(data_files),
    )

    return output_path


def save_model_inline(
    model: onnx.ModelProto,
    output_path: str | os.PathLike,
) -> Path:
    """Save a model with all tensor data embedded inline.

    This saves the model as a standard .onnx file with no external data
    references. If the model currently uses external data, it must have
    its raw_data loaded first.

    Args:
        model: The ModelProto to save.
        output_path: Path for the output .onnx model file.

    Returns:
        The Path to the saved model file.

    Raises:
        ValueError: If the model's serialized size exceeds 2GB.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Saving model inline (no external data) to %s", output_path)

    onnx.save_model(model, str(output_path))

    logger.info("Model saved: %s", output_path.name)

    return output_path
