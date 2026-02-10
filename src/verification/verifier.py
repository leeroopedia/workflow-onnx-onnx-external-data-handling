"""Verify ONNX models with external data for integrity and correctness.

This module validates that models saved with external data can be
loaded and pass the ONNX checker. It uses path-based validation which
is required for models exceeding the 2GB protobuf limit.

Source reference: onnx/checker.py (check_model path branch),
onnx/shape_inference.py (infer_shapes_path)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import onnx
import onnx.checker
import onnx.shape_inference

logger = logging.getLogger(__name__)


def verify_model(
    model_path: str | os.PathLike,
    full_check: bool = False,
) -> bool:
    """Verify that a model with external data is valid.

    Uses path-based checking which supports models >2GB. The checker
    resolves external data references relative to the model file
    location and validates the complete model structure.

    Args:
        model_path: Path to the .onnx model file. External data files
            must be in the same directory or at the relative paths
            specified in the model's tensor entries.
        full_check: If True, also run shape inference as part of
            validation.

    Returns:
        True if the model passes validation.

    Raises:
        onnx.checker.ValidationError: If the model fails validation.
        FileNotFoundError: If the model file does not exist.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    logger.info("Verifying model at %s (full_check=%s)", model_path, full_check)

    # Use path-based check_model which supports >2GB models and
    # resolves external data references from the file system
    onnx.checker.check_model(str(model_path), full_check=full_check)

    logger.info("Model validation passed")
    return True


def verify_model_with_shape_inference(
    model_path: str | os.PathLike,
    output_path: str | os.PathLike | None = None,
    check_type: bool = False,
    strict_mode: bool = False,
    data_prop: bool = False,
) -> Path:
    """Verify the model and apply path-based shape inference.

    This function runs shape inference on disk, which is required for
    models exceeding 2GB. The inferred model is written to output_path
    (or overwrites the input if output_path is None).

    Args:
        model_path: Path to the .onnx model file.
        output_path: Path to write the shape-inferred model. If None,
            the input model is overwritten.
        check_type: Check type equality for input/output during
            inference.
        strict_mode: Raise errors instead of silently stopping on
            inference failures.
        data_prop: Enable data propagation for limited operators.

    Returns:
        Path to the shape-inferred model file.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    resolved_output = Path(output_path) if output_path else model_path

    logger.info(
        "Running path-based shape inference on %s -> %s",
        model_path,
        resolved_output,
    )

    onnx.shape_inference.infer_shapes_path(
        str(model_path),
        output_path=str(resolved_output),
        check_type=check_type,
        strict_mode=strict_mode,
        data_prop=data_prop,
    )

    logger.info("Shape inference completed: %s", resolved_output)
    return resolved_output
