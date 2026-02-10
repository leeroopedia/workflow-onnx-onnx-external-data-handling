"""Load ONNX models with support for external data resolution.

This module provides functions to load ONNX models that may store tensor
data in external binary files. It handles both standard loading (where
external data is co-located with the model) and deferred loading (where
external data is in a separate directory).

Source reference: onnx/__init__.py (load_model), onnx/external_data_helper.py
(load_external_data_for_model)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import onnx
from onnx.external_data_helper import load_external_data_for_model

logger = logging.getLogger(__name__)


def load_model(
    model_path: str | os.PathLike,
    load_external_data: bool = True,
) -> onnx.ModelProto:
    """Load an ONNX model, optionally resolving external data references.

    When load_external_data is True (default), external data files are
    loaded from the same directory as the model file. The resulting
    ModelProto has all tensor raw_data populated in memory.

    Args:
        model_path: Path to the .onnx model file.
        load_external_data: If True, automatically load external tensor
            data from the model's directory. Set to False to load only
            the model structure.

    Returns:
        The loaded ModelProto with tensor data in memory (if
        load_external_data is True).

    Raises:
        FileNotFoundError: If the model file does not exist.
        onnx.checker.ValidationError: If external data files are
            referenced but not found.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    logger.info("Loading model from %s (load_external_data=%s)", model_path, load_external_data)

    model = onnx.load_model(str(model_path), load_external_data=load_external_data)

    tensor_count = len(list(model.graph.initializer))
    logger.info("Loaded model with %d initializer tensors", tensor_count)

    return model


def load_model_deferred(
    model_path: str | os.PathLike,
    external_data_dir: str | os.PathLike,
) -> onnx.ModelProto:
    """Load an ONNX model with external data stored in a different directory.

    This is useful when the model structure file and the external data
    files are not co-located. The model is first loaded without external
    data, then external data is explicitly resolved from the specified
    directory.

    Args:
        model_path: Path to the .onnx model file.
        external_data_dir: Directory containing the external data files
            referenced by the model's tensor entries.

    Returns:
        The loaded ModelProto with all tensor data resolved from the
        external data directory.

    Raises:
        FileNotFoundError: If the model file or external data directory
            does not exist.
    """
    model_path = Path(model_path)
    external_data_dir = Path(external_data_dir)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not external_data_dir.is_dir():
        raise FileNotFoundError(f"External data directory not found: {external_data_dir}")

    logger.info("Loading model from %s (deferred external data from %s)", model_path, external_data_dir)

    model = onnx.load_model(str(model_path), load_external_data=False)
    load_external_data_for_model(model, str(external_data_dir))

    tensor_count = len(list(model.graph.initializer))
    logger.info("Loaded model with %d initializer tensors (external data resolved)", tensor_count)

    return model
