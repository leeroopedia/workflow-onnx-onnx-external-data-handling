"""End-to-end pipeline for ONNX external data handling.

Orchestrates the full workflow: load -> convert -> save -> verify.
This module ties together the individual steps into a single cohesive
pipeline that can be configured via YAML or programmatic parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import onnx

from src.loading.loader import load_model, load_model_deferred
from src.conversion.converter import convert_to_external_data
from src.saving.saver import save_model_with_external_data
from src.verification.verifier import verify_model, verify_model_with_shape_inference

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the external data handling pipeline."""

    # Input
    model_path: str = ""
    external_data_dir: str | None = None

    # Conversion
    all_tensors_to_one_file: bool = True
    location: str | None = "model_weights.data"
    size_threshold: int = 1024
    convert_attribute: bool = False

    # Output
    output_dir: str = "output"
    output_filename: str = "model_external.onnx"

    # Verification
    full_check: bool = False
    run_shape_inference: bool = False
    shape_inference_output: str | None = None


def run_pipeline(config: PipelineConfig) -> Path:
    """Execute the full external data handling pipeline.

    Steps:
        1. Load the model (with or without deferred external data)
        2. Convert tensor data to external data references
        3. Save the model with external data files
        4. Verify the saved model and optionally run shape inference

    Args:
        config: Pipeline configuration parameters.

    Returns:
        Path to the saved model with external data.

    Raises:
        FileNotFoundError: If the input model does not exist.
        onnx.checker.ValidationError: If model verification fails.
    """
    logger.info("=" * 60)
    logger.info("Starting External Data Handling Pipeline")
    logger.info("=" * 60)

    # Step 1: Load the model
    logger.info("[Step 1/4] Loading model")
    if config.external_data_dir:
        model = load_model_deferred(config.model_path, config.external_data_dir)
    else:
        model = load_model(config.model_path)

    _log_model_summary(model)

    # Step 2: Convert to external data format
    logger.info("[Step 2/4] Converting to external data format")
    convert_to_external_data(
        model,
        all_tensors_to_one_file=config.all_tensors_to_one_file,
        location=config.location,
        size_threshold=config.size_threshold,
        convert_attribute=config.convert_attribute,
    )

    # Step 3: Save with external data
    logger.info("[Step 3/4] Saving model with external data")
    output_path = Path(config.output_dir) / config.output_filename
    save_model_with_external_data(
        model,
        output_path,
        all_tensors_to_one_file=config.all_tensors_to_one_file,
        location=config.location,
        size_threshold=config.size_threshold,
        convert_attribute=config.convert_attribute,
    )

    # Step 4: Verify external data integrity
    logger.info("[Step 4/4] Verifying external data integrity")
    verify_model(output_path, full_check=config.full_check)

    if config.run_shape_inference:
        inference_output = config.shape_inference_output
        verify_model_with_shape_inference(
            output_path,
            output_path=inference_output,
        )

    logger.info("=" * 60)
    logger.info("Pipeline completed successfully")
    logger.info("Output: %s", output_path)
    logger.info("=" * 60)

    return output_path


def _log_model_summary(model: onnx.ModelProto) -> None:
    """Log a summary of the loaded model."""
    graph = model.graph
    logger.info("  Model IR version: %d", model.ir_version)
    logger.info("  Graph name: %s", graph.name)
    logger.info("  Inputs: %d", len(graph.input))
    logger.info("  Outputs: %d", len(graph.output))
    logger.info("  Nodes: %d", len(graph.node))
    logger.info("  Initializers: %d", len(graph.initializer))

    if model.opset_import:
        for opset in model.opset_import:
            domain = opset.domain or "ai.onnx"
            logger.info("  Opset: %s v%d", domain, opset.version)
