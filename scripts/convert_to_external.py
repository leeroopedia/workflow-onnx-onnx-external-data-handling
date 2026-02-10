#!/usr/bin/env python3
"""Convert an ONNX model to use external data storage.

This is the main entry point for the external data handling workflow.
It loads an ONNX model, converts its tensor data to external files,
saves the result, and verifies integrity.

Usage:
    python scripts/convert_to_external.py model.onnx -o output/
    python scripts/convert_to_external.py model.onnx --config config/default.yaml
    python scripts/convert_to_external.py model.onnx --location weights.data --threshold 0
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import PipelineConfig, run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "model_path",
        type=str,
        help="Path to the input ONNX model file",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default="output",
        help="Output directory for the model and external data (default: output/)",
    )
    parser.add_argument(
        "--output-filename",
        type=str,
        default=None,
        help="Output model filename (default: <input_name>_external.onnx)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (overrides CLI arguments)",
    )
    parser.add_argument(
        "--location",
        type=str,
        default="model_weights.data",
        help="External data filename (default: model_weights.data)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=1024,
        help="Minimum tensor size in bytes to externalize (default: 1024, set 0 for all)",
    )
    parser.add_argument(
        "--separate-files",
        action="store_true",
        help="Store each tensor in a separate file instead of one combined file",
    )
    parser.add_argument(
        "--convert-attributes",
        action="store_true",
        help="Also externalize attribute tensors (e.g., Constant node values)",
    )
    parser.add_argument(
        "--external-data-dir",
        type=str,
        default=None,
        help="Directory containing external data for the input model (if not co-located)",
    )
    parser.add_argument(
        "--full-check",
        action="store_true",
        help="Run full validation including shape inference during verification",
    )
    parser.add_argument(
        "--shape-inference",
        action="store_true",
        help="Run path-based shape inference on the output model",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging",
    )

    return parser.parse_args()


def load_yaml_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    try:
        import yaml
    except ImportError:
        logger.error("PyYAML is required to use --config. Install with: pip install pyyaml")
        sys.exit(1)

    with open(config_path) as f:
        return yaml.safe_load(f)


def build_config(args: argparse.Namespace) -> PipelineConfig:
    """Build a PipelineConfig from CLI arguments and optional YAML config."""
    config = PipelineConfig()

    if args.config:
        yaml_config = load_yaml_config(args.config)

        loading = yaml_config.get("loading", {})
        conversion = yaml_config.get("conversion", {})
        saving = yaml_config.get("saving", {})
        verification = yaml_config.get("verification", {})

        config.external_data_dir = loading.get("external_data_base_dir")
        config.all_tensors_to_one_file = conversion.get("all_tensors_to_one_file", True)
        config.location = conversion.get("location")
        config.size_threshold = conversion.get("size_threshold", 1024)
        config.convert_attribute = conversion.get("convert_attribute", False)
        config.output_dir = saving.get("output_dir", "output")
        config.output_filename = saving.get("output_filename", "model_external.onnx")
        config.full_check = verification.get("full_check", False)
        config.run_shape_inference = verification.get("run_shape_inference", False)
        config.shape_inference_output = verification.get("shape_inference_output")

    # CLI arguments override YAML config
    config.model_path = args.model_path

    if args.output_dir != "output" or not args.config:
        config.output_dir = args.output_dir

    if args.output_filename:
        config.output_filename = args.output_filename
    elif not args.config:
        input_stem = Path(args.model_path).stem
        config.output_filename = f"{input_stem}_external.onnx"

    if args.external_data_dir:
        config.external_data_dir = args.external_data_dir

    if args.separate_files:
        config.all_tensors_to_one_file = False

    if args.location != "model_weights.data" or not args.config:
        config.location = args.location

    if args.threshold != 1024 or not args.config:
        config.size_threshold = args.threshold

    if args.convert_attributes:
        config.convert_attribute = True

    if args.full_check:
        config.full_check = True

    if args.shape_inference:
        config.run_shape_inference = True

    return config


def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = build_config(args)

    try:
        output_path = run_pipeline(config)
        logger.info("Done. Output model: %s", output_path)
    except FileNotFoundError as e:
        logger.error("File not found: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.error("Pipeline failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
