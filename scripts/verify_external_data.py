#!/usr/bin/env python3
"""Verify an ONNX model that uses external data storage.

Checks that external data file references resolve correctly and the
model passes the ONNX validator. Optionally runs shape inference.

Usage:
    python scripts/verify_external_data.py output/model_external.onnx
    python scripts/verify_external_data.py output/model_external.onnx --full-check
    python scripts/verify_external_data.py output/model_external.onnx --shape-inference
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.verification.verifier import verify_model, verify_model_with_shape_inference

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
        help="Path to the ONNX model file to verify",
    )
    parser.add_argument(
        "--full-check",
        action="store_true",
        help="Run full validation including shape inference check",
    )
    parser.add_argument(
        "--shape-inference",
        action="store_true",
        help="Run path-based shape inference and save the result",
    )
    parser.add_argument(
        "--shape-output",
        type=str,
        default=None,
        help="Output path for shape-inferred model (default: overwrite input)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    model_path = Path(args.model_path)
    if not model_path.exists():
        logger.error("Model file not found: %s", model_path)
        sys.exit(1)

    try:
        verify_model(model_path, full_check=args.full_check)
        logger.info("Validation PASSED: %s", model_path)
    except Exception as e:
        logger.error("Validation FAILED: %s", e)
        sys.exit(1)

    if args.shape_inference:
        try:
            output = verify_model_with_shape_inference(
                model_path,
                output_path=args.shape_output,
            )
            logger.info("Shape inference completed: %s", output)
        except Exception as e:
            logger.error("Shape inference FAILED: %s", e)
            sys.exit(1)

    logger.info("All checks passed.")


if __name__ == "__main__":
    main()
