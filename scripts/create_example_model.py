#!/usr/bin/env python3
"""Create a sample ONNX model with large initializers for testing.

Generates a simple linear model (MatMul + Add) with configurable
weight sizes, useful for testing the external data handling workflow.

Usage:
    python scripts/create_example_model.py
    python scripts/create_example_model.py --input-dim 1024 --output-dim 512
    python scripts/create_example_model.py -o my_model.onnx
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_linear_model(
    input_dim: int = 256,
    output_dim: int = 128,
    batch_size: str = "N",
) -> onnx.ModelProto:
    """Create a simple linear model: Y = X @ W + B.

    Args:
        input_dim: Dimension of input features.
        output_dim: Dimension of output features.
        batch_size: Symbolic name for the batch dimension.

    Returns:
        An ONNX ModelProto with weight and bias initializers.
    """
    # Create weight and bias tensors with random data
    W = np.random.randn(input_dim, output_dim).astype(np.float32)
    B = np.random.randn(output_dim).astype(np.float32)

    # Define graph inputs/outputs
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [batch_size, input_dim])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [batch_size, output_dim])

    # Create initializers
    W_init = numpy_helper.from_array(W, name="W")
    B_init = numpy_helper.from_array(B, name="B")

    # Create nodes
    matmul_node = helper.make_node("MatMul", inputs=["X", "W"], outputs=["matmul_out"])
    add_node = helper.make_node("Add", inputs=["matmul_out", "B"], outputs=["Y"])

    # Assemble graph
    graph = helper.make_graph(
        nodes=[matmul_node, add_node],
        name="linear_model",
        inputs=[X],
        outputs=[Y],
        initializer=[W_init, B_init],
    )

    # Build model
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8

    # Validate
    onnx.checker.check_model(model)

    weight_bytes = W.nbytes + B.nbytes
    logger.info(
        "Created linear model: input=%d, output=%d, weight data=%.1f KB",
        input_dim,
        output_dim,
        weight_bytes / 1024,
    )

    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default="example_model.onnx",
        help="Output path for the generated model (default: example_model.onnx)",
    )
    parser.add_argument(
        "--input-dim",
        type=int,
        default=256,
        help="Input feature dimension (default: 256)",
    )
    parser.add_argument(
        "--output-dim",
        type=int,
        default=128,
        help="Output feature dimension (default: 128)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model = create_linear_model(
        input_dim=args.input_dim,
        output_dim=args.output_dim,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(output_path))

    logger.info("Saved example model to %s", output_path)
    logger.info(
        "To convert to external data: "
        "python scripts/convert_to_external.py %s",
        output_path,
    )


if __name__ == "__main__":
    main()
