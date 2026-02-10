"""Tests for the external data handling pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.loading.loader import load_model, load_model_deferred
from src.conversion.converter import convert_to_external_data, convert_from_external_data
from src.saving.saver import save_model_with_external_data, save_model_inline
from src.verification.verifier import verify_model
from src.pipeline import PipelineConfig, run_pipeline


def _make_test_model(weight_shape: tuple[int, int] = (64, 32)) -> onnx.ModelProto:
    """Create a minimal ONNX model with initializers for testing."""
    W = np.random.randn(*weight_shape).astype(np.float32)
    B = np.random.randn(weight_shape[1]).astype(np.float32)

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", weight_shape[0]])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["N", weight_shape[1]])

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X", "W"], ["mm_out"]),
            helper.make_node("Add", ["mm_out", "B"], ["Y"]),
        ],
        "test_model",
        [X],
        [Y],
        initializer=[
            numpy_helper.from_array(W, name="W"),
            numpy_helper.from_array(B, name="B"),
        ],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


class TestLoadModel:
    def test_load_standard_model(self, tmp_path: Path) -> None:
        model = _make_test_model()
        model_path = tmp_path / "test.onnx"
        onnx.save_model(model, str(model_path))

        loaded = load_model(model_path)
        assert len(loaded.graph.initializer) == 2
        assert loaded.graph.name == "test_model"

    def test_load_model_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_model(tmp_path / "nonexistent.onnx")

    def test_load_deferred_external_data(self, tmp_path: Path) -> None:
        model = _make_test_model()
        model_path = tmp_path / "model.onnx"
        onnx.save_model(
            model,
            str(model_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.data",
            size_threshold=0,
        )

        loaded = load_model_deferred(model_path, tmp_path)
        assert len(loaded.graph.initializer) == 2


class TestConversion:
    def test_convert_to_external(self) -> None:
        model = _make_test_model()
        convert_to_external_data(model, location="test.data", size_threshold=0)

        external_count = sum(
            1 for t in model.graph.initializer
            if t.data_location == TensorProto.EXTERNAL
        )
        assert external_count == 2

    def test_convert_from_external(self, tmp_path: Path) -> None:
        model = _make_test_model()
        model_path = tmp_path / "model.onnx"
        onnx.save_model(
            model,
            str(model_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.data",
            size_threshold=0,
        )

        loaded = load_model(model_path)
        convert_from_external_data(loaded)

        for t in loaded.graph.initializer:
            assert t.data_location != TensorProto.EXTERNAL


class TestSaving:
    def test_save_with_external_data(self, tmp_path: Path) -> None:
        model = _make_test_model()
        output_path = tmp_path / "output" / "model.onnx"

        save_model_with_external_data(
            model,
            output_path,
            location="weights.data",
            size_threshold=0,
        )

        assert output_path.exists()
        assert (tmp_path / "output" / "weights.data").exists()

    def test_save_inline(self, tmp_path: Path) -> None:
        model = _make_test_model()
        output_path = tmp_path / "inline.onnx"

        save_model_inline(model, output_path)
        assert output_path.exists()


class TestVerification:
    def test_verify_model_with_external_data(self, tmp_path: Path) -> None:
        model = _make_test_model()
        model_path = tmp_path / "model.onnx"
        onnx.save_model(
            model,
            str(model_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.data",
            size_threshold=0,
        )

        assert verify_model(model_path) is True


class TestPipeline:
    def test_full_pipeline(self, tmp_path: Path) -> None:
        # Create and save a test model
        model = _make_test_model()
        input_path = tmp_path / "input" / "model.onnx"
        input_path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save_model(model, str(input_path))

        output_dir = tmp_path / "output"

        config = PipelineConfig(
            model_path=str(input_path),
            output_dir=str(output_dir),
            output_filename="converted.onnx",
            location="weights.data",
            size_threshold=0,
        )

        result_path = run_pipeline(config)
        assert result_path.exists()
        assert (output_dir / "weights.data").exists()
