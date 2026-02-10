# ONNX External Data Handling

> Convert large ONNX model weights to external binary files and manage models with externally stored tensor data.

## Overview

### What is this?

When ONNX models grow large (especially those with millions of parameters like transformers or large CNNs), their weight data can exceed the 2GB limit of Protocol Buffers serialization. This workflow separates the heavy tensor data (weights, biases, embeddings) into external binary files while keeping the lightweight model graph structure in the `.onnx` file.

### Why use this?

Without external data handling, you cannot save or share ONNX models larger than 2GB. Even for smaller models, externalizing weights keeps the model structure file compact, making it faster to inspect the graph, and allows weights to be managed, versioned, or updated independently from the model architecture.

### When to use this?

Use this workflow when you need to:

- Save models with weights exceeding the 2GB protobuf limit
- Reduce the size of the model structure file for faster graph inspection
- Manage model architecture and weights as separate artifacts
- Convert between inline and external data formats for deployment flexibility
- Share models where the structure and weights need different storage or versioning

**Example use cases:**
- Exporting a fine-tuned LLM to ONNX format for inference deployment
- Splitting a large vision model's weights for artifact management in CI/CD
- Loading a model whose weights are stored on a different mount or volume

---

## Quick Start

### Prerequisites

- Python 3.10+
- No GPU required (this workflow handles model serialization, not inference)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-onnx-onnx-external-data-handling.git
cd workflow-onnx-onnx-external-data-handling
pip install -r requirements.txt
```

### Basic Usage

```bash
# 1. Create an example model for testing
python scripts/create_example_model.py -o example_model.onnx

# 2. Convert the model to use external data
python scripts/convert_to_external.py example_model.onnx -o output/

# 3. Verify the output
python scripts/verify_external_data.py output/example_model_external.onnx
```

---

## Project Structure

```
workflow-onnx-onnx-external-data-handling/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml             # Pipeline configuration
├── src/
│   ├── __init__.py
│   ├── pipeline.py              # End-to-end pipeline orchestrator
│   ├── loading/
│   │   ├── __init__.py
│   │   └── loader.py            # Model loading with external data resolution
│   ├── conversion/
│   │   ├── __init__.py
│   │   └── converter.py         # Inline <-> external data conversion
│   ├── saving/
│   │   ├── __init__.py
│   │   └── saver.py             # Saving models with external data files
│   └── verification/
│       ├── __init__.py
│       └── verifier.py          # Validation and shape inference
├── scripts/
│   ├── convert_to_external.py   # Main entry point
│   ├── verify_external_data.py  # Standalone verification
│   └── create_example_model.py  # Generate test models
└── tests/
    ├── __init__.py
    └── test_pipeline.py         # Unit tests
```

**Why this structure?** The workflow follows a clear data pipeline pattern (load -> convert -> save -> verify), so each stage is a separate module under `src/`. This makes it straightforward to use individual stages independently or compose them differently for custom workflows.

---

## Configuration

The pipeline can be configured via YAML or CLI arguments. CLI arguments override YAML values.

### YAML Configuration

```bash
python scripts/convert_to_external.py model.onnx --config config/default.yaml
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--location` | External data filename (relative to output model) | `model_weights.data` |
| `--threshold` | Minimum tensor size in bytes to externalize | `1024` |
| `--separate-files` | Store each tensor in its own file | `false` |
| `--convert-attributes` | Also externalize attribute tensors | `false` |
| `--external-data-dir` | Directory for input model's external data | Same as model |
| `--full-check` | Run full validation with shape inference | `false` |
| `--shape-inference` | Run path-based shape inference on output | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow has four steps:

**Step 1: Load the Model**

Load an ONNX model into memory. If the model already uses external data, the loader resolves file references from the model's directory. For models with external data in a different location, use the `--external-data-dir` flag.

```bash
# Model with co-located external data (automatic resolution)
python scripts/convert_to_external.py model_with_weights/model.onnx

# Model with external data in a different directory
python scripts/convert_to_external.py model.onnx --external-data-dir /path/to/weights/
```

**Step 2: Convert to External Data**

Tensor data is converted from inline (embedded in protobuf) to external references. Only tensors at or above the size threshold are externalized.

```bash
# Externalize all tensors (threshold=0)
python scripts/convert_to_external.py model.onnx --threshold 0

# Externalize only tensors >= 4KB, each in its own file
python scripts/convert_to_external.py model.onnx --threshold 4096 --separate-files
```

**Step 3: Save with External Data**

The model structure is saved as a compact `.onnx` file, and the tensor data is written to the external data file(s) in the same output directory.

**Step 4: Verify Integrity**

The saved model is validated using path-based checking (required for >2GB models). Optionally, shape inference is run to enrich the model with inferred type/shape information.

```bash
# Basic verification
python scripts/verify_external_data.py output/model_external.onnx

# Full verification with shape inference
python scripts/verify_external_data.py output/model_external.onnx --full-check --shape-inference
```

### Programmatic Usage

```python
from src.pipeline import PipelineConfig, run_pipeline

config = PipelineConfig(
    model_path="model.onnx",
    output_dir="output",
    output_filename="model_external.onnx",
    location="weights.data",
    size_threshold=0,
)

output_path = run_pipeline(config)
```

Or use individual components:

```python
from src.loading import load_model
from src.conversion import convert_to_external_data
from src.saving import save_model_with_external_data
from src.verification import verify_model

model = load_model("model.onnx")
convert_to_external_data(model, location="weights.data", size_threshold=0)
save_model_with_external_data(model, "output/model.onnx", location="weights.data")
verify_model("output/model.onnx")
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Logging is used at INFO level for progress and DEBUG for details.

---

## References

- [ONNX External Data Documentation](https://onnx.ai/onnx/repo-docs/ExternalData.html)
- [ONNX Python API](https://onnx.ai/onnx/api)
- [ONNX GitHub Repository](https://github.com/onnx/onnx)
- Source implementation: `onnx/external_data_helper.py`, `onnx/__init__.py`

---

## License

Apache-2.0 (consistent with the ONNX project)
