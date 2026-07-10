"""AutoML backend catalog + lazy adapter registry.

The catalog (AUTOML_LIBRARIES) is static metadata safe to import anywhere,
including the lean API/beat image — it holds no ML-library imports. Concrete
adapters are imported lazily via get_backend(), only inside the worker that
actually has that library installed, so importing this module never drags in
AutoGluon/H2O/etc.
"""
from __future__ import annotations

import importlib

# Queue name per library — each library's Celery worker consumes only its own.
LIBRARY_QUEUES: dict[str, str] = {
    "autogluon": "autogluon",
    "h2o": "h2o",
    "flaml": "flaml",
    "tpot": "tpot",
    "pycaret": "pycaret",
}

# id -> (module_path, class_name) for adapters that are actually implemented +
# installed in a worker image. Phase 1 ships AutoGluon only; each later phase
# adds one entry here (and its worker image/queue). get_backend() for anything
# not listed raises a clean ValueError.
_BACKENDS: dict[str, tuple[str, str]] = {
    "autogluon": ("app.services.automl.autogluon_backend", "AutoGluonBackend"),
    "h2o": ("app.services.automl.h2o_backend", "H2OBackend"),
    "flaml": ("app.services.automl.flaml_backend", "FLAMLBackend"),
    "tpot": ("app.services.automl.tpot_backend", "TPOTBackend"),
    "pycaret": ("app.services.automl.pycaret_backend", "PyCaretBackend"),
}

# Display catalog for the project-creation picker. `available` is derived from
# _BACKENDS so an entry can't claim to be selectable before its worker exists.
_CATALOG: list[dict] = [
    {
        "id": "autogluon",
        "display_name": "AutoGluon",
        "version": "1.5.0",
        "description": "Amazon's AutoML: stacked ensembles of tabular models, plus native time-series forecasting.",
        "supports_timeseries": True,
        "supports_onnx": True,
        "supports_shap": True,
    },
    {
        "id": "h2o",
        "display_name": "H2O AutoML",
        "version": "3.46.0.11",
        "description": "H2O.ai's AutoML: ranked leaderboard of GBM/GLM/DL/stacked ensembles (runs on a JVM).",
        "supports_timeseries": False,
        "supports_onnx": False,
        "supports_shap": True,
    },
    {
        "id": "flaml",
        "display_name": "FLAML",
        "version": "2.6.0",
        "description": "Microsoft's fast, lightweight AutoML with economical hyperparameter search over tree-based models.",
        "supports_timeseries": True,
        "supports_onnx": False,
        "supports_shap": True,
    },
    {
        "id": "tpot",
        "display_name": "TPOT",
        "version": "1.1.0",
        "description": "Automated scikit-learn pipeline search — reports its single best pipeline (not a multi-model ensemble).",
        "supports_timeseries": False,
        "supports_onnx": False,
        "supports_shap": True,
    },
    {
        "id": "pycaret",
        "display_name": "PyCaret",
        "version": "3.3.2",
        "description": "Low-code AutoML: genuine multi-model leaderboard via compare_models(), each with its own bundled preprocessing.",
        "supports_timeseries": True,
        "supports_onnx": False,
        "supports_shap": True,
    },
]


def list_libraries() -> list[dict]:
    """Catalog for the frontend picker, each entry annotated with `available`."""
    return [{**entry, "available": entry["id"] in _BACKENDS} for entry in _CATALOG]


def library_meta(library_id: str) -> dict | None:
    for entry in _CATALOG:
        if entry["id"] == library_id:
            return {**entry, "available": entry["id"] in _BACKENDS}
    return None


def is_available(library_id: str) -> bool:
    return library_id in _BACKENDS


_instances: dict[str, object] = {}


def get_backend(library_id: str):
    """Lazily import + instantiate the adapter for a library. Only ever called
    inside that library's worker; raises ValueError for unknown/unavailable
    ids (e.g. a not-yet-shipped library)."""
    if library_id not in _BACKENDS:
        raise ValueError(f"AutoML library '{library_id}' is not available")
    if library_id not in _instances:
        module_path, class_name = _BACKENDS[library_id]
        module = importlib.import_module(module_path)
        _instances[library_id] = getattr(module, class_name)()
    return _instances[library_id]
