import json
from pathlib import Path

import h5py
import numpy as np
import torch

try:
    from ML.modules.metrics import (
        TRAINING_PARAMETER_ENVELOPE,
        check_surrogate_validity,
    )
    from ML.modules.models import FNOnet
except ModuleNotFoundError:
    from src.ML.modules.metrics import (
        TRAINING_PARAMETER_ENVELOPE,
        check_surrogate_validity,
    )
    from src.ML.modules.models import FNOnet

DEVICE = torch.device("cpu")

DENORMALIZE_OUTPUT = {
    "ddb": True,
    "dds": False,
    "ddn": True,
    "idb": True,
    "ids": False,
    "idn": True,
    "dab": True,
    "das": True,
    "dan": True,
    "iab": False,
    "ias": True,
    "ian": False,
}

DATASET_MAPPING = {"b": "BARS", "s": "SLOPE", "n": "NOISE"}


class ModelHandler:
    def __init__(self, model_store_path: Path):
        self._models = {}
        self._configs = {}
        self.load_all_models(model_store_path)

    def load_all_models(self, model_store_path: Path):
        print("--- Scanning for models... ---")
        if not model_store_path.is_dir():
            print(
                f"  [WARN] Model store directory not found at '{model_store_path}'. Initializing empty store."
            )
            model_store_path.mkdir(parents=True, exist_ok=True)
            print(f"--- Finished loading {len(self._models)} models. ---")
            return

        for model_dir in model_store_path.iterdir():
            if model_dir.is_dir():
                model_key = model_dir.name
                try:
                    model, config = self._load_single_model(model_dir)
                    self._models[model_key] = model
                    self._configs[model_key] = config
                    print(f"  [SUCCESS] Loaded model '{model_key}'")
                except Exception as e:
                    print(f"  [FAILURE] Could not load model '{model_key}': {e}")
        print(f"--- Finished loading {len(self._models)} models. ---")

    def _load_single_model(self, model_dir: Path):
        model_path = model_dir / "model.pth"
        config_path = model_dir / "model_config.json"

        if not model_path.exists() or not config_path.exists():
            raise FileNotFoundError(
                f"model.pth or model_config.json missing in {model_dir}"
            )

        with open(config_path) as f:
            config = json.load(f)

        model_key = model_dir.name
        dataset_suffix = model_key[-1]
        dataset_name = DATASET_MAPPING.get(dataset_suffix)
        data_dir = model_dir.parent.parent.parent.parent / "data"

        # Fail loudly instead of silently guessing normalization stats across datasets.
        if "stats" in config and isinstance(config["stats"], dict):
            config.setdefault("stats_source", "model_config.json")
        else:
            stats_dataset = config.get("stats_dataset")
            if not stats_dataset:
                raise ValueError(
                    f"Model '{model_key}' must declare either embedded 'stats' or "
                    f"'stats_dataset' in {config_path} (no silent fallback)."
                )
            dat_path = data_dir / stats_dataset
            if not dat_path.exists():
                raise FileNotFoundError(
                    f"Declared stats_dataset '{stats_dataset}' for model '{model_key}' "
                    f"not found at '{dat_path}'."
                )
            with h5py.File(dat_path, "r") as h5f:
                if "statistics" not in h5f:
                    raise ValueError(
                        f"No 'statistics' group found in '{dat_path}' for model '{model_key}'."
                    )
                stats = h5f["statistics"]
                config["stats"] = {}
                import math

                for k in stats.attrs:
                    val = float(stats.attrs[k])
                    if math.isnan(val) or math.isinf(val):
                        config["stats"][k] = None
                    else:
                        config["stats"][k] = val
                config["stats_source"] = dat_path.name
                print(
                    f"  [INFO] Loaded {len(config['stats'])} stats for {model_key} from {dat_path.name}"
                )

        if "recommended_datasets" not in config:
            if config.get("stats_dataset"):
                config["recommended_datasets"] = [config["stats_dataset"]]
            elif dataset_name:
                config["recommended_datasets"] = [
                    f"test_{dataset_name}.hdf5",
                    f"train_val_{dataset_name}.hdf5",
                ]

        # Keep UI scalar slider bounds aligned with the physical training envelope
        for scalar_cfg in config.get("input_scalars", []):
            name = scalar_cfg.get("name")
            if name in TRAINING_PARAMETER_ENVELOPE:
                low, high = TRAINING_PARAMETER_ENVELOPE[name]
                scalar_cfg["min"] = low
                scalar_cfg["max"] = high
                default_val = scalar_cfg.get("default", low)
                scalar_cfg["default"] = min(max(default_val, low), high)

        model_hparams = config.get("model_hparams", {})
        model = FNOnet(
            field_inputs_n=len(config["input_fields"]),
            scalar_inputs_n=len(config["input_scalars"]),
            field_outputs_n=len(config["output_fields"]),
            scalar_outputs_n=len(config["output_scalars"]),
            **model_hparams,
        )

        try:
            state_dict = torch.load(model_path, map_location=DEVICE, weights_only=True)
        except Exception:
            state_dict = torch.load(model_path, map_location=DEVICE, weights_only=False)

        if "_metadata" in state_dict:
            state_dict.pop("_metadata")

        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()
        return model, config

    def get_available_models(self):
        return self._configs

    def predict(self, model_key: str, api_input: dict):
        if model_key not in self._models:
            raise KeyError(f"Model '{model_key}' not loaded.")

        model = self._models[model_key]
        config = self._configs[model_key]

        # 1. Preprocess (keep raw scalars for validity-envelope verification)
        raw_scalars = list(api_input.get("scalar_features", []))
        model_inputs = self._preprocess_input(api_input, config)

        # 2. Infer
        with torch.no_grad():
            raw_predictions = model(model_inputs)

        # 3. Postprocess & V&V validity check
        results = self._postprocess_output(raw_predictions, config, model_key)
        results["validity"] = self._assess_validity(raw_scalars, results, config)
        return results

    def _preprocess_input(self, api_input: dict, config: dict):
        scalar_values = list(api_input.get("scalar_features", []))
        if len(scalar_values) != len(config["input_scalars"]):
            raise ValueError(
                f"Expected {len(config['input_scalars'])} scalar features, but got {len(scalar_values)}."
            )

        scalar_names = [s.get("name") for s in config["input_scalars"]]
        for i, name in enumerate(scalar_names):
            if (
                "stats" in config
                and f"{name}_mean" in config["stats"]
                and f"{name}_variance" in config["stats"]
            ):
                mean = config["stats"][f"{name}_mean"]
                std = np.sqrt(config["stats"][f"{name}_variance"])
                scalar_values[i] = (scalar_values[i] - mean) / std

        scalar_tensors = [
            torch.tensor([v], dtype=torch.float32, device=DEVICE) for v in scalar_values
        ]

        field_flat = api_input.get("field_data_flat", [])
        if config["input_fields"]:  # Only check if fields are expected
            dims = config["grid_dims"]
            expected_size = dims["height"] * dims["width"] * len(config["input_fields"])
            if len(field_flat) != expected_size:
                raise ValueError(
                    f"Expected {len(config['input_fields'])} field(s) with {expected_size} total elements, but got {len(field_flat)}."
                )

            # Reshape and split into list of fields
            all_fields_tensor = torch.tensor(
                field_flat, dtype=torch.float32, device=DEVICE
            ).view(len(config["input_fields"]), dims["height"], dims["width"])

            for i, name in enumerate(config["input_fields"]):
                if (
                    "stats" in config
                    and f"{name}_mean" in config["stats"]
                    and f"{name}_variance" in config["stats"]
                ):
                    mean = config["stats"][f"{name}_mean"]
                    std = np.sqrt(config["stats"][f"{name}_variance"])
                    all_fields_tensor[i] = (all_fields_tensor[i] - mean) / std

            field_tensors = [
                f.unsqueeze(0) for f in all_fields_tensor
            ]  # Add batch dim to each
        else:
            field_tensors = []

        scalar_tensors_batched = [s.unsqueeze(0) for s in scalar_tensors]
        return (field_tensors, scalar_tensors_batched)

    def _postprocess_output(self, raw_predictions, config: dict, model_key: str = ""):
        field_preds, scalar_preds = raw_predictions
        results = {"error": None}

        denormalize = DENORMALIZE_OUTPUT.get(model_key, True)

        if field_preds is not None:
            field_preds_squeezed = field_preds.squeeze(0).cpu().numpy()
            output_field_names = config["output_fields"]
            results["field_predictions_shape"] = list(field_preds_squeezed.shape)
            results["field_predictions_info"] = (
                f"Returning {len(output_field_names)} field(s)."
            )

            if denormalize:
                for i, name in enumerate(output_field_names):
                    if (
                        "stats" in config
                        and f"{name}_mean" in config["stats"]
                        and f"{name}_variance" in config["stats"]
                    ):
                        mean = config["stats"][f"{name}_mean"]
                        std = np.sqrt(config["stats"][f"{name}_variance"])
                        field_preds_squeezed[i] = field_preds_squeezed[i] * std + mean

            flat_data_dict = {
                name: np.nan_to_num(
                    field_preds_squeezed[i], nan=0.0, posinf=0.0, neginf=0.0
                )
                .flatten()
                .tolist()
                for i, name in enumerate(output_field_names)
            }
            results["field_predictions_flat"] = flat_data_dict

        if scalar_preds is not None:
            scalar_preds_squeezed = scalar_preds.squeeze(0).cpu().numpy()
            output_scalar_names = config.get("output_scalars", [])

            if denormalize:
                for i, name in enumerate(output_scalar_names):
                    if (
                        "stats" in config
                        and f"{name}_mean" in config["stats"]
                        and f"{name}_variance" in config["stats"]
                    ):
                        mean = config["stats"][f"{name}_mean"]
                        std = np.sqrt(config["stats"][f"{name}_variance"])
                        scalar_preds_squeezed[i] = scalar_preds_squeezed[i] * std + mean

            results["scalar_predictions"] = np.nan_to_num(
                scalar_preds_squeezed, nan=0.0, posinf=0.0, neginf=0.0
            ).tolist()

        return results

    def _assess_validity(
        self, raw_scalars: list[float], results: dict, config: dict
    ) -> dict:
        """Delegate surrogate validity checking to `ML.modules.metrics.check_surrogate_validity`."""
        scalar_names = [s.get("name") for s in config.get("input_scalars", [])]
        raw_scalar_map = dict(zip(scalar_names, raw_scalars, strict=False))

        flat_fields = results.get("field_predictions_flat") or {}
        shape = results.get("field_predictions_shape")
        h_t = u_t = v_t = None
        dx = dy = None

        if shape and len(shape) == 3 and "H" in flat_fields:
            _, ny, nx = shape
            h_t = torch.tensor(flat_fields["H"], dtype=torch.float32).view(ny, nx)
            if "U" in flat_fields and "V" in flat_fields:
                u_t = torch.tensor(flat_fields["U"], dtype=torch.float32).view(ny, nx)
                v_t = torch.tensor(flat_fields["V"], dtype=torch.float32).view(ny, nx)
                channel_length = float(config.get("channel_length", 12.0))
                channel_width = float(config.get("channel_width", 0.3))
                dx = channel_length / max(nx - 1, 1)
                dy = channel_width / max(ny - 1, 1)

        return check_surrogate_validity(
            raw_scalar_map, h=h_t, u=u_t, v=v_t, dx=dx, dy=dy
        )
