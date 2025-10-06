# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
from typing import Any, Dict, Union

from models.ar_dit import ARDiT, ARDiT_models

from models.discrete_unet import DiscreteUNetModel
from models.dit import DiT, DiT_models
from models.ema import EMA
from models.unet import UNetModel

MODEL_CONFIGS = {
    "cifar10": {
        "UNet": {
            "in_channels": 3,
            "model_channels": 128,
            "out_channels": 3,
            "num_res_blocks": 4,
            "attention_resolutions": [2],
            "dropout": 0.3,
            "channel_mult": [2, 2, 2],
            "conv_resample": False,
            "dims": 2,
            "num_classes": None,
            "use_checkpoint": False,
            "num_heads": 1,
            "num_head_channels": -1,
            "num_heads_upsample": -1,
            "use_scale_shift_norm": True,
            "resblock_updown": False,
            "use_new_attention_order": True,
            "with_fourier_features": False,
        },
        "UNet_discrete": {
            "in_channels": 3,
            "model_channels": 96,
            "out_channels": 3,
            "num_res_blocks": 5,
            "attention_resolutions": [2],
            "dropout": 0.4,
            "channel_mult": [3, 4, 4],
            "conv_resample": False,
            "dims": 2,
            "num_classes": None,
            "use_checkpoint": False,
            "num_heads": -1,
            "num_head_channels": 64,
            "num_heads_upsample": -1,
            "use_scale_shift_norm": True,
            "resblock_updown": False,
            "use_new_attention_order": True,
            "with_fourier_features": False,
        },
        "DiT": {
            "size": "DiT-S/2",  # Reference to DiT.py function
            "input_size": 32,
            "in_channels": 3,
            "num_classes": None,
            "class_dropout_prob": 1.0,
            "learn_sigma": False,
        },
        "ARDiT": {
            "size": "ARDiT-S/2",
            "input_size": 32,
            "in_channels": 3,
            "num_classes": None,
            "class_dropout_prob": 1.0,
            "max_un_masked_ratio": 0.3,
            "training_method_prob": 0.5,
            "training_auto_regressive_mode_prob": 0.7,
        },
    },
    "imagenet": {
        "UNet": {
            "in_channels": 3,
            "model_channels": 192,
            "out_channels": 3,
            "num_res_blocks": 3,
            "attention_resolutions": [2, 4, 8],
            "dropout": 0.1,
            "channel_mult": [1, 2, 3, 4],
            "num_classes": 1000,
            "use_checkpoint": False,
            "num_heads": 4,
            "num_head_channels": 64,
            "use_scale_shift_norm": True,
            "resblock_updown": True,
            "use_new_attention_order": True,
            "with_fourier_features": False,
        },
        "UNet_discrete": {
            "in_channels": 3,
            "model_channels": 192,
            "out_channels": 3,
            "num_res_blocks": 4,
            "attention_resolutions": [2, 4, 8],
            "dropout": 0.2,
            "channel_mult": [2, 3, 4, 4],
            "num_classes": 1000,
            "use_checkpoint": False,
            "num_heads": -1,
            "num_head_channels": 64,
            "use_scale_shift_norm": True,
            "resblock_updown": True,
            "use_new_attention_order": True,
            "with_fourier_features": False,
        },
        "DiT": {
            "size": "DiT-S/2",  # Reference to DiT.py function
            "input_size": 32,
            "in_channels": 3,
            "num_classes": 1000,
            "class_dropout_prob": 0.1,
            "learn_sigma": False,
        },
        "ARDiT": {
            "size": "ARDiT-S/2",
            "input_size": 32,
            "in_channels": 3,
            "num_classes": 1000,
            "class_dropout_prob": 0.1,
            "max_un_masked_ratio": 0.3,
            "training_method_prob": 0.5,
            "training_auto_regressive_mode_prob": 0.7,
        },
    },
}


def instantiate_model(
    dataset: str,
    model_type: str,
    is_discrete: bool = False,
    use_ema: bool = False,
    **additional_kwargs,
) -> Union[UNetModel, DiscreteUNetModel, DiT, ARDiT]:
    """
    Instantiate a model based on dataset and model type.

    Args:
        dataset (str): Dataset name ('cifar10' or 'imagenet')
        model_type (str): Model type ('UNet' or 'DiT')
        is_discrete (bool): Whether to use discrete UNet (only for UNet models)
        use_ema (bool): Whether to wrap with EMA
        **additional_kwargs: Additional parameters to pass to the model

    Returns:
        Union[UNetModel, DiscreteUNetModel, DiT, ARDiT]: The instantiated model

    Raises:
        ValueError: If the model type is not supported
    """
    assert (
        dataset in MODEL_CONFIGS
    ), f"Dataset {dataset} is missing its config. Available: {list(MODEL_CONFIGS.keys())}"

    assert (
        model_type in MODEL_CONFIGS[dataset]
    ), f"Model type {model_type} is missing for dataset {dataset}. Available: {list(MODEL_CONFIGS[dataset].keys())}"

    config = MODEL_CONFIGS[dataset][model_type].copy()

    # Handle DiT models
    if model_type == "DiT":
        # Get the DiT size function from DiT.py
        dit_size = config.pop("size")  # e.g., "DiT_S_4"

        assert (
            dit_size in DiT_models
        ), f"DiT size {dit_size} not found. Available: {list(DiT_models.keys())}"

        # Get the DiT function and call it with the config
        dit_function = DiT_models[dit_size]
        config.update(additional_kwargs)
        model = dit_function(**config)

    # Handle ARDiT models
    elif model_type == "ARDiT":
        ardit_size = config.pop("size")

        assert (
            ardit_size in ARDiT_models
        ), f"ARDiT size {ardit_size} not found. Available: {list(ARDiT_models.keys())}"

        ardit_function = ARDiT_models[ardit_size]
        config.update(additional_kwargs)
        model = ardit_function(**config)

    # Handle UNet models
    elif model_type == "UNet":
        if is_discrete:
            # Use discrete UNet config
            discrete_key = model_type + "_discrete"
            if discrete_key in MODEL_CONFIGS[dataset]:
                config = MODEL_CONFIGS[dataset][discrete_key].copy()
            # Merge additional kwargs
            config.update(additional_kwargs)
            model = DiscreteUNetModel(
                vocab_size=257,
                **config,
            )
        else:
            # Use regular UNet config
            config.update(additional_kwargs)
            model = UNetModel(**config)

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    if use_ema:
        return EMA(model=model)
    else:
        return model


def list_available_models() -> Dict[str, Any]:
    """
    List all available model configurations.

    Returns:
        Dict[str, Any]: Dictionary with dataset names and their model configurations
    """
    return MODEL_CONFIGS.copy()


def get_model_info(dataset: str, model_type: str = None) -> Dict[str, Any]:
    """
    Get information about a specific model configuration.

    Args:
        dataset (str): Dataset name ('cifar10' or 'imagenet')
        model_type (str, optional): Optional model type ('UNet' or 'DiT'). If None, returns all model types for the dataset

    Returns:
        Dict[str, Any]: Dictionary with model configuration(s)

    Raises:
        ValueError: If the dataset or model type is not found
    """
    if dataset not in MODEL_CONFIGS:
        raise ValueError(
            f"Dataset {dataset} not found. Available: {list(MODEL_CONFIGS.keys())}"
        )

    if model_type is None:
        return MODEL_CONFIGS[dataset].copy()

    if model_type not in MODEL_CONFIGS[dataset]:
        raise ValueError(
            f"Model type {model_type} not found for dataset {dataset}. Available: {list(MODEL_CONFIGS[dataset].keys())}"
        )

    return MODEL_CONFIGS[dataset][model_type].copy()


def list_available_datasets() -> list:
    """
    List all available datasets.

    Returns:
        list: List of dataset names
    """
    return list(MODEL_CONFIGS.keys())


def list_available_model_types(dataset: str) -> list:
    """
    List all available model types for a given dataset.

    Args:
        dataset (str): Dataset name

    Returns:
        list: List of model type names

    Raises:
        ValueError: If the dataset is not found
    """
    if dataset not in MODEL_CONFIGS:
        raise ValueError(
            f"Dataset {dataset} not found. Available: {list(MODEL_CONFIGS.keys())}"
        )

    return list(MODEL_CONFIGS[dataset].keys())
