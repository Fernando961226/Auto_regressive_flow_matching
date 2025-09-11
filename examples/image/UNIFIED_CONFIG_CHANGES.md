# Unified Model Configuration System - Complete Restructuring

## Overview
The model configuration system has been completely restructured to provide a unified interface for both UNet and DiT models, organized by dataset and model type.

## Key Changes

### 1. New Configuration Structure
```python
MODEL_CONFIGS = {
    "cifar10": {
        "UNet": { /* CIFAR-10 UNet config */ },
        "UNet_discrete": { /* CIFAR-10 discrete UNet config */ },
        "DiT": {
            "size": "DiT_S_4",  # References DiT.py function
            "input_size": 32,
            "num_classes": 10,
        }
    },
    "imagenet": {
        "UNet": { /* ImageNet UNet config */ },
        "UNet_discrete": { /* ImageNet discrete UNet config */ },
        "DiT": {
            "size": "DiT_B_4",  # References DiT.py function
            "input_size": 224,
            "num_classes": 1000,
        }
    }
}
```

### 2. Updated Function Signature
```python
# OLD:
instantiate_model(architecture="imagenet", is_discrete=False, use_ema=True)

# NEW:
instantiate_model(dataset="imagenet", model_type="UNet", is_discrete=False, use_ema=True)
```

### 3. New Helper Functions
- `list_available_datasets()` - List all available datasets
- `list_available_model_types(dataset)` - List model types for a dataset
- `get_model_info(dataset, model_type=None)` - Get configuration info

## Files Modified

### Core Files
1. **`models/model_configs.py`**
   - Restructured `MODEL_CONFIGS` with dataset/model_type hierarchy
   - Updated `instantiate_model()` function
   - Added new helper functions
   - Integrated DiT functions from `DiT.py`

2. **`train_arg_parser.py`**
   - Added `--model_type` argument
   - Updated dataset choices to use new helper functions

3. **`train.py`**
   - Updated `instantiate_model()` call to use new signature

### Test and Example Files
4. **`test_unified_configs.py`**
   - Updated all test cases for new structure
   - Added tests for new helper functions

5. **`unified_config_usage_examples.py`**
   - Updated all examples for new structure
   - Added comprehensive usage scenarios

6. **`quick_test.py`** (NEW)
   - Simple test script to verify system works

## Usage Examples

### Basic Usage
```python
from models.model_configs import instantiate_model

# Create UNet for ImageNet
model = instantiate_model("imagenet", "UNet", is_discrete=False, use_ema=True)

# Create DiT for CIFAR-10
model = instantiate_model("cifar10", "DiT", use_ema=True)

# Create discrete UNet
model = instantiate_model("cifar10", "UNet", is_discrete=True, use_ema=False)
```

### Training Script Usage
```bash
# Train UNet on ImageNet
python train.py --dataset imagenet --model_type UNet --use_ema

# Train DiT on CIFAR-10
python train.py --dataset cifar10 --model_type DiT --use_ema

# Train discrete UNet on CIFAR-10
python train.py --dataset cifar10 --model_type UNet --discrete_flow_matching
```

### Model Inspection
```python
from models.model_configs import list_available_datasets, get_model_info

# List all datasets
datasets = list_available_datasets()  # ['cifar10', 'imagenet']

# Get DiT configuration for CIFAR-10
config = get_model_info("cifar10", "DiT")
print(config)  # {'size': 'DiT_S_4', 'input_size': 32, 'num_classes': 10}
```

## Key Benefits

1. **Unified Interface**: Same function for all model types
2. **Dataset-Centric**: Organized by dataset (cifar10/imagenet)
3. **Model Type Selection**: Choose UNet or DiT explicitly
4. **DiT Integration**: References actual DiT functions from `DiT.py`
5. **Flexible Parameters**: Easy to override default parameters
6. **Backward Compatibility**: Training scripts work with new arguments
7. **Type Safety**: Clear parameter validation and error messages

## DiT Size Variants
The system automatically maps DiT size references to the actual functions in `DiT.py`:
- `"DiT_S_4"` → `DiT_models["DiT-S/4"]`
- `"DiT_B_4"` → `DiT_models["DiT-B/4"]`
- etc.

## Migration Guide

### For Training Scripts
Add `--model_type` argument:
```bash
# OLD
python train.py --dataset imagenet

# NEW
python train.py --dataset imagenet --model_type UNet
```

### For Code
Update function calls:
```python
# OLD
model = instantiate_model("imagenet", is_discrete=False, use_ema=True)

# NEW
model = instantiate_model("imagenet", "UNet", is_discrete=False, use_ema=True)
```

## Testing
Run the test scripts to verify everything works:
```bash
python quick_test.py
python test_unified_configs.py
python unified_config_usage_examples.py
```

The system is now ready for use with both UNet and DiT models through a clean, unified interface!
