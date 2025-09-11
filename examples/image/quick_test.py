#!/usr/bin/env python3
"""
Quick test to verify the unified configuration system works.
"""


def test_config_structure():
    """Test the configuration structure."""
    try:
        from models.model_configs import (
            list_available_datasets,
            list_available_model_types,
        )

        datasets = list_available_datasets()
        print(f"✓ Available datasets: {datasets}")

        for dataset in datasets:
            model_types = list_available_model_types(dataset)
            print(f"  {dataset}: {model_types}")

        return True
    except Exception as e:
        print(f"✗ Configuration structure test failed: {e}")
        return False


def test_model_creation():
    """Test basic model creation."""
    try:
        from models.model_configs import instantiate_model

        # Test UNet creation
        unet_model = instantiate_model(
            dataset="cifar10", model_type="UNet", is_discrete=False, use_ema=False
        )
        print(f"✓ Created UNet model: {type(unet_model).__name__}")

        # Test DiT creation
        dit_model = instantiate_model(
            dataset="cifar10", model_type="DiT", use_ema=False
        )
        print(f"✓ Created DiT model: {type(dit_model).__name__}")

        return True
    except Exception as e:
        print(f"✗ Model creation test failed: {e}")
        return False


def test_get_model_info():
    """Test the get_model_info function."""
    try:
        from models.model_configs import get_model_info

        # Test getting a specific model config
        unet_info = get_model_info("cifar10", "UNet")
        assert isinstance(unet_info, dict)
        print("✓ Got UNet info for cifar10")

        # Test getting all model configs for a dataset
        all_cifar_models = get_model_info("cifar10")
        assert isinstance(all_cifar_models, dict)
        assert "UNet" in all_cifar_models
        assert "DiT" in all_cifar_models
        print("✓ Got all model info for cifar10")

        # Test invalid dataset
        try:
            get_model_info("nonexistent_dataset")
            print("✗ Failed to raise error for invalid dataset")
            return False
        except ValueError:
            print("✓ Correctly raised error for invalid dataset")

        # Test invalid model type
        try:
            get_model_info("cifar10", "nonexistent_model")
            print("✗ Failed to raise error for invalid model type")
            return False
        except ValueError:
            print("✓ Correctly raised error for invalid model type")

        return True
    except Exception as e:
        print(f"✗ get_model_info test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("Quick Test of Unified Configuration System")
    print("=" * 50)

    tests = [
        test_config_structure,
        test_model_creation,
        test_get_model_info,
    ]

    passed = 0
    for test in tests:
        if test():
            passed += 1
        print()

    print(f"Tests passed: {passed}/{len(tests)}")

    if passed == len(tests):
        print(
            "🎉 All tests passed! The unified configuration system is working correctly."
        )
    else:
        print("❌ Some tests failed. Please check the errors above.")


if __name__ == "__main__":
    main()
