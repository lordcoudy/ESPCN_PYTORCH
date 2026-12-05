"""
Automatic configuration module for ESPCN based on machine specifications.

This module detects hardware capabilities (CPU, RAM, GPU) and automatically
configures optimal training settings for best performance.
"""

import argparse
import multiprocessing
import platform
import sys
from typing import Dict, Tuple

import psutil
import torch
import yaml

from custom_logger import get_logger

logger = get_logger('autoconfig')


class MachineSpecs:
    """Detects and stores machine hardware specifications."""
    
    def __init__(self):
        self.cpu_count = multiprocessing.cpu_count()
        self.physical_cores = psutil.cpu_count(logical=False) or self.cpu_count
        self.logical_cores = psutil.cpu_count(logical=True) or self.cpu_count
        self.ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        self.available_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
        self.platform = platform.system()
        self.platform_release = platform.release()
        self.python_version = sys.version_info
        
        # GPU Detection
        self.has_cuda = torch.cuda.is_available()
        self.has_mps = torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False
        
        if self.has_cuda:
            self.cuda_device_count = torch.cuda.device_count()
            self.cuda_device_name = torch.cuda.get_device_name(0) if self.cuda_device_count > 0 else None
            self.cuda_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if self.cuda_device_count > 0 else 0
        else:
            self.cuda_device_count = 0
            self.cuda_device_name = None
            self.cuda_memory_gb = 0
        
        # Determine device priority: CUDA > MPS > CPU
        if self.has_cuda:
            self.recommended_device = "cuda"
        elif self.has_mps:
            self.recommended_device = "mps"
        else:
            self.recommended_device = "cpu"
    
    def __repr__(self):
        lines = [
            "Machine Specifications:",
            f"  Platform: {self.platform} {self.platform_release}",
            f"  CPU: {self.physical_cores} physical cores, {self.logical_cores} logical cores",
            f"  RAM: {self.ram_gb:.2f} GB total, {self.available_ram_gb:.2f} GB available",
            f"  GPU (CUDA): {'Yes' if self.has_cuda else 'No'}",
        ]
        
        if self.has_cuda:
            lines.append(f"    Device: {self.cuda_device_name}")
            lines.append(f"    VRAM: {self.cuda_memory_gb:.2f} GB")
        
        lines.append(f"  GPU (MPS/Apple Silicon): {'Yes' if self.has_mps else 'No'}")
        lines.append(f"  Recommended Device: {self.recommended_device}")
        
        return "\n".join(lines)


class AutoConfig:
    """Automatically configures settings based on hardware specifications."""
    
    # Performance tiers based on hardware capabilities
    TIER_LOW = "low"
    TIER_MEDIUM = "medium"
    TIER_HIGH = "high"
    TIER_ULTRA = "ultra"
    
    def __init__(self, specs: MachineSpecs = None, upscale_factor: int = 2):
        self.specs = specs or MachineSpecs()
        self.upscale_factor = upscale_factor
        self.tier = self._determine_tier()
        logger.info(f"Hardware tier: {self.tier.upper()}")
    
    def _determine_tier(self) -> str:
        """Determine hardware performance tier."""
        ram = self.specs.ram_gb
        cores = self.specs.physical_cores
        has_gpu = self.specs.has_cuda or self.specs.has_mps
        
        # Ultra tier: High-end GPU + lots of RAM
        if self.specs.has_cuda and self.specs.cuda_memory_gb >= 8 and ram >= 16:
            return self.TIER_ULTRA
        
        # High tier: Any GPU + decent RAM + multi-core
        if has_gpu and ram >= 8 and cores >= 4:
            return self.TIER_HIGH
        
        # Medium tier: GPU or decent CPU + moderate RAM
        if (has_gpu and ram >= 4) or (cores >= 4 and ram >= 8):
            return self.TIER_MEDIUM
        
        # Low tier: Limited resources
        return self.TIER_LOW
    
    def get_optimal_threads(self) -> int:
        """Calculate optimal number of worker threads for DataLoader.
        
        Returns:
            Number of worker threads (0 for MPS to avoid multiprocessing issues)
        """
        # MPS requires 0 workers to avoid multiprocessing deadlocks
        if self.specs.recommended_device == "mps":
            return 0
        
        # Use physical cores, leave some headroom for OS
        cores = self.specs.physical_cores
        
        if cores <= 2:
            return 0  # Single-threaded for very limited systems
        elif cores <= 4:
            return 2
        elif cores <= 8:
            return min(4, cores - 1)
        else:
            return min(8, cores - 2)  # Cap at 8 to avoid diminishing returns
    
    def get_optimal_batch_size(self) -> Tuple[int, int]:
        """Choose train and test batch sizes from the available memory."""
        if self.specs.has_cuda:
            budget_gb = self.specs.cuda_memory_gb * 0.7
            thresholds = ((8, 32), (4, 16), (2, 8))
            train_batch = 4
        elif self.specs.has_mps:
            budget_gb = self.specs.ram_gb * 0.4
            thresholds = ((8, 16), (4, 8))
            train_batch = 4
        else:
            budget_gb = self.specs.ram_gb * 0.5
            thresholds = ((8, 8), (4, 4))
            train_batch = 2

        for minimum_gb, batch_size in thresholds:
            if budget_gb >= minimum_gb:
                train_batch = batch_size
                break

        if self.upscale_factor >= 4:
            train_batch = max(1, train_batch // 2)
        return train_batch, max(1, train_batch // 2)

    def get_device_settings(self) -> Dict:
        """Get device-specific settings (CUDA/MPS/CPU)."""
        cuda = self.specs.recommended_device == "cuda"
        mps = self.specs.recommended_device == "mps"
        compile_model = cuda and hasattr(torch, 'compile')
        compile_mode = 'default'
        if compile_model and self.tier == self.TIER_ULTRA:
            compile_mode = 'max-autotune'

        return {
            'cuda': cuda,
            'mps': mps,
            'mixed_precision': cuda,
            'channels_last': cuda or mps,
            'compile_model': compile_model,
            'compile_mode': compile_mode,
            'use_fused_optimizer': cuda,
            'persistent_workers': cuda or (not mps and self.specs.physical_cores > 4),
            'cache_dataset': self.specs.ram_gb >= (12 if mps else 16),
        }

    def get_training_settings(self) -> Dict:
        """Get optimized training settings."""
        train_batch, test_batch = self.get_optimal_batch_size()
        return {
            'batch_size': train_batch,
            'test_batch_size': test_batch,
            'threads': self.get_optimal_threads(),
            'gradient_accumulation_steps': 2 if self.tier == self.TIER_LOW else 1,
        }

    def get_optimizer_settings(self) -> Dict:
        """Get optimized optimizer settings based on hardware."""
        settings = {
            'optimizer': 'adam',  # Adam is generally robust
            'learning_rate': 0.001,
            'momentum': 0.9,
            'weight_decay': 1e-4,
            'scheduler': True  # OneCycleLR works well
        }
        
        # AdamW can be better on high-tier hardware
        if self.tier in [self.TIER_HIGH, self.TIER_ULTRA]:
            settings['optimizer'] = 'adamw'
        
        return settings
    
    def _apply_recommendations(self, config: Dict) -> Dict:
        config.update(self.get_device_settings())
        config.update(self.get_training_settings())
        if not config.get('tuning', False):
            config.update(self.get_optimizer_settings())
        return config

    def generate_config(self, base_config_path: str = "settings.yaml") -> Dict:
        """Generate optimized settings using the existing configuration as a base."""
        try:
            with open(base_config_path, 'r') as f:
                config = yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Base config not found: {base_config_path}, using defaults")
            config = {}
        return self._apply_recommendations(config)

    def save_config(self, output_path: str = "settings_auto.yaml"):
        """Generate and save optimized configuration to YAML file."""
        config = self.generate_config()
        
        with open(output_path, 'w') as f:
            yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"Auto-configured settings saved to: {output_path}")
        return config
    
    def apply_to_current_settings(self, settings_path: str = "settings.yaml", backup: bool = True):
        """Apply autoconfiguration to current settings.yaml file.
        
        Args:
            settings_path: Path to settings.yaml
            backup: If True, create backup before modifying
        """
        if backup:
            import shutil
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f"settings.yaml.backup_{timestamp}"
            shutil.copy(settings_path, backup_path)
            logger.info(f"Backup created: {backup_path}")
        
        with open(settings_path, 'r') as f:
            optimized = self._apply_recommendations(yaml.safe_load(f))

        with open(settings_path, 'w') as f:
            yaml.safe_dump(optimized, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"Auto-configured settings applied to: {settings_path}")
        return optimized
    
    def print_recommendations(self):
        """Print hardware specs and recommended settings."""
        print("\n" + "=" * 70)
        print("ESPCN AUTO-CONFIGURATION")
        print("=" * 70)
        print(self.specs)
        print("\nRecommended Settings:")
        print(f"  Performance Tier: {self.tier.upper()}")
        
        device_settings = self.get_device_settings()
        print(f"  Device: {self.specs.recommended_device.upper()}")
        print(f"  Mixed Precision: {device_settings['mixed_precision']}")
        print(f"  Channels Last: {device_settings['channels_last']}")
        print(f"  Compile Model: {device_settings['compile_model']}")
        if device_settings['compile_model']:
            print(f"    Compile Mode: {device_settings['compile_mode']}")
        
        train_settings = self.get_training_settings()
        print(f"\n  Batch Size (Train): {train_settings['batch_size']}")
        print(f"  Batch Size (Test): {train_settings['test_batch_size']}")
        print(f"  DataLoader Threads: {train_settings['threads']}")
        print(f"  Gradient Accumulation: {train_settings['gradient_accumulation_steps']}")
        
        print(f"\n  Cache Dataset: {device_settings['cache_dataset']}")
        print(f"  Persistent Workers: {device_settings['persistent_workers']}")
        print(f"  Fused Optimizer: {device_settings['use_fused_optimizer']}")
        
        print("=" * 70 + "\n")


def detect_and_configure(
    apply: bool = False,
    save_to: str = None,
    print_info: bool = True,
    upscale_factor: int = None
) -> Dict:
    """Main entry point for autoconfiguration.
    
    Args:
        apply: If True, applies changes to settings.yaml
        save_to: If provided, saves config to this file instead
        print_info: If True, prints recommendations
        upscale_factor: Upscale factor to optimize for (2, 3, 4, or 8).
                       If None, reads from current settings.yaml
    
    Returns:
        Dictionary with optimized settings
    """
    # Determine upscale factor
    if upscale_factor is None:
        try:
            with open("settings.yaml", 'r') as f:
                current_config = yaml.safe_load(f)
                upscale_factor = current_config.get('upscale_factor', 2)
        except FileNotFoundError:
            upscale_factor = 2
            logger.warning("settings.yaml not found, using default upscale_factor=2")
    
    # Create autoconfig
    specs = MachineSpecs()
    autoconfig = AutoConfig(specs, upscale_factor=upscale_factor)
    
    if print_info:
        autoconfig.print_recommendations()
    
    if apply:
        return autoconfig.apply_to_current_settings()
    elif save_to:
        return autoconfig.save_config(save_to)
    else:
        return autoconfig.generate_config()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auto-configure ESPCN settings based on hardware specs"
    )
    parser.add_argument(
        '--apply',
        action='store_true',
        help='Apply autoconfiguration to settings.yaml'
    )
    parser.add_argument(
        '--save-to', '--save',
        metavar='FILE',
        help='Save configuration to FILE'
    )
    parser.add_argument(
        '--upscale-factor', '--upscale',
        type=int,
        choices=[2, 3, 4, 8],
        help='Upscale factor to optimize for'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress output'
    )
    
    return parser


if __name__ == "__main__":
    args = build_argument_parser().parse_args()
    detect_and_configure(
        apply=args.apply,
        save_to=args.save_to,
        print_info=not args.quiet,
        upscale_factor=args.upscale_factor
    )
