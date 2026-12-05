import multiprocessing
from functools import cache
from os.path import exists, join

import numpy
import progress.bar
import torch
import yaml
from torch import nn, optim
from torch.utils.data import DataLoader

# Fix multiprocessing on macOS - must use 'spawn' for MPS compatibility
if multiprocessing.get_start_method(allow_none=True) != 'spawn':
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set

from data import (get_test_set, get_training_set, get_validation_set,
                  worker_init_fn)


class Settings:
    def __init__(self):
        with open("settings.yaml", 'r') as stream:
            self.dictionary = yaml.safe_load(stream)
        if not isinstance(self.dictionary, dict):
            raise ValueError("settings.yaml must contain a mapping")
        
        # Configure logging verbosity first (before other imports trigger loggers)
        self._verbose_logging = self.dictionary.get('verbose_logging', False)
        from custom_logger import set_verbose_logging
        set_verbose_logging(self._verbose_logging)
        
        self.input_path = self.dictionary['input_path']
        self.output_path = self.dictionary['output_path']
        self.model_path = self.dictionary['model_path']
        self.upscale_factor = self.dictionary['upscale_factor']
        # Validate upscale_factor
        valid_factors = (2, 3, 4, 8)
        if self.upscale_factor not in valid_factors:
            raise ValueError(
                f"upscale_factor must be one of {valid_factors}, got {self.upscale_factor}"
            )
        self.mode = self.dictionary['mode']
        self.epochs_number = self.dictionary['epochs_number']
        self.epoch = self.dictionary['epoch']
        self.checkpoint_frequency = self.dictionary['checkpoint_frequency']
        self._batch_size = self.dictionary['batch_size']
        self.test_batch_size = self.dictionary['test_batch_size']
        self._lr = self.dictionary['learning_rate']
        self._momentum = self.dictionary['momentum']
        self._weight_decay = self.dictionary['weight_decay']
        self.threads = self.dictionary['threads']
        self._optimizer_type = self.dictionary['optimizer']
        self.psnr_delta = self.dictionary['psnr_delta']
        self.stuck_level = self.dictionary['stuck_level']
        self.target_min_psnr = self.dictionary['target_min_psnr']
        self.early_stopping = self.dictionary.get('early_stopping', True)
        self.early_stopping_patience = self.dictionary.get('early_stopping_patience', 50)
        self.cuda = self.dictionary['cuda']
        self.mps = self.dictionary.get('mps', False)
        self.tuning = self.dictionary['tuning']
        self.trials = self.dictionary['trials']
        self.mixed_precision = self.dictionary['mixed_precision']
        self.compile_model = self.dictionary.get('compile_model', False)
        self.channels_last = self.dictionary.get('channels_last', False)
        self.persistent_workers = self.dictionary.get('persistent_workers', False)
        self.optimized = self.dictionary['optimized']
        self.num_classes = self.dictionary['num_classes']
        self.separable = self.dictionary['separable']
        self.dropout_rate = self.dictionary.get('dropout_rate', 0.0)
        self.use_bn = self.dictionary.get('use_bn', False)
        self.scheduler_enabled = self.dictionary['scheduler']
        self.pruning = self.dictionary['pruning']
        self.prune_amount = self.dictionary['prune_amount']
        self.preload = self.dictionary['preload']
        self.preload_path = self.dictionary['preload_path']
        self.seed = self.dictionary['seed']
        self.show_progress_bar = self.dictionary['show_progress_bar']
        self.profiler = self.dictionary['show_profiler']
        self.show_result = self.dictionary['show_result']
        self.cycles = self.dictionary['cycles']
        
        # New optimization settings
        self.gradient_accumulation_steps = self.dictionary.get('gradient_accumulation_steps', 1)
        self.use_fused_optimizer = self.dictionary.get('use_fused_optimizer', False)
        self.cache_dataset = self.dictionary.get('cache_dataset', False)
        self.compile_mode = self.dictionary.get('compile_mode', 'default')  # default, reduce-overhead, max-autotune
        
        train_set = get_training_set(self.upscale_factor)
        test_set = get_test_set(self.upscale_factor)
        val_set = get_validation_set(self.upscale_factor)
        
        # Cache datasets in RAM if enabled (eliminates I/O bottleneck)
        if self.cache_dataset:
            from data import CachedDataset
            train_set = CachedDataset(train_set)
            test_set = CachedDataset(test_set)
            val_set = CachedDataset(val_set)
        
        if self.optimized:
            self.pruning = False
        # Device selection priority: CUDA > MPS (Apple Neural Engine) > CPU
        if self.cuda and torch.cuda.is_available():
            self._device = torch.device("cuda")
            torch.cuda.manual_seed(self.seed)
            torch.backends.cudnn.benchmark = True
        elif self.mps and torch.backends.mps.is_available():
            self._device = torch.device("mps")
            # MPS-specific optimizations
            # Enable memory-efficient attention for Apple Silicon
            if hasattr(torch.backends, 'mps'):
                torch.mps.set_per_process_memory_fraction(0.0)  # Allow dynamic memory allocation
        else:
            self._device = torch.device("cpu")
            if self.threads > 0:
                torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        numpy.random.seed(self.seed)
        
        if self.cuda and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        self._model = self.create_model()
        if self.mode == 'train' and self.preload and exists(self.preload_path):
            from utils import load_checkpoint_weights
            load_checkpoint_weights(self._model, self.preload_path)
        
        if self.compile_model and hasattr(torch, 'compile') and not (self.mps and torch.backends.mps.is_available()):
            try:
                # Compile modes: default (balanced), reduce-overhead (lower latency), max-autotune (best perf)
                compile_mode = self.compile_mode if self.compile_mode in ['default', 'reduce-overhead', 'max-autotune'] else 'default'
                self._model = torch.compile(self._model, backend='inductor', mode=compile_mode)
            except Exception as e:
                import logging
                logging.warning(f"torch.compile failed, continuing without compilation: {e}")
        
        self._criterion = nn.MSELoss().to(self._device)
        
        # Use fused optimizers when available for ~10-20% speedup
        fused_available = self.use_fused_optimizer and self._device.type == 'cuda'
        
        if self._optimizer_type == 'SGD':
            self._optimizer = optim.SGD(
                self._model.parameters(), 
                lr=self._lr, 
                momentum=self._momentum, 
                weight_decay=self._weight_decay,
                fused=fused_available
            )
        elif self._optimizer_type.lower() == 'adamw':
            self._optimizer = optim.AdamW(
                self._model.parameters(), 
                lr=self._lr, 
                weight_decay=self._weight_decay,
                fused=fused_available
            )
        else:  # Adam
            self._optimizer = optim.Adam(
                self._model.parameters(), 
                lr=self._lr, 
                weight_decay=self._weight_decay,
                fused=fused_available
            )
        # Determine device type for GradScaler (MPS uses CPU scaler as MPS doesn't support native AMP scaler)
        device_type = str(self._device.type)
        scaler_enabled = self.mixed_precision and device_type == 'cuda'  # AMP GradScaler only supported on CUDA
        self._scaler = torch.amp.GradScaler(device='cuda' if device_type == 'cuda' else 'cpu', enabled=scaler_enabled)
        # Optimized DataLoader settings
        # pin_memory: Faster CPU->GPU transfer (CUDA only)
        # persistent_workers: Keep workers alive between epochs (reduces spawn overhead)
        # prefetch_factor: Number of batches loaded in advance per worker
        # NOTE: On MPS, use 0 workers to avoid multiprocessing deadlocks
        pin_mem = self.cuda and torch.cuda.is_available()
        effective_threads = 0 if self.mps else self.threads  # MPS: disable multiprocessing
        persistent = self.persistent_workers and effective_threads > 0
        prefetch = 4 if persistent else 2  # Higher prefetch with persistent workers
        
        self._training_data_loader = DataLoader(
            dataset=train_set, 
            num_workers=effective_threads,
            batch_size=self._batch_size, 
            shuffle=True,
            pin_memory=pin_mem,
            persistent_workers=persistent,
            prefetch_factor=prefetch if effective_threads > 0 else None,
            worker_init_fn=worker_init_fn if effective_threads > 0 else None
        )
        self._testing_data_loader = DataLoader(
            dataset=test_set, 
            num_workers=effective_threads,
            batch_size=self.test_batch_size,
            shuffle=False,
            pin_memory=pin_mem,
            persistent_workers=persistent,
            prefetch_factor=prefetch if effective_threads > 0 else None,
            worker_init_fn=worker_init_fn if effective_threads > 0 else None
        )
        self._validation_data_loader = DataLoader(
            dataset=val_set, 
            num_workers=effective_threads,
            batch_size=self.test_batch_size,
            shuffle=True,
            pin_memory=pin_mem,
            persistent_workers=persistent,
            prefetch_factor=prefetch if effective_threads > 0 else None,
            worker_init_fn=worker_init_fn if effective_threads > 0 else None
        )
        if self.scheduler_enabled:
            # Ensure optimizer step count is set BEFORE creating scheduler to avoid warning
            self._optimizer._step_count = 1
            self._scheduler = optim.lr_scheduler.OneCycleLR(
                self._optimizer,
                max_lr=self._lr,
                steps_per_epoch=len(self._training_data_loader),
                epochs=self.epochs_number,
                anneal_strategy='cos',
                final_div_factor=1e4
            )
            # Also set the scheduler's internal counter to match
            self._scheduler._step_count = 1

    def update_setting(self, key, value):
        self.dictionary[key] = value

    @property
    def model(self):
        return self._model

    @property
    def batch_size(self):
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value):
        self._batch_size = value
        self.update_setting('batch_size', self._batch_size)

    @property
    def learning_rate(self):
        return self._lr

    @learning_rate.setter
    def learning_rate(self, lr: float):
        self._lr = lr
        self.update_setting('learning_rate', lr)

    @property
    def momentum(self):
        return self._momentum

    @momentum.setter
    def momentum(self, momentum: float):
        self._momentum = momentum
        self.update_setting('momentum', momentum)

    @property
    def weight_decay(self):
        return self._weight_decay

    @weight_decay.setter
    def weight_decay(self, weight_decay: float):
        self._weight_decay = weight_decay
        self.update_setting('weight_decay', weight_decay)

    @property
    def optimizer_type(self):
        return self._optimizer_type

    @optimizer_type.setter
    def optimizer_type(self, optimizer_type):
        self._optimizer_type = optimizer_type
        self.update_setting('optimizer', optimizer_type)

    @property
    def scheduler(self):
        return self._scheduler

    @property
    def device(self):
        return self._device

    @property
    def criterion(self):
        return self._criterion

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer
        self._optimizer_type = optimizer.__class__.__name__
        self.update_setting('optimizer', self._optimizer_type)

    @property
    def scaler(self):
        return self._scaler

    @property
    def training_data_loader(self):
        return self._training_data_loader

    @property
    def testing_data_loader(self):
        return self._testing_data_loader

    @property
    def validation_data_loader(self):
        return self._validation_data_loader

    @property
    def name(self):
        name = f"{self.upscale_factor}x_epochs({self.epochs_number})"
        if self.optimized:
            name += f"_optimized({self.num_classes})"
        if self.cuda:
            name += "_cuda"
        if self.mps:
            name += "_mps"
        if self.tuning:
            name += "_tuning"
        if self.pruning:
            name += f"_pruning({self.prune_amount})"
        if self.mixed_precision:
            name += "_mixed_precision"
        if self.scheduler_enabled:
            name += "_with_scheduler"
        if self.separable:
            name += "_separable"
        if self._optimizer_type:
            name += f"_optimizer({self._optimizer_type})"
        if self.preload:
            name += "_preloaded"
        name += f"_seed({self.seed})_batch_size({self._batch_size})"
        return name

    def create_model(self):
        """Create a new model instance with current settings."""
        if self.optimized:
            from model_ench import ObjectAwareESPCN as espcn
            model = espcn(
                num_classes=self.num_classes,
                upscale_factor=self.upscale_factor,
                separable=self.separable
            )
        else:
            from model import ESPCN as espcn
            model = espcn(
                upscale_factor=self.upscale_factor,
                separable=self.separable,
                dropout_rate=self.dropout_rate,
                use_bn=self.use_bn
            )
        
        # Apply channels_last memory format if enabled
        if self.channels_last:
            model = model.to(memory_format=torch.channels_last)
        
        return model.to(self.device)

    @property
    def model_dir(self):
        return f'{join(self.model_path, self.name)}/'
    
    @classmethod
    def reset(cls):
        """Reload settings the next time instance() is called."""
        instance.cache_clear()


@cache
def instance():
    return Settings()


def model_dir_i():
    return instance().model_dir

