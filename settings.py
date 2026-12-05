import multiprocessing
import os
from functools import cache
from os.path import join

import numpy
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
        settings_path = os.environ.get("ESPCN_SETTINGS_FILE", "settings.yaml")
        with open(settings_path, encoding='utf-8') as stream:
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
        self.optimized = self.dictionary.get('optimized', False)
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
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        self.use_fused_optimizer = self.dictionary.get('use_fused_optimizer', False)
        self.cache_dataset = self.dictionary.get('cache_dataset', False)
        self.compile_mode = self.dictionary.get('compile_mode', 'default')  # default, reduce-overhead, max-autotune
        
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
        
        self._testing_data_loader = None
        if self.mode != 'train':
            return

        self._model = self.create_training_model()
        self._criterion = nn.MSELoss().to(self._device)
        self._optimizer = self.create_optimizer(self._model)
        device_type = self._device.type
        self._scaler = torch.amp.GradScaler(
            device='cuda' if device_type == 'cuda' else 'cpu',
            enabled=self.mixed_precision and device_type == 'cuda'
        )
        train_set = self.prepare_dataset(get_training_set)
        val_set = self.prepare_dataset(get_validation_set)
        self._training_data_loader = self.create_data_loader(train_set, self._batch_size, shuffle=True)
        self._validation_data_loader = self.create_data_loader(val_set, self.test_batch_size)
        self.reset_scheduler()

    def prepare_dataset(self, load_dataset):
        dataset = load_dataset(self.upscale_factor)
        if self.cache_dataset:
            from data import CachedDataset
            dataset = CachedDataset(dataset)
        return dataset

    def create_training_model(self, *, dropout_rate=None, allow_compile=True):
        preload = self.mode == 'train' and self.preload
        model = self.create_model(dropout_rate=dropout_rate, pretrained_classifier=not preload)
        if preload:
            from utils import load_checkpoint_weights
            load_checkpoint_weights(model, self.preload_path)

        if allow_compile and self.compile_model and self.device.type != 'mps':
            try:
                model = torch.compile(model, backend='inductor', mode=self.compile_mode)
            except Exception as e:
                import logging
                logging.warning(f"torch.compile failed, continuing without compilation: {e}")
        return model

    def create_optimizer(self, model, *, name=None, lr=None, weight_decay=None):
        name = (self._optimizer_type if name is None else name).lower()
        options = {
            'lr': self._lr if lr is None else lr,
            'weight_decay': self._weight_decay if weight_decay is None else weight_decay,
            'fused': self.use_fused_optimizer and self.device.type == 'cuda',
        }
        optimizers = {'adam': optim.Adam, 'adamw': optim.AdamW, 'sgd': optim.SGD}
        if name not in optimizers:
            raise ValueError(f"Unsupported optimizer: {name}")
        if name == 'sgd':
            options['momentum'] = self._momentum
        return optimizers[name](model.parameters(), **options)

    def create_data_loader(self, dataset, batch_size, *, shuffle=False):
        workers = 0 if self.device.type == 'mps' else self.threads
        persistent = self.persistent_workers and workers > 0
        return DataLoader(
            dataset=dataset,
            num_workers=workers,
            batch_size=batch_size,
            shuffle=shuffle,
            pin_memory=self.device.type == 'cuda',
            persistent_workers=persistent,
            prefetch_factor=(4 if persistent else 2) if workers > 0 else None,
            worker_init_fn=worker_init_fn if workers > 0 else None,
        )

    def reset_scheduler(self):
        self._scheduler = None
        if self.scheduler_enabled:
            batches = len(self._training_data_loader)
            accumulation = self.gradient_accumulation_steps
            self._scheduler = optim.lr_scheduler.OneCycleLR(
                self._optimizer,
                max_lr=self._lr,
                steps_per_epoch=(batches + accumulation - 1) // accumulation,
                epochs=self.epochs_number,
                anneal_strategy='cos',
                final_div_factor=1e4
            )

    def apply_tuning(self, params):
        self.learning_rate = params['lr']
        self.weight_decay = params['weight_decay']
        self.optimizer_type = params['optimizer']
        self.dropout_rate = params['dropout_rate']
        self.update_setting('dropout_rate', self.dropout_rate)
        self.batch_size = params['batch_size']
        self._model = self.create_training_model()
        self._optimizer = self.create_optimizer(self._model)
        self.reset_scheduler()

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
        if value != self._batch_size:
            self._training_data_loader = self.create_data_loader(
                self._training_data_loader.dataset, value, shuffle=True
            )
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
        if self._testing_data_loader is None:
            self._testing_data_loader = self.create_data_loader(
                self.prepare_dataset(get_test_set), self.test_batch_size
            )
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

    def create_model(self, *, dropout_rate=None, pretrained_classifier=True):
        """Create a new model instance with current settings."""
        dropout_rate = self.dropout_rate if dropout_rate is None else dropout_rate
        if self.optimized:
            from model_ench import ObjectAwareESPCN as espcn
            model = espcn(
                num_classes=self.num_classes,
                upscale_factor=self.upscale_factor,
                separable=self.separable,
                dropout_rate=dropout_rate,
                pretrained_classifier=pretrained_classifier,
            )
        else:
            from model import ESPCN as espcn
            model = espcn(
                upscale_factor=self.upscale_factor,
                separable=self.separable,
                dropout_rate=dropout_rate,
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

