import optuna
import torch
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from custom_logger import get_logger, report_progress
from utils import measure_time, train_step

logger = get_logger('tuning')


def train_model_with_pruning(settings, dataloader, val_dataloader, model, optimizer, trial):
    """Train a trial for one epoch and return its mean validation loss."""
    model.train()
    epoch_loss = 0.0
    for iteration, (data, target) in enumerate(dataloader, 1):
        data = data.to(settings.device, non_blocking=True)
        target = target.to(settings.device, non_blocking=True)
        if settings.channels_last:
            data = data.to(memory_format=torch.channels_last)
            target = target.to(memory_format=torch.channels_last)

        loss, _ = train_step(settings, data, target, model, optimizer, iteration, dataloader)
        epoch_loss += loss
        if iteration % 4 == 0:
            trial.report(epoch_loss / iteration, iteration)
            if trial.should_prune():
                raise optuna.TrialPruned()

    model.eval()
    val_loss = 0.0
    images = 0
    with torch.inference_mode():
        for data, target in val_dataloader:
            data = data.to(settings.device, non_blocking=True)
            target = target.to(settings.device, non_blocking=True)
            if settings.channels_last:
                data = data.to(memory_format=torch.channels_last)
                target = target.to(memory_format=torch.channels_last)

            count = data.size(0)
            val_loss += settings.criterion(model(data), target).item() * count
            images += count

    return val_loss / images


def objective(trial, settings, train_loaders):
    message = f"Tuning trial {trial.number + 1}/{settings.trials}"
    logger.info(message)
    print(message, flush=True)
    report_progress(
        'tune', message=message, current_epoch=trial.number + 1, total_epochs=settings.trials
    )

    lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    optimizer_name = trial.suggest_categorical('optimizer', ['Adam', 'AdamW'])
    dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.3)

    if batch_size not in train_loaders:
        train_loaders[batch_size] = settings.create_data_loader(
            settings.training_data_loader.dataset, batch_size, shuffle=True
        )
    model = settings.create_training_model(dropout_rate=dropout_rate, allow_compile=False)
    optimizer = settings.create_optimizer(model, name=optimizer_name, lr=lr, weight_decay=weight_decay)
    return train_model_with_pruning(
        settings, train_loaders[batch_size], settings.validation_data_loader, model, optimizer, trial
    )


@measure_time
def tune(settings):
    """Find hyperparameters and rebuild training with the winning configuration."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        study_name="ESPCN_tuning",
        sampler=TPESampler(seed=settings.seed, n_startup_trials=10),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=4, interval_steps=4),
    )
    train_loaders = {settings.batch_size: settings.training_data_loader}
    study.optimize(
        lambda trial: objective(trial, settings, train_loaders),
        n_trials=settings.trials,
        show_progress_bar=settings.show_progress_bar,
        gc_after_trial=True,
    )

    best_trial = study.best_trial
    logger.info(f"Best trial loss: {best_trial.value:.6f}")
    for key, value in best_trial.params.items():
        logger.info(f'  {key}: {value}')
    settings.apply_tuning(best_trial.params)
    logger.info("Tuning complete, ready for training")
    return best_trial.params
