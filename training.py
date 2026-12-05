from contextlib import nullcontext
from math import isfinite
from pathlib import Path

import progress.bar
import torch
from torch.profiler import ProfilerActivity

from custom_logger import get_logger, report_progress
from utils import (
    calculate_ssim, checkpoint, export_model, get_params, load_checkpoint_weights,
    measure_time, prune_model, record_best_checkpoint, train_step,
)

logger = get_logger('training')


def evaluate(settings, loader, model=None, bar=None, label='Evaluating'):
    """Return mean MSE, PSNR, and SSIM over individual images."""
    model = settings.model if model is None else model
    model.eval()
    mse_sum = psnr_sum = ssim_sum = 0.0
    images = 0
    with torch.inference_mode():
        for iteration, (inputs, target) in enumerate(loader, 1):
            inputs = inputs.to(settings.device, non_blocking=True)
            target = target.to(settings.device, non_blocking=True)
            if settings.channels_last:
                inputs = inputs.to(memory_format=torch.channels_last)
                target = target.to(memory_format=torch.channels_last)

            output = model(inputs)
            mse = (output - target).square().flatten(1).mean(1)
            count = inputs.size(0)
            mse_sum += mse.sum().item()
            psnr_sum += (-10 * torch.log10(mse + 1e-10)).sum().item()
            ssim_sum += calculate_ssim(output, target) * count
            images += count

            if bar is not None:
                bar.bar_prefix = f'{label} [{iteration}/{len(loader)}]: '
                bar.next()

    if images == 0:
        raise ValueError(f"{label} requires at least one image")
    return mse_sum / images, psnr_sum / images, ssim_sum / images


@measure_time
def test(settings, bar=None, epoch=None, *, model=None):
    """Evaluate the selected model on the held-out test split."""
    label = 'Testing' if epoch is None else f'Testing epoch {epoch + 1}'
    _, psnr, ssim = evaluate(settings, settings.testing_data_loader, model, bar, label)
    logger.info(f"Test Avg. PSNR: {psnr:.4f} dB | Avg. SSIM: {ssim:.4f}")
    return psnr, ssim


@measure_time
def train_model(settings):
    """Select checkpoints on validation and test the best checkpoint once."""
    best_psnr = -float('inf')
    last_meaningful_psnr = -float('inf')
    best_val_loss = float('inf')
    best_checkpoint = None
    patience_counter = early_stop_counter = 0
    has_reached_target = False
    prev_train_loss = prev_val_loss = float('inf')
    train_batches = len(settings.training_data_loader)
    val_batches = len(settings.validation_data_loader)
    report_progress(
        'train', message='Training in progress', current_epoch=0, total_epochs=settings.epochs_number,
        current_loss=0, psnr=0, best_psnr=0,
    )
    bar = None
    if settings.show_progress_bar:
        bar = progress.bar.IncrementalBar(
            max=settings.epochs_number * (train_batches + val_batches),
            suffix='[%(percent).3f%%] - [%(elapsed).2fs>%(eta).2fs - %(avg).2fs / it]'
        )
        bar.start()

    profiler_context = nullcontext()
    if settings.profiler:
        activities = [ProfilerActivity.CPU]
        if settings.device.type == 'cuda':
            activities.append(ProfilerActivity.CUDA)
        profiler_context = torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            with_modules=True,
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1)
        )

    with profiler_context as prof:
        for epoch in range(1, settings.epochs_number + 1):
            settings.model.train()
            epoch_loss = 0.0
            for iteration, (data, target) in enumerate(settings.training_data_loader, 1):
                data = data.to(settings.device, non_blocking=True)
                target = target.to(settings.device, non_blocking=True)
                if settings.channels_last:
                    data = data.to(memory_format=torch.channels_last)
                    target = target.to(memory_format=torch.channels_last)

                loss, stepped = train_step(
                    settings, data, target, settings.model, settings.optimizer, iteration,
                    settings.training_data_loader,
                )
                epoch_loss += loss
                if stepped and settings.scheduler_enabled:
                    settings.scheduler.step()
                if prof is not None:
                    prof.step()
                if bar is not None:
                    bar.bar_prefix = f'Training epoch {epoch} [{iteration}/{train_batches}]: '
                    bar.next()
                logger.debug(f"Epoch[{epoch}]({iteration}/{train_batches}): Loss: {loss:.6f}")

            if prof is not None and epoch == 1:
                get_logger('profiler').info(
                    prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=10)
                )

            if settings.pruning and epoch % 200 == 0:
                prune_model(settings.model, settings.prune_amount)

            avg_train_loss = epoch_loss / train_batches
            val_loss, val_psnr, val_ssim = evaluate(
                settings, settings.validation_data_loader, bar=bar, label=f'Validating epoch {epoch}'
            )
            if not isfinite(val_loss) or not isfinite(val_psnr):
                raise RuntimeError(f"Non-finite validation metrics at epoch {epoch}")
            logger.info(
                f"Epoch {epoch}/{settings.epochs_number} | Train Loss: {avg_train_loss:.6f}"
                f" | Val Loss: {val_loss:.6f} | Val PSNR: {val_psnr:.4f} dB"
            )

            has_reached_target |= val_psnr >= settings.target_min_psnr
            improved = val_psnr > best_psnr
            if val_psnr > last_meaningful_psnr + settings.psnr_delta:
                last_meaningful_psnr = val_psnr
                patience_counter = 0
            else:
                patience_counter += 1
            if improved:
                best_psnr = val_psnr
            report_progress(
                'train', current_epoch=epoch, total_epochs=settings.epochs_number,
                current_loss=avg_train_loss if isfinite(avg_train_loss) else None,
                psnr=val_psnr, best_psnr=best_psnr,
                message=f"Epoch {epoch}/{settings.epochs_number} · Validation PSNR {val_psnr:.2f} dB",
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stop_counter = 0
            else:
                early_stop_counter += 1

            if avg_train_loss < prev_train_loss * 0.99 and val_loss > prev_val_loss * 1.01:
                logger.warning(
                    f"Potential overfitting: train loss {prev_train_loss:.6f} to {avg_train_loss:.6f}"
                    f" | val loss {prev_val_loss:.6f} to {val_loss:.6f}"
                )
            prev_train_loss, prev_val_loss = avg_train_loss, val_loss

            frequency = settings.checkpoint_frequency
            if improved or (frequency > 0 and epoch % frequency == 0):
                path = checkpoint(settings, settings.model, epoch)
                export_model(settings, settings.model, epoch)
                if improved:
                    best_checkpoint = path
                    record_best_checkpoint(path)
                with (Path(settings.model_dir) / 'max_psnrs.txt').open('a', encoding='utf-8') as stream:
                    print(f"Epoch {epoch}: Val PSNR={val_psnr:.4f} dB, SSIM={val_ssim:.4f}", file=stream)
                if bar is not None:
                    bar.suffix = f'[%(percent).3f%%] - Best validation PSNR: {best_psnr:.4f} dB'

            if settings.early_stopping and has_reached_target and early_stop_counter >= settings.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch} | Best validation PSNR: {best_psnr:.4f} dB")
                break
            if patience_counter >= settings.stuck_level and not has_reached_target:
                logger.error(f"Validation PSNR stalled below {settings.target_min_psnr} dB. Restarting.")
                (Path(settings.model_dir) / 'max_psnrs.txt').unlink(missing_ok=True)
                if bar is not None:
                    bar.finish()
                return -2

    if bar is not None:
        bar.finish()
    if best_checkpoint is None:
        raise RuntimeError("Training did not select a checkpoint")
    logger.info(f"Testing checkpoint selected by validation: {best_checkpoint}")
    selected_model = settings.create_model(pretrained_classifier=False)
    load_checkpoint_weights(selected_model, best_checkpoint)
    test(settings, model=selected_model)
    get_params(settings.model)
    return 0


def train(settings):
    logger.info(f"Upscale factor: {settings.upscale_factor} | Epochs: {settings.epochs_number}")
    logger.debug(
        f"Batch size: {settings.batch_size} | Learning rate: {settings.learning_rate} "
        f"| Weight decay: {settings.weight_decay} | Optimizer: {settings.optimizer_type}"
    )
    logger.debug(f"Model: {settings.model}")
    times = Path('times')
    times.mkdir(exist_ok=True)
    with (times / 'time_train_model.txt').open('a', encoding='utf-8') as stream:
        print(f"{settings.name}: ", file=stream)
    return train_model(settings)
