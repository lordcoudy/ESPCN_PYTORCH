from __future__ import print_function

import os
import re
from pathlib import Path
from pickle import UnpicklingError

import progress.bar
import torch
from PIL import Image
from PIL.Image import Resampling
from torchvision.transforms import ToTensor
from torchvision.transforms.v2 import ToPILImage

from custom_logger import get_logger, report_progress
from data import download_bsd500
from utils import BEST_CHECKPOINT_FILE, load_checkpoint_weights, measure_time

logger = get_logger('demo')


@measure_time
def model_seq(settings, model: torch.nn.Module, input_tensor: torch.Tensor) -> torch.Tensor:
    """Run model inference with inference_mode optimization."""
    with torch.inference_mode():
        return model(input_tensor)


def process_image(
    input_image: str, 
    settings, 
    model: torch.nn.Module, 
    output_path: str
) -> None:
    """Process a single image through the super-resolution model.
    
    Args:
        input_image: Path to input image
        settings: Settings object
        model: Super-resolution model
        output_path: Directory to save output
    """
    image = Image.open(input_image).convert('YCbCr')
    y, cb, cr = image.split()
    
    # Prepare input tensor
    input_tensor = ToTensor()(y).unsqueeze(0)
    input_tensor = input_tensor.to(settings.device, non_blocking=True)
    
    if settings.channels_last:
        input_tensor = input_tensor.to(memory_format=torch.channels_last)
    
    # Super-resolve
    output = model_seq(settings, model, input_tensor)
    output = output.cpu().squeeze(0).clamp(0, 1)
    
    # Reconstruct color image
    out_image_y = ToPILImage()(output)
    out_image_cb = cb.resize(out_image_y.size, Resampling.LANCZOS)
    out_image_cr = cr.resize(out_image_y.size, Resampling.LANCZOS)
    out_image = Image.merge('YCbCr', [out_image_y, out_image_cb, out_image_cr]).convert('RGB')
    
    # Save result
    output_filename = os.path.splitext(os.path.basename(input_image))[0]
    output_filepath = os.path.join(output_path, f"{output_filename}.png")
    out_image.save(output_filepath)
    
    if settings.show_result:
        out_image.show(f"{output_filename}.png")
    
    logger.info(f"Image saved to {output_filepath}")


def load_weights(settings, path):
    model = settings.create_model(pretrained_classifier=False)
    load_checkpoint_weights(model, path)
    model.eval()
    return model


def run_checkpoints(directory):
    """Yield the validation-selected checkpoint, then legacy numbered weights."""
    numbered = re.compile(re.escape(directory.name) + r"_ckp([0-9]+)\.pth")
    try:
        filename = (directory / BEST_CHECKPOINT_FILE).read_text(encoding='utf-8').strip()
    except (OSError, UnicodeError):
        pass
    else:
        if numbered.fullmatch(filename):
            yield directory / filename

    checkpoints = []
    for path in directory.glob("*_ckp*.pth"):
        epoch = numbered.fullmatch(path.name)
        if epoch:
            checkpoints.append((int(epoch[1]), path))
    for _, path in sorted(checkpoints, reverse=True):
        yield path


def checkpoint_candidates(settings):
    root = Path(settings.model_path)
    exact_dir = Path(settings.model_dir)
    filename = f"{settings.name}_ckp{settings.epoch}.pth"
    if settings.epoch == settings.epochs_number:
        yield from run_checkpoints(exact_dir)
    yield exact_dir / filename
    yield root / filename
    yield Path(filename)

    router_tag = f"_optimized({settings.num_classes})" if settings.optimized else ""
    directories = sorted(
        (path for path in root.glob(f"{settings.upscale_factor}x_epochs(*)*") if path.is_dir()),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    for directory in directories:
        router = re.search(r"_optimized\([0-9]+\)", directory.name)
        if (router[0] if router else "") != router_tag:
            continue
        if ("_separable_" in directory.name) != settings.separable:
            continue

        if directory != exact_dir or settings.epoch != settings.epochs_number:
            yield from run_checkpoints(directory)


def load_model(settings) -> torch.nn.Module:
    """Load explicit weights or discover a compatible run's checkpoint."""
    if settings.preload:
        path = Path(settings.preload_path)
        if not path.is_file():
            raise FileNotFoundError(f"Selected checkpoint does not exist: {path}")
        return load_weights(settings, path)

    seen = set()
    for path in checkpoint_candidates(settings):
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            return load_weights(settings, path)
        except (OSError, EOFError, RuntimeError, UnpicklingError, ValueError) as error:
            logger.debug(f"Skipping incompatible checkpoint {path}: {error}")
    raise FileNotFoundError(f"No compatible weights in {settings.model_path}. Set preload_path to select a checkpoint.")


def run(settings) -> None:
    """Run super-resolution demo on input images.
    
    Args:
        settings: Settings object with paths and configuration
    """
    model = load_model(settings)
    
    output_path = os.path.join(settings.output_path, settings.name)
    os.makedirs(output_path, exist_ok=True)
    
    # Determine input source
    input_path = Path(settings.input_path or './dataset/BSDS500/images/test/')
    if input_path.is_file():
        # Single image
        logger.info("Demo progress 1/1")
        process_image(input_path, settings, model, output_path)
        report_progress('demo', current_epoch=1, total_epochs=1, message='Demo 1/1')
    else:
        # Directory of images
        if not input_path.is_dir() and input_path == Path('./dataset/BSDS500/images/test/'):
            input_path = Path(download_bsd500()) / 'test'
        input_dir = input_path
        
        # Get list of image files
        image_files = [
            f for f in os.listdir(input_dir) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        if not image_files:
            raise FileNotFoundError(f"No input images in {input_dir}")
        max_images = min(settings.cycles, len(image_files))
        
        # Setup progress bar
        bar = None
        if settings.show_progress_bar:
            bar = progress.bar.IncrementalBar(
                max=max_images,
                suffix='[%(percent).3f%%] - [%(elapsed).2fs>%(eta).2fs - %(avg).2fs / it]'
            )
            bar.start()
        
        # Process images
        for idx, filename in enumerate(image_files[:max_images]):
            if bar:
                bar.bar_prefix = f'Processing {filename} [{idx+1}/{max_images}]: '
                bar.next()
            
            input_image = os.path.join(input_dir, filename)
            logger.info(f"Demo progress {idx+1}/{max_images}")
            process_image(input_image, settings, model, output_path)
            report_progress(
                'demo', current_epoch=idx + 1, total_epochs=max_images, message=f"Demo {idx + 1}/{max_images}"
            )
        
        if bar:
            bar.finish()
