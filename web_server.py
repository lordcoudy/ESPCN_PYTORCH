"""
ESPCN PyTorch Web Server
A Flask-based web interface for training, evaluating, and monitoring ESPCN models.
"""
import atexit
import json
import multiprocessing
import os
import platform
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import warnings
from datetime import datetime
from ipaddress import ip_address
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

# Suppress multiprocessing semaphore warnings on macOS
warnings.filterwarnings('ignore', category=UserWarning, module='multiprocessing.resource_tracker')

# Fix multiprocessing on macOS - must use 'spawn' for compatibility
if multiprocessing.get_start_method(allow_none=True) != 'spawn':
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set

import psutil
import yaml
from flask import (Flask, Response, abort, jsonify, render_template, request,
                   send_from_directory)
from werkzeug.exceptions import HTTPException

# Initialize Flask app
app = Flask(__name__, 
            template_folder='web/templates',
            static_folder='web/static')
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024

# Configuration
SETTINGS_FILE = 'settings.yaml'
MODELS_DIR = 'models'
RESULTS_DIR = 'results'
LOGS_DIR = 'logs'
IMAGE_TYPES = {'.png', '.jpg', '.jpeg'}

# Global state for training
training_state = {
    'is_running': False,
    'is_paused': False,
    'mode': None,  # 'train', 'demo', 'tune'
    'process': None,
    'start_time': None,
    'elapsed': 0.0,
    'progress': {
        'current_epoch': 0,
        'total_epochs': 0,
        'current_loss': 0,
        'psnr': 0,
        'best_psnr': 0,
        'eta': None,
        'message': 'Idle'
    },
    'logs': []
}

log_queue = queue.Queue(maxsize=1000)
training_lock = threading.Lock()


def is_loopback(host):
    if host == 'localhost':
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


@app.before_request
def require_local_dashboard():
    try:
        host = urlsplit(request.host_url).hostname
    except ValueError:
        abort(400, "Invalid request host")
    if not is_loopback(request.remote_addr) or not is_loopback(host):
        abort(403, "The dashboard is available on localhost")
    if request.method not in ('GET', 'HEAD', 'OPTIONS'):
        origin = request.headers.get('Origin')
        if origin is not None and origin != request.host_url.rstrip('/'):
            abort(403, "Use the dashboard's own origin")
        if not request.is_json:
            abort(415, "Send settings and actions as JSON")


@app.after_request
def set_security_headers(response):
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; "
        "script-src 'self' https://cdnjs.cloudflare.com/ajax/libs/js-yaml/4.3.2/js-yaml.min.js; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdnjs.cloudflare.com; "
        "font-src 'self' https://fonts.gstatic.com https://cdnjs.cloudflare.com; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    )
    response.headers['X-Content-Type-Options'] = 'nosniff'
    if request.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.errorhandler(HTTPException)
def handle_http_error(error):
    if request.path.startswith('/api/'):
        return jsonify({'success': False, 'message': error.description}), error.code
    return error


def json_object():
    payload = request.get_json()
    if not isinstance(payload, dict):
        abort(400, "Expected a JSON object")
    return payload


def managed_child(root, name):
    """Return one direct, non-symlink child of a managed directory."""
    if (
        not isinstance(name, str)
        or name in ('', '.', '..')
        or any(character in name for character in ('/', '\\', '\x00'))
        or Path(name).drive
    ):
        raise ValueError("Invalid artifact name")
    base = Path(root).resolve()
    child = base / name
    if linked_path(child) or child.resolve().parent != base:
        raise ValueError("Invalid artifact path")
    return child


def linked_path(path):
    return path.is_symlink() or path.is_junction()


def real_directory(path):
    return not linked_path(path) and path.is_dir()


def real_file(path):
    return not linked_path(path) and path.is_file()


def weight_file(path):
    return path.suffix.lower() == '.pth' and '_TRACED_' not in path.name and real_file(path)


def _current_elapsed_time() -> float:
    """Return elapsed time, frozen when not running."""
    elapsed = training_state.get('elapsed', 0.0) or 0.0
    if training_state.get('is_running') and training_state.get('start_time'):
        elapsed += max(0.0, time.time() - training_state['start_time'])
    return elapsed


# ============== Utility Functions ==============

def load_settings():
    """Load settings from YAML file."""
    try:
        with open(SETTINGS_FILE, 'r') as f:
            return yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        app.logger.exception("Failed to load settings")
        return {'error': 'Failed to load settings'}


def save_settings(settings):
    """Save settings to YAML file."""
    temporary = None
    try:
        target = Path(SETTINGS_FILE).resolve()
        with NamedTemporaryFile(mode='w', dir=target.parent, encoding='utf-8', delete=False) as stream:
            temporary = Path(stream.name)
            yaml.safe_dump(settings, stream, default_flow_style=False, sort_keys=False)
        temporary.replace(target)
        return True
    except (OSError, yaml.YAMLError):
        app.logger.exception("Failed to save settings")
        return False
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def get_system_stats():
    """Get comprehensive system statistics."""
    stats = {
        'cpu': {
            'percent': psutil.cpu_percent(interval=0.1),
            'count': psutil.cpu_count(),
            'freq': None,
            'per_cpu': psutil.cpu_percent(interval=0.1, percpu=True)
        },
        'memory': {
            'total': psutil.virtual_memory().total,
            'used': psutil.virtual_memory().used,
            'percent': psutil.virtual_memory().percent,
            'available': psutil.virtual_memory().available
        },
        'disk': {
            'total': psutil.disk_usage('/').total,
            'used': psutil.disk_usage('/').used,
            'percent': psutil.disk_usage('/').percent,
            'free': psutil.disk_usage('/').free
        },
        'system': {
            'platform': platform.system(),
            'platform_release': platform.release(),
            'processor': platform.processor(),
            'python_version': sys.version,
            'hostname': platform.node()
        },
        'gpu': get_gpu_stats()
    }
    
    # CPU frequency (may not be available on all systems)
    try:
        freq = psutil.cpu_freq()
        if freq:
            stats['cpu']['freq'] = {
                'current': freq.current,
                'min': freq.min,
                'max': freq.max
            }
    except:
        pass
    
    return stats


def get_gpu_stats():
    """Get GPU statistics (supports CUDA and Apple MPS)."""
    gpu_info = {
        'available': False,
        'type': None,
        'devices': []
    }
    
    try:
        import torch

        # Check CUDA
        if torch.cuda.is_available():
            gpu_info['available'] = True
            gpu_info['type'] = 'CUDA'
            for i in range(torch.cuda.device_count()):
                device_info = {
                    'id': i,
                    'name': torch.cuda.get_device_name(i),
                    'memory_total': torch.cuda.get_device_properties(i).total_memory,
                    'memory_allocated': torch.cuda.memory_allocated(i),
                    'memory_cached': torch.cuda.memory_reserved(i)
                }
                gpu_info['devices'].append(device_info)
        
        # Check MPS (Apple Silicon)
        elif torch.backends.mps.is_available():
            gpu_info['available'] = True
            gpu_info['type'] = 'MPS (Apple Silicon)'
            # MPS doesn't have detailed memory stats like CUDA
            gpu_info['devices'].append({
                'id': 0,
                'name': 'Apple Neural Engine',
                'memory_total': None,
                'memory_allocated': None
            })
    except ImportError:
        pass
    except Exception as e:
        gpu_info['error'] = str(e)
    
    return gpu_info


def artifact_directories(root):
    directory = Path(root)
    if directory.is_dir():
        yield from (child for child in directory.iterdir() if real_directory(child))


def artifact_details(path):
    stat = path.stat()
    return {
        'name': path.name,
        'path': path.as_posix(),
        'size': stat.st_size,
        'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }


def get_available_models():
    """List model directories and their latest weight checkpoint."""
    models = []
    for directory in artifact_directories(MODELS_DIR):
        latest = max(
            (path for path in directory.iterdir() if weight_file(path)),
            key=lambda path: path.stat().st_mtime,
            default=None,
        )
        models.append({
            'name': directory.name,
            'path': directory.as_posix(),
            'checkpoints': [artifact_details(latest)] if latest is not None else [],
            'has_logs': real_directory(directory / 'logs'),
            'has_times': real_directory(directory / 'times'),
        })
    return sorted(models, key=lambda model: model['name'], reverse=True)


def get_results():
    """List the result images a client can retrieve."""
    results = []
    for directory in artifact_directories(RESULTS_DIR):
        images = [
            artifact_details(path)
            for path in sorted(directory.iterdir())
            if path.suffix.lower() in IMAGE_TYPES and real_file(path)
        ]
        results.append({'name': directory.name, 'path': directory.as_posix(), 'images': images})
    return sorted(results, key=lambda result: result['name'], reverse=True)


def start_training_process(mode, overrides, *, message=None, busy_message='Another process is running'):
    """Save settings and reserve the worker before starting its thread."""
    with training_lock:
        if training_state['is_running']:
            return jsonify({'success': False, 'message': busy_message}), 400

        settings = load_settings()
        if not isinstance(settings, dict) or settings.keys() == {'error'}:
            return jsonify({'success': False, 'message': 'Failed to load settings'}), 500

        settings.update(overrides)
        settings['mode'] = 'train' if mode in ('train', 'tune') else mode
        if not save_settings(settings):
            return jsonify({'success': False, 'message': 'Failed to save settings'}), 500

        effective_mode = settings['mode']
        if effective_mode == 'train' and settings.get('tuning'):
            effective_mode = 'tune'
        thread = threading.Thread(target=run_training_process, args=(effective_mode, settings), daemon=True)
        training_state['is_running'] = True
        try:
            thread.start()
        except RuntimeError as error:
            training_state['is_running'] = False
            return jsonify({'success': False, 'message': str(error)}), 500

        return jsonify({'success': True, 'message': message or f'{effective_mode.capitalize()} started'})


def run_training_process(mode, settings):
    """Run training/demo in a subprocess and capture output."""
    training_state['elapsed'] = 0.0
    training_state['start_time'] = time.time()
    training_state['mode'] = mode
    training_state['progress']['current_epoch'] = 0
    training_state['progress']['psnr'] = 0
    training_state['progress']['best_psnr'] = 0
    training_state['progress']['current_loss'] = 0
    training_state['progress']['message'] = 'Starting tuning...' if mode == 'tune' else f'Starting {mode}...'
    training_state['logs'] = []

    try:
        trials = settings.get('trials', 0)

        # Initialize total_epochs for UI progress bar
        if mode == 'tune' and trials:
            training_state['progress']['total_epochs'] = trials
        elif mode == 'demo':
            def count_demo_items(cfg):
                input_path = cfg.get('input_path') or ''
                cycles = cfg.get('cycles', 1)
                if os.path.isfile(input_path):
                    return 1
                search_dir = input_path if os.path.isdir(input_path) else './dataset/BSDS500/images/test/'
                images = [f for f in os.listdir(search_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                return min(len(images), cycles) if images else 0

            training_state['progress']['total_epochs'] = count_demo_items(settings)
        else:
            training_state['progress']['total_epochs'] = settings.get('epochs_number', settings.get('epoch', 0))
        
        # Run the main script with unbuffered output
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'
        with subprocess.Popen(
            [sys.executable, '-u', 'main.py'],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=os.getcwd(),
            env=env
        ) as process:
            training_state['process'] = process
            training_state['logs'].append({
                'timestamp': datetime.now().isoformat(),
                'message': f'Process started (PID: {process.pid})'
            })

            for line in process.stdout:
                training_state['logs'].append({
                    'timestamp': datetime.now().isoformat(),
                    'message': line.strip()
                })
                parse_training_log(line)

                # Keep only last 500 log entries
                if len(training_state['logs']) > 500:
                    training_state['logs'] = training_state['logs'][-500:]
        
    except Exception as e:
        training_state['logs'].append({
            'timestamp': datetime.now().isoformat(),
            'message': f'Error: {str(e)}'
        })
    finally:
        with training_lock:
            if training_state['start_time'] is None:
                training_state['progress']['message'] = 'Stopped by user'
            else:
                training_state['elapsed'] = _current_elapsed_time()
                training_state['progress']['message'] = (
                    'Tuning completed' if training_state['mode'] == 'tune' else 'Completed'
                )
            training_state['is_running'] = False
            training_state['start_time'] = None
            training_state['process'] = None


def parse_training_log(line):
    """Parse training log line to extract progress information."""
    global training_state
    import re
    
    line = line.strip()

    # Track stage transitions
    if 'Tuning mode' in line:
        training_state['mode'] = 'tune'
        training_state['progress']['message'] = 'Tuning in progress...'
    if 'Training mode' in line:
        training_state['mode'] = 'train'
        training_state['progress']['current_epoch'] = 0
        training_state['progress']['psnr'] = 0
        training_state['progress']['best_psnr'] = 0
        training_state['progress']['message'] = 'Training in progress...'
    if 'Demo mode' in line:
        training_state['mode'] = 'demo'
        training_state['progress']['message'] = 'Demo in progress...'

    # Parse tuning progress: "Tuning trial X/Y"
    tune_match = re.search(r'Tuning\s+trial\s+(\d+)(?:/(\d+))?', line, re.IGNORECASE)
    if tune_match:
        trial_num = int(tune_match.group(1))
        training_state['progress']['current_epoch'] = trial_num
        if tune_match.group(2):
            training_state['progress']['total_epochs'] = int(tune_match.group(2))
        total_trials = training_state['progress'].get('total_epochs') or '?'
        training_state['progress']['message'] = f"Tuning trial {trial_num}/{total_trials}"

    # Parse demo progress: "Demo progress X/Y"
    demo_match = re.search(r'Demo\s+progress\s+(\d+)/(\d+)', line, re.IGNORECASE)
    if demo_match:
        current = int(demo_match.group(1))
        total = int(demo_match.group(2))
        training_state['mode'] = 'demo'
        training_state['progress']['current_epoch'] = current
        training_state['progress']['total_epochs'] = total
        training_state['progress']['message'] = f"Demo {current}/{total}"
    
    # Parse epoch information: "Epoch 1/2000 | Train Loss: 0.123... | Val Loss: 0.456..."
    epoch_match = re.search(r'Epoch\s+(\d+)/(\d+)\s*\|', line)
    if epoch_match:
        training_state['progress']['current_epoch'] = int(epoch_match.group(1))
        training_state['progress']['total_epochs'] = int(epoch_match.group(2))
    
    # Parse train loss from epoch line: "Train Loss: 0.000123456789"
    train_loss_match = re.search(r'Train\s+Loss:\s*([\d.e+-]+)', line)
    if train_loss_match:
        try:
            training_state['progress']['current_loss'] = float(train_loss_match.group(1))
        except ValueError:
            pass
    
    # Parse PSNR: "Avg. PSNR: 25.123456789012 dB"
    psnr_match = re.search(r'Avg\.\s*PSNR:\s*([\d.]+)\s*dB', line)
    if psnr_match:
        try:
            psnr = float(psnr_match.group(1))
            training_state['progress']['psnr'] = psnr
            if psnr > training_state['progress']['best_psnr']:
                training_state['progress']['best_psnr'] = psnr
        except ValueError:
            pass
    
    # Parse upscale factor and epochs from initial log: "Upscale factor: 2 | Epochs: 2000"
    init_match = re.search(r'Upscale\s+factor:\s*(\d+)\s*\|\s*Epochs:\s*(\d+)', line)
    if init_match:
        training_state['progress']['total_epochs'] = int(init_match.group(2))
        training_state['progress']['message'] = f"Initializing {init_match.group(1)}x model..."
    
    # Update message when training is in progress
    if training_state['progress']['current_epoch'] > 0:
        training_state['progress']['message'] = (
            f"Epoch {training_state['progress']['current_epoch']}/{training_state['progress']['total_epochs']} "
            f"- PSNR: {training_state['progress']['psnr']:.4f} dB"
        )


# ============== API Routes ==============

@app.route('/')
def index():
    """Render main dashboard."""
    return render_template('index.html')


@app.route('/api/settings', methods=['GET'])
def api_get_settings():
    """Get current settings."""
    settings = load_settings()
    if not isinstance(settings, dict) or settings.keys() == {'error'}:
        abort(500, "Failed to load settings")
    return jsonify(settings)


@app.route('/api/settings', methods=['POST'])
def api_save_settings():
    """Save settings."""
    new_settings = json_object()
    if not save_settings(new_settings):
        abort(500, "Failed to save settings")
    return jsonify({'success': True, 'message': 'Settings saved successfully'})


@app.route('/api/settings/reset', methods=['POST'])
def api_reset_settings():
    """Clear cached settings for hot-reload."""
    try:
        from settings import Settings
        Settings.reset()
        return jsonify({'success': True, 'message': 'Settings reset successfully'})
    except Exception:
        app.logger.exception("Failed to reset settings")
        abort(500, "Failed to reset settings")


@app.route('/api/stats', methods=['GET'])
def api_system_stats():
    """Get system statistics."""
    return jsonify(get_system_stats())


@app.route('/api/stats/stream')
def api_stats_stream():
    """Server-sent events stream for real-time system stats."""
    def generate():
        while True:
            stats = get_system_stats()
            stats['training'] = {
                'is_running': training_state['is_running'],
                'mode': training_state['mode'],
                'progress': training_state['progress'],
                'elapsed_time': _current_elapsed_time()
            }
            yield f"data: {json.dumps(stats)}\n\n"
            time.sleep(1)
    
    return Response(generate(), mimetype='text/event-stream')


@app.route('/api/models', methods=['GET'])
def api_get_models():
    """Get list of available models."""
    return jsonify(get_available_models())


def delete_artifact(root, label):
    name = json_object().get('name')
    try:
        target = managed_child(root, name)
    except ValueError:
        abort(400, f"Invalid {label.lower()} name")
    if not real_directory(target):
        abort(404, f"{label} not found")
    try:
        if hasattr(os, 'geteuid') and target.stat().st_uid != os.geteuid():
            abort(403, f"The dashboard user must own this {label.lower()}")
        shutil.rmtree(target)
    except FileNotFoundError:
        abort(404, f"{label} not found")
    except OSError:
        app.logger.exception("Failed to delete %s", label.lower())
        abort(500, f"Failed to delete {label.lower()}")
    return jsonify({'success': True, 'message': f'{label} deleted'})


@app.route('/api/models/delete', methods=['POST'])
def api_delete_model():
    return delete_artifact(MODELS_DIR, 'Model')


@app.route('/api/results', methods=['GET'])
def api_get_results():
    """Get list of available results."""
    return jsonify(get_results())


@app.route('/api/results/delete', methods=['POST'])
def api_delete_result_set():
    return delete_artifact(RESULTS_DIR, 'Result set')


@app.route('/api/results/<path:filepath>')
def api_serve_result(filepath):
    """Serve an image from a managed result set."""
    parts = PurePosixPath(filepath).parts
    if len(parts) != 3 or parts[0] != RESULTS_DIR:
        abort(404, "Result image not found")
    try:
        directory = managed_child(RESULTS_DIR, parts[1])
        image = managed_child(directory, parts[2])
    except ValueError:
        abort(404, "Result image not found")
    if image.suffix.lower() not in IMAGE_TYPES or not real_file(image):
        abort(404, "Result image not found")
    return send_from_directory(image.parent, image.name)


@app.route('/api/training/start', methods=['POST'])
def api_start_training():
    """Start training process."""
    payload = json_object()
    mode = payload.get('mode', 'train')
    if mode not in ('train', 'tune', 'demo'):
        abort(400, "Invalid training mode")
    overrides = {}
    if payload.get('tuning') is not None:
        if not isinstance(payload['tuning'], bool):
            abort(400, "Tuning must be true or false")
        overrides['tuning'] = payload['tuning']
    if payload.get('trials') is not None:
        trials = payload['trials']
        if isinstance(trials, bool) or not isinstance(trials, (int, str)):
            abort(400, "Trials must be a positive integer")
        try:
            overrides['trials'] = int(trials)
        except ValueError:
            abort(400, "Trials must be a positive integer")
        if overrides['trials'] <= 0:
            abort(400, "Trials must be a positive integer")
    return start_training_process(mode, overrides, busy_message='Training already in progress')


@app.route('/api/training/stop', methods=['POST'])
def api_stop_training():
    """Stop training process."""
    with training_lock:
        if not training_state['is_running']:
            return jsonify({'success': False, 'message': 'No training in progress'}), 400

        process = training_state['process']
        if process is None:
            return jsonify({'success': False, 'message': 'Process is starting'}), 409
        process.terminate()
        training_state['elapsed'] = _current_elapsed_time()
        training_state['start_time'] = None
        training_state['progress']['message'] = 'Stopped by user'
    
    return jsonify({'success': True, 'message': 'Training stopped'})


@app.route('/api/training/status', methods=['GET'])
def api_training_status():
    """Get current training status."""
    return jsonify({
        'is_running': training_state['is_running'],
        'is_paused': training_state['is_paused'],
        'mode': training_state['mode'],
        'progress': training_state['progress'],
        'elapsed_time': _current_elapsed_time()
    })


@app.route('/api/training/logs', methods=['GET'])
def api_training_logs():
    """Get training logs."""
    limit = request.args.get('limit', 100, type=int)
    return jsonify(training_state['logs'][-limit:])


@app.route('/api/training/logs/stream')
def api_logs_stream():
    """Server-sent events stream for real-time logs."""
    def generate():
        last_count = 0
        while True:
            current_count = len(training_state['logs'])
            if current_count > last_count:
                new_logs = training_state['logs'][last_count:]
                for log in new_logs:
                    yield f"data: {json.dumps(log)}\n\n"
                last_count = current_count
            time.sleep(0.5)
    
    return Response(generate(), mimetype='text/event-stream')


@app.route('/api/demo/run', methods=['POST'])
def api_run_demo():
    """Run demo/evaluation on images."""
    input_path = json_object().get('input_path')
    if input_path is not None and not isinstance(input_path, str):
        abort(400, "Input path must be a string")
    overrides = {'input_path': input_path} if input_path else {}
    return start_training_process('demo', overrides)


@app.route('/api/tune/start', methods=['POST'])
def api_start_tuning():
    """Start hyperparameter tuning."""
    return start_training_process('tune', {'tuning': True}, message='Hyperparameter tuning started')


@app.route('/api/model/load', methods=['POST'])
def api_load_model():
    """Select a weight checkpoint from the model browser."""
    model_path = json_object().get('model_path')
    if not isinstance(model_path, str) or not model_path:
        abort(400, "Select a model checkpoint")
    checkpoint = Path(model_path)
    try:
        relative = checkpoint.resolve().relative_to(Path(MODELS_DIR).resolve())
        directory = managed_child(MODELS_DIR, relative.parts[0]) if len(relative.parts) == 2 else None
    except (OSError, ValueError):
        abort(400, "Select a weight checkpoint from the models directory")
    if directory is None or linked_path(checkpoint.parent) or not weight_file(checkpoint):
        abort(400, "Select a weight checkpoint from the models directory")

    settings = load_settings()
    if not isinstance(settings, dict) or settings.keys() == {'error'}:
        abort(500, "Failed to load settings")
    settings['preload'] = True
    settings['preload_path'] = model_path
    if not save_settings(settings):
        abort(500, "Failed to save settings")
    return jsonify({'success': True, 'message': f'Model path set to {model_path}'})


@app.route('/api/datasets', methods=['GET'])
def api_get_datasets():
    """Get available datasets."""
    return jsonify([
        {
            'name': directory.name,
            'path': directory.as_posix(),
            'has_train': real_directory(directory / 'images' / 'train'),
            'has_test': real_directory(directory / 'images' / 'test'),
            'has_val': real_directory(directory / 'images' / 'val'),
        }
        for directory in artifact_directories('dataset')
    ])


@app.route('/api/logs/model/<model_name>', methods=['GET'])
def api_get_model_logs(model_name):
    """Read log files belonging to a managed model."""
    try:
        directory = managed_child(MODELS_DIR, model_name)
    except ValueError:
        abort(404, "Model not found")
    if not real_directory(directory):
        abort(404, "Model not found")

    def read_logs(folder, pattern):
        if not real_directory(folder):
            return []
        return [
            {'name': path.name, 'content': path.read_text(encoding='utf-8', errors='replace')}
            for path in folder.glob(pattern)
            if real_file(path)
        ]

    psnr_path = directory / 'max_psnrs.txt'
    return jsonify({
        'logs': read_logs(directory / 'logs', '*.log'),
        'times': read_logs(directory / 'times', '*.txt'),
        'psnrs': psnr_path.read_text(encoding='utf-8', errors='replace').splitlines() if real_file(psnr_path) else [],
    })


# ============== AutoConfig Routes ==============

@app.route('/api/autoconfig/detect', methods=['GET'])
def api_autoconfig_detect():
    """Detect hardware and get recommendations."""
    upscale_factor = request.args.get('upscale_factor', 2, type=int)
    if upscale_factor not in (2, 3, 4, 8):
        abort(400, "Upscale factor must be 2, 3, 4, or 8")
    try:
        from autoconfig import AutoConfig, MachineSpecs
        
        specs = MachineSpecs()
        autoconfig = AutoConfig(specs, upscale_factor=upscale_factor)
        
        # Format hardware specs
        hw_info = {
            'platform': specs.platform,
            'platform_release': specs.platform_release,
            'cpu_cores': {
                'physical': specs.physical_cores,
                'logical': specs.logical_cores
            },
            'ram_gb': {
                'total': round(specs.ram_gb, 2),
                'available': round(specs.available_ram_gb, 2)
            },
            'gpu': {
                'has_cuda': specs.has_cuda,
                'has_mps': specs.has_mps,
                'recommended_device': specs.recommended_device
            }
        }
        
        if specs.has_cuda:
            hw_info['gpu']['cuda_device_count'] = specs.cuda_device_count
            hw_info['gpu']['cuda_device_name'] = specs.cuda_device_name
            hw_info['gpu']['cuda_memory_gb'] = round(specs.cuda_memory_gb, 2) if specs.cuda_memory_gb > 0 else 0
        
        # Get tier and recommendations
        recommendations = {
            'tier': autoconfig.tier.upper(),
            'device_settings': autoconfig.get_device_settings(),
            'training_settings': autoconfig.get_training_settings(),
            'optimizer_settings': autoconfig.get_optimizer_settings(),
            'complete_config': autoconfig.generate_config(SETTINGS_FILE)
        }
        
        return jsonify({
            'success': True,
            'hardware': hw_info,
            'recommendations': recommendations
        })
    
    except Exception:
        app.logger.exception("Hardware detection failed")
        abort(500, "Hardware detection failed")


@app.route('/api/autoconfig/apply', methods=['POST'])
def api_autoconfig_apply():
    """Apply autoconfiguration to settings."""
    payload = json_object()
    upscale_factor = payload.get('upscale_factor')
    if upscale_factor is None:
        current = load_settings()
        if not isinstance(current, dict) or current.keys() == {'error'}:
            abort(500, "Failed to load settings")
        upscale_factor = current.get('upscale_factor', 2)
    if upscale_factor not in (2, 3, 4, 8):
        abort(400, "Upscale factor must be 2, 3, 4, or 8")
    create_backup = payload.get('backup', True)
    if not isinstance(create_backup, bool):
        abort(400, "Backup must be true or false")
    try:
        from autoconfig import AutoConfig, MachineSpecs
        
        # Generate and apply configuration
        specs = MachineSpecs()
        autoconfig = AutoConfig(specs, upscale_factor=upscale_factor)
        optimized_config = autoconfig.apply_to_current_settings(SETTINGS_FILE, backup=create_backup)
        
        return jsonify({
            'success': True,
            'message': 'Autoconfiguration applied successfully',
            'config': optimized_config,
            'tier': autoconfig.tier.upper()
        })
    
    except Exception:
        app.logger.exception("Failed to apply autoconfiguration")
        abort(500, "Failed to apply autoconfiguration")


@app.route('/api/autoconfig/compare', methods=['GET'])
def api_autoconfig_compare():
    """Compare current settings with recommendations."""
    try:
        from autoconfig import AutoConfig, MachineSpecs
        
        current = load_settings()
        upscale_factor = current.get('upscale_factor', 2)
        
        specs = MachineSpecs()
        autoconfig = AutoConfig(specs, upscale_factor=upscale_factor)
        recommended = autoconfig.generate_config(SETTINGS_FILE)
        
        # Group comparisons
        categories = {
            'device': ['cuda', 'mps', 'mixed_precision', 'channels_last', 'compile_model', 'compile_mode'],
            'performance': ['batch_size', 'test_batch_size', 'threads', 'gradient_accumulation_steps', 
                          'persistent_workers', 'cache_dataset', 'use_fused_optimizer'],
            'optimizer': ['optimizer', 'learning_rate']
        }
        
        comparison = {}
        for category, keys in categories.items():
            comparison[category] = {}
            for key in keys:
                comparison[category][key] = {
                    'current': current.get(key),
                    'recommended': recommended.get(key),
                    'matches': current.get(key) == recommended.get(key)
                }
        
        return jsonify({
            'success': True,
            'tier': autoconfig.tier.upper(),
            'comparison': comparison
        })
    
    except Exception:
        app.logger.exception("Failed to compare settings")
        abort(500, "Failed to compare settings")


def cleanup():
    """Clean up resources on exit."""
    global training_state
    if training_state['process'] is not None:
        try:
            training_state['process'].terminate()
            training_state['process'].wait(timeout=5)
        except Exception:
            pass
    training_state['is_running'] = False


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    cleanup()
    sys.exit(0)


# Register cleanup handlers
atexit.register(cleanup)
signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)


def run_server(host='127.0.0.1', port=5000, debug=False):
    """Run the Flask development server."""
    if not is_loopback(host):
        raise ValueError("Use a loopback host for the local dashboard")
    address = f'[{host}]' if ':' in host else host
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║          ESPCN PyTorch Web Server                            ║
╠══════════════════════════════════════════════════════════════╣
║  Dashboard: http://{address}:{port}                               ║
╚══════════════════════════════════════════════════════════════╝
    """)
    app.run(host=host, port=port, debug=debug, threaded=True, use_debugger=False)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='ESPCN PyTorch Web Server')
    parser.add_argument('--host', default='127.0.0.1', help='Loopback host to bind to')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to')
    parser.add_argument('--debug', action='store_true', help='Enable debug logging and reloading')
    
    args = parser.parse_args()
    if not is_loopback(args.host):
        parser.error("--host must be a loopback address")
    run_server(host=args.host, port=args.port, debug=args.debug)
