/**
 * ESPCN PyTorch Web UI - Main Application JavaScript
 */

// ============================================
// Global State
// ============================================
const state = {
    settings: {},
    models: [],
    results: [],
    currentResultSet: null,
    lightboxImages: [],
    lightboxIndex: 0,
    statsEventSource: null,
    logsEventSource: null,
    gpu: null
};

// ============================================
// Utility Functions
// ============================================
function formatBytes(bytes, decimals = 2) {
    if (bytes === 0 || bytes === null) return '0 Bytes';
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

function formatTime(seconds) {
    const hrs = Math.floor(seconds / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    const secs = Math.floor(seconds % 60);
    return `${hrs.toString().padStart(2, '0')}:${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
}

function element(tag, className = '', text = '') {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
}

function symbol(name) {
    const icon = element('span', 'symbol', name);
    icon.setAttribute('aria-hidden', 'true');
    return icon;
}

function emptyState(icon, title, description) {
    const panel = element('div', 'empty-state');
    panel.append(symbol(icon), element('h3', '', title), element('p', '', description));
    return panel;
}

function actionButton(icon, title, handler) {
    const button = element('button', 'btn btn-icon');
    button.type = 'button';
    button.title = title;
    button.setAttribute('aria-label', title);
    button.append(symbol(icon));
    button.addEventListener('click', handler);
    return button;
}

function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;

    const icons = {
        success: 'check_circle',
        error: 'error',
        warning: 'warning',
        info: 'info'
    };

    toast.append(symbol(icons[type]), element('span', '', message));

    container.appendChild(toast);

    setTimeout(() => {
        toast.style.animation = 'slideOut 0.3s ease forwards';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

async function apiCall(endpoint, method = 'GET', data = null) {
    try {
        const options = {
            method,
            headers: { 'Content-Type': 'application/json' }
        };

        if (data) {
            options.body = JSON.stringify(data);
        }

        const response = await fetch(`/api${endpoint}`, options);
        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.message || 'API request failed');
        }

        return result;
    } catch (error) {
        console.error('API Error:', error);
        throw error;
    }
}

// ============================================
// Navigation
// ============================================
function initNavigation() {
    const nav = document.querySelector('.sidebar');
    const links = [...nav.querySelectorAll('a[data-tab]')];
    const more = document.getElementById('more-nav');
    const lightbox = document.getElementById('lightbox');

    function setMoreOpen(open) {
        nav.classList.toggle('more-open', open);
        more.setAttribute('aria-expanded', String(open));
    }

    function showSection(moveFocus = false) {
        const section = window.location.hash.slice(1) || 'dashboard';
        if (section !== 'results' && lightbox.open) lightbox.close();

        const activeLink = links.find(link => link.dataset.tab === section);
        if (!activeLink) return;

        const activePanel = document.getElementById(`${section}-tab`);

        links.forEach(link => {
            const active = link === activeLink;
            link.classList.toggle('active', active);
            if (active) link.setAttribute('aria-current', 'page');
            else link.removeAttribute('aria-current');
        });
        more.classList.toggle('active', Boolean(activeLink.closest('.secondary-nav')));
        document.querySelectorAll('.tab-content').forEach(panel => {
            panel.classList.toggle('active', panel === activePanel);
        });
        setMoreOpen(false);
        window.scrollTo({ top: 0, behavior: 'instant' });
        if (moveFocus) {
            const heading = activePanel.querySelector('h2');
            heading.tabIndex = -1;
            heading.focus({ preventScroll: true });
        }

        if (section === 'models') loadModels();
        if (section === 'results') loadResults();
        if (section === 'settings') loadSettings();
    }

    more.addEventListener('click', () => setMoreOpen(!nav.classList.contains('more-open')));
    links.forEach(link => link.addEventListener('click', event => {
        if (link.hash !== window.location.hash || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        showSection(true);
    }));
    document.addEventListener('click', event => {
        if (!nav.contains(event.target)) setMoreOpen(false);
    });
    document.addEventListener('keydown', event => {
        if (event.key === 'Escape' && nav.classList.contains('more-open')) {
            setMoreOpen(false);
            more.focus();
        }
    });
    window.addEventListener('hashchange', () => showSection(true));
    showSection();
}

function initAppearance() {
    const control = document.getElementById('appearance');
    const preference = window.matchMedia('(prefers-color-scheme: dark)');
    const storageKey = 'espcn-appearance';
    try {
        const saved = localStorage.getItem(storageKey);
        if (['system', 'light', 'dark'].includes(saved)) control.value = saved;
    } catch {
        // System appearance also works when storage is unavailable.
    }
    function applyAppearance() {
        document.documentElement.dataset.theme =
            control.value === 'system' ? (preference.matches ? 'dark' : 'light') : control.value;
    }
    control.addEventListener('change', () => {
        applyAppearance();
        try {
            localStorage.setItem(storageKey, control.value);
        } catch {
            // The current page can still use the selected appearance.
        }
    });
    preference.addEventListener('change', applyAppearance);
    applyAppearance();
}

function initComparison() {
    const slider = document.getElementById('comparison-slider');
    const preview = document.getElementById('comparison-image');
    const lowCaption = preview.querySelector('.caption-low');
    const referenceCaption = preview.querySelector('.caption-reference');
    function updateComparison() {
        const percent = Number(slider.value);
        preview.style.setProperty('--comparison', percent / 100);
        slider.setAttribute('aria-valuetext', `${slider.value}% low resolution`);
        lowCaption.hidden = percent === 0;
        referenceCaption.hidden = percent === 100;
    }
    slider.addEventListener('input', updateComparison);
    updateComparison();
}

// ============================================
// Dashboard & Stats
// ============================================
function initStatsStream() {
    if (state.statsEventSource) {
        state.statsEventSource.close();
    }

    state.statsEventSource = new EventSource('/api/stats/stream');

    state.statsEventSource.onmessage = (event) => {
        const stats = JSON.parse(event.data);
        updateStats(stats);
    };

    state.statsEventSource.onerror = () => updateConnection('offline', 'Reconnecting');
}

function updateConnection(status, label) {
    const indicator = document.getElementById('server-connection');
    if (indicator.dataset.status === status) return;
    indicator.dataset.status = status;
    document.getElementById('server-status-text').textContent = label;
}

function updateMeter(id, value) {
    const fill = document.getElementById(id);
    const percent = Math.min(100, Math.max(0, value));
    fill.style.width = percent + '%';
    fill.parentElement.setAttribute('aria-valuenow', percent);
}

function updateStats(stats) {
    updateConnection('online', 'Connected');

    // CPU
    const cpuPercent = stats.cpu.percent.toFixed(1);
    document.getElementById('cpu-usage').textContent = cpuPercent + '%';
    updateMeter('cpu-progress', stats.cpu.percent);
    document.getElementById('cpu-gauge-value').textContent = cpuPercent + '%';
    updateGauge('cpu-gauge', stats.cpu.percent);
    document.getElementById('cpu-count').textContent = stats.cpu.count;
    document.getElementById('cpu-summary').textContent =
        stats.cpu.count === 1 ? '1 logical core' : `${stats.cpu.count} logical cores`;

    if (stats.cpu.freq) {
        document.getElementById('cpu-freq').textContent =
            `${(stats.cpu.freq.current / 1000).toFixed(2)} GHz`;
    }

    // CPU cores
    const coresContainer = document.getElementById('cpu-cores');
    if (stats.cpu.per_cpu && coresContainer) {
        const bars = stats.cpu.per_cpu.map((usage, index) => {
            const bar = element('div', 'core-bar');
            const fill = element('div', 'core-bar-fill');
            bar.title = 'Core ' + index + ': ' + usage + '%';
            fill.style.height = usage + '%';
            bar.append(fill);
            return bar;
        });
        coresContainer.replaceChildren(...bars);
    }

    // Memory
    const memPercent = stats.memory.percent.toFixed(1);
    document.getElementById('memory-usage').textContent = memPercent + '%';
    updateMeter('memory-progress', stats.memory.percent);
    document.getElementById('memory-summary').textContent =
        `${formatBytes(stats.memory.used, 1)} of ${formatBytes(stats.memory.total, 1)}`;
    document.getElementById('memory-gauge-value').textContent = memPercent + '%';
    updateGauge('memory-gauge', stats.memory.percent);
    document.getElementById('memory-used').textContent = formatBytes(stats.memory.used);
    document.getElementById('memory-available').textContent = formatBytes(stats.memory.available);
    document.getElementById('memory-total').textContent = formatBytes(stats.memory.total);

    // Disk
    document.getElementById('disk-gauge-value').textContent = stats.disk.percent.toFixed(1) + '%';
    updateGauge('disk-gauge', stats.disk.percent);
    document.getElementById('disk-used').textContent = formatBytes(stats.disk.used);
    document.getElementById('disk-free').textContent = formatBytes(stats.disk.free);
    document.getElementById('disk-total').textContent = formatBytes(stats.disk.total);

    // GPU
    updateGPUInfo(stats.gpu);

    // Training Status
    if (stats.training) {
        updateTrainingStatus(stats.training);
    }

    // System Info
    updateSystemInfo(stats.system);
}

function updateGauge(gaugeId, value) {
    const gauge = document.getElementById(gaugeId);
    if (gauge) {
        const fill = gauge.querySelector('.gauge-fill');
        if (fill) {
            fill.style.setProperty('--value', value);
            fill.style.background = `conic-gradient(
                var(--accent-primary) ${value * 3.6}deg,
                var(--bg-tertiary) 0deg
            )`;
        }
    }
}

function updateGPUInfo(gpu) {
    state.gpu = gpu;
    updateDeviceSummary();
    const gpuInfo = document.getElementById('gpu-info');
    const gpuStatus = document.getElementById('gpu-status');
    const gpuTrack = document.getElementById('gpu-track');
    const summary = document.getElementById('gpu-summary');

    if (gpu.available) {
        gpuStatus.textContent = gpu.type;
        const device = gpu.devices[0];
        summary.textContent = device?.name || 'GPU acceleration available';
        gpuTrack.hidden = !device?.memory_total;
        if (device?.memory_total) {
            updateMeter('gpu-progress', ((device.memory_allocated || 0) / device.memory_total) * 100);
        }
        const status = element('p', 'gpu-available');
        status.append(symbol('check_circle'), ' ' + gpu.type + ' available');
        gpuInfo.replaceChildren(status);
        for (const device of gpu.devices) {
            const details = element('div', 'system-details');
            const name = element('p');
            name.append(element('strong', '', 'Device:'), ' ', element('span', '', device.name));
            details.append(name);
            if (device.memory_total) {
                const memory = element('p');
                const usage = formatBytes(device.memory_allocated) + ' / ' + formatBytes(device.memory_total);
                memory.append(element('strong', '', 'Memory:'), ' ', element('span', '', usage));
                details.append(memory);
            }
            gpuInfo.append(details);
        }

    } else {
        gpuStatus.textContent = 'CPU only';
        summary.textContent = 'No accelerator detected';
        gpuTrack.hidden = true;
        const status = element('p', 'gpu-unavailable');
        status.append(symbol('info'), ' No GPU detected');
        gpuInfo.replaceChildren(status);
    }
}

function updateDeviceSummary() {
    const requested = document.querySelector('input[name="device"]:checked')?.value;
    if (!requested || !state.gpu) return;
    const info = document.getElementById('device-info');
    const summary = document.getElementById('device-summary');
    const available = requested === 'cpu' || state.gpu.type?.toLowerCase().startsWith(requested);
    const label = requested.toUpperCase();
    const message = available
        ? `Training will run on ${label}.`
        : `${label} is unavailable. Training will run on CPU.`;
    info.classList.toggle('device-fallback', !available);
    if (summary.textContent !== message) summary.textContent = message;
}

function updateTrainingStatus(training) {
    const statusEl = document.getElementById('training-status');
    const progress = training.progress;
    const startBtn = document.getElementById('btn-start-training');
    const stopBtn = document.getElementById('btn-stop-training');
    const startBtn2 = document.getElementById('btn-start-training-2');

    const running = training.is_running;
    const status = progress.message || (running ? 'Running' : 'Idle');
    if (statusEl.textContent !== status) statusEl.textContent = status;
    statusEl.dataset.status = running ? 'running' : status.startsWith('Failed') ? 'failed' : 'idle';
    startBtn.hidden = running;
    startBtn2.disabled = running;
    stopBtn.hidden = !running;
    stopBtn.disabled = !running;
    document.getElementById('btn-run-demo').disabled = running;
    document.getElementById('btn-tune').disabled = running;

    const hasMetrics = training.mode === 'train' && progress.current_epoch > 0;
    document.getElementById('current-epoch').textContent =
        progress.total_epochs ? `${progress.current_epoch} / ${progress.total_epochs}` : '—';
    document.getElementById('current-psnr').textContent =
        hasMetrics ? `${progress.psnr.toFixed(2)} dB` : '—';
    document.getElementById('best-psnr').textContent =
        hasMetrics ? `${progress.best_psnr.toFixed(2)} dB` : '—';
    document.getElementById('elapsed-time').textContent =
        formatTime(training.elapsed_time || 0);

    // Epoch progress bar
    const percent = progress.total_epochs > 0 ? Math.round(progress.current_epoch / progress.total_epochs * 100) : 0;
    updateMeter('epoch-progress-bar', percent);
    document.getElementById('epoch-progress-text').textContent = percent + '%';
}

function updateSystemInfo(system) {
    const grid = document.getElementById('system-info-grid');
    if (grid && system) {
        const fields = [
            ['Platform', system.platform + ' ' + system.platform_release],
            ['Processor', system.processor || 'Unknown'],
            ['Hostname', system.hostname],
            ['Python Version', system.python_version.split(' ')[0]],
        ];
        grid.replaceChildren(...fields.map(([label, value]) => {
            const item = element('div', 'info-item');
            item.append(element('label', '', label), element('span', '', value));
            return item;
        }));
    }
}

// ============================================
// Training Controls
// ============================================
const trainingFieldSelector = '#training-tab [data-setting]';

function readTrainingField(field) {
    switch (field.dataset.valueType) {
        case 'int':
            return parseInt(field.value, 10);
        case 'float':
            return parseFloat(field.value);
        default:
            return field.type === 'checkbox' ? field.checked : field.value;
    }
}

function getTuningFormValues() {
    const tuningCheckbox = document.getElementById('train-enable-tuning');
    const trialsInput = document.getElementById('train-trials');

    const trialsValue = trialsInput ? parseInt(trialsInput.value, 10) : NaN;

    return {
        tuning: tuningCheckbox ? tuningCheckbox.checked : undefined,
        trials: Number.isFinite(trialsValue) ? trialsValue : undefined
    };
}

function initTrainingControls() {
    document.querySelectorAll('input[name="device"]').forEach(input => {
        input.addEventListener('change', updateDeviceSummary);
    });

    // Start Training button (Dashboard)
    document.getElementById('btn-start-training').addEventListener('click', async () => {
        try {
            const { tuning, trials } = getTuningFormValues();
            const payload = { mode: 'train' };
            if (tuning !== undefined) payload.tuning = tuning;
            if (trials !== undefined) payload.trials = trials;

            await apiCall('/training/start', 'POST', payload);
            showToast('Training started', 'success');
        } catch (error) {
            showToast(error.message, 'error');
        }
    });

    // Start Training button (Training tab)
    document.getElementById('btn-start-training-2').addEventListener('click', async () => {
        if (!await saveTrainingConfig()) return;
        try {
            const { tuning, trials } = getTuningFormValues();
            const payload = { mode: 'train' };
            if (tuning !== undefined) payload.tuning = tuning;
            if (trials !== undefined) payload.trials = trials;

            await apiCall('/training/start', 'POST', payload);
            showToast('Training started', 'success');
        } catch (error) {
            showToast(error.message, 'error');
        }
    });

    // Stop Training button
    document.getElementById('btn-stop-training').addEventListener('click', async () => {
        try {
            await apiCall('/training/stop', 'POST');
            showToast('Training stopped', 'warning');
        } catch (error) {
            showToast(error.message, 'error');
        }
    });

    // Run Demo button
    document.getElementById('btn-run-demo').addEventListener('click', async () => {
        try {
            await apiCall('/demo/run', 'POST', {});
            showToast('Demo started', 'success');
        } catch (error) {
            showToast(error.message, 'error');
        }
    });

    // Tune button
    document.getElementById('btn-tune').addEventListener('click', async () => {
        try {
            await apiCall('/tune/start', 'POST');
            showToast('Tuning started', 'success');
        } catch (error) {
            showToast(error.message, 'error');
        }
    });

    // Save Config button
    document.getElementById('btn-save-config').addEventListener('click', saveTrainingConfig);

    // Pruning toggle
    document.getElementById('train-pruning').addEventListener('change', (e) => {
        document.getElementById('prune-amount-group').style.display =
            e.target.checked ? 'block' : 'none';
    });

    // Prune amount slider
    document.getElementById('train-prune-amount').addEventListener('input', (e) => {
        document.getElementById('prune-amount-value').textContent = e.target.value;
    });

    // Dropout rate slider
    document.getElementById('train-dropout-rate').addEventListener('input', (e) => {
        document.getElementById('dropout-rate-value').textContent = parseFloat(e.target.value).toFixed(2);
    });

    // Object-Aware ESPCN toggle
    document.getElementById('train-optimized').addEventListener('change', (e) => {
        document.getElementById('num-classes-group').style.display =
            e.target.checked ? 'block' : 'none';
    });

    // Early Stopping toggle
    document.getElementById('train-early-stopping').addEventListener('change', (e) => {
        const group = document.getElementById('early-stopping-group');
        const targetGroup = document.getElementById('target-psnr-group');
        const stuckGroup = document.getElementById('stuck-level-group');
        group.style.display = e.target.checked ? 'block' : 'none';
        targetGroup.style.display = e.target.checked ? 'block' : 'none';
        stuckGroup.style.display = e.target.checked ? 'block' : 'none';
    });

    // Preload toggle
    document.getElementById('train-preload').addEventListener('change', async (e) => {
        const group = document.getElementById('preload-path-group');
        group.style.display = e.target.checked ? 'block' : 'none';

        if (e.target.checked) {
            await loadModelOptions();
        }
    });
}

async function saveTrainingConfig() {
    try {
        const settings = await apiCall('/settings');

        for (const field of document.querySelectorAll(trainingFieldSelector)) {
            const key = field.dataset.setting;
            const value = readTrainingField(field);
            if (key !== 'trials' || !Number.isNaN(value)) {
                settings[key] = value;
            }
        }
        settings.epoch = settings.epochs_number;

        // Preload
        settings.preload = document.getElementById('train-preload').checked;
        if (settings.preload) {
            settings.preload_path = document.getElementById('train-preload-path').value;
            if (!settings.preload_path) throw new Error('Choose a checkpoint to preload');
        }

        // Device settings
        const device = document.querySelector('input[name="device"]:checked')?.value;
        if (device) {
            settings.cuda = device === 'cuda';
            settings.mps = device === 'mps';
        }

        await apiCall('/settings', 'POST', settings);
        state.settings = settings;
        updateOverviewSettings(settings);
        showToast('Training settings saved', 'success');
        return true;
    } catch (error) {
        showToast(error.message || 'Failed to save configuration', 'error');
        return false;
    }
}

function selectPreloadPath(path) {
    const select = document.getElementById('train-preload-path');
    if (path && !Array.from(select.options).some(option => option.value === path)) {
        const option = document.createElement('option');
        option.value = path;
        option.textContent = path;
        select.appendChild(option);
    }
    select.value = path || '';
}

function updatePreloadForm(settings) {
    document.getElementById('train-preload').checked = Boolean(settings.preload);
    document.getElementById('preload-path-group').style.display = settings.preload ? 'block' : 'none';
    selectPreloadPath(settings.preload_path);
}

async function loadModelOptions() {
    try {
        const models = await apiCall('/models');
        const select = document.getElementById('train-preload-path');
        const selected = select.value;
        select.innerHTML = '<option value="">Select a model...</option>';

        models.forEach(model => {
            model.checkpoints.forEach(ckp => {
                const option = document.createElement('option');
                option.value = ckp.path;
                option.textContent = `${model.name} - ${ckp.name}`;
                select.appendChild(option);
            });
        });
        selectPreloadPath(selected);
    } catch (error) {
        console.error('Failed to load models:', error);
    }
}

// ============================================
// Logs
// ============================================
function initLogsStream() {
    if (state.logsEventSource) {
        state.logsEventSource.close();
    }

    state.logsEventSource = new EventSource('/api/training/logs/stream');

    state.logsEventSource.onmessage = (event) => {
        const log = JSON.parse(event.data);
        appendLog(log);
    };
}

function appendLog(log) {
    const container = document.getElementById('logs-container');
    const placeholder = container.querySelector('.log-placeholder');
    if (placeholder) placeholder.remove();

    const entry = document.createElement('div');
    entry.className = 'log-entry';

    const timestamp = new Date(log.timestamp).toLocaleTimeString();
    let messageClass = '';
    if (log.message.toLowerCase().includes('error')) messageClass = 'error';
    else if (log.message.toLowerCase().includes('warning')) messageClass = 'warning';
    else if (log.message.toLowerCase().includes('success') || log.message.toLowerCase().includes('saved')) messageClass = 'success';

    entry.append(
        element('span', 'log-timestamp', timestamp),
        element('span', 'log-message ' + messageClass, log.message)
    );

    container.appendChild(entry);
    container.scrollTop = container.scrollHeight;
}

function initClearLogs() {
    document.getElementById('btn-clear-logs').addEventListener('click', () => {
        const container = document.getElementById('logs-container');
        container.replaceChildren(element('div', 'log-placeholder', 'Waiting for new output.'));
    });
}

// ============================================
// Settings
// ============================================
async function loadSettings() {
    try {
        const settings = await apiCall('/settings');
        state.settings = settings;

        updateTrainingForm(settings);
        document.getElementById('yaml-editor').value = jsyaml.dump(settings);
        if (settings.preload) await loadModelOptions();
    } catch (error) {
        showToast('Failed to load settings', 'error');
    }
}

function updateOverviewSettings(settings) {
    const scale = settings.upscale_factor;
    document.getElementById('overview-scale').textContent = scale ? `${scale}×` : '—';
    document.getElementById('overview-epochs').textContent = (settings.epochs_number ?? settings.epoch)?.toLocaleString() ?? '—';
    document.getElementById('overview-batch').textContent = settings.batch_size?.toLocaleString() ?? '—';
}

function updateTrainingForm(settings) {
    updateOverviewSettings(settings);
    for (const field of document.querySelectorAll(trainingFieldSelector)) {
        const key = field.dataset.setting;
        const value = settings[key];
        if (field.type === 'checkbox') {
            field.checked = field.defaultChecked ? value !== false : Boolean(value);
        } else if (key === 'epochs_number') {
            field.value = value || settings.epoch;
        } else if (field.hasAttribute('data-use-default')) {
            field.value = value || Number(field.defaultValue);
        } else {
            field.value = value;
        }
    }

    document.getElementById('dropout-rate-value').textContent = (settings.dropout_rate || 0).toFixed(2);
    document.getElementById('prune-amount-value').textContent = (settings.prune_amount || 0.1).toFixed(2);
    document.getElementById('num-classes-group').style.display =
        settings.optimized ? 'block' : 'none';

    // Show/hide conditional fields
    document.getElementById('prune-amount-group').style.display =
        settings.pruning ? 'block' : 'none';
    updatePreloadForm(settings);

    // Device
    if (settings.cuda) {
        const cudaRadio = document.querySelector('input[name="device"][value="cuda"]');
        if (cudaRadio) cudaRadio.checked = true;
    } else if (settings.mps) {
        const mpsRadio = document.querySelector('input[name="device"][value="mps"]');
        if (mpsRadio) mpsRadio.checked = true;
    } else {
        const cpuRadio = document.querySelector('input[name="device"][value="cpu"]');
        if (cpuRadio) cpuRadio.checked = true;
    }
    updateDeviceSummary();
}

function initSettingsControls() {
    document.getElementById('btn-reload-settings').addEventListener('click', loadSettings);

    document.getElementById('btn-save-yaml').addEventListener('click', async () => {
        try {
            const yamlText = document.getElementById('yaml-editor').value;
            const settings = jsyaml.load(yamlText);
            await apiCall('/settings', 'POST', settings);
            state.settings = settings;
            updateTrainingForm(settings);
            showToast('Settings saved', 'success');
            await apiCall('/settings/reset', 'POST');
        } catch (error) {
            showToast('Failed to save settings: ' + error.message, 'error');
        }
    });
}

// ============================================
// Models
// ============================================
async function loadModels() {
    const grid = document.getElementById('models-grid');
    grid.setAttribute('aria-busy', 'true');
    try {
        const models = await apiCall('/models');
        state.models = models;
        renderModels(models);
    } catch (error) {
        grid.replaceChildren(emptyState('error', 'Unable to load models', 'Open Models again to retry.'));
        showToast('Failed to load models', 'error');
    } finally {
        grid.removeAttribute('aria-busy');
    }
}

function renderModels(models) {
    const grid = document.getElementById('models-grid');

    if (models.length === 0) {
        const empty = emptyState('view_in_ar', 'No model checkpoints', 'Train a model to save its weights here.');
        const action = element('a', 'btn btn-secondary', 'Open training');
        action.href = '#training';
        empty.append(action);
        grid.replaceChildren(empty);
        return;
    }

    grid.replaceChildren();
    for (const model of models) {
        const card = element('div', 'model-card');
        const header = element('div', 'model-card-header');
        const meta = element('div', 'model-meta');
        for (const [tag, label] of [['mps', 'MPS'], ['cuda', 'CUDA'], ['tuning', 'Tuned'], ['separable', 'Separable']]) {
            if (model.name.includes(tag)) {
                meta.append(element('span', 'model-tag ' + tag, label));
            }
        }
        meta.append(actionButton('delete', 'Delete model', () => deleteModel(model.name)));
        header.append(element('h4', '', model.name), meta);

        const body = element('div', 'model-card-body');
        const count = element('p', 'checkpoint-count', model.checkpoints.length + ' checkpoint(s)');
        const checkpoints = element('div', 'checkpoint-list');
        for (const checkpoint of model.checkpoints.slice(0, 5)) {
            const item = element('div', 'checkpoint-item');
            const actions = element('div', 'checkpoint-actions');
            actions.append(actionButton('upload', 'Load Model', () => loadModel(checkpoint.path)));
            item.append(element('span', 'checkpoint-name', checkpoint.name), actions);
            checkpoints.append(item);
        }
        if (model.checkpoints.length > 5) {
            checkpoints.append(element('p', 'checkpoint-overflow', '+' + (model.checkpoints.length - 5) + ' more checkpoints'));
        }
        body.append(count, checkpoints);
        card.append(header, body);
        grid.append(card);
    }
}

async function loadModel(path) {
    try {
        await apiCall('/model/load', 'POST', { model_path: path });
        state.settings = { ...state.settings, preload: true, preload_path: path };
        updatePreloadForm(state.settings);
        showToast('Checkpoint selected', 'success');
    } catch (error) {
        showToast('Failed to set model path', 'error');
    }
}

async function deleteModel(name) {
    if (!confirm(`Delete model "${name}"? This will remove all checkpoints and logs.`)) return;
    try {
        await apiCall('/models/delete', 'POST', { name });
        showToast('Model deleted', 'success');
        loadModels();
    } catch (error) {
        showToast(error.message, 'error');
    }
}

// ============================================
// Results
// ============================================
async function loadResults() {
    const gallery = document.getElementById('image-gallery');
    gallery.setAttribute('aria-busy', 'true');
    try {
        const results = await apiCall('/results');
        state.results = results;
        renderResultSets(results);
        if (results.length) {
            const current = results.find(result => result.path === state.currentResultSet?.path);
            selectResultSet((current || results[0]).path);
        }
    } catch (error) {
        gallery.replaceChildren(emptyState('error', 'Unable to load results', 'Open Results again to retry.'));
        showToast('Failed to load results', 'error');
    } finally {
        gallery.removeAttribute('aria-busy');
    }
}

function renderResultSets(results) {
    const list = document.getElementById('result-sets');

    if (results.length === 0) {
        list.replaceChildren(element('li', 'result-list-empty', 'No results yet'));
        const panel = emptyState('photo_library', 'No images yet', 'Run the demo to generate super-resolution results.');
        const action = element('a', 'btn btn-secondary', 'Open overview');
        action.href = '#dashboard';
        panel.append(action);
        document.getElementById('image-gallery').replaceChildren(panel);
        return;
    }

    list.replaceChildren();
    for (const result of results) {
        const item = element('li', 'result-set-item');
        const row = element('div', 'result-set-row');
        const name = element('button', 'result-set-name', result.name);
        name.type = 'button';
        name.append(element('span', 'result-image-count', result.images.length + ' images'));
        row.append(name, actionButton('delete', 'Delete results', event => deleteResultSet(event, result.name)));
        item.dataset.path = result.path;
        name.addEventListener('click', () => selectResultSet(result.path));
        item.append(row);
        list.append(item);
    }
}

function selectResultSet(path) {
    // Update active state
    document.querySelectorAll('.result-set-item').forEach(item => {
        const active = item.dataset.path === path;
        item.classList.toggle('active', active);
        const button = item.querySelector('.result-set-name');
        if (active) button.setAttribute('aria-current', 'true');
        else button.removeAttribute('aria-current');
    });

    // Find result set
    const resultSet = state.results.find(r => r.path === path);
    if (!resultSet) return;

    state.currentResultSet = resultSet;
    state.lightboxImages = resultSet.images;

    renderGallery(resultSet.images);
}

async function deleteResultSet(event, name) {
    event.stopPropagation();
    if (!confirm(`Delete result set "${name}"?`)) return;
    try {
        await apiCall('/results/delete', 'POST', { name });
        showToast('Result set deleted', 'success');
        state.currentResultSet = null;
        await loadResults();
    } catch (error) {
        showToast(error.message, 'error');
    }
}

function renderGallery(images) {
    const gallery = document.getElementById('image-gallery');

    if (images.length === 0) {
        gallery.replaceChildren(emptyState('image', 'No images in this result set', 'Choose another result set to view its images.'));
        return;
    }

    gallery.replaceChildren(...images.map((image, index) => {
        const item = element('button', 'gallery-item');
        item.type = 'button';
        item.setAttribute('aria-label', 'View ' + image.name);
        const thumbnail = element('img');
        thumbnail.src = resultImageUrl(image.path);
        thumbnail.alt = image.name;
        thumbnail.loading = 'lazy';
        item.append(thumbnail, element('span', 'gallery-item-name', image.name));
        item.addEventListener('click', () => openLightbox(index));
        return item;
    }));
}

function resultImageUrl(path) {
    return '/api/results/' + path.split('/').map(encodeURIComponent).join('/');
}

function openLightbox(index) {
    state.lightboxIndex = index;
    const lightbox = document.getElementById('lightbox');
    const image = document.getElementById('lightbox-image');
    const info = document.getElementById('lightbox-info');

    const img = state.lightboxImages[index];
    image.src = resultImageUrl(img.path);
    image.alt = img.name;
    info.textContent = `${img.name} (${index + 1}/${state.lightboxImages.length})`;

    lightbox.showModal();
}

function closeLightbox() {
    document.getElementById('lightbox').close();
}

function prevImage() {
    state.lightboxIndex = (state.lightboxIndex - 1 + state.lightboxImages.length) % state.lightboxImages.length;
    updateLightboxImage();
}

function nextImage() {
    state.lightboxIndex = (state.lightboxIndex + 1) % state.lightboxImages.length;
    updateLightboxImage();
}

function updateLightboxImage() {
    const image = document.getElementById('lightbox-image');
    const info = document.getElementById('lightbox-info');
    const img = state.lightboxImages[state.lightboxIndex];

    image.src = resultImageUrl(img.path);
    image.alt = img.name;
    info.textContent = `${img.name} (${state.lightboxIndex + 1}/${state.lightboxImages.length})`;
}

function initLightbox() {
    document.querySelector('.lightbox-close').addEventListener('click', closeLightbox);
    document.querySelector('.lightbox-prev').addEventListener('click', prevImage);
    document.querySelector('.lightbox-next').addEventListener('click', nextImage);

    document.getElementById('lightbox').addEventListener('click', (e) => {
        if (e.target.id === 'lightbox') closeLightbox();
    });

    document.addEventListener('keydown', (e) => {
        const lightbox = document.getElementById('lightbox');
        if (!lightbox.open) return;

        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
            e.preventDefault();
            if (e.key === 'ArrowLeft') prevImage();
            else nextImage();
        }
    });
}

// ============================================
// Auto-Config Functions
// ============================================
async function detectHardware() {
    const loading = document.getElementById('hardware-loading');
    const specs = document.getElementById('hardware-specs');
    const error = document.getElementById('hardware-error');
    const recommendationsGrid = document.getElementById('recommendations-grid');

    // Show loading state
    specs.style.display = 'none';
    error.style.display = 'none';
    recommendationsGrid.style.display = 'none';
    loading.style.display = 'block';

    try {
        const upscaleFactor = parseInt(document.getElementById('autoconfig-upscale-factor').value);
        const result = await apiCall(`/autoconfig/detect?upscale_factor=${upscaleFactor}`);

        if (result.success) {
            const hw = result.hardware;
            const recommendations = result.recommendations;

            // Update hardware specs
            document.getElementById('spec-platform').textContent = `${hw.platform}`;
            document.getElementById('spec-platform-release').textContent = `${hw.platform_release}`;
            document.getElementById('spec-cpu-physical').textContent = `${hw.cpu_cores.physical}`;
            document.getElementById('spec-cpu-logical').textContent = `${hw.cpu_cores.logical}`;
            document.getElementById('spec-ram-total').textContent = `${hw.ram_gb.total}`;
            document.getElementById('spec-ram-available').textContent = `${hw.ram_gb.available}`;

            const gpuDetails = document.getElementById('gpu-details');
            if (hw.gpu.has_cuda) {
                gpuDetails.replaceChildren(
                    element('strong', '', hw.gpu.cuda_device_name),
                    element('br'),
                    'VRAM: ' + hw.gpu.cuda_memory_gb + ' GB'
                );
            } else if (hw.gpu.has_mps) {
                gpuDetails.replaceChildren(element('strong', '', 'Apple Neural Engine (MPS)'));
            } else {
                gpuDetails.replaceChildren(element('em', '', 'No dedicated GPU detected'));
            }

            // Update device badge
            const deviceBadge = document.getElementById('spec-device');
            deviceBadge.textContent = hw.gpu.recommended_device.toUpperCase();
            deviceBadge.className = `badge ${hw.gpu.recommended_device}`;

            // Update tier
            const tierName = document.getElementById('tier-name');
            const tierDisplay = document.getElementById('tier-display');
            const tierBadge = document.getElementById('tier-badge');

            tierName.textContent = recommendations.tier;
            tierBadge.className = `tier-badge ${recommendations.tier.toLowerCase()}`;

            const tierDescriptions = {
                'ULTRA': 'High-end GPU with ample RAM. Maximum performance, all optimizations enabled.',
                'HIGH': 'Good GPU and CPU/RAM balance. Fast training with modern optimizations.',
                'MEDIUM': 'Moderate resources. Balanced settings with smart memory management.',
                'LOW': 'Limited resources. Conservative settings with gradient accumulation.'
            };

            document.getElementById('tier-description').textContent = tierDescriptions[recommendations.tier] || '';
            tierDisplay.style.display = 'block';

            // Update recommendations
            updateRecommendations(recommendations);

            // Hide error and loading
            loading.style.display = 'none';
            specs.style.display = 'block';
            recommendationsGrid.style.display = 'grid';
            error.style.display = 'none';

            showToast('Hardware detected', 'success');
        } else {
            throw new Error(result.error || 'Detection failed');
        }
    } catch (err) {
        loading.style.display = 'none';
        error.style.display = 'block';
        document.getElementById('hardware-error-message').textContent = err.message;
        showToast(`Error: ${err.message}`, 'error');
    }
}

function updateRecommendations(rec) {
    const recommendations = rec;

    // Device settings
    document.getElementById('rec-device').textContent = recommendations.device_settings.cuda ? 'CUDA' :
        recommendations.device_settings.mps ? 'MPS' : 'CPU';
    document.getElementById('rec-mixed-precision').textContent = recommendations.device_settings.mixed_precision ? 'Yes' : 'No';
    document.getElementById('rec-channels-last').textContent = recommendations.device_settings.channels_last ? 'Yes' : 'No';

    // Performance settings
    document.getElementById('rec-batch-size').textContent = recommendations.training_settings.batch_size;
    document.getElementById('rec-test-batch-size').textContent = recommendations.training_settings.test_batch_size;
    document.getElementById('rec-threads').textContent = recommendations.training_settings.threads;
    document.getElementById('rec-cache-dataset').textContent = recommendations.device_settings.cache_dataset ? 'Yes' : 'No';

    // Advanced optimizations
    document.getElementById('rec-compile').textContent = recommendations.device_settings.compile_model ?
        (recommendations.device_settings.compile_mode || 'default') : 'No';
    document.getElementById('rec-fused-opt').textContent = recommendations.device_settings.use_fused_optimizer ? 'Yes' : 'No';
    document.getElementById('rec-persistent').textContent = recommendations.device_settings.persistent_workers ? 'Yes' : 'No';

    // Store for later use
    state.currentRecommendations = recommendations.complete_config;
}

async function compareSettings() {
    const table = document.getElementById('comparison-table');
    const tbody = document.getElementById('comparison-tbody');
    const placeholder = document.querySelector('.comparison-placeholder');

    try {
        const result = await apiCall('/autoconfig/compare');

        if (result.success) {
            tbody.replaceChildren();

            const comparison = result.comparison;
            let matchCount = 0;
            let totalCount = 0;

            for (const items of Object.values(comparison)) {
                for (const [key, comparison_data] of Object.entries(items)) {
                    totalCount++;
                    const current = comparison_data.current;
                    const recommended = comparison_data.recommended;
                    const matches = comparison_data.matches;

                    if (matches) matchCount++;

                    const row = document.createElement('tr');
                    row.className = matches ? 'match' : 'mismatch';

                    const status = element('span', matches ? 'badge success' : 'badge warning');
                    status.append(
                        symbol(matches ? 'check' : 'priority_high'),
                        matches ? ' Match' : ' Different'
                    );
                    const label = element('td');
                    label.append(element('strong', '', key));
                    const statusCell = element('td');
                    statusCell.append(status);
                    row.append(
                        label,
                        element('td', '', JSON.stringify(current)),
                        element('td', '', JSON.stringify(recommended)),
                        statusCell
                    );

                    tbody.appendChild(row);
                }
            }

            // Show summary
            showToast(`${matchCount}/${totalCount} settings match recommendations`, 'info');

            placeholder.style.display = 'none';
            table.style.display = 'block';
        } else {
            throw new Error(result.error || 'Comparison failed');
        }
    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
    }
}

async function applyAutoconfig() {
    const upscaleFactor = parseInt(document.getElementById('autoconfig-upscale-factor').value);
    const createBackup = document.getElementById('autoconfig-backup').checked;

    if (!confirm('Apply auto-configuration to settings.yaml? Your custom settings will be preserved.')) {
        return;
    }

    try {
        const result = await apiCall('/autoconfig/apply', 'POST', {
            upscale_factor: upscaleFactor,
            backup: createBackup
        });

        if (result.success) {
            showToast(`Recommendations applied (${result.tier} tier)`, 'success');
            // Reload settings
            await loadSettings();
        } else {
            throw new Error(result.error || 'Apply failed');
        }
    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
    }
}

async function downloadAutoconfig() {
    try {
        const upscaleFactor = parseInt(document.getElementById('autoconfig-upscale-factor').value);
        const result = await apiCall(`/autoconfig/detect?upscale_factor=${upscaleFactor}`);

        if (result.success) {
            const config = result.recommendations.complete_config;
            const yaml = JSON.stringify(config, null, 2); // Simple JSON representation

            // Create blob and download
            const blob = new Blob([JSON.stringify(config, null, 2)], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `settings_autoconfig_${Date.now()}.json`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);

            showToast('Configuration downloaded', 'success');
        } else {
            throw new Error(result.error || 'Download failed');
        }
    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
    }
}

function initAutoConfig() {
    const detectBtn = document.getElementById('btn-detect-hardware');
    const compareBtn = document.getElementById('btn-compare-settings');
    const applyBtn = document.getElementById('btn-apply-autoconfig');
    const downloadBtn = document.getElementById('btn-download-autoconfig');

    if (detectBtn) detectBtn.addEventListener('click', detectHardware);
    if (compareBtn) compareBtn.addEventListener('click', compareSettings);
    if (applyBtn) applyBtn.addEventListener('click', applyAutoconfig);
    if (downloadBtn) downloadBtn.addEventListener('click', downloadAutoconfig);

    // Auto-run detection when tab is opened
    const autoConfigTab = document.getElementById('autoconfig-tab');
    if (autoConfigTab) {
        // Use a simple flag to detect when tab is shown
        const observer = new MutationObserver(() => {
            if (autoConfigTab.classList.contains('active') && !state.hardwareDetected) {
                detectHardware();
                state.hardwareDetected = true;
            }
        });

        observer.observe(autoConfigTab, { attributes: true, attributeFilter: ['class'] });
    }
}

// ============================================
// Initialization
// ============================================
document.addEventListener('DOMContentLoaded', () => {
    initAppearance();
    initComparison();
    initAutoConfig();
    initNavigation();
    initStatsStream();
    initLogsStream();
    initTrainingControls();
    initClearLogs();
    initSettingsControls();
    initLightbox();

    // Initial data load
    loadSettings();
});
