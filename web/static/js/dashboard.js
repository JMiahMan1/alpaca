// Set by the Image Studio wiring below, so the module-global Animate block can
// switch modes. switchSDMode is declared inside the DOMContentLoaded closure,
// and module-global code cannot see a closure-local -- the same boundary that
// made `activeTab` throw (see SHARED TAB STATE below). Declared at module scope
// on purpose: a closure CAN see an outer binding, so this one line is all it
// takes for both halves to agree.
let sdModeSwitch = null;

document.addEventListener('DOMContentLoaded', () => {
    // Escape HTML helper for safe innerHTML interpolation
    function escapeHtml(s) {
        return String(s == null ? '' : s)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    // Online model prefix tester
    function isOnlineModelName(model) {
        return /^(openrouter|huggingface|hf|cloudflare|opencode_zen|opencode|groq|orcarouter|gemini|claude|codex|deepseek|pi):/i.test(String(model || '').trim());
    }

    // The provider a model id belongs to, and the /api/online/providers key that answers for
    // it. A provider whose key has been removed is gone from this box, so its models must not
    // keep sitting in the grid as "past" entries.
    const ONLINE_PROVIDER_KEYS = {
        openrouter: 'openrouter',
        huggingface: 'huggingface',
        hf: 'huggingface',
        cloudflare: 'cloudflare',
        opencode_zen: 'opencode_zen',
        opencode: 'opencode_zen',
        groq: 'groq',
        orcarouter: 'orcarouter',
        gemini: 'gemini',
        claude: 'claude',
        codex: 'codex',
        deepseek: 'deepseek',
        pi: 'pi',
    };

    function onlineProviderKey(model) {
        const raw = (model && typeof model === 'object') ? (model.id || model.model || '') : model;
        const match = /^([a-z_]+):/i.exec(String(raw || '').trim());
        if (!match) return null;
        const prefix = match[1].toLowerCase();
        return ONLINE_PROVIDER_KEYS[prefix] || prefix;
    }

    // null until /api/online/providers has answered, so nothing is hidden on first paint.
    let configuredProviders = null;

    function providerStillAvailable(model) {
        if (!configuredProviders) return true;
        const key = onlineProviderKey(model);
        if (!key) return true;
        // An unknown key is kept on purpose: a provider the page does not know about yet must
        // not vanish before its credentials are listed.
        if (!(key in configuredProviders)) return true;
        return Boolean(configuredProviders[key]);
    }

    // Socket initialization
    const socket = io();

    // Navigation Tabs Elements
    const tabBtnMonitor = document.getElementById('tab-btn-monitor');
    const tabBtnGeneral = document.getElementById('tab-btn-general');
    const tabBtnShared = document.getElementById('tab-btn-shared');
    const tabBtnTests = document.getElementById('tab-btn-tests');
    const tabBtnProfiles = document.getElementById('tab-btn-profiles');
    const tabBtnRequests = document.getElementById('tab-btn-requests');
    const tabBtnDocs = document.getElementById('tab-btn-docs');
    const tabBtnSd = document.getElementById('tab-btn-sd');
    const tabBtnAudio = document.getElementById('tab-btn-audio');
    const tabBtnPodcast = document.getElementById('tab-btn-podcast');
    const tabBtnVideo = document.getElementById('tab-btn-video');
    const tabBtnWhatsNew = document.getElementById('tab-btn-whats-new');
    const tabBtnCurator = document.getElementById('tab-btn-curator');
    const viewMonitor = document.getElementById('view-monitor');
    const viewGeneral = document.getElementById('view-general');
    const viewShared = document.getElementById('view-shared');
    const viewTests = document.getElementById('view-tests');
    const viewProfiles = document.getElementById('view-profiles');
    const viewRequests = document.getElementById('view-requests');
    const viewDocs = document.getElementById('view-docs');
    const viewImageStudio = document.getElementById('view-image-studio');
    const viewAudio = document.getElementById('view-audio');
    const viewPodcast = document.getElementById('view-podcast');
    const viewVideo = document.getElementById('view-video');
    const viewWhatsNew = document.getElementById('view-whats-new');
    const viewCurator = document.getElementById('view-curator');


    // Controls Elements
    const connectionStatusBadge = document.getElementById('connection-status-badge');
    const runnerStatusBadge = document.getElementById('runner-status-badge');
    const modelCheckboxes = document.getElementById('model-checkboxes');
    const modelSwitcherSelect = document.getElementById('model-switcher-select');
    const btnSwitchModel = document.getElementById('btn-switch-model');
    const btnUnloadCurrent = document.getElementById('btn-unload-current');
    const modelSwitcherStatus = document.getElementById('model-switcher-status');
    const modeProxyBtn = document.getElementById('mode-proxy-btn');
    const modeDirectBtn = document.getElementById('mode-direct-btn');
    const btnRun = document.getElementById('btn-run');
    const btnRunFrontierAll = document.getElementById('btn-run-frontier-all');
    const btnRunQuick = document.getElementById('btn-run-quick');
    const btnRunVision = document.getElementById('btn-run-vision');
    const btnRunShared = document.getElementById('btn-run-shared');
    const btnRunMultistep = document.getElementById('btn-run-multistep');
    const btnRunOutdated = document.getElementById('btn-run-outdated');
    const headerLogoutBtn = document.getElementById('header-logout-btn');

    if (headerLogoutBtn) {
        fetch('/api/auth/status')
            .then(res => res.json())
            .then(data => {
                if (data.authenticated && !data.is_local) {
                    headerLogoutBtn.style.display = 'inline-flex';
                }
            })
            .catch(() => {});
    }
    const btnCancel = document.getElementById('btn-cancel');
    const btnKill = document.getElementById('btn-kill');
     const selectAllBtn = document.getElementById('btn-select-all');
    const deselectAllBtn = document.getElementById('btn-deselect-all');
    const testCheckboxes = document.getElementById('test-checkboxes');
    const groupCheckboxes = document.getElementById('group-checkboxes');
    const selectAllTestsBtn = document.getElementById('btn-select-all-tests');
    const deselectAllTestsBtn = document.getElementById('btn-deselect-all-tests');
    
    // Progress UI Elements
    const progressCard = document.getElementById('progress-card');
    const progressText = document.getElementById('progress-text');
    const progressPercent = document.getElementById('progress-percent');
    const progressBarFill = document.getElementById('progress-bar-fill');
    const statusModel = document.getElementById('status-model');
    const statusTest = document.getElementById('status-test');
    const statusCategory = document.getElementById('status-category');

    // Tab 1: System Monitor Elements
    const proxyStatusCard = document.getElementById('proxy-status-card');
    const proxyConnectionTitle = document.getElementById('proxy-connection-title');
    const proxyConnectionSubtitle = document.getElementById('proxy-connection-subtitle');
    const proxyUptimeBadge = document.getElementById('proxy-uptime-badge');
    const cpuPercent = document.getElementById('cpu-percent');
    const cpuBar = document.getElementById('cpu-bar');
    const ramUsageText = document.getElementById('ram-usage-text');
    const ramBar = document.getElementById('ram-bar');
    const vramUsageText = document.getElementById('vram-usage-text');
    const vramBar = document.getElementById('vram-bar');
    const loadedModelName = document.getElementById('loaded-model-name');
    const loadedModelRequests = document.getElementById('loaded-model-requests');
    const loadedModelContext = document.getElementById('loaded-model-context');
    const loadedModelTtl = document.getElementById('loaded-model-ttl');
    const proxyTotalRequests = document.getElementById('proxy-total-requests');
    const proxyAvgLatency = document.getElementById('proxy-avg-latency');
    const proxyPromptTokens = document.getElementById('proxy-prompt-tokens');
    const proxyGenTokens = document.getElementById('proxy-gen-tokens');
    const monitorClients = document.getElementById('monitor-clients');
    const monitorEndpoints = document.getElementById('monitor-endpoints');
    const slotsGridContainer = document.getElementById('slots-grid-container');

    // Tab 2: General Metrics Overview Cards Elements
    const metricTps = document.getElementById('metric-tps');
    const metricTtft = document.getElementById('metric-ttft');
    const metricSuccess = document.getElementById('metric-success');
    const metricCount = document.getElementById('metric-count');
    const consoleTerminal = document.getElementById('console-terminal');
    const historyList = document.getElementById('history-list');
    const modelTabs = document.getElementById('model-tabs');
    const detailedResultsBody = document.getElementById('detailed-results-body');

    // Tab 3: SharedLLM Metrics Cards Elements
    const sharedMetricFastpath = document.getElementById('shared-metric-fastpath');
    const sharedMetricLibrarian = document.getElementById('shared-metric-librarian');
    const sharedMetricRaven = document.getElementById('shared-metric-raven');
    const sharedMetricCount = document.getElementById('shared-metric-count');
    const sharedConsoleTerminal = document.getElementById('shared-console-terminal');
    const sharedModelTabs = document.getElementById('shared-model-tabs');
    const sharedDetailedResultsBody = document.getElementById('shared-detailed-results-body');

    // Modal Elements
    const modalOverlay = document.getElementById('modal-overlay');
    const modalClose = document.getElementById('modal-close');
    const modalPrompt = document.getElementById('modal-prompt');
    const modalResponse = document.getElementById('modal-response');

    // Chart Variables (General)
    let tpsChart = null;
    let ttftChart = null;
    let categoryChart = null;

    // Chart Variables (SharedLLM)
    let sharedLatencyChart = null;
    let sharedAstChart = null;
    
    // Memory Creep and Optimizations
    let memoryCreepChart = null;
    let currentRecommendations = null;

    // State variables
    // activeTab is declared at module scope below the DOMContentLoaded closure
    // (see the note there) because the Audio Studio's status poller lives outside
    // this closure and has to read it.
    let benchmarkMode = 'proxy'; // 'proxy' or 'direct'
    let availableModels = [];
    let currentResults = []; // Currently loaded run results
    // Per-run trend data collected from run snapshots (not per-model aggregates):
    // entries {label, model, score} where label is the run's timestamp.
    const TREND_DATA = { general: [], shared: [] };
    const TREND_CHARTS = { general: null, shared: null };
    const RADAR_CHARTS = {};
    // Chart.js palette for per-model trend lines (cycled).
    const TREND_COLORS = ['#8b5cf6', '#06b6d4', '#10b981', '#f59e0b', '#ef4444',
        '#3b82f6', '#ec4899', '#84cc16', '#f97316', '#14b8a6'];
    let currentSharedResults = [];
    let monitorIntervalId = null;

    // Model comparison filter state (per view type: 'general' | 'shared')
    let filterAllModels = { general: [], shared: [] };              // every model id seen in each view
    let filterSelection = { general: new Set(), shared: new Set() }; // selected model ids (empty until first results)
    let filterInitialized = { general: false, shared: false };
    let filterCheckboxInputs = { general: {}, shared: {} };          // model id -> <input> element

    // Parse a model id into readable display components (preserving full online model names
    // instead of burning characters on the provider prefix like "openrouter:").
    const MODEL_PROVIDER_LABELS = {
        openrouter: 'OpenRouter',
        opencode_zen: 'Zen',
        opencode: 'OpenCode',
        huggingface: 'HF',
        hf: 'HF',
        cloudflare: 'Cloudflare',
        groq: 'Groq',
        orcarouter: 'OrcaRouter',
        gemini: 'Gemini',
        claude: 'Claude',
        codex: 'Codex',
        deepseek: 'DeepSeek',
        pi: 'Pi',
    };

    function parseModelDisplay(name) {
        if (!name) return { provider: '', providerLabel: '', shortName: '', fullName: '' };
        let cleanName = String(name).trim().replace(/\.gguf$/i, '');
        cleanName = cleanName.replace(/--/g, ':').replace(/:latest$/, '');

        const match = cleanName.match(/^(openrouter|huggingface|hf|cloudflare|opencode_zen|opencode|groq|orcarouter|gemini|claude|codex|deepseek|pi):(.*)$/i);
        if (match) {
            const provider = match[1].toLowerCase();
            let shortName = match[2].trim();
            // Deduplicate redundant "<provider>/<model>" prefix (e.g. "opencode:opencode/mimo-...")
            if (shortName.toLowerCase().startsWith(provider + '/')) {
                shortName = shortName.slice(provider.length + 1);
            }
            return {
                provider,
                providerLabel: MODEL_PROVIDER_LABELS[provider] || provider,
                shortName: shortName || cleanName,
                fullName: cleanName,
            };
        }
        return { provider: '', providerLabel: '', shortName: cleanName, fullName: cleanName };
    }

    // Utility function to format/truncate very long model names while keeping the actual
    // model name legible (strips redundant online provider prefixes rather than chopping
    // out the middle of the model name).
    function truncateModelName(name, maxLen = 48) {
        if (!name) return '';
        const parsed = parseModelDisplay(name);
        const display = parsed.shortName || parsed.fullName;
        if (display.length <= maxLen) return display;
        const head = Math.max(16, Math.floor((maxLen - 1) * 0.62));
        const tail = Math.max(10, maxLen - head - 1);
        return display.substring(0, head) + '…' + display.substring(display.length - tail);
    }

    /** The tab an address opens: "#costs?period=all" is a saved view inside the Curator tab. */
    function tabOfHash() {
        const name = window.location.hash.substring(1).split('?')[0];
        return (name === 'costs' || name === 'work') ? 'curator' : name;
    }

    // Tab Navigation Logic
    function switchTab(tabName) {
        activeTab = tabName;
        
        // Update URL hash without causing page reload
        if (tabOfHash() !== tabName) {
            history.replaceState(null, null, `#${tabName}`);
        }
        
        // Update tab buttons
        tabBtnMonitor.classList.remove('active');
        tabBtnGeneral.classList.remove('active');
        tabBtnShared.classList.remove('active');
        tabBtnTests.classList.remove('active');
        tabBtnProfiles.classList.remove('active');
        tabBtnRequests.classList.remove('active');
        tabBtnDocs.classList.remove('active');
        tabBtnSd.classList.remove('active');
        tabBtnAudio.classList.remove('active');
        tabBtnPodcast.classList.remove('active');
        tabBtnVideo.classList.remove('active');
        if (tabBtnWhatsNew) tabBtnWhatsNew.classList.remove('active');
        if (tabBtnCurator) tabBtnCurator.classList.remove('active');
        document.querySelectorAll('.main-tabs .nav-tab').forEach(btn => btn.setAttribute('aria-selected', 'false'));

        // Hide views
        viewMonitor.classList.add('d-none');
        viewGeneral.classList.add('d-none');
        viewShared.classList.add('d-none');
        viewTests.classList.add('d-none');
        viewProfiles.classList.add('d-none');
        viewRequests.classList.add('d-none');
        viewDocs.classList.add('d-none');
        viewImageStudio.classList.add('d-none');
        viewAudio.classList.add('d-none');
        viewPodcast.classList.add('d-none');
        viewVideo.classList.add('d-none');
        if (viewWhatsNew) viewWhatsNew.classList.add('d-none');
        if (viewCurator) viewCurator.classList.add('d-none');
        
        // Stop both polls to start clean
        stopMonitorPolling();
        stopRequestsPolling();
        
        if (tabName === 'monitor') {
            tabBtnMonitor.classList.add('active');
            viewMonitor.classList.remove('d-none');
            // Resume/start fast monitor polling
            startMonitorPolling();
        } else if (tabName === 'general') {
            tabBtnGeneral.classList.add('active');
            viewGeneral.classList.remove('d-none');
        } else if (tabName === 'shared') {
            tabBtnShared.classList.add('active');
            viewShared.classList.remove('d-none');
            loadRoutingMatrix();
        } else if (tabName === 'tests') {
            tabBtnTests.classList.add('active');
            viewTests.classList.remove('d-none');
            loadTestBrowser();
        } else if (tabName === 'profiles') {
            tabBtnProfiles.classList.add('active');
            viewProfiles.classList.remove('d-none');
            loadModelProfiles();
            startMonitorPolling();
        } else if (tabName === 'requests') {
            tabBtnRequests.classList.add('active');
            viewRequests.classList.remove('d-none');
            startRequestsPolling();
        } else if (tabName === 'docs') {
            tabBtnDocs.classList.add('active');
            viewDocs.classList.remove('d-none');
            setupDocsMenuHandlers();
        } else if (tabName === 'sd') {
            tabBtnSd.classList.add('active');
            viewImageStudio.classList.remove('d-none');
            loadSdModels();
            loadSdCapabilities();
            loadSdPresets();
            initAnimateStudio();
        } else if (tabName === 'audio') {
            tabBtnAudio.classList.add('active');
            viewAudio.classList.remove('d-none');
            initAudioStudio();
        } else if (tabName === 'podcast') {
            tabBtnPodcast.classList.add('active');
            viewPodcast.classList.remove('d-none');
            loadPodcastStatus();
        } else if (tabName === 'video') {
            tabBtnVideo.classList.add('active');
            viewVideo.classList.remove('d-none');
            initVideoStudio();
        } else if (tabName === 'whats-new') {
            if (tabBtnWhatsNew) tabBtnWhatsNew.classList.add('active');
            if (viewWhatsNew) viewWhatsNew.classList.remove('d-none');
        } else if (tabName === 'curator') {
            // curator.js loads its data on the tabChanged event below.
            if (tabBtnCurator) tabBtnCurator.classList.add('active');
            if (viewCurator) viewCurator.classList.remove('d-none');
        }
        const activeBtn = document.querySelector('.main-tabs .nav-tab.active');
        if (activeBtn) {
            activeBtn.setAttribute('aria-selected', 'true');
            const tabsBar = activeBtn.parentElement;
            if (typeof activeBtn.scrollIntoView === 'function' && tabsBar && tabsBar.scrollWidth > tabsBar.clientWidth) {
                activeBtn.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
            }
        }
        if (window.alpacaResponsive && typeof window.alpacaResponsive.syncDockActive === 'function') {
            window.alpacaResponsive.syncDockActive(tabName);
        }
        document.dispatchEvent(new CustomEvent('tabChanged', { detail: tabName }));
    }

    tabBtnMonitor.addEventListener('click', () => switchTab('monitor'));
    tabBtnGeneral.addEventListener('click', () => switchTab('general'));
    tabBtnShared.addEventListener('click', () => switchTab('shared'));
    tabBtnTests.addEventListener('click', () => switchTab('tests'));
    tabBtnProfiles.addEventListener('click', () => switchTab('profiles'));
    tabBtnRequests.addEventListener('click', () => switchTab('requests'));
    tabBtnDocs.addEventListener('click', () => switchTab('docs'));
    tabBtnSd.addEventListener('click', () => switchTab('sd'));
    tabBtnAudio.addEventListener('click', () => switchTab('audio'));
    tabBtnPodcast.addEventListener('click', () => switchTab('podcast'));
    if (tabBtnVideo) tabBtnVideo.addEventListener('click', () => switchTab('video'));
    if (tabBtnWhatsNew) tabBtnWhatsNew.addEventListener('click', () => switchTab('whats-new'));
    if (tabBtnCurator) tabBtnCurator.addEventListener('click', () => switchTab('curator'));

    // Image Studio (Stable Diffusion)

    // Samplers, schedulers and upscalers differ between stable-diffusion.cpp
    // builds and between model families, so the advanced controls are filled
    // from what the engine reports rather than a hard-coded list that may name
    // options the running build does not have.
    let sdCapabilities = null;
    let sdPresets = {};
    // Photo-edit recipes: one photo, one change, optional reference photos.
    // The list of changes comes from /api/sd/edit-recipes, never from here, so
    // adding a change on the server needs no edit to this file.
    const sdRecipe = { recipes: [], capabilities: null, selected: '', photo: null, references: [] };

    // isQwenImage21Model() used to gate the whole identity feature: the panel
    // refused to open for anything else, so the feature only worked with one
    // model. Which models can read reference images is now the proxy's answer
    // (model_capabilities) and is fetched per model, so a new instruct model
    // needs no edit here. Removed rather than left as dead code.

    async function loadSdPresets() {
        try {
            const res = await fetch('/api/sd/presets');
            const data = await res.json();
            if (res.ok && data && typeof data === 'object') {
                sdPresets = data;
                updateIdentityWorkflowVisibility(document.getElementById('sd-model-select')?.value || '');
            }
        } catch (e) {
            console.warn('Could not load image presets:', e);
        }
    }

    function fillSdOptionList(selectId, names, defaultLabel) {
        const sel = document.getElementById(selectId);
        if (!sel || !Array.isArray(names) || names.length === 0) return;
        const previous = sel.value;
        sel.innerHTML = `<option value="">${defaultLabel}</option>` +
            names.map(n => {
                const value = (typeof n === 'string') ? n : (n.name || '');
                return value ? `<option value="${value}">${value}</option>` : '';
            }).join('');
        if (previous && Array.from(sel.options).some(o => o.value === previous)) sel.value = previous;
    }

    async function loadSdCapabilities() {
        const note = document.getElementById('sd-gen-caps-note');
        try {
            const res = await fetch('/api/sd/capabilities');
            const data = await res.json();
            if (!res.ok || !data.native) throw new Error(data.error || 'engine did not report capabilities');
            sdCapabilities = data;
            fillSdOptionList('sd-gen-sampler', data.samplers, 'Engine default');
            fillSdOptionList('sd-gen-scheduler', data.schedulers, 'Engine default');
            fillSdOptionList('sd-gen-hires-upscaler', data.upscalers, 'Engine default');
            if (note) {
                const counts = [
                    `${(data.samplers || []).length} samplers`,
                    `${(data.schedulers || []).length} schedulers`,
                    `${(data.upscalers || []).length} upscalers`,
                ];
                note.textContent = `Engine reports ${counts.join(', ')}. Blank = the model's own default.`;
                note.style.color = '#64748b';
            }
        } catch (e) {
            sdCapabilities = null;
            if (note) {
                note.textContent = `Engine capabilities unavailable (${e.message}) - advanced settings are not sent.`;
                note.style.color = '#f59e0b';
            }
        }
    }

    // A seed of -1 asks the engine for a random one and it never tells us which,
    // so a good image cannot be reproduced. Roll it here instead: every result
    // then carries the exact seed that produced it.
    // Ask for a picture, with a Stop button beside `button` for as long as it is being made. Leaving the
    // page stops it too: otherwise the cards draw on for minutes for nobody.
    async function askForPicture(url, options, button) {
        const name = `page-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
        const stop = document.createElement('button');
        stop.type = 'button';
        stop.className = 'btn btn-outline-danger btn-auto sd-stop-btn';
        stop.textContent = 'Stop';
        const leave = () => navigator.sendBeacon(`/api/stop/${name}`);
        stop.addEventListener('click', async () => {
            stop.disabled = true;
            stop.textContent = 'Stopping...';
            try {
                const res = await fetch(`/api/stop/${name}`, { method: 'POST' });
                if (!res.ok) throw new Error('not stopped');
            } catch {
                stop.disabled = false;
                stop.textContent = 'Could not stop it. Try again';
            }
        });
        button.after(stop);
        window.addEventListener('pagehide', leave);
        try {
            return await fetch(url, { ...options, headers: { ...options.headers, 'X-Stop-Name': name } });
        } finally {
            window.removeEventListener('pagehide', leave);
            stop.remove();
        }
    }

    function resolveSdSeed(rawValue) {
        const parsed = parseInt(rawValue, 10);
        if (Number.isInteger(parsed) && parsed >= 0) return parsed;
        return Math.floor(Math.random() * 2147483647);
    }

    // Advanced engine settings shared by the generation panels. Only keys the
    // user actually set are returned, so the model's own defaults stand.
    function collectSdAdvancedSettings() {
        const settings = globalThis.sdLoras?.fields() || {};
        if (!sdCapabilities) return settings;
        const value = id => {
            const el = document.getElementById(id);
            return el ? String(el.value).trim() : '';
        };
        const sampler = value('sd-gen-sampler');
        const scheduler = value('sd-gen-scheduler');
        const cacheMode = value('sd-gen-cache');
        const cacheOption = value('sd-gen-cache-option');
        const clipSkip = value('sd-gen-clip-skip');
        if (sampler) settings.sampler = sampler;
        if (scheduler) settings.scheduler = scheduler;
        if (cacheMode) settings.cache_mode = cacheMode;
        if (cacheOption) settings.cache_option = cacheOption;
        if (clipSkip !== '') settings.clip_skip = parseInt(clipSkip, 10);

        const hires = document.getElementById('sd-gen-hires-enable');
        if (hires && hires.checked) {
            settings.hires_enabled = true;
            const upscaler = value('sd-gen-hires-upscaler');
            if (upscaler) settings.hires_upscaler = upscaler;
            const scale = parseFloat(value('sd-gen-hires-scale'));
            if (scale > 0) settings.hires_scale = scale;
            const steps = parseInt(value('sd-gen-hires-steps'), 10);
            if (steps > 0) settings.hires_steps = steps;
            const denoise = parseFloat(value('sd-gen-hires-denoise'));
            if (denoise > 0) settings.hires_denoising_strength = denoise;
        }
        return settings;
    }

    const sdHiresEnable = document.getElementById('sd-gen-hires-enable');
    if (sdHiresEnable) {
        const syncHiresInputs = () => {
            const box = document.getElementById('sd-gen-hires-inputs');
            if (box) box.style.opacity = sdHiresEnable.checked ? '1' : '0.5';
        };
        sdHiresEnable.addEventListener('change', syncHiresInputs);
        syncHiresInputs();
    }

    async function loadSdModels() {
        const sel = document.getElementById('sd-model-select');
        if (!sel) return;
        // Signatures that indicate a true image-generation model
        const SD_PATTERNS = [
            /\.safetensors$/i,
            /\bflux\b/i,
            /\bsdxl\b/i,
            /\bsd[123x]\b/i,
            /\bstable.diffusion\b/i,
            /\bsd-/i,
            /-sd\b/i,
            /\bimage.gen\b/i,
            /\bqwen[- ]image\b/i,
        ];
        const isImageModel = name =>
            SD_PATTERNS.some(re => re.test(name)) ||
            // family tag returned by the API
            false;

        try {
            const res = await fetch('/api/sd/models');
            const data = await res.json();
            const allModels = (data.data || []);
            // Filter: prefer family tag from API; fall back to name heuristic
            const imageModels = allModels.filter(m => {
                const family = (m.family || '').toLowerCase();
                if (family === 'stable-diffusion' || family === 'flux' || family === 'sdxl' || family === 'qwen-image') return true;
                return isImageModel(m.name || '');
            });
            if (imageModels.length === 0) {
                sel.innerHTML = '<option value="">No image-generation models found</option>';
                return;
            }
            sel.innerHTML = imageModels.map(m => `<option value="${m.name}">${m.name}</option>`).join('');

            // Attach change listener to update UI options dynamically for Qwen vs Diffusion models
            // An empty field means: what suits the model. The hint shows what that is.
            const showModelDefaults = () => {
                const own = (imageModels.find(m => m.name === sel.value) || {}).defaults || {};
                const hint = (id, value) => {
                    const field = document.getElementById(id);
                    if (field && value) field.placeholder = `Best: ${value}`;
                };
                hint('sd-gen-steps', own.steps);
                hint('sd-edit-steps', own.steps);
                hint('sd-gen-guidance', own.cfg_scale);
            };
            sel.addEventListener('change', showModelDefaults);
            showModelDefaults();
            sel.addEventListener('change', () => updateSDUIForModel(sel.value));
            if (sel.value) updateSDUIForModel(sel.value);
            globalThis.sdLoras?.refresh();

            // Populate Vision & Synthesis model selectors in Image-to-Prompt Assistant
            const visionSel = document.getElementById('sd-promptgen-vision-model');
            const synthSel = document.getElementById('sd-promptgen-synth-model');

            // Humanize router alias names (e.g. "qwen2.5-vl--3b" → "qwen2.5-vl:3b")
            const humanizeModelName = (id) => id.replace(/--/g, ':');

            if (visionSel) {
                // Vision: Strictly VL multimodal vision models (e.g. qwen2.5-vl:7b)
                try {
                    const res = await fetch('/api/models/vision');
                    const data = await res.json();
                    const models = data.models || [];
                    visionSel.innerHTML = models.length
                        ? models.map(m => `<option value="${m}">${humanizeModelName(m)}</option>`).join('')
                        : '<option value="" disabled>No vision models available (load a VL model)</option>';
                } catch(err) {
                    console.warn('Could not populate vision model selector:', err);
                }
            }

            if (synthSel) {
                // Synthesis: Ollama text-only models (VL excluded - optimised for image understanding)
                try {
                    const res = await fetch('/api/models');
                    const data = await res.json();
                    const models = (data.models || []).filter(m => !m.toLowerCase().includes('vl'));
                    synthSel.innerHTML = models.length
                        ? '<option value="">Automatic (the model in use)</option>'
                            + models.map(m => `<option value="${m}">${humanizeModelName(m)}</option>`).join('')
                        : '<option value="" disabled>No models available</option>';
                } catch(err) {
                    console.warn('Could not populate synthesis model selector:', err);
                }
            }
        } catch (e) {
            sel.innerHTML = '<option value="">Error loading models</option>';
            logToTerminal('Failed to load SD models: ' + e.message, 'error');
        }
    }

    function updateIdentityWorkflowVisibility(modelName) {
        // Photo edits are not tied to one model. Any loaded model can edit a
        // photo from text alone; whether it can also *read* reference photos is
        // a capability the server reports, and the panel says so rather than
        // hiding itself. Gating this panel on one model name is what made the
        // feature feel broken.
        const workflow = document.getElementById('sd-recipe-workflow');
        if (!workflow) return;
        workflow.classList.toggle('d-none', !modelName);
        if (!modelName) return;
        const caps = sdRecipe.capabilities;
        const chip = document.getElementById('sd-recipe-capability');
        if (chip) {
            if (!caps) {
                chip.textContent = 'loading capabilities…';
            } else if (caps.reference_images) {
                chip.textContent = `reads ${caps.max_reference_images} reference photo${caps.max_reference_images === 1 ? '' : 's'}`;
            } else {
                chip.textContent = 'text only - no reference photos';
            }
        }
        const refInput = document.getElementById('sd-recipe-reference');
        // No capabilities means no model loaded, which is *unknown*, not "this
        // model cannot read references". Disabling here made a face swap
        // unreachable before a model was chosen -- the one change that always
        // needs two photos could not be given its second photo. Only a model that
        // has actually said it reads one image at a time gets the input closed.
        if (refInput) refInput.disabled = !!(caps && !caps.reference_images);
        const refLabel = document.getElementById('sd-recipe-reference-label');
        if (refLabel) {
            refLabel.textContent = !caps
                ? '2 · Reference photo (optional)'
                : caps.reference_images
                    ? '2 · Reference photo of what you want (optional)'
                    : '2 · Reference photo - this model reads one image at a time, so describe it in words instead';
        }
    }

    function updateSDUIForModel(modelName) {
        if (!modelName) return;
        const nameLower = modelName.toLowerCase();
        const isQwen = nameLower.includes('qwen');
        const isFlux = nameLower.includes('flux');
        updateIdentityWorkflowVisibility(modelName);
        // What this model can do (how many reference photos it reads) comes with its list of edits.
        if (sdRecipe.capabilitiesFor !== modelName) {
            sdRecipe.capabilitiesFor = modelName;
            loadRecipeCatalogue(modelName);
        }

        const badge = document.getElementById('sd-model-type-badge');
        const editNeg = document.getElementById('sd-edit-negative');
        const genNeg = document.getElementById('sd-gen-negative');
        const targetModelSel = document.getElementById('sd-promptgen-target-model');

        if (isQwen) {
            if (badge) {
                badge.textContent = 'Qwen Image Edit (Instruction VLM)';
                badge.style.background = '#7e22ce';
                badge.style.color = 'white';
                badge.style.border = '1px solid #a855f7';
            }
            if (editNeg) {
                editNeg.disabled = true;
                editNeg.style.opacity = '0.4';
                editNeg.title = 'Negative prompts are not used by Qwen Image Edit instruction models';
            }
            if (genNeg) {
                genNeg.disabled = true;
                genNeg.style.opacity = '0.4';
                genNeg.title = 'Negative prompts are not used by Qwen Image Edit instruction models';
            }
            if (targetModelSel) targetModelSel.value = 'qwen-image-edit';
        } else if (isFlux) {
            if (badge) {
                badge.textContent = 'Flux (Natural Description)';
                badge.style.background = '#0284c7';
                badge.style.color = 'white';
                badge.style.border = '1px solid #38bdf8';
            }
            if (editNeg) { editNeg.disabled = false; editNeg.style.opacity = '1.0'; editNeg.title = ''; }
            if (genNeg) { genNeg.disabled = false; genNeg.style.opacity = '1.0'; genNeg.title = ''; }
            if (targetModelSel) targetModelSel.value = 'flux';
        } else {
            if (badge) {
                badge.textContent = 'Diffusion Model (CFG + Negative)';
                badge.style.background = 'rgba(56, 189, 248, 0.15)';
                badge.style.color = '#38bdf8';
                badge.style.border = '1px solid rgba(56, 189, 248, 0.3)';
            }
            if (editNeg) { editNeg.disabled = false; editNeg.style.opacity = '1.0'; editNeg.title = ''; }
            if (genNeg) { genNeg.disabled = false; genNeg.style.opacity = '1.0'; genNeg.title = ''; }
            if (targetModelSel) targetModelSel.value = 'stable-diffusion';
        }
    }


    const sdLoadBtn = document.getElementById('sd-load-btn');
    const sdUnloadBtn = document.getElementById('sd-unload-btn');
    const sdStatus = document.getElementById('sd-status');
    const sdEditBtn = document.getElementById('sd-edit-btn');
    const sdGenBtn = document.getElementById('sd-gen-btn');
    const sdEditStatus = document.getElementById('sd-edit-status');
    const sdGenStatus = document.getElementById('sd-gen-status');
    const sdResults = document.getElementById('sd-results');
    const sdClearResults = document.getElementById('sd-clear-results');

    if (sdClearResults) {
        sdClearResults.addEventListener('click', () => {
            if (sdResults) sdResults.innerHTML = '';
            if (sdEditStatus) sdEditStatus.textContent = 'Results cleared.';
        });
    }

    if (sdLoadBtn) {
        sdLoadBtn.addEventListener('click', async () => {
            const model = document.getElementById('sd-model-select').value;
            if (!model) { sdStatus.textContent = 'Select a model first.'; return; }
            sdStatus.textContent = `Loading ${model} into Stable Diffusion...`;
            sdLoadBtn.disabled = true;
            try {
                const res = await fetch('/api/sd/load', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model })
                });
                const data = await res.json();
                if (res.ok) {
                    sdStatus.textContent = `✅ Loaded: ${model}`;
                } else {
                    sdStatus.textContent = `❌ ${data.error || 'Failed to load model'}`;
                }
            } catch (e) {
                sdStatus.textContent = `❌ ${e.message}`;
            } finally {
                sdLoadBtn.disabled = false;
            }
        });
    }

    if (sdUnloadBtn) {
        sdUnloadBtn.addEventListener('click', async () => {
            sdStatus.textContent = 'Unloading SD model...';
            try {
                const res = await fetch('/api/sd/unload', { method: 'POST' });
                const data = await res.json();
                sdStatus.textContent = data.status === 'success' ? '⏏️ Unloaded.' : `❌ ${data.error || 'Failed'}`;
            } catch (e) {
                sdStatus.textContent = `❌ ${e.message}`;
            }
        });
    }

    // Helper to render SD result cards with Download & Send to Canvas
    function renderSDResultCard(item, container, filePrefix = 'result', meta = {}) {
        if (item.b64_json) {
            const card = document.createElement('div');
            card.style.display = 'inline-block';
            card.style.margin = '6px';
            card.style.textAlign = 'center';
            card.style.background = '#0f172a';
            card.style.padding = '8px';
            card.style.borderRadius = '8px';
            card.style.border = '1px solid var(--border-color)';
            container.prepend(card);
            const outputFormat = String(meta.output_format || meta.outputFormat || 'png').toLowerCase();
            const outputExt = outputFormat === 'jpeg' ? 'jpg' : outputFormat;
            const outputMime = outputFormat === 'jpg' || outputFormat === 'jpeg'
                ? 'image/jpeg'
                : outputFormat === 'webp' ? 'image/webp' : 'image/png';

            const img = document.createElement('img');
            img.src = `data:${outputMime};base64,${item.b64_json}`;
            img.style.maxWidth = '320px';
            img.style.borderRadius = '6px';
            img.style.border = '1px solid var(--border-color)';
            card.appendChild(img);

            const btnBox = document.createElement('div');
            btnBox.style.display = 'flex';
            btnBox.style.gap = '0.5rem';
            btnBox.style.justifyContent = 'center';
            btnBox.style.marginTop = '6px';

            const dl = document.createElement('a');
            dl.textContent = `⬇ Download ${outputExt.toUpperCase()}`;
            dl.href = '#';
            dl.title = 'Download this image';
            dl.style.fontSize = '0.75rem';
            dl.style.color = 'var(--color-primary)';
            dl.style.textDecoration = 'none';
            dl.style.cursor = 'pointer';
            dl.addEventListener('click', (ev) => {
                ev.preventDefault();
                const bin = atob(item.b64_json);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                const blob = new Blob([bytes], { type: outputMime });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `${filePrefix}_${Date.now()}.${outputExt}`;
                document.body.appendChild(a);
                a.click();
                a.remove();
                URL.revokeObjectURL(url);
            });
            btnBox.appendChild(dl);

            const canvasBtn = document.createElement('a');
            canvasBtn.textContent = '✏️ Text Canvas';
            canvasBtn.href = '#';
            canvasBtn.title = 'Send image to interactive text canvas studio';
            canvasBtn.style.fontSize = '0.75rem';
            canvasBtn.style.color = '#38bdf8';
            canvasBtn.style.textDecoration = 'none';
            canvasBtn.style.cursor = 'pointer';
            canvasBtn.addEventListener('click', (ev) => {
                ev.preventDefault();
                loadB64IntoCanvas(item.b64_json);
            });
            btnBox.appendChild(canvasBtn);

            // Reusing a result as the source of the next edit is the move this
            // studio was missing: previously an image had to be downloaded and
            // re-uploaded to refine it.
            const editBtn = document.createElement('a');
            editBtn.textContent = '🎨 Refine';
            editBtn.href = '#';
            editBtn.title = 'Send this image to the Photo Editor as the source';
            editBtn.style.fontSize = '0.75rem';
            editBtn.style.color = '#4ade80';
            editBtn.style.textDecoration = 'none';
            editBtn.style.cursor = 'pointer';
            editBtn.addEventListener('click', (ev) => {
                ev.preventDefault();
                sendB64ToPhotoEditor(item.b64_json, meta.prompt || '', outputFormat);
            });
            btnBox.appendChild(editBtn);

            // One generation is enough for an animation: the motion is applied
            // programmatically to the still the model just produced. Seeding the
            // same prompt again would give a second unrelated picture, not the
            // next frame.
            const animBtn = document.createElement('a');
            animBtn.textContent = '🎞️ Animate';
            animBtn.href = '#';
            animBtn.title = 'Turn this image into an animation';
            animBtn.style.fontSize = '0.75rem';
            animBtn.style.color = '#a78bfa';
            animBtn.style.textDecoration = 'none';
            animBtn.style.cursor = 'pointer';
            animBtn.addEventListener('click', (ev) => {
                ev.preventDefault();
                sendB64ToAnimate(item.b64_json);
            });
            btnBox.appendChild(animBtn);

            card.appendChild(btnBox);

            if (meta.seed !== undefined && meta.seed !== null) {
                const seedRow = document.createElement('div');
                seedRow.style.marginTop = '6px';
                seedRow.style.fontSize = '0.7rem';
                seedRow.style.color = '#94a3b8';
                seedRow.style.display = 'flex';
                seedRow.style.gap = '0.4rem';
                seedRow.style.alignItems = 'center';
                seedRow.style.justifyContent = 'center';

                const seedLabel = document.createElement('span');
                seedLabel.textContent = `seed ${meta.seed}`;
                seedRow.appendChild(seedLabel);

                const reuse = document.createElement('a');
                reuse.textContent = '♻ Reuse';
                reuse.href = '#';
                reuse.title = 'Put this seed back in the generator to vary one setting at a time';
                reuse.style.color = '#c084fc';
                reuse.style.textDecoration = 'none';
                reuse.style.cursor = 'pointer';
                reuse.addEventListener('click', (ev) => {
                    ev.preventDefault();
                    const seedInput = document.getElementById(meta.reuseTarget === 'recipe' ? 'sd-recipe-seed' : 'sd-gen-seed');
                    if (seedInput) {
                        seedInput.value = meta.seed;
                        seedInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    }
                    showToast(`Seed ${meta.seed} loaded for the next render.`, 'success');
                });
                seedRow.appendChild(reuse);
                card.appendChild(seedRow);
            }
        } else if (item.url) {
            const a = document.createElement('a');
            a.href = item.url;
            a.textContent = item.url;
            a.target = '_blank';
            container.appendChild(a);
        }
    }

    // Image Studio Mode Tabs & Enhanced Presets / Canvas Logic
    const modeTabs = {
        gen: document.getElementById('sd-mode-tab-gen'),
        flyer: document.getElementById('sd-mode-tab-flyer'),
        photo: document.getElementById('sd-mode-tab-photo'),
        canvas: document.getElementById('sd-mode-tab-canvas'),
        animate: document.getElementById('sd-mode-tab-animate'),
        ocr: document.getElementById('sd-mode-tab-ocr'),
        promptgen: document.getElementById('sd-mode-tab-promptgen')
    };

    const modePanels = {
        gen: document.getElementById('sd-panel-gen'),
        flyer: document.getElementById('sd-panel-flyer'),
        photo: document.getElementById('sd-panel-photo'),
        canvas: document.getElementById('sd-panel-canvas'),
        animate: document.getElementById('sd-panel-animate'),
        ocr: document.getElementById('sd-panel-ocr'),
        promptgen: document.getElementById('sd-panel-promptgen')
    };

    function switchSDMode(modeKey) {
        Object.keys(modeTabs).forEach(k => {
            if (modeTabs[k]) {
                if (k === modeKey) {
                    modeTabs[k].classList.add('active');
                    // On a phone the tools are one sideways strip; keep the chosen one in view.
                    modeTabs[k].scrollIntoView({ block: 'nearest', inline: 'center' });
                    modeTabs[k].style.background = 'var(--color-primary)';
                    modeTabs[k].style.color = 'white';
                } else {
                    modeTabs[k].classList.remove('active');
                    modeTabs[k].style.background = 'transparent';
                    modeTabs[k].style.color = 'var(--text-muted)';
                }
            }
            if (modePanels[k]) {
                if (k === modeKey) {
                    modePanels[k].classList.remove('d-none');
                } else {
                    modePanels[k].classList.add('d-none');
                }
            }
        });
    }

    if (modeTabs.gen) modeTabs.gen.addEventListener('click', () => switchSDMode('gen'));
    // Hand the switcher to the module-global Animate block (see the declaration
    // above). Without this, a click on an Image Studio result card would try to
    // call a function it cannot see.
    sdModeSwitch = switchSDMode;
    if (modeTabs.flyer) modeTabs.flyer.addEventListener('click', () => switchSDMode('flyer'));
    if (modeTabs.photo) modeTabs.photo.addEventListener('click', () => switchSDMode('photo'));
    if (modeTabs.canvas) modeTabs.canvas.addEventListener('click', () => switchSDMode('canvas'));
    if (modeTabs.animate) modeTabs.animate.addEventListener('click', () => { switchSDMode('animate'); initAnimateStudio(); });
    if (modeTabs.ocr) modeTabs.ocr.addEventListener('click', () => switchSDMode('ocr'));
    if (modeTabs.promptgen) modeTabs.promptgen.addEventListener('click', () => switchSDMode('promptgen'));

    // --- OCR Document Extractor Handlers ---
    const ocrDropzone = document.getElementById('sd-ocr-dropzone');
    const ocrFileInput = document.getElementById('sd-ocr-file');
    const ocrEmptyState = document.getElementById('sd-ocr-dropzone-empty');
    const ocrPreviewState = document.getElementById('sd-ocr-dropzone-preview');
    const ocrPreviewImg = document.getElementById('sd-ocr-preview-img');
    const ocrPreviewName = document.getElementById('sd-ocr-preview-name');
    const ocrPreviewInfo = document.getElementById('sd-ocr-preview-info');
    const ocrRemoveBtn = document.getElementById('sd-ocr-remove-btn');
    const ocrRunBtn = document.getElementById('sd-ocr-run-btn');
    const ocrStatus = document.getElementById('sd-ocr-status');
    const ocrResultsContainer = document.getElementById('sd-ocr-results-container');
    const ocrResHeadline = document.getElementById('sd-ocr-res-headline');
    const ocrResSubtext = document.getElementById('sd-ocr-res-subtext');
    const ocrResBadge = document.getElementById('sd-ocr-res-badge');
    const ocrResFull = document.getElementById('sd-ocr-res-full');
    const ocrTransferBtn = document.getElementById('sd-ocr-transfer-btn');

    let currentOcrFile = null;

    if (ocrDropzone && ocrFileInput) {
        ocrDropzone.addEventListener('click', (e) => {
            if (e.target !== ocrRemoveBtn) ocrFileInput.click();
        });

        ocrFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                handleOcrFileSelected(e.target.files[0]);
            }
        });

        ocrDropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            ocrDropzone.style.borderColor = '#a855f7';
        });

        ocrDropzone.addEventListener('dragleave', () => {
            ocrDropzone.style.borderColor = 'rgba(168, 85, 247, 0.4)';
        });

        ocrDropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            ocrDropzone.style.borderColor = 'rgba(168, 85, 247, 0.4)';
            if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                handleOcrFileSelected(e.dataTransfer.files[0]);
            }
        });
    }

    function handleOcrFileSelected(file) {
        currentOcrFile = file;
        if (ocrPreviewName) ocrPreviewName.textContent = file.name;
        if (ocrPreviewInfo) ocrPreviewInfo.textContent = `${(file.size / 1024).toFixed(1)} KB • Ready for OCR`;

        if (file.type.startsWith('image/')) {
            const reader = new FileReader();
            reader.onload = (e) => {
                if (ocrPreviewImg) {
                    ocrPreviewImg.src = e.target.result;
                    ocrPreviewImg.classList.remove('d-none');
                }
            };
            reader.readAsDataURL(file);
        } else {
            if (ocrPreviewImg) ocrPreviewImg.classList.add('d-none');
        }

        if (ocrEmptyState) ocrEmptyState.classList.add('d-none');
        if (ocrPreviewState) ocrPreviewState.classList.remove('d-none');
    }

    if (ocrRemoveBtn) {
        ocrRemoveBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            currentOcrFile = null;
            if (ocrFileInput) ocrFileInput.value = '';
            if (ocrEmptyState) ocrEmptyState.classList.remove('d-none');
            if (ocrPreviewState) ocrPreviewState.classList.add('d-none');
            if (ocrResultsContainer) ocrResultsContainer.classList.add('d-none');
        });
    }

    if (ocrRunBtn) {
        ocrRunBtn.addEventListener('click', async () => {
            if (!currentOcrFile) {
                showToast('Please upload an image or PDF file first.', 'info');
                return;
            }

            ocrRunBtn.disabled = true;
            if (ocrStatus) ocrStatus.textContent = '⏳ Extracting text & document structure via Qwen2.5-VL...';

            const formData = new FormData();
            formData.append('file', currentOcrFile);

            try {
                const resp = await fetch('/api/vision/ocr', {
                    method: 'POST',
                    body: formData
                });
                const data = await resp.json();

                if (resp.ok && data.status === 'success') {
                    const res = data.ocr_result || {};
                    if (ocrResHeadline) ocrResHeadline.value = res.headline || '';
                    if (ocrResSubtext) ocrResSubtext.value = res.subtext || '';
                    if (ocrResBadge) ocrResBadge.value = res.badge || '';
                    if (ocrResFull) ocrResFull.value = res.full_text || data.raw_response || '';

                    if (ocrResultsContainer) ocrResultsContainer.classList.remove('d-none');
                    if (ocrStatus) ocrStatus.textContent = data.warning ? `⚠️ ${data.warning}` : '✅ Text & Layout extracted successfully!';
                } else {
                    if (ocrStatus) ocrStatus.textContent = `❌ OCR failed: ${[data.error || 'Unknown error', data.details].filter(Boolean).join(': ')}`;
                }
            } catch (err) {
                if (ocrStatus) ocrStatus.textContent = `❌ OCR request error: ${err.message}`;
            } finally {
                ocrRunBtn.disabled = false;
            }
        });
    }

    if (ocrTransferBtn) {
        ocrTransferBtn.addEventListener('click', () => {
            const headline = ocrResHeadline ? ocrResHeadline.value : '';
            const subtext = ocrResSubtext ? ocrResSubtext.value : '';
            const badge = ocrResBadge ? ocrResBadge.value : '';

            const flyerHeadline = document.getElementById('sd-flyer-headline');
            const flyerSubtext = document.getElementById('sd-flyer-subtext');
            const flyerBadge = document.getElementById('sd-flyer-badge');

            if (flyerHeadline && headline) flyerHeadline.value = headline;
            if (flyerSubtext && subtext) flyerSubtext.value = subtext;
            if (flyerBadge && badge) flyerBadge.value = badge;

            switchSDMode('flyer');
            if (typeof updateFlyerPromptPreview === 'function') updateFlyerPromptPreview();
            showToast('✅ Extracted text transferred to Flyer Creator!', 'success');
        });
    }

    // Image-to-Prompt Assistant Logic
    let currentPromptgenFile = null;
    let synthesizedMasterPrompt = '';
    let synthesizedSuggestedNegative = '';

    const promptgenDropzone = document.getElementById('sd-promptgen-dropzone');
    const promptgenFileInput = document.getElementById('sd-promptgen-file-input');
    const promptgenEmptyState = document.getElementById('sd-promptgen-empty-state');
    const promptgenPreviewState = document.getElementById('sd-promptgen-preview-state');
    const promptgenPreviewImg = document.getElementById('sd-promptgen-preview-img');
    const promptgenPreviewName = document.getElementById('sd-promptgen-preview-name');

    const promptgenAnalyzeBtn = document.getElementById('sd-promptgen-analyze-btn');
    const promptgenDescTextarea = document.getElementById('sd-promptgen-desc');
    const promptgenChangesTextarea = document.getElementById('sd-promptgen-changes');
    const promptgenPresetSelect = document.getElementById('sd-promptgen-preset');
    const promptgenSynthBtn = document.getElementById('sd-promptgen-synth-btn');
    const promptgenStatus = document.getElementById('sd-promptgen-status');
    const promptgenResultPrompt = document.getElementById('sd-promptgen-result-prompt');
    const promptgenSendPhotoBtn = document.getElementById('sd-promptgen-send-photo-btn');

    if (promptgenDropzone && promptgenFileInput) {
        promptgenDropzone.addEventListener('click', () => promptgenFileInput.click());

        promptgenFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                handlePromptgenFileSelected(e.target.files[0]);
            }
        });

        promptgenDropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            promptgenDropzone.style.borderColor = '#a855f7';
        });

        promptgenDropzone.addEventListener('dragleave', () => {
            promptgenDropzone.style.borderColor = 'rgba(168, 85, 247, 0.4)';
        });

        promptgenDropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            promptgenDropzone.style.borderColor = 'rgba(168, 85, 247, 0.4)';
            if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                handlePromptgenFileSelected(e.dataTransfer.files[0]);
            }
        });
    }

    function handlePromptgenFileSelected(file) {
        currentPromptgenFile = file;
        if (promptgenPreviewName) promptgenPreviewName.textContent = file.name;

        if (file.type.startsWith('image/')) {
            const reader = new FileReader();
            reader.onload = (e) => {
                if (promptgenPreviewImg) {
                    promptgenPreviewImg.src = e.target.result;
                }
            };
            reader.readAsDataURL(file);
        }

        if (promptgenEmptyState) promptgenEmptyState.classList.add('d-none');
        if (promptgenPreviewState) promptgenPreviewState.classList.remove('d-none');
    }

    if (promptgenAnalyzeBtn) {
        promptgenAnalyzeBtn.addEventListener('click', async () => {
            if (!currentPromptgenFile) {
                showToast('Please upload an image first.', 'info');
                return;
            }

            if (promptgenStatus) promptgenStatus.textContent = '⏳ Analyzing scene with Vision AI...';
            promptgenAnalyzeBtn.disabled = true;

            try {
                const formData = new FormData();
                formData.append('image', currentPromptgenFile);

                const visionModel = document.getElementById('sd-promptgen-vision-model')?.value;
                if (!visionModel) {
                    if (promptgenStatus) promptgenStatus.textContent = '❌ Please select a Vision AI model first.';
                    return;
                }
                formData.append('model', visionModel);

                const res = await fetch('/api/vision/describe', {
                    method: 'POST',
                    body: formData
                });

                const data = await res.json();
                if (res.ok && data.image_description) {
                    if (promptgenDescTextarea) promptgenDescTextarea.value = data.image_description;
                    if (promptgenStatus) promptgenStatus.textContent = '✅ Scene analysis complete!';
                } else {
                    if (promptgenStatus) promptgenStatus.textContent = `❌ Analysis error: ${data.error || 'Failed'}`;
                }
            } catch (err) {
                if (promptgenStatus) promptgenStatus.textContent = `❌ Analysis error: ${err.message}`;
            } finally {
                promptgenAnalyzeBtn.disabled = false;
            }
        });
    }

    if (promptgenSynthBtn) {
        promptgenSynthBtn.addEventListener('click', async () => {
            const baseDesc = promptgenDescTextarea ? promptgenDescTextarea.value.trim() : '';
            const changes = promptgenChangesTextarea ? promptgenChangesTextarea.value.trim() : '';
            const preset = promptgenPresetSelect ? promptgenPresetSelect.value : 'Photorealistic Retouch';
            const synthModel = document.getElementById('sd-promptgen-synth-model')?.value;

            if (!baseDesc || !changes) {
                showToast('Please provide both the base image description and desired modifications.', 'info');
                return;
            }

            if (promptgenStatus) promptgenStatus.textContent = '✨ Synthesizing master prompt...';
            promptgenSynthBtn.disabled = true;

            try {
                const targetModel = document.getElementById('sd-promptgen-target-model')?.value || 'qwen-image-edit';
                const preserveFace = document.getElementById('sd-promptgen-preserve-face')?.checked ?? true;

                const payload = {
                    base_description: baseDesc,
                    desired_changes: changes,
                    style_preset: preset,
                    target_image_model: targetModel,
                    preserve_face: preserveFace
                };
                if (synthModel) payload.model = synthModel;

                const res = await fetch('/api/vision/synthesize_edit_prompt', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                const data = await res.json();
                if (res.ok && data.master_prompt) {
                    synthesizedMasterPrompt = data.master_prompt;
                    synthesizedSuggestedNegative = data.suggested_negative ?? '';
                    if (promptgenResultPrompt) promptgenResultPrompt.textContent = data.master_prompt;
                    if (promptgenStatus) promptgenStatus.textContent = `✅ Master prompt ready!`;
                } else {
                    if (promptgenStatus) promptgenStatus.textContent = `❌ Error: ${data.error || 'Failed'}`;
                }
            } catch (err) {
                if (promptgenStatus) promptgenStatus.textContent = `❌ Error: ${err.message}`;
            } finally {
                promptgenSynthBtn.disabled = false;
            }
        });
    }

    if (promptgenSendPhotoBtn) {
        promptgenSendPhotoBtn.addEventListener('click', () => {
            const masterPrompt = promptgenResultPrompt ? promptgenResultPrompt.textContent.trim() : '';
            if (!masterPrompt || masterPrompt.includes('Synthesized master prompt will appear here')) {
                showToast('Please synthesize a master prompt first.', 'info');
                return;
            }

            // 1. Transfer master edit prompt to Photo Editor prompt input
            const photoPromptElem = document.getElementById('sd-edit-prompt') || document.getElementById('sd-photo-edit-prompt');
            if (photoPromptElem) photoPromptElem.value = masterPrompt;

            // 2. Auto-select "Custom Edit Prompt" preset so it won't be overwritten by defaults
            const photoPresetSel = document.getElementById('sd-photo-preset-select');
            if (photoPresetSel) {
                photoPresetSel.value = 'custom';
            }

            // 2b. The written instruction decides how much changes.
            document.querySelector('.sd-strength-preset[data-strength="auto"]')?.click();

            // 2c. Apply suggested negative prompt from synthesis response
            const photoNegativeInput = document.getElementById('sd-edit-negative');
            if (photoNegativeInput && synthesizedSuggestedNegative) {
                photoNegativeInput.value = synthesizedSuggestedNegative;
            }

            // 3. Transfer uploaded source image file and update preview in Photo Editor Studio
            if (currentPromptgenFile) {
                const photoInput = document.getElementById('sd-edit-image');
                if (photoInput) {
                    try {
                        const dt = new DataTransfer();
                        dt.items.add(currentPromptgenFile);
                        photoInput.files = dt.files;
                    } catch (e) {
                        console.warn('Could not set DataTransfer on photoInput:', e);
                    }
                }
                if (typeof showPhotoPreview === 'function') {
                    showPhotoPreview([currentPromptgenFile]);
                }
            }

            // 4. Switch active panel to Photo Editor Studio
            switchSDMode('photo');
        });
    }

    // Flyer Creator Synthesizer Logic
    const flyerPresetSel = document.getElementById('sd-flyer-preset-select');
    const flyerAspectSel = document.getElementById('sd-flyer-aspect-select');
    const flyerHeadline = document.getElementById('sd-flyer-headline');
    const flyerSubtext = document.getElementById('sd-flyer-subtext');
    const flyerBadge = document.getElementById('sd-flyer-badge');
    const flyerVisuals = document.getElementById('sd-flyer-visuals');
    const flyerPromptPreview = document.getElementById('sd-flyer-prompt-preview');
    const flyerGenBtn = document.getElementById('sd-flyer-gen-btn');
    const flyerStatus = document.getElementById('sd-flyer-status');

    const flyerPresets = {
        music_event: {
            name: 'Music & Party Event',
            prompt: 'vibrant music event poster, energetic neon lighting, dynamic background graphic, high contrast layout',
            size: '832x1216',
            visuals: 'neon stage spotlights, crowd silhouette, dark moody atmosphere'
        },
        corporate_business: {
            name: 'Corporate & Business',
            prompt: 'professional corporate business flyer, clean modern typography layout, sleek geometry, dark navy theme',
            size: '832x1216',
            visuals: 'sleek office building, abstract geometric vector shapes, executive background'
        },
        product_sale: {
            name: 'Product Sale & Offer',
            prompt: 'retail promotional flyer, bold sale badge accents, sleek product display pedestal, crisp studio background',
            size: '1024x1024',
            visuals: 'floating promotional podium, golden confetti accents, studio lighting'
        },
        restaurant_menu: {
            name: 'Restaurant & Food Menu',
            prompt: 'gourmet restaurant food poster, delicious culinary styling, elegant menu border, rustic slate background',
            size: '832x1216',
            visuals: 'steaking hot gourmet burger, fresh ingredients, dark wooden tabletop'
        },
        minimalist_modern: {
            name: 'Minimalist Modern',
            prompt: 'minimalist graphic design flyer, high contrast typography space, geometric aesthetic, subtle gradient',
            size: '768x1344',
            visuals: 'abstract clean waves, pastel accent shapes, spacious aesthetic layout'
        }
    };

    function updateFlyerPromptPreview() {
        if (!flyerPromptPreview) return;
        const presetKey = flyerPresetSel ? flyerPresetSel.value : 'music_event';
        const preset = flyerPresets[presetKey] || flyerPresets.music_event;
        const headline = (flyerHeadline ? flyerHeadline.value.trim() : '') || 'EVENT TITLE';
        const subtext = (flyerSubtext ? flyerSubtext.value.trim() : '') || 'DATE & TIME';
        const badge = (flyerBadge ? flyerBadge.value.trim() : '') || 'SPECIAL OFFER';
        const visuals = (flyerVisuals ? flyerVisuals.value.trim() : '') || preset.visuals;

        const synthesized = `flyer graphic design, main title text reading "${headline}", subtext reading "${subtext}", badge tag "${badge}", ${visuals}, ${preset.prompt}, sharp typography, clean professional layout, 8k resolution`;
        flyerPromptPreview.textContent = synthesized;
    }

    if (flyerPresetSel) {
        flyerPresetSel.addEventListener('change', () => {
            const p = flyerPresets[flyerPresetSel.value];
            if (p) {
                if (flyerAspectSel) flyerAspectSel.value = p.size;
                if (flyerVisuals) flyerVisuals.value = p.visuals;
            }
            updateFlyerPromptPreview();
        });
    }

    [flyerHeadline, flyerSubtext, flyerBadge, flyerVisuals].forEach(elem => {
        if (elem) elem.addEventListener('input', updateFlyerPromptPreview);
    });

    updateFlyerPromptPreview();

    if (flyerGenBtn) {
        flyerGenBtn.addEventListener('click', async () => {
            const model = document.getElementById('sd-model-select').value;
            if (!model) { flyerStatus.textContent = '❌ Load an image model first.'; return; }

            const prompt = flyerPromptPreview ? flyerPromptPreview.textContent.trim() : '';
            const size = flyerAspectSel ? flyerAspectSel.value : '832x1216';
            const negative = 'garbled text, distorted letters, bad typography, misspelled text, blurry letters, low contrast, messy composition';

            const flyerSeed = resolveSdSeed(-1);
            const payload = {
                model,
                prompt,
                size,
                n: 1,
                negative_prompt: negative,
                seed: flyerSeed,
                ...collectSdAdvancedSettings(),
            };

            const qrEnable = document.getElementById('sd-flyer-qr-enable');
            const qrUrl = document.getElementById('sd-flyer-qr-url');
            const qrPosition = document.getElementById('sd-flyer-qr-position');
            const qrLabel = document.getElementById('sd-flyer-qr-label');

            if (qrEnable && qrEnable.checked && qrUrl && qrUrl.value.trim()) {
                payload.qr_url = qrUrl.value.trim();
                payload.qr_position = qrPosition ? qrPosition.value : 'auto';
                payload.qr_label = qrLabel ? qrLabel.value.trim() : 'SCAN ME';
            }

            flyerStatus.textContent = '🚀 Generating flyer graphic with QR Code embedding...';
            flyerGenBtn.disabled = true;
            try {
                const res = await askForPicture('/api/sd/generate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                }, flyerGenBtn);
                const data = await res.json();
                if (res.ok && data.data) {
                    data.data.forEach(item => renderSDResultCard(item, sdResults, 'flyer', { seed: flyerSeed, prompt }));
                    flyerStatus.textContent = data.qr_error
                        ? `⚠️ Flyer generated (seed ${flyerSeed}), but without its QR code: ${data.qr_error}`
                        : `✅ Flyer generated (seed ${flyerSeed}).`;
                } else {
                    flyerStatus.textContent = `❌ ${data.error || 'Flyer generation failed'}`;
                }
            } catch (e) {
                flyerStatus.textContent = `❌ ${e.message}`;
            } finally {
                flyerGenBtn.disabled = false;
            }
        });
    }

    // Photo Realism Retouch Controls
    const photoPresetSel = document.getElementById('sd-photo-preset-select');
    const photoStrengthInput = document.getElementById('sd-edit-strength');
    const photoStrengthVal = document.getElementById('sd-strength-val');
    const photoPromptInput = document.getElementById('sd-edit-prompt');
    const photoNegativeInput = document.getElementById('sd-edit-negative');
    const strengthButtons = document.querySelectorAll('.sd-strength-preset');

    const photoPresets = {
        portrait: {
            prompt: '8k RAW photo, portrait photograph of subject, detailed skin texture, natural soft studio lighting, sharp focus, 85mm lens f/1.8',
            negative: 'cgi, 3d render, illustration, smooth plastic skin, oversaturated, distorted features, overprocessed, low quality, noise',
            strength: 0.45
        },
        studio_product: {
            prompt: 'commercial studio product photo, clean directional studio lighting, sharp details, professional color grade, 4k',
            negative: 'blurry, dark, noisy, amateur photo, harsh reflections, low quality, distorted',
            strength: 0.35
        },
        outdoor_retouch: {
            prompt: 'vibrant natural outdoor photo, golden hour sunlight, sharp detail, high dynamic range, photorealistic',
            negative: 'overexposed, muddy, low contrast, heavy grain, cgi, unnatural colors',
            strength: 0.40
        },
        tone_color_grade: {
            prompt: 'cinematic photo color grading, balanced lighting, deep contrast, natural skin tones, professional photography',
            negative: 'flat color, oversaturated, washed out, noisy, artifact',
            strength: 0.30
        },
        restore_polish: {
            prompt: 'clean sharp photograph, noise reduction, crisp focus, enhanced clarity, realistic texture',
            negative: 'blurry, pixelated, artifact, low resolution, noise, distortion',
            strength: 0.25
        }
    };

    if (photoPresetSel) {
        photoPresetSel.addEventListener('change', () => {
            const p = photoPresets[photoPresetSel.value];
            if (p) {
                if (photoPromptInput) photoPromptInput.value = p.prompt;
                if (photoNegativeInput) photoNegativeInput.value = p.negative;
                setEditStrength(p.strength);
            }
        });
    }

    // Quick Inspiration Chips & Dimension Presets
    document.querySelectorAll('.sd-quick-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            const promptInput = document.getElementById('sd-gen-prompt');
            if (promptInput && chip.dataset.prompt) {
                promptInput.value = chip.dataset.prompt;
                promptInput.focus();
            }
        });
    });

    const genSizePreset = document.getElementById('sd-gen-size-preset');
    const genSizeInput = document.getElementById('sd-gen-size');
    if (genSizePreset && genSizeInput) {
        genSizePreset.addEventListener('change', () => {
            genSizeInput.value = genSizePreset.value;
        });
    }

    // Drag & Drop Photo Upload Zone
    const photoDropzone = document.getElementById('sd-photo-dropzone');
    const photoInput = document.getElementById('sd-edit-image');
    const photoEmpty = document.getElementById('sd-photo-dropzone-empty');
    const photoPreview = document.getElementById('sd-photo-dropzone-preview');
    const photoImg = document.getElementById('sd-photo-preview-img');
    const photoName = document.getElementById('sd-photo-preview-name');
    const photoRemoveBtn = document.getElementById('sd-photo-remove-btn');

    if (photoDropzone && photoInput) {
        photoDropzone.addEventListener('click', (e) => {
            if (e.target !== photoRemoveBtn) photoInput.click();
        });
        photoDropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            photoDropzone.style.borderColor = '#38bdf8';
            photoDropzone.style.background = 'rgba(56, 189, 248, 0.1)';
        });
        photoDropzone.addEventListener('dragleave', () => {
            photoDropzone.style.borderColor = 'rgba(56, 189, 248, 0.4)';
            photoDropzone.style.background = '#090d16';
        });
        photoDropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            photoDropzone.style.borderColor = 'rgba(56, 189, 248, 0.4)';
            photoDropzone.style.background = '#090d16';
            if (e.dataTransfer.files && e.dataTransfer.files.length) {
                photoInput.files = e.dataTransfer.files;
                showPhotoPreview(Array.from(e.dataTransfer.files));
            }
        });
        photoInput.addEventListener('change', () => {
            if (photoInput.files && photoInput.files.length) {
                showPhotoPreview(Array.from(photoInput.files));
            }
        });
        if (photoRemoveBtn) {
            photoRemoveBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                photoInput.value = '';
                if (photoPreview) photoPreview.classList.add('d-none');
                if (photoEmpty) photoEmpty.classList.remove('d-none');
            });
        }
    }

    let photoThumbStrip = null;
    function ensurePhotoThumbStrip() {
        if (photoThumbStrip && photoThumbStrip.isConnected) return photoThumbStrip;
        photoThumbStrip = document.getElementById('sd-photo-thumb-strip');
        if (photoThumbStrip) return photoThumbStrip;
        photoThumbStrip = document.createElement('div');
        photoThumbStrip.id = 'sd-photo-thumb-strip';
        photoThumbStrip.className = 'd-none';
        photoThumbStrip.style.cssText = 'display:none;flex-wrap:wrap;gap:0.4rem;justify-content:center;margin-top:0.6rem;';
        const zone = document.getElementById('sd-photo-dropzone');
        if (zone) zone.appendChild(photoThumbStrip);
        return photoThumbStrip;
    }

    function showPhotoPreview(fileOrFiles) {
        if (!photoImg || !photoName) return;
        const files = Array.isArray(fileOrFiles) ? fileOrFiles : (fileOrFiles ? [fileOrFiles] : []);
        if (!files.length) return;
        const info = document.getElementById('sd-photo-preview-info');
        if (files.length === 1) {
            photoName.textContent = files[0].name;
            if (info) info.textContent = 'Ready for editing';
        } else {
            photoName.textContent = `${files.length} images selected`;
            if (info) info.textContent = 'Face swap / merge / composite ready';
        }
        const reader = new FileReader();
        reader.onload = (e) => {
            photoImg.src = e.target.result;
            if (photoEmpty) photoEmpty.classList.add('d-none');
            if (photoPreview) photoPreview.classList.remove('d-none');
        };
        reader.readAsDataURL(files[0]);

        const strip = ensurePhotoThumbStrip();
        strip.innerHTML = '';
        files.forEach((f, i) => {
            const wrap = document.createElement('div');
            wrap.style.cssText = 'text-align:center;';
            const th = document.createElement('img');
            th.title = f.name;
            th.alt = f.name;
            th.style.cssText = 'width:56px;height:56px;object-fit:cover;border-radius:6px;border:1px solid var(--border-color);';
            const lbl = document.createElement('div');
            lbl.style.cssText = 'font-size:0.65rem;color:#94a3b8;max-width:56px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;';
            lbl.textContent = i === 0 ? `img ${i + 1} (base)` : `img ${i + 1}`;
            th.onload = () => URL.revokeObjectURL(th.src);
            th.src = URL.createObjectURL(f);
            wrap.appendChild(th);
            wrap.appendChild(lbl);
            strip.appendChild(wrap);
        });
        if (files.length === 1) {
            strip.classList.add('d-none');
            strip.style.display = 'none';
        } else {
            strip.classList.remove('d-none');
            strip.style.display = 'flex';
        }
    }

    function selectedRecipe() {
        return sdRecipe.recipes.find(recipe => recipe.id === sdRecipe.selected) || null;
    }

    function renderRecipeChips() {
        const box = document.getElementById('sd-recipe-chips');
        if (!box) return;
        box.innerHTML = '';
        sdRecipe.recipes.forEach(recipe => {
            const chip = document.createElement('button');
            chip.type = 'button';
            chip.dataset.recipeId = recipe.id;
            const on = recipe.id === sdRecipe.selected;
            // Mark the changes that cannot be done from one photo, so the chip
            // says so before anyone clicks it and discovers it at render time.
            const needsTwo = !!recipe.needs_reference;
            chip.textContent = recipe.label + (needsTwo ? ' · needs 2 photos' : '');
            chip.title = needsTwo
                ? (recipe.note || recipe.label) + ' - needs a second photo: the face you are copying from.'
                : (recipe.note || recipe.label);
            chip.style.cssText = 'border:1px solid ' + (on ? '#a855f7' : 'rgba(148,163,184,0.35)')
                + ';background:' + (on ? 'rgba(168,85,247,0.18)' : '#0f172a')
                + ';color:' + (on ? '#f3e8ff' : '#cbd5e1')
                + ';border-radius:16px;padding:0.3rem 0.7rem;font-size:0.75rem;cursor:pointer;';
            chip.addEventListener('click', () => {
                sdRecipe.selected = recipe.id;
                // A photo given for one change must not serve another: a face photo offered
                // as an outfit is worse than none. One that was added before any change
                // was picked, as the form asks, belongs to the change picked now.
                sdRecipe.picked = true;
                const status = document.getElementById('sd-recipe-status');
                if (status) status.textContent = '';
                const given = sdRecipe.references[0]?.role;
                if (given && recipe.expects && recipe.expects !== given) {
                    sdRecipe.references = [];
                    const input = document.getElementById('sd-recipe-reference');
                    if (input) input.value = '';
                    if (status) status.textContent = `The second photo was given as the ${given}. Add one for this change.`;
                }
                sdRecipe.references.forEach(file => { file.role = recipe.expects; });
                renderRecipeChips();
                renderRecipeThumbs();
                renderRecipePreview();
                renderRecipeButton();
            });
            box.appendChild(chip);
        });
    }

    function renderRecipePreview() {
        const box = document.getElementById('sd-recipe-preview');
        if (!box) return;
        const recipe = selectedRecipe();
        if (!recipe || !recipe.instruction) {
            box.style.display = 'none';
            return;
        }
        box.style.display = 'block';
        box.textContent = recipe.instruction;

        // The reference slot is the one thing a first-time user cannot guess, and
        // whether it is required depends on the change they just picked, not on
        // the model. "Swap the face" is meaningless with one photo, so the label
        // has to say which photo is wanted rather than leaving "optional" up
        // next to an input the button will refuse without.
        const label = document.getElementById('sd-recipe-reference-label');
        if (label && !_recipeReferenceDisabled()) {
            if (recipe.needs_reference) {
                label.textContent = '2 · The face to copy FROM (required)';
            } else if (recipe.expects === 'scene') {
                label.textContent = '2 · A photo of the place you want (optional)';
            } else {
                label.textContent = '2 · Reference photo (optional)';
            }
        }
    }

    // True when the loaded model has said it cannot read reference images at
    // all, in which case updateIdentityWorkflowVisibility owns the label.
    // A null `capabilities` means no model is loaded -- unknown, not "no" -- so
    // the label is left alone and the slot stays open.
    function _recipeReferenceDisabled() {
        const caps = sdRecipe.capabilities;
        return !!(caps && !caps.reference_images);
    }

    function recipeEntries() {
        const recipe = selectedRecipe();
        const entries = [];
        if (sdRecipe.photo) entries.push({ role: 'scene', file: sdRecipe.photo });
        sdRecipe.references.forEach((file, index) => {
            const role = index === 0 && recipe && recipe.expects ? recipe.expects : 'style';
            entries.push({ role, file });
        });
        return entries;
    }

    function renderRecipeThumbs() {
        const list = document.getElementById('sd-recipe-thumbs');
        if (!list) return;
        list.innerHTML = '';
        const entries = recipeEntries();
        entries.forEach((entry, index) => {
            const card = document.createElement('div');
            card.style.cssText = 'display:flex;align-items:center;gap:0.4rem;padding:0.3rem 0.45rem;'
                + 'border:1px solid rgba(192,132,252,0.25);border-radius:6px;background:#0f172a;';
            const image = document.createElement('img');
            const url = URL.createObjectURL(entry.file);
            image.src = url;
            image.alt = entry.file.name;
            image.style.cssText = 'width:42px;height:42px;object-fit:cover;border-radius:4px;';
            image.onload = () => URL.revokeObjectURL(url);
            const label = document.createElement('span');
            const caption = index === 0 ? 'the photo to edit' : entry.role + ' reference';
            label.style.cssText = 'font-size:0.68rem;color:#cbd5e1;max-width:150px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;';
            label.textContent = caption;
            label.title = entry.file.name;
            const remove = document.createElement('button');
            remove.type = 'button';
            remove.textContent = '×';
            remove.title = 'Remove ' + caption;
            remove.style.cssText = 'border:0;background:transparent;color:#94a3b8;cursor:pointer;font-size:1rem;';
            remove.addEventListener('click', () => {
                if (index === 0) {
                    sdRecipe.photo = null;
                    const input = document.getElementById('sd-recipe-photo');
                    if (input) input.value = '';
                } else {
                    sdRecipe.references.splice(index - 1, 1);
                }
                renderRecipeThumbs();
                renderRecipeButton();
            });
            card.append(image, label, remove);
            list.appendChild(card);
        });
        renderRecipeButton();
    }

    function renderRecipeButton() {
        const btn = document.getElementById('sd-recipe-btn');
        if (!btn) return;
        const recipe = selectedRecipe();
        const photo = !!sdRecipe.photo;
        if (!recipe) {
            btn.disabled = true;
            btn.textContent = 'Pick what to change';
            return;
        }
        if (!photo) {
            btn.disabled = true;
            btn.textContent = `Add the photo to edit`;
            return;
        }
        // A face swap is the one change that cannot be described in words: it
        // needs the face you are copying FROM. The proxy refuses it for the same
        // reason, but refusing after the upload wastes the user's time, so the
        // button says so here first.
        if (recipe.needs_reference && !sdRecipe.references.length) {
            btn.disabled = true;
            btn.textContent = 'Add the face to copy from';
            return;
        }
        btn.disabled = false;
        btn.textContent = recipe.label;
    }

    function clearRecipe() {
        sdRecipe.photo = null;
        sdRecipe.references = [];
        ['sd-recipe-photo', 'sd-recipe-reference'].forEach(id => {
            const input = document.getElementById(id);
            if (input) input.value = '';
        });
        const prompt = document.getElementById('sd-recipe-prompt');
        if (prompt) prompt.value = '';
        renderRecipeThumbs();
    }

    async function loadRecipeCatalogue(modelName) {
        const model = String(modelName || '').trim();
        try {
            const url = model ? `/api/sd/edit-recipes?model=${encodeURIComponent(model)}` : '/api/sd/edit-recipes';
            const res = await fetch(url);
            const data = await res.json();
            // A slower answer for the list without a model, or for the model chosen before, is out of date.
            if ((sdRecipe.capabilitiesFor || '') !== model) return;
            if (!res.ok) {
                const status = document.getElementById('sd-recipe-status');
                if (status) status.textContent = data.error || 'Could not load the list of edits.';
                return;
            }
            sdRecipe.recipes = Array.isArray(data.recipes) ? data.recipes : [];
            sdRecipe.capabilities = data.capabilities || null;
            if (sdRecipe.selected && !sdRecipe.recipes.some(r => r.id === sdRecipe.selected)) {
                sdRecipe.selected = sdRecipe.recipes.length ? sdRecipe.recipes[0].id : '';
            }
            if (!sdRecipe.selected && sdRecipe.recipes.length) sdRecipe.selected = sdRecipe.recipes[0].id;
            renderRecipeChips();
            renderRecipeThumbs();
            renderRecipePreview();
            updateIdentityWorkflowVisibility(document.getElementById('sd-model-select')?.value || '');
        } catch (e) {
            const status = document.getElementById('sd-recipe-status');
            if (status) status.textContent = 'Could not load the list of edits: ' + e.message;
        }
    }

    const recipePhotoInput = document.getElementById('sd-recipe-photo');
    if (recipePhotoInput) {
        recipePhotoInput.addEventListener('change', () => {
            const file = Array.from(recipePhotoInput.files || []).find(f => f.type.startsWith('image/'));
            sdRecipe.photo = file || null;
            renderRecipeThumbs();
        });
    }
    const recipeRefInput = document.getElementById('sd-recipe-reference');
    if (recipeRefInput) {
        recipeRefInput.addEventListener('change', () => {
            const caps = sdRecipe.capabilities;
            // "Not known yet" is not "zero". A cap of 0 while the catalogue is
            // still loading silently discarded every reference, which made the
            // one change that always needs two photos impossible to submit.
            // Only cap once the server has actually said what it can read; until
            // then take what was given and let the proxy refuse honestly.
            const limit = caps
                ? (caps.reference_images ? caps.max_reference_images : 0)
                : null;
            const files = Array.from(recipeRefInput.files || []).filter(f => f.type.startsWith('image/'));
            const kept = limit == null ? files : files.slice(0, limit);
            sdRecipe.references = kept;
            kept.forEach(file => { file.role = sdRecipe.picked ? selectedRecipe()?.expects : undefined; });
            const status = document.getElementById('sd-recipe-status');
            if (status && kept.length < files.length) {
                status.textContent = limit
                    ? `This model reads ${limit} reference photo${limit === 1 ? '' : 's'}; the rest were dropped.`
                    : 'This model reads one image at a time - describe the change in words instead.';
            }
            renderRecipeThumbs();
        });
    }
    const clearRecipeBtn = document.getElementById('sd-recipe-clear-btn');
    if (clearRecipeBtn) clearRecipeBtn.addEventListener('click', clearRecipe);
    const recipePromptInput = document.getElementById('sd-recipe-prompt');
    if (recipePromptInput) {
        recipePromptInput.addEventListener('input', () => {
            const status = document.getElementById('sd-recipe-status');
            if (status && status.dataset.role === 'refs') status.textContent = '';
        });
    }
    loadRecipeCatalogue('');

    /** Downscale oversized JPEG/PNG sources in-browser so multi-image edits
     *  do not push multi-MB camera files through the proxy onto 8GB VRAM. */
    function downscaleEditFile(file, maxEdge = 1024) {
        return new Promise((resolve) => {
            if (!file || !file.type.startsWith('image/')) {
                resolve(file);
                return;
            }
            const url = URL.createObjectURL(file);
            const img = new Image();
            img.onload = () => {
                const scale = Math.min(1, maxEdge / Math.max(img.width, img.height));
                URL.revokeObjectURL(url);
                if (scale >= 1 && file.size <= 2 * 1024 * 1024) {
                    resolve(file);
                    return;
                }
                const w = Math.max(1, Math.round(img.width * scale));
                const h = Math.max(1, Math.round(img.height * scale));
                const canvas = document.createElement('canvas');
                canvas.width = w;
                canvas.height = h;
                canvas.getContext('2d').drawImage(img, 0, 0, w, h);
                const sourceType = file.type.toLowerCase();
                const outputType = sourceType === 'image/jpeg' || sourceType === 'image/jpg' ? 'image/jpeg' : 'image/png';
                const extension = outputType === 'image/jpeg' ? 'jpg' : 'png';
                canvas.toBlob((blob) => {
                    if (!blob || (blob.size >= file.size && scale >= 1)) {
                        resolve(file);
                        return;
                    }
                    const name = file.name.replace(/\.(png|jpe?g|webp)$/i, '') + '.' + extension;
                    resolve(new File([blob], name, { type: outputType, lastModified: Date.now() }));
                }, outputType, outputType === 'image/jpeg' ? 0.92 : undefined);
            };
            img.onerror = () => {
                URL.revokeObjectURL(url);
                resolve(file);
            };
            img.src = url;
        });
    }

    const strengthGuide = document.getElementById('sd-strength-guide');

    // 'auto' leaves the choice to the server: an instruction model draws the edit new.
    // Any number starts from the photo itself, which suits light retouching only.
    function setEditStrength(value) {
        const auto = value === 'auto' || value === undefined || value === null;
        const v = auto ? 1 : parseFloat(value);
        if (photoStrengthInput) {
            photoStrengthInput.dataset.auto = auto ? '1' : '';
            photoStrengthInput.value = v;
        }
        if (photoStrengthVal) photoStrengthVal.textContent = auto ? 'Automatic' : `${Math.round(v * 100)} %`;
        if (strengthGuide) {
            strengthGuide.textContent = auto ? 'Does what you ask and keeps the rest'
                : v <= 0.35 ? 'Touches up skin, colour and sharpness only'
                : v <= 0.75 ? 'Small changes; big ones may be ignored'
                : 'Free to change light, place and faces';
        }
        strengthButtons.forEach(b => b.classList.toggle('active',
            auto ? b.dataset.strength === 'auto' : parseFloat(b.dataset.strength) === v));
    }
    setEditStrength('auto');

    if (photoStrengthInput) {
        photoStrengthInput.addEventListener('input', () => setEditStrength(photoStrengthInput.value));
    }
    strengthButtons.forEach(btn => btn.addEventListener('click', () => setEditStrength(btn.dataset.strength)));

    // Interactive Canvas Text & Typography Studio Engine
    const canvasElem = document.getElementById('sd-text-canvas');
    const canvasHint = document.getElementById('sd-canvas-empty-hint');
    const canvasUpload = document.getElementById('sd-canvas-upload');
    const canvasUploadTriggerBtn = document.getElementById('sd-canvas-upload-trigger-btn');
    const canvasText1 = document.getElementById('sd-canvas-text1');
    const canvasFont1 = document.getElementById('sd-canvas-font1');
    const canvasColor1 = document.getElementById('sd-canvas-color1');
    const canvasText2 = document.getElementById('sd-canvas-text2');
    const canvasText3 = document.getElementById('sd-canvas-text3');
    const canvasBadgeBg = document.getElementById('sd-canvas-badge-bg');
    const canvasLayout = document.getElementById('sd-canvas-layout');
    const canvasExportBtn = document.getElementById('sd-canvas-export-btn');

    let currentCanvasImage = null;

    if (canvasUploadTriggerBtn && canvasUpload) {
        canvasUploadTriggerBtn.addEventListener('click', () => canvasUpload.click());
    }

    if (canvasUpload) {
        canvasUpload.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                const reader = new FileReader();
                reader.onload = (ev) => {
                    const img = new Image();
                    img.onload = () => {
                        currentCanvasImage = img;
                        renderCanvasTextOverlay();
                        switchSDMode('canvas');
                    };
                    img.src = ev.target.result;
                };
                reader.readAsDataURL(e.target.files[0]);
            }
        });
    }

    // Round-trip a generated image straight back into the Photo Editor so a
    // result can be refined without a download/re-upload detour.
    function sendB64ToPhotoEditor(b64Data, sourcePrompt, outputFormat = 'png') {
        const bin = atob(b64Data);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const normalizedFormat = String(outputFormat || 'png').toLowerCase();
        const mimeType = normalizedFormat === 'jpg' || normalizedFormat === 'jpeg'
            ? 'image/jpeg'
            : normalizedFormat === 'webp' ? 'image/webp' : 'image/png';
        const extension = mimeType === 'image/jpeg' ? 'jpg' : mimeType === 'image/webp' ? 'webp' : 'png';
        const file = new File([bytes], `render_${Date.now()}.${extension}`, { type: mimeType });

        const photoInput = document.getElementById('sd-edit-image');
        if (photoInput) {
            try {
                const dt = new DataTransfer();
                dt.items.add(file);
                photoInput.files = dt.files;
            } catch (e) {
                console.warn('Could not attach the rendered image to the photo editor:', e);
                showToast('This browser blocked attaching the image automatically.', 'error');
                return;
            }
        }
        showPhotoPreview(file);

        // Carry the prompt across so the refine pass starts from what made the image.
        const photoPrompt = document.getElementById('sd-edit-prompt');
        if (photoPrompt && sourcePrompt && !photoPrompt.value.trim()) {
            photoPrompt.value = sourcePrompt;
            const presetSel = document.getElementById('sd-photo-preset-select');
            if (presetSel && Array.from(presetSel.options).some(o => o.value === 'custom')) presetSel.value = 'custom';
        }
        switchSDMode('photo');
        showToast('Image sent to the Photo Editor.', 'success');
    }

    function loadB64IntoCanvas(b64Data) {
        const img = new Image();
        img.onload = () => {
            currentCanvasImage = img;
            renderCanvasTextOverlay();
            switchSDMode('canvas');
        };
        img.src = 'data:image/png;base64,' + b64Data;
    }

    // The text in lines that fit the width, as large as `size` where possible.
    function fitCanvasText(ctx, text, font, size, maxWidth, maxLines) {
        for (;; size = Math.floor(size * 0.94)) {
            ctx.font = font(size);
            const lines = [];
            let line = '';
            text.split(/\s+/).forEach(word => {
                const longer = line ? `${line} ${word}` : word;
                if (line && ctx.measureText(longer).width > maxWidth) {
                    lines.push(line);
                    line = word;
                } else {
                    line = longer;
                }
            });
            lines.push(line);
            const fits = lines.length <= maxLines && lines.every(l => ctx.measureText(l).width <= maxWidth);
            if (fits || size <= 10) return { lines, size };
        }
    }

    function renderCanvasTextOverlay() {
        if (!canvasElem) return;
        const ctx = canvasElem.getContext('2d');
        if (!currentCanvasImage) {
            if (canvasHint) canvasHint.style.display = 'block';
            canvasElem.style.display = 'none';
            return;
        }

        if (canvasHint) canvasHint.style.display = 'none';
        canvasElem.style.display = 'block';

        canvasElem.width = currentCanvasImage.width || 1024;
        canvasElem.height = currentCanvasImage.height || 1024;

        ctx.clearRect(0, 0, canvasElem.width, canvasElem.height);
        ctx.drawImage(currentCanvasImage, 0, 0, canvasElem.width, canvasElem.height);

        const w = canvasElem.width;
        const h = canvasElem.height;

        const t1 = canvasText1 ? canvasText1.value.trim() : '';
        const t2 = canvasText2 ? canvasText2.value.trim() : '';
        const t3 = canvasText3 ? canvasText3.value.trim() : '';
        const font1 = canvasFont1 ? canvasFont1.value : 'Impact, sans-serif';
        const color1 = canvasColor1 ? canvasColor1.value : '#ffffff';
        const badgeBg = canvasBadgeBg ? canvasBadgeBg.value : '#3b82f6';
        const layout = canvasLayout ? canvasLayout.value : 'top';

        let startY = h * 0.15;
        if (layout === 'center') startY = h * 0.40;
        else if (layout === 'bottom') startY = h * 0.72;

        ctx.textAlign = 'center';
        ctx.shadowColor = 'rgba(0, 0, 0, 0.85)';
        ctx.shadowBlur = 12;
        ctx.shadowOffsetX = 2;
        ctx.shadowOffsetY = 4;

        // Headline
        if (t1) {
            const { lines, size } = fitCanvasText(ctx, t1, s => `900 ${s}px ${font1}`, Math.round(w * 0.085), w * 0.9, 2);
            ctx.fillStyle = color1;
            lines.forEach(line => {
                ctx.fillText(line, w / 2, startY);
                startY += size * 1.15;
            });
        }

        // Subtitle
        if (t2) {
            const { lines, size } = fitCanvasText(ctx, t2, s => `600 ${s}px system-ui, sans-serif`, Math.round(w * 0.038), w * 0.88, 2);
            ctx.fillStyle = '#e2e8f0';
            lines.forEach(line => {
                ctx.fillText(line, w / 2, startY);
                startY += size * 1.3;
            });
            startY += size * 0.4;
        }

        // Badge Tag (Pill)
        if (t3) {
            const { size: size3 } = fitCanvasText(ctx, t3, s => `700 ${s}px system-ui, sans-serif`, Math.round(w * 0.032), w * 0.8, 1);
            const textMetrics = ctx.measureText(t3);
            const padX = size3 * 1.2;
            const padY = size3 * 0.5;
            const bw = textMetrics.width + padX * 2;
            const bh = size3 + padY * 2;
            const bx = (w - bw) / 2;
            const by = Math.min(startY - size3 * 0.4, h - bh - size3 * 0.5);

            ctx.shadowColor = 'transparent';
            ctx.fillStyle = badgeBg;
            ctx.beginPath();
            if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, bh / 2);
            else ctx.rect(bx, by, bw, bh);
            ctx.fill();

            ctx.shadowColor = 'rgba(0,0,0,0.5)';
            ctx.shadowBlur = 4;
            ctx.fillStyle = '#ffffff';
            ctx.fillText(t3, w / 2, by + bh / 2 + size3 * 0.35);
        }
    }

    [canvasText1, canvasFont1, canvasColor1, canvasText2, canvasText3, canvasBadgeBg, canvasLayout].forEach(el => {
        if (el) el.addEventListener('input', renderCanvasTextOverlay);
    });

    if (canvasExportBtn) {
        canvasExportBtn.addEventListener('click', () => {
            if (!canvasElem || !currentCanvasImage) return;
            const link = document.createElement('a');
            link.download = 'flyer_graphic_export.png';
            link.href = canvasElem.toDataURL('image/png');
            document.body.appendChild(link);
            link.click();
            link.remove();
        });
    }

    const sdRecipeBtn = document.getElementById('sd-recipe-btn');
    const sdRecipeStatus = document.getElementById('sd-recipe-status');
    if (sdRecipeBtn) {
        sdRecipeBtn.addEventListener('click', async () => {
            const model = document.getElementById('sd-model-select').value;
            const recipe = selectedRecipe();
            // The gate is the photo and the chosen change, never a model name:
            // whether references can be used is the proxy's business, and it says
            // so in a sentence a person can act on.
            if (!recipe) {
                if (sdRecipeStatus) sdRecipeStatus.textContent = 'Pick what to change.';
                return;
            }
            if (!sdRecipe.photo) {
                if (sdRecipeStatus) sdRecipeStatus.textContent = 'Add the photo to edit.';
                return;
            }
            // The button is already disabled in this state; this is here so the
            // reason survives a keyboard activation or a stale disabled flag
            // rather than the request going out and coming back refused.
            if (recipe.needs_reference && !sdRecipe.references.length) {
                if (sdRecipeStatus) sdRecipeStatus.textContent = recipe.label
                    + ' needs two people: the photo you are editing, and a photo of the face you are copying from.';
                return;
            }
            const size = document.getElementById('sd-recipe-size').value.trim() || 'auto';
            const instruction = document.getElementById('sd-recipe-prompt').value.trim();
            const seed = resolveSdSeed(document.getElementById('sd-recipe-seed').value);
            const entries = recipeEntries();
            const fd = new FormData();
            fd.append('model', model);
            fd.append('preset', recipe.id);
            // Roles are positional and one per image; the first is always the
            // photo being edited. The proxy refuses a mismatch by count, so this
            // must stay in lockstep with recipeEntries().
            fd.append('reference_roles', JSON.stringify(entries.map(entry => entry.role)));
            fd.append('prompt', instruction);
            fd.append('size', size);
            fd.append('n', '1');
            fd.append('seed', String(seed));
            fd.append('output_format', 'png');
            Object.entries(globalThis.sdLoras?.fields() || {}).forEach(([k, v]) => fd.append(k, v));
            sdRecipeBtn.disabled = true;
            let progressTimer = null;
            const progressStart = Date.now();
            try {
                if (sdRecipeStatus) sdRecipeStatus.textContent = 'Preparing your photo and references...';
                const prepared = await Promise.all(entries.map(entry => downscaleEditFile(entry.file, 1024)));
                prepared.forEach((file, index) => fd.append(`image__${entries[index].role}`, file));
                if (sdRecipeStatus) sdRecipeStatus.textContent = `${recipe.label} - rendering…`;
                progressTimer = setInterval(() => {
                    const seconds = Math.round((Date.now() - progressStart) / 1000);
                    if (sdRecipeStatus) sdRecipeStatus.textContent = `${recipe.label} - rendering… ${seconds}s`;
                }, 1000);
                const res = await askForPicture('/api/sd/edit', { method: 'POST', body: fd }, sdRecipeBtn);
                const data = await res.json();
                if (!res.ok || !data.data) {
                    throw new Error(data.error || data.detail || `${recipe.label} failed`);
                }
                const responseSeed = data.seed ?? seed;
                data.data.forEach(item => renderSDResultCard(item, sdResults, 'recipe', {
                    prompt: data.effective_prompt || instruction,
                    seed: responseSeed,
                    outputFormat: data.output_format || 'png',
                    reuseTarget: 'recipe',
                }));
                if (sdRecipeStatus) sdRecipeStatus.textContent = `Completed with seed ${responseSeed}.`;
            } catch (e) {
                if (sdRecipeStatus) sdRecipeStatus.textContent = `${e.message}. Your photo and references are kept - press the button again to retry.`;
            } finally {
                if (progressTimer) clearInterval(progressTimer);
                renderRecipeButton();
            }
        });
    }

    if (sdEditBtn) {
        sdEditBtn.addEventListener('click', async () => {
            const model = document.getElementById('sd-model-select').value;
            const fileInput = document.getElementById('sd-edit-image');
            const prompt = document.getElementById('sd-edit-prompt').value.trim();
            const size = document.getElementById('sd-edit-size').value.trim();
            const n = document.getElementById('sd-edit-n').value;
            const strength = document.getElementById('sd-edit-strength');
            const negative = document.getElementById('sd-edit-negative').value.trim();
            const steps = document.getElementById('sd-edit-steps');
            const files = Array.from((fileInput && fileInput.files) || []);
            if (!model) { sdEditStatus.textContent = 'Load an image model first.'; return; }
            if (files.length === 0) { sdEditStatus.textContent = 'Choose at least one source image.'; return; }
            if (files.length > 4) { sdEditStatus.textContent = 'Maximum 4 source images.'; return; }
            if (!prompt) { sdEditStatus.textContent = 'Enter an edit prompt.'; return; }

            // Send the edit controls as plain form fields: the proxy folds them into
            // the native <sd_cpp_extra_args> block sd-server reads. Hand-building
            // that JSON here used to break on a quote or newline in the prompt.
            // Multi-image uses image[] (sd-server preferred field); single uses image.
            const fd = new FormData();
            fd.append('model', model);
            // A quick action with its own recipe (face swap) runs that recipe; words
            // typed after its text go along as an extra wish.
            const { quickPreset, quickText } = document.getElementById('sd-edit-prompt').dataset;
            const byRecipe = !!quickPreset && files.length > 1 && prompt.startsWith(quickText);
            if (byRecipe) fd.append('preset', quickPreset);
            fd.append('prompt', byRecipe ? prompt.slice(quickText.length).trim() : prompt);
            fd.append('size', size);
            fd.append('n', n);
            if (strength && !strength.dataset.auto) fd.append('strength', strength.value);
            const stepVal = steps ? parseInt(steps.value, 10) : 0;
            if (stepVal > 0) fd.append('steps', String(stepVal));
            if (negative) fd.append('negative_prompt', negative);
            Object.entries(collectSdAdvancedSettings()).forEach(([k, v]) => fd.append(k, String(v)));
            sdEditBtn.disabled = true;
            let progressTimer = null;
            let progressStart = 0;
            try {
                sdEditStatus.textContent = files.length > 1
                    ? `Preparing ${files.length} images (downscaling if needed)...`
                    : 'Preparing image...';
                const prepared = await Promise.all(files.map(f => downscaleEditFile(f, 1024)));
                if (prepared.length === 1) {
                    fd.append('image', prepared[0]);
                } else {
                    prepared.forEach(f => fd.append('image[]', f));
                }

                progressStart = Date.now();
                progressTimer = setInterval(() => {
                    const secs = Math.round((Date.now() - progressStart) / 1000);
                    sdEditStatus.textContent = prepared.length > 1
                        ? `⚙ Editing ${prepared.length} images… ${secs}s (multi-image can take a few minutes)`
                        : `⚙ Editing… ${secs}s (can take a few minutes)`;
                }, 1000);
                sdEditStatus.textContent = prepared.length > 1
                    ? `Editing ${prepared.length} images…`
                    : 'Editing image…';

                const res = await askForPicture('/api/sd/edit', { method: 'POST', body: fd }, sdEditBtn);
                const data = await res.json();
                if (res.ok && data.data) {
                    data.data.forEach(item => renderSDResultCard(item, sdResults, 'photo_edit', { prompt }));
                    const secs = Math.round((Date.now() - progressStart) / 1000);
                    sdEditStatus.textContent = `✅ Edited ${data.data.length} image(s) in ${secs}s.`;
                } else {
                    sdEditStatus.textContent = `❌ ${data.error || data.detail || 'Edit failed'}`;
                }
            } catch (e) {
                sdEditStatus.textContent = `❌ ${e.message}`;
            } finally {
                if (progressTimer) clearInterval(progressTimer);
                sdEditBtn.disabled = false;
            }
        });
    }

    document.querySelectorAll('.sd-edit-quick').forEach(btn => {
        btn.addEventListener('click', () => {
            const promptEl = document.getElementById('sd-edit-prompt');
            if (promptEl && btn.dataset.prompt) {
                promptEl.value = btn.dataset.prompt;
                promptEl.dataset.quickPreset = btn.dataset.preset || '';
                promptEl.dataset.quickText = btn.dataset.prompt;
            }
            const fileInput = document.getElementById('sd-edit-image');
            const count = (fileInput && fileInput.files) ? fileInput.files.length : 0;
            const status = document.getElementById('sd-edit-status');
            if (status) {
                if (count < 2) {
                    status.textContent = 'Add 2+ source images below for this action.';
                } else {
                    status.textContent = `Ready - ${count} images queued.`;
                }
            }
        });
    });

    if (sdGenBtn) {
        sdGenBtn.addEventListener('click', async () => {
            const model = document.getElementById('sd-model-select').value;
            const prompt = document.getElementById('sd-gen-prompt').value.trim();
            const size = document.getElementById('sd-gen-size').value.trim();
            const n = document.getElementById('sd-gen-n').value;
            const negative = document.getElementById('sd-gen-negative').value.trim();
            const steps = document.getElementById('sd-gen-steps').value;
            const guidance = document.getElementById('sd-gen-guidance').value;
            if (!model) { sdGenStatus.textContent = 'Load an image model first.'; return; }
            if (!prompt) { sdGenStatus.textContent = 'Enter a prompt.'; return; }
            const seed = resolveSdSeed(document.getElementById('sd-gen-seed').value);

            const payload = {
                model,
                prompt,
                size,
                n: parseInt(n, 10) || 1,
                seed,
                ...collectSdAdvancedSettings(),
            };
            if (negative) payload.negative_prompt = negative;
            if (steps && parseInt(steps, 10) > 0) payload.steps = parseInt(steps, 10);
            if (guidance && parseFloat(guidance) > 0) payload.guidance = parseFloat(guidance);

            sdGenStatus.textContent = 'Generating image (this can take a while)...';
            sdGenBtn.disabled = true;
            try {
                const res = await askForPicture('/api/sd/generate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                }, sdGenBtn);
                const data = await res.json();
                if (res.ok && data.data) {
                    data.data.forEach(item => renderSDResultCard(item, sdResults, 'generation', { seed, prompt }));
                    sdGenStatus.textContent = `✅ Generated ${data.data.length} image(s) with seed ${seed}.`;
                } else {
                    sdGenStatus.textContent = `❌ ${data.error || 'Generation failed'}`;
                }
            } catch (e) {
                sdGenStatus.textContent = `❌ ${e.message}`;
            } finally {
                sdGenBtn.disabled = false;
            }
        });
    }


    let docsMenuSetup = false;
    function setupDocsMenuHandlers() {
        if (docsMenuSetup) return;
        docsMenuSetup = true;

        const activateDocItem = (item) => {
            document.querySelectorAll('.doc-menu-item').forEach(mi => {
                mi.classList.remove('active');
                mi.style.borderColor = 'var(--border-color)';
                mi.setAttribute('aria-current', 'false');
            });
            item.classList.add('active');
            item.style.borderColor = 'var(--color-primary)';
            item.setAttribute('aria-current', 'true');

            document.querySelectorAll('.doc-detail-pane').forEach(pane => {
                pane.classList.add('d-none');
            });
            const targetId = item.getAttribute('data-target');
            const targetPane = document.getElementById(targetId);
            if (targetPane) {
                targetPane.classList.remove('d-none');
                if (typeof targetPane.scrollIntoView === 'function' && window.matchMedia && window.matchMedia('(max-width: 900px)').matches) {
                    targetPane.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
            }
        };

        document.querySelectorAll('.doc-menu-item').forEach(item => {
            item.setAttribute('tabindex', '0');
            item.setAttribute('role', 'button');
            item.addEventListener('click', () => activateDocItem(item));
            item.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    activateDocItem(item);
                }
            });
        });
    }

    // Setup Charts
    function initCharts() {
        const ctxTps = document.getElementById('tps-chart').getContext('2d');
        const ctxTtft = document.getElementById('ttft-chart').getContext('2d');
        const ctxCategory = document.getElementById('category-chart').getContext('2d');
        
        const ctxSharedLatency = document.getElementById('shared-latency-chart').getContext('2d');
        const ctxSharedAst = document.getElementById('shared-ast-chart').getContext('2d');
        
        const ctxMemoryCreep = document.getElementById('memory-creep-chart').getContext('2d');

        // Common Chart.js styling overrides
        Chart.defaults.color = '#94a3b8';
        Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.06)';
        Chart.defaults.font.family = "'Inter', sans-serif";

        const perModelTooltip = {
            callbacks: {
                title: function(context) {
                    // For per-model datasets, show the original full model name
                    return context[0].dataset.originalLabel || context[0].dataset.label || '';
                },
                label: function(context) {
                    return ` ${context.parsed.y}`;
                }
            }
        };

        tpsChart = new Chart(ctxTps, {
            type: 'bar',
            data: {
                labels: [''],
                datasets: []
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { 
                    legend: { 
                        display: true,
                        position: 'top',
                        labels: { boxWidth: 10, padding: 8, font: { size: 11 } }
                    },
                    tooltip: perModelTooltip
                },
                scales: {
                    x: { ticks: { display: false }, grid: { display: false } },
                    y: { beginAtZero: true, title: { display: true, text: 'Tokens/s' } }
                }
            }
        });

        ttftChart = new Chart(ctxTtft, {
            type: 'bar',
            data: {
                labels: [''],
                datasets: []
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { 
                    legend: { 
                        display: true,
                        position: 'top',
                        labels: { boxWidth: 10, padding: 8, font: { size: 11 } }
                    },
                    tooltip: perModelTooltip
                },
                scales: {
                    x: { ticks: { display: false }, grid: { display: false } },
                    y: { beginAtZero: true, title: { display: true, text: 'Time (ms)' } }
                }
            }
        });

        categoryChart = new Chart(ctxCategory, {
            type: 'bar',
            data: {
                labels: ['Coding', 'Reasoning', 'Instruction', 'Creative', 'Home Automation'],
                datasets: []
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'top', labels: { boxWidth: 12, padding: 10 } },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                let label = context.dataset.originalLabel || context.dataset.label || '';
                                if (label) {
                                    label += ': ';
                                }
                                if (context.parsed.y !== null) {
                                    label += context.parsed.y + '%';
                                }
                                return label;
                            }
                        }
                    }
                },
                scales: { y: { beginAtZero: true, max: 100, title: { display: true, text: 'Success Rate (%)' } } }
            }
        });

        // SharedLLM latency comparison chart - uses legend instead of X-axis labels
        // to avoid diagonal/overflowing model name text on the axis
        sharedLatencyChart = new Chart(ctxSharedLatency, {
            type: 'bar',
            data: {
                labels: [],
                datasets: [
                    { label: 'FastPath (Intent)', data: [], backgroundColor: 'rgba(139, 92, 246, 0.7)', borderRadius: 4 },
                    { label: 'Librarian (Tools)', data: [], backgroundColor: 'rgba(6, 182, 212, 0.7)', borderRadius: 4 },
                    { label: 'Raven (Coding)', data: [], backgroundColor: 'rgba(16, 185, 129, 0.7)', borderRadius: 4 },
                    { label: 'Troubleshoot & Patch', data: [], backgroundColor: 'rgba(245, 158, 11, 0.7)', borderRadius: 4 },
                    { label: 'Media & Docs', data: [], backgroundColor: 'rgba(236, 72, 153, 0.7)', borderRadius: 4 },
                    { label: 'Composite Chaining', data: [], backgroundColor: 'rgba(59, 130, 246, 0.7)', borderRadius: 4 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { 
                    legend: { position: 'top', labels: { boxWidth: 12, padding: 8 } },
                    tooltip: {
                        callbacks: {
                            title: function(context) {
                                const index = context[0].dataIndex;
                                const originalLabels = context[0].chart.data.originalLabels;
                                return (originalLabels && originalLabels[index]) ? originalLabels[index] : context[0].label;
                            },
                            label: function(context) {
                                let label = context.dataset.label || '';
                                if (label) label += ': ';
                                if (context.parsed.y !== null) label += context.parsed.y.toFixed(2) + 's';
                                return label;
                            }
                        }
                    }
                },
                scales: {
                    // Hide X labels - models are in the tooltip title and legend
                    x: {
                        ticks: { display: false },
                        grid: { display: false }
                    },
                    y: { beginAtZero: true, title: { display: true, text: 'Latency (seconds)' } }
                }
            }
        });

        // SharedLLM AST Compliance & Execution Breakdown chart
        sharedAstChart = new Chart(ctxSharedAst, {
            type: 'bar',
            data: {
                labels: ['Syntax / Parsing', 'Schema / Structure', 'Contracts / Logic', 'Overall Pass Rate'],
                datasets: []
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: 'top', labels: { boxWidth: 12, padding: 8 } } },
                scales: { y: { beginAtZero: true, max: 100, title: { display: true, text: 'Pass Rate (%)' } } }
            }
        });

        // Memory Creep and OOM monitoring line chart
        memoryCreepChart = new Chart(ctxMemoryCreep, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'System RAM (%)',
                        data: [],
                        borderColor: '#06b6d4',
                        backgroundColor: 'rgba(6, 182, 212, 0.05)',
                        borderWidth: 2,
                        tension: 0.2,
                        fill: true
                    },
                    {
                        label: 'GPU VRAM (%)',
                        data: [],
                        borderColor: '#10b981',
                        backgroundColor: 'rgba(16, 185, 129, 0.05)',
                        borderWidth: 2,
                        tension: 0.2,
                        fill: true
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'top', labels: { boxWidth: 12 } }
                },
                scales: {
                    x: {
                        grid: { display: false },
                        title: { display: true, text: 'Time' },
                        ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 8 }
                    },
                    y: {
                        beginAtZero: true,
                        max: 100,
                        title: { display: true, text: 'Memory Usage (%)' }
                    }
                }
            }
        });

        // Adapt Chart.js legends for narrow mobile viewports so legends don't crush bars
        const applyResponsiveCharts = () => {
            const narrow = !!(window.matchMedia && window.matchMedia('(max-width: 640px)').matches);
            const charts = [tpsChart, ttftChart, categoryChart, sharedLatencyChart, sharedAstChart];
            charts.forEach(ch => {
                if (!ch || !ch.options || !ch.options.plugins || !ch.options.plugins.legend) return;
                ch.options.plugins.legend.position = narrow ? 'bottom' : 'top';
                ch.options.plugins.legend.labels = {
                    ...(ch.options.plugins.legend.labels || {}),
                    boxWidth: narrow ? 8 : 11,
                    padding: narrow ? 6 : 9,
                    font: { size: narrow ? 10 : 11 },
                };
                ch.update('none');
            });
        };
        applyResponsiveCharts();
        if (window.matchMedia) {
            const chartMq = window.matchMedia('(max-width: 640px)');
            if (chartMq.addEventListener) chartMq.addEventListener('change', applyResponsiveCharts);
        }
    }

    // Modal Control - supports thinking models with <think>...</think> blocks
    const modalThinking = document.getElementById('modal-thinking');
    const modalThinkingSection = document.getElementById('modal-thinking-section');

    function openModal(prompt, rawResponse, thinking) {
        modalPrompt.textContent = prompt || 'No prompt recorded.';

        // Parse out <think>...</think> block if present, or use separate thinking field
        // (when --reasoning-format deepseek routes thoughts to message.thinking).
        let thinkingContent = '';
        let actualResponse = '';
        let thinkingBlockFound = false;

        if (thinking) {
            thinkingContent = String(thinking).trim();
            thinkingBlockFound = !!thinkingContent;
            actualResponse = rawResponse ? String(rawResponse).trim() : '';
        } else if (rawResponse) {
            try {
                const thinkMatch = rawResponse.match(/<think>([\s\S]*?)<\/think>/i);
                if (thinkMatch) {
                    thinkingBlockFound = true;
                    thinkingContent = thinkMatch[1].trim();
                    const remainingContent = rawResponse.replace(/<think>[\s\S]*?<\/think>/i, '');
                    actualResponse = remainingContent.trim();
                } else {
                    actualResponse = rawResponse.trim();
                }
            } catch (error) {
                actualResponse = rawResponse ? rawResponse.trim() : '';
                console.warn('Error parsing thinking block:', error);
            }
        }

        if (thinkingBlockFound) {
            modalThinking.textContent = thinkingContent || '(empty thinking block)';
            modalThinkingSection.style.display = '';
        } else {
            modalThinkingSection.style.display = 'none';
        }

        modalResponse.textContent = actualResponse || '(No response content.)';
        modalOverlay.classList.add('open');
    }

    function closeModal() {
        modalOverlay.classList.remove('open');
    }

    modalClose.addEventListener('click', closeModal);
    modalOverlay.addEventListener('click', (e) => {
        if (e.target === modalOverlay) closeModal();
    });

    // Logging helpers
    function logToTerminal(message, type = 'info', targetTerminal = 'general') {
        const timestamp = new Date().toLocaleTimeString();
        const line = document.createElement('div');
        line.className = `console-line ${type}`;
        
        const timeSpan = document.createElement('span');
        timeSpan.className = 'console-line timestamp';
        timeSpan.textContent = `[${timestamp}]`;
        
        const contentSpan = document.createElement('span');
        contentSpan.textContent = message;
        
        line.appendChild(timeSpan);
        line.appendChild(contentSpan);
        
        const term = targetTerminal === 'shared' ? sharedConsoleTerminal : consoleTerminal;
        term.appendChild(line);
        term.scrollTop = term.scrollHeight;
    }

    // Toggle Direct / Proxy Mode
    modeProxyBtn.addEventListener('click', () => {
        benchmarkMode = 'proxy';
        modeProxyBtn.classList.add('active');
        modeDirectBtn.classList.remove('active');
        logToTerminal("Switched mode to: Proxy (using alpaca-proxy)");
        logToTerminal("Switched mode to: Proxy (using alpaca-proxy)", 'info', 'shared');
    });

    modeDirectBtn.addEventListener('click', () => {
        benchmarkMode = 'direct';
        modeDirectBtn.classList.add('active');
        modeProxyBtn.classList.remove('active');
        logToTerminal("Switched mode to: Direct (using direct llama-servers)");
        logToTerminal("Switched mode to: Direct (using direct llama-servers)", 'info', 'shared');
    });

    selectAllBtn.addEventListener('click', () => {
        const boxes = modelCheckboxes.querySelectorAll('input[type="checkbox"]');
        boxes.forEach(box => box.checked = true);
        logToTerminal("All models selected");
    });

    const selectNewBtn = document.getElementById('btn-select-new');
    if (selectNewBtn) {
        selectNewBtn.addEventListener('click', () => {
            const items = modelCheckboxes.querySelectorAll('.checkbox-item');
            let selectedCount = 0;
            items.forEach(item => {
                const box = item.querySelector('input[type="checkbox"]');
                if (item.getAttribute('data-status') === 'new') {
                    if (box) { box.checked = true; selectedCount++; }
                } else if (box) {
                    box.checked = false;
                }
            });
            logToTerminal(`Selected ${selectedCount} newly added unbenchmarked model(s)`);
        });
    }

    deselectAllBtn.addEventListener('click', () => {
        const boxes = modelCheckboxes.querySelectorAll('input[type="checkbox"]');
        boxes.forEach(box => box.checked = false);
        logToTerminal("All models deselected");
    });

    // Model Filter Tabs (All, New, Benchmarked)
    function applyModelListFilter(filterType) {
        const items = modelCheckboxes.querySelectorAll('.checkbox-item');
        const sep = modelCheckboxes.querySelector('.online-models-separator');
        
        items.forEach(item => {
            const status = item.getAttribute('data-status') || 'new';
            if (filterType === 'all') {
                item.style.display = 'flex';
            } else if (filterType === 'new') {
                item.style.display = status === 'new' ? 'flex' : 'none';
            } else if (filterType === 'benchmarked') {
                item.style.display = status === 'benchmarked' ? 'flex' : 'none';
            }
        });

        // Update active tab button style
        ['all', 'new', 'benchmarked'].forEach(type => {
            const btn = document.getElementById(`filter-models-${type}`);
            if (btn) {
                if (type === filterType) {
                    btn.classList.add('active');
                    btn.style.background = '#1e293b';
                    btn.style.borderColor = type === 'new' ? '#34d399' : (type === 'benchmarked' ? '#818cf8' : 'var(--color-primary)');
                } else {
                    btn.classList.remove('active');
                    btn.style.background = '#090d16';
                    btn.style.borderColor = 'var(--border-color)';
                }
            }
        });
    }

    const filterAllBtn = document.getElementById('filter-models-all');
    const filterNewBtn = document.getElementById('filter-models-new');
    const filterBenchBtn = document.getElementById('filter-models-benchmarked');
    if (filterAllBtn) filterAllBtn.addEventListener('click', () => applyModelListFilter('all'));
    if (filterNewBtn) filterNewBtn.addEventListener('click', () => applyModelListFilter('new'));
    if (filterBenchBtn) filterBenchBtn.addEventListener('click', () => applyModelListFilter('benchmarked'));

    selectAllTestsBtn.addEventListener('click', () => {
        const boxes = testCheckboxes.querySelectorAll('input[type="checkbox"]');
        boxes.forEach(box => box.checked = true);
        logToTerminal("All tests selected");
    });

    deselectAllTestsBtn.addEventListener('click', () => {
        const boxes = testCheckboxes.querySelectorAll('input[type="checkbox"]');
        boxes.forEach(box => box.checked = false);
        logToTerminal("All tests deselected");
    });

    function getSelectedTests() {
        const boxes = testCheckboxes.querySelectorAll('input[type="checkbox"]:checked');
        return Array.from(boxes).map(box => box.value);
    }

    function getSelectedGroups() {
        if (!groupCheckboxes) return [];
        const boxes = groupCheckboxes.querySelectorAll('input[type="checkbox"]:checked');
        return Array.from(boxes).map(box => box.value);
    }

    function getSelectedSharedTests() {
        const container = document.getElementById('shared-test-checkboxes');
        if (!container) return [];
        const boxes = container.querySelectorAll('input[type="checkbox"]:checked');
        return Array.from(boxes).map(box => box.value);
    }

    function getSelectedMultistepWorkflows() {
        const container = document.getElementById('multistep-workflow-checkboxes');
        if (!container) return [];
        const boxes = container.querySelectorAll('input[type="checkbox"]:checked');
        return Array.from(boxes).map(box => box.value);
    }

    function getSelectedModels() {
        const boxes = modelCheckboxes.querySelectorAll('input[type="checkbox"]:checked');
        return Array.from(boxes).map(box => box.value);
    }

    // Polling Stable Diffusion Status
    async function pollSDStatus() {
        const sdStatusCard = document.getElementById('sd-status-card');
        const sdConnectionTitle = document.getElementById('sd-connection-title');
        const sdConnectionSubtitle = document.getElementById('sd-connection-subtitle');
        const sdActiveModelBadge = document.getElementById('sd-active-model-badge');
        const sdStatusBadge = document.getElementById('sd-status-badge');

        if (!sdStatusCard) return;

        try {
            const res = await fetch('/api/sd/status', { signal: AbortSignal.timeout(3000) });
            const data = await res.json();

            if (!data.online) {
                sdStatusCard.style.borderLeftColor = 'var(--color-danger)';
                sdConnectionTitle.textContent = "Stable Diffusion Backend Offline";
                sdConnectionSubtitle.textContent = `Error connecting to Stable Diffusion proxy: ${data.error || 'Server unreachable'}`;
                sdActiveModelBadge.textContent = "Model: None";
                sdStatusBadge.className = "badge badge-danger";
                sdStatusBadge.textContent = "Offline";
                const offlineBtn = document.getElementById('sd-reload-last-btn');
                if (offlineBtn) offlineBtn.remove();
                return;
            }

            // Proxy is reachable - check if sd-server is still booting (model swap in progress)
            if (data.online && !data.sd_server_healthy) {
                sdStatusCard.style.borderLeftColor = 'var(--color-warning)';
                sdConnectionTitle.textContent = "Stable Diffusion Backend [Loading...]";
                sdConnectionSubtitle.textContent = "SD-Server is starting up - auto-loading a model. This may take up to 60 seconds.";
                sdActiveModelBadge.textContent = data.active_model ? `Loading: ${data.active_model.split('/').pop()}` : "Model: Loading...";
                sdStatusBadge.className = "badge badge-warning";
                sdStatusBadge.textContent = "Loading";
                const loadingBtn = document.getElementById('sd-reload-last-btn');
                if (loadingBtn) loadingBtn.remove();
                return;
            }

            sdStatusCard.style.borderLeftColor = 'var(--color-success)';
            sdConnectionTitle.textContent = "Stable Diffusion Backend [Online]";
            sdStatusBadge.className = "badge badge-success";
            sdStatusBadge.textContent = "Online";

            if (data.wangp_active_model) {
                sdActiveModelBadge.textContent = `Model: ${data.wangp_active_model} (WanGP)`;
                sdConnectionSubtitle.textContent = `WanGP is rendering a video. GPU VRAM: ${data.vram_used_mb}MB / ${data.vram_total_mb}MB`;
                const activeBtn = document.getElementById('sd-reload-last-btn');
                if (activeBtn) activeBtn.remove();
            } else if (data.active_model) {
                const modelName = data.active_model.split('/').pop();
                sdActiveModelBadge.textContent = `Model: ${modelName}`;
                sdConnectionSubtitle.textContent = `SD-Server is active. Queue depth: ${data.queue_depth || 0}. GPU VRAM: ${data.vram_used_mb}MB / ${data.vram_total_mb}MB`;
                const activeBtn = document.getElementById('sd-reload-last-btn');
                if (activeBtn) activeBtn.remove();
            } else {
                const last = data.last_model;
                const lastPath = last && last.model_path ? last.model_path : '';
                if (lastPath) {
                    const lastName = lastPath.split('/').pop();
                    sdActiveModelBadge.textContent = `Model: None (Idle) - Last: ${lastName}`;
                    sdConnectionSubtitle.textContent = 'SD-Server is idling. Reload last-good model with one click.';
                    if (!document.getElementById('sd-reload-last-btn')) {
                        const btn = document.createElement('button');
                        btn.id = 'sd-reload-last-btn';
                        btn.type = 'button';
                        btn.className = 'btn btn-sm btn-secondary';
                        btn.textContent = '↻ Reload last';
                        btn.title = 'Reload the last successfully loaded image model';
                        btn.onclick = async () => {
                            btn.disabled = true;
                            try {
                                const loadRes = await fetch('/api/sd/load', {
                                    method: 'POST',
                                    headers: { 'Content-Type': 'application/json' },
                                    body: JSON.stringify({
                                        model: lastPath,
                                        family: (last && last.model_family) || undefined,
                                    }),
                                });
                                const loadJson = await loadRes.json().catch(() => ({}));
                                if (!loadRes.ok) {
                                    logToTerminal('SD reload failed: ' + (loadJson.error || loadRes.statusText), 'error');
                                } else {
                                    logToTerminal('SD reloading last model: ' + lastName, 'info');
                                }
                            } catch (err) {
                                logToTerminal('SD reload failed: ' + err.message, 'error');
                            } finally {
                                btn.disabled = false;
                                pollSDStatus();
                            }
                        };
                        sdConnectionSubtitle.insertAdjacentElement('afterend', btn);
                    }
                } else {
                    sdActiveModelBadge.textContent = "Model: None (Idle)";
                    sdConnectionSubtitle.textContent = "SD-Server is active and idling. Waiting for generation requests.";
                }
            }

        } catch (err) {
            // Swallow fetch errors (timeout / network) - proxy may be momentarily busy during model swap
            if (err.name !== 'AbortError' && err.name !== 'TimeoutError') {
                console.error("SD Poller error:", err);
            }
        }
    }

    // Polling System Metrics from proxy
    async function pollProxyStatus() {
        try {
            pollSDStatus();
            const res = await fetch('/api/proxy/status', { signal: AbortSignal.timeout(4000) });
            const data = await res.json();
            
            if (!data.online) {
                // Proxy Offline
                proxyStatusCard.style.borderLeftColor = 'var(--color-danger)';
                proxyConnectionTitle.textContent = "Server Monitor Offline";
                proxyConnectionSubtitle.textContent = `Error connecting to proxy: ${data.error || 'Server unreachable'}`;
                proxyUptimeBadge.className = "badge badge-danger";
                proxyUptimeBadge.textContent = "Offline";
                
                const downloadLogsBtn = document.getElementById('btn-download-logs');
                if (downloadLogsBtn) downloadLogsBtn.style.display = 'none';
                
                // Clear hardware gauges
                if (cpuPercent) cpuPercent.textContent = "0%";
                if (cpuBar) cpuBar.style.width = "0%";
                if (ramUsageText) ramUsageText.textContent = "0GB / 0GB (0%)";
                if (ramBar) ramBar.style.width = "0%";
                if (vramUsageText) vramUsageText.textContent = "0MB / 0MB (0%)";
                if (vramBar) vramBar.style.width = "0%";
                if (loadedModelName) loadedModelName.textContent = "Offline";
                currentModelName = null;

                const pCpuPct = document.getElementById('profile-cpu-percent');
                const pCpuBar = document.getElementById('profile-cpu-bar');
                const pRamUsage = document.getElementById('profile-ram-usage-text');
                const pRamBar = document.getElementById('profile-ram-bar');
                const pVramUsage = document.getElementById('profile-vram-usage-text');
                const pVramBar = document.getElementById('profile-vram-bar');

                if (pCpuPct) pCpuPct.textContent = "0%";
                if (pCpuBar) pCpuBar.style.width = "0%";
                if (pRamUsage) pRamUsage.textContent = "0GB / 0GB (0%)";
                if (pRamBar) pRamBar.style.width = "0%";
                if (pVramUsage) pVramUsage.textContent = "0MB / 0MB (0%)";
                if (pVramBar) pVramBar.style.width = "0%";
                
                return;
            }

            // Proxy Online
            proxyStatusCard.style.borderLeftColor = 'var(--color-success)';
            proxyConnectionTitle.textContent = `Alpaca Proxy Monitor [Online]`;
            
            const downloadLogsBtn = document.getElementById('btn-download-logs');
            if (downloadLogsBtn) downloadLogsBtn.style.display = 'flex';
            
            // Format uptime
            const uptimeSec = data.metrics.uptime_seconds || 0;
            const uptimeHr = Math.floor(uptimeSec / 3600);
            const uptimeMin = Math.floor((uptimeSec % 3600) / 60);
            proxyConnectionSubtitle.textContent = `Proxy running on primary network node. Host: ${data.system.hostname || 'unknown'}`;
            proxyUptimeBadge.className = "badge badge-success";
            proxyUptimeBadge.textContent = uptimeHr > 0 ? `Uptime: ${uptimeHr}h ${uptimeMin}m` : `Uptime: ${uptimeMin}m`;

            const pCpuPct = document.getElementById('profile-cpu-percent');
            const pCpuBar = document.getElementById('profile-cpu-bar');
            const pRamUsage = document.getElementById('profile-ram-usage-text');
            const pRamBar = document.getElementById('profile-ram-bar');
            const pVramUsage = document.getElementById('profile-vram-usage-text');
            const pVramBar = document.getElementById('profile-vram-bar');

            // 1. Hardware Utilization Gauges
            if (data.system.cpu_usage) {
                const cpu = Math.round(data.system.cpu_usage.percent || 0);
                if (cpuPercent) cpuPercent.textContent = `${cpu}%`;
                if (cpuBar) cpuBar.style.width = `${cpu}%`;
                if (pCpuPct) pCpuPct.textContent = `${cpu}%`;
                if (pCpuBar) pCpuBar.style.width = `${cpu}%`;
            }
            if (data.system.ram_usage) {
                const ram = data.system.ram_usage;
                const ramStr = `${ram.used_gb}GB / ${ram.total_gb}GB (${ram.used_pct}%)`;
                if (ramUsageText) ramUsageText.textContent = ramStr;
                if (ramBar) ramBar.style.width = `${ram.used_pct}%`;
                if (pRamUsage) pRamUsage.textContent = ramStr;
                if (pRamBar) pRamBar.style.width = `${ram.used_pct}%`;
            }
            if (data.system.gpus && data.system.gpus.length > 0) {
                const gpus = data.system.gpus;
                const gpuPct = (g) => Number(g.used_pct != null ? g.used_pct : Math.round(((g.used_mb || 0) / Math.max(g.total_mb || 1, 1)) * 100));
                const gpuShortName = (g) => String(g.name || 'GPU').replace(/^NVIDIA GeForce /, '').replace(/^Tesla /, '').split('-')[0];
                // Show the GPU doing the work (the busiest card), not just the first one in the list.
                const gpu = gpus.reduce((best, g) => (gpuPct(g) > gpuPct(best) ? g : best));
                const total = gpu.total_mb;
                const used = gpu.used_mb;
                const pct = gpuPct(gpu);
                const vramStr = gpus.length > 1
                    ? `${gpuShortName(gpu)}: ${used}MB / ${total}MB (${pct}%)`
                    : `${used}MB / ${total}MB (${pct}%)`;
                const vramAll = gpus.map((g) => `${g.name}: ${g.used_mb}MB / ${g.total_mb}MB (${gpuPct(g)}%)`).join(' | ');
                if (vramUsageText) {
                    vramUsageText.textContent = vramStr;
                    vramUsageText.title = vramAll;
                }
                if (vramBar) vramBar.style.width = `${pct}%`;
                if (pVramUsage) {
                    pVramUsage.textContent = vramStr;
                    pVramUsage.title = vramAll;
                }
                if (pVramBar) pVramBar.style.width = `${pct}%`;
            }

            // 2. Currently Loaded Model Details
            const loaded = data.runtime.loaded_models || [];
            const wangp = data.runtime.wangp || {};
            let activeModelName = null;
            const runningSettingsContainer = document.getElementById('loaded-model-running-settings');
            const syncBadge = document.getElementById('loaded-model-sync-badge');
            const peakReqs = document.getElementById('loaded-model-peak-requests');
            const totalReqs = document.getElementById('loaded-model-total-requests');
            
            if (runningSettingsContainer) {
                runningSettingsContainer.innerHTML = '';
            }
            if (syncBadge) {
                syncBadge.classList.add('d-none');
            }
            
            if (wangp.active_model) {
                // WanGP holds the card while it renders a video; show it as the loaded model.
                activeModelName = wangp.active_model;
                currentModelName = null;
                loadedModelName.textContent = `${wangp.active_model} (WanGP)`;
                loadedModelRequests.textContent = wangp.active_requests || 0;
                if (peakReqs) peakReqs.textContent = wangp.active_requests || 0;
                if (totalReqs) totalReqs.textContent = wangp.total_requests || 0;
                loadedModelContext.textContent = "Video render";
                loadedModelTtl.textContent = "Unloads when the render ends";
                if (runningSettingsContainer) {
                    [
                        ['Engine', 'WanGP'],
                        ['Status', 'Rendering on the card']
                    ].forEach(([label, val]) => {
                        const div = document.createElement('div');
                        div.className = 'flex-space';
                        div.innerHTML = `<span style="font-size:0.75rem; color:var(--text-muted);">${label}</span><span style="font-size:0.8rem; color:white;">${val}</span>`;
                        runningSettingsContainer.appendChild(div);
                    });
                }
            } else if (loaded.length > 0) {
                const activeModel = loaded[0];
                activeModelName = activeModel.name;
                currentModelName = activeModel.name;
                loadedModelName.textContent = activeModel.name;
                loadedModelRequests.textContent = activeModel.active_requests || 0;
                if (peakReqs) peakReqs.textContent = activeModel.peak_active_requests || 0;
                if (totalReqs) totalReqs.textContent = activeModel.total_requests_processed || 0;
                
                // Determine context length - prefer running_settings ctx-size over
                // the model record's context_length, which may be stale/default
                const runningSettings = activeModel.running_settings || {};
                let ctxLength = runningSettings['ctx-size'] || activeModel.context_length;
                if (!ctxLength && data.system && data.system.llama_server_props) {
                    ctxLength = data.system.llama_server_props.n_ctx;
                }
                if (!ctxLength) {
                    ctxLength = '?';
                }
                loadedModelContext.textContent = ctxLength !== '?' ? `${Number(ctxLength).toLocaleString()} tokens` : 'Unknown';
                
                if (activeModel.expires_at.startsWith('9999') || activeModel.expires_at.startsWith('0001')) {
                    loadedModelTtl.textContent = "Persistent (Never Evict)";
                } else {
                    const expiry = new Date(activeModel.expires_at);
                    const now = new Date();
                    const ttlMin = Math.max(0, Math.round((expiry - now) / 60000));
                    loadedModelTtl.textContent = `Unloads in ${ttlMin} mins`;
                }

                // Render running settings
                const settings = activeModel.running_settings || {};
                const keysToDisplay = {
                    'ctx-size': 'Context Size',
                    'n-gpu-layers': 'GPU Layers',
                    'flash-attn': 'Flash Attention',
                    'cache-type-k': 'KV Key Cache',
                    'cache-type-v': 'KV Value Cache',
                    'kv-unified': 'KV Unified',
                    'spec-type': 'Speculative Type',
                    'spec-draft-n-max': 'Spec Draft Max',
                    'n-cpu-moe': 'MoE Layers on CPU',
                    'moe-cache-mib': 'MoE Expert Cache (MiB)',
                    'moe-cache-cpu-share': 'MoE Cache CPU Share'
                };
                
                if (runningSettingsContainer) {
                    Object.entries(keysToDisplay).forEach(([key, label]) => {
                        if (settings[key] !== undefined) {
                            const val = settings[key];
                            const div = document.createElement('div');
                            div.className = 'flex-space';
                            div.innerHTML = `<span style="font-size:0.75rem; color:var(--text-muted);">${label}</span><span style="font-size:0.8rem; color:white;">${val}</span>`;
                            runningSettingsContainer.appendChild(div);
                        }
                    });
                }
                
                // Compare with Disk logic
                if (syncBadge && activeModel.backend_model && modelProfiles[activeModel.backend_model]) {
                    const profileSettings = modelProfiles[activeModel.backend_model];
                    let outOfSync = false;
                    const fieldsToCompare = ['ctx-size', 'n-gpu-layers', 'cache-type-k', 'cache-type-v', 'flash-attn', 'kv-unified', 'spec-type', 'spec-draft-n-max', 'n-cpu-moe'];
                    for (const f of fieldsToCompare) {
                        const runVal = settings[f];
                        const diskVal = profileSettings[f];
                        if (runVal !== undefined && diskVal !== undefined) {
                            if (String(runVal) !== String(diskVal)) {
                                outOfSync = true;
                                break;
                            }
                        }
                    }
                    if (outOfSync) {
                        syncBadge.classList.remove('d-none');
                    }
                }
            } else {
                const loading = data.runtime.loading_models || [];
                currentModelName = null;
                if (loading.length > 0) {
                    loadedModelName.innerHTML = `<span style="color:var(--color-secondary); animation: pulse 1.5s infinite;">Attempting to load: ${loading[0].name} (${loading[0].elapsed_seconds}s)</span>`;
                    loadedModelRequests.textContent = "0";
                    if (peakReqs) peakReqs.textContent = "0";
                    if (totalReqs) totalReqs.textContent = "0";
                    loadedModelContext.textContent = "Loading...";
                    loadedModelTtl.textContent = "In progress...";
                } else {
                    loadedModelName.textContent = "No model active (Evicted/Idle)";
                    loadedModelRequests.textContent = "0";
                    if (peakReqs) peakReqs.textContent = "0";
                    if (totalReqs) totalReqs.textContent = "0";
                    loadedModelContext.textContent = "-";
                    loadedModelTtl.textContent = "-";
                }
            }

            // 3. Performance Metrics Counters
            proxyTotalRequests.textContent = data.metrics.requests_total || 0;
            proxyAvgLatency.textContent = data.metrics.avg_latency_ms ? `${Math.round(data.metrics.avg_latency_ms)} ms` : '0 ms';
            proxyPromptTokens.textContent = data.metrics.tokens_prompted || 0;
            proxyGenTokens.textContent = data.metrics.tokens_generated || 0;

            // 4. Connected Clients Parsing
            const logLines = data.logs || [];
            const clients = {};
            const requestTypes = {};
            
            // Regex to parse log statements: Hit: POST /v1/chat/completions | Origin: browser/ui | IP: 172.22.0.1
            const logRegex = /Hit: (\w+ \S+) \| Origin: ([^|]+) \| IP: ([^|]+)/;
            
            logLines.forEach(line => {
                const match = logRegex.exec(line);
                if (match) {
                    const endpoint = match[1];
                    const origin = match[2].trim();
                    const ip = match[3].trim();
                    
                    // Client totals
                    if (!clients[origin]) {
                        clients[origin] = { ip: ip, count: 0 };
                    }
                    clients[origin].count += 1;
                    
                    // Endpoints count
                    requestTypes[endpoint] = (requestTypes[endpoint] || 0) + 1;
                }
            });

            // Display Clients
            monitorClients.innerHTML = '';
            const clientKeys = Object.keys(clients);
            if (clientKeys.length === 0) {
                monitorClients.innerHTML = `<div style="color:var(--text-muted);font-size:0.75rem;padding:0.5rem;text-align:center;">No clients detected in buffer</div>`;
            } else {
                clientKeys.forEach(origin => {
                    const item = document.createElement('div');
                    item.className = 'monitor-list-item';
                    
                    const left = document.createElement('div');
                    left.className = 'monitor-list-item-left';
                    const title = document.createElement('div');
                    title.className = 'monitor-list-item-title';
                    title.textContent = origin.toUpperCase();
                    const sub = document.createElement('div');
                    sub.className = 'monitor-list-item-sub';
                    sub.textContent = `IP: ${clients[origin].ip}`;
                    
                    left.appendChild(title);
                    left.appendChild(sub);
                    
                    const badge = document.createElement('span');
                    badge.className = 'monitor-list-item-badge';
                    badge.textContent = `${clients[origin].count} reqs`;
                    
                    item.appendChild(left);
                    item.appendChild(badge);
                    monitorClients.appendChild(item);
                });
            }

            // Display Request Types
            monitorEndpoints.innerHTML = '';
            const endpointKeys = Object.keys(requestTypes);
            if (endpointKeys.length === 0) {
                monitorEndpoints.innerHTML = `<div style="color:var(--text-muted);font-size:0.75rem;padding:0.5rem;text-align:center;">No requests in buffer</div>`;
            } else {
                endpointKeys.forEach(endpoint => {
                    const item = document.createElement('div');
                    item.className = 'monitor-list-item';
                    
                    const left = document.createElement('div');
                    left.className = 'monitor-list-item-left';
                    const title = document.createElement('div');
                    title.className = 'monitor-list-item-title';
                    title.textContent = endpoint;
                    left.appendChild(title);
                    
                    const badge = document.createElement('span');
                    badge.className = 'monitor-list-item-badge';
                    badge.textContent = `${requestTypes[endpoint]} hits`;
                    
                    item.appendChild(left);
                    item.appendChild(badge);
                    monitorEndpoints.appendChild(item);
                });
            }

            // 5. Server Slots Grid (llama.cpp)
            slotsGridContainer.innerHTML = '';
            const slots = data.slots.slots || [];
            if (slots.length === 0) {
                slotsGridContainer.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;text-align:center;padding:2rem;width:100%;">No server slots detected</div>`;
            } else {
                slots.forEach(slot => {
                    const isBusy = slot.is_processing || slot.alpaca?.is_busy || false;
                    const usedPct = slot.alpaca?.context_used_pct || 0;
                    
                    const card = document.createElement('div');
                    card.className = `slot-card ${isBusy ? 'busy' : 'idle'}`;
                    
                    const header = document.createElement('div');
                    header.className = 'slot-header';
                    const slotId = document.createElement('span');
                    slotId.className = 'slot-id';
                    slotId.textContent = `Slot #${slot.id}`;
                    const statusText = document.createElement('span');
                    statusText.className = `slot-status-text ${isBusy ? 'busy' : 'idle'}`;
                    statusText.textContent = isBusy ? 'Processing' : 'Idle';
                    
                    header.appendChild(slotId);
                    header.appendChild(statusText);
                    
                    const ctxItem = document.createElement('div');
                    ctxItem.className = 'slot-detail-item';
                    ctxItem.innerHTML = `<span>Context Util</span><strong>${usedPct}%</strong>`;
                    
                    const ctxTokensItem = document.createElement('div');
                    ctxTokensItem.className = 'slot-detail-item';
                    ctxTokensItem.innerHTML = `<span>Context Tokens</span><strong>${slot.n_past || 0} / ${slot.n_ctx || 0}</strong>`;
                    
                    const tokensItem = document.createElement('div');
                    tokensItem.className = 'slot-detail-item';
                    tokensItem.innerHTML = `<span>Tokens Gen</span><strong>${slot.n_written || slot.n_decoded || 0}</strong>`;
                    
                    const hitTokens = slot.n_prompt_tokens_cache || 0;
                    const totalTokens = slot.n_prompt_tokens || 0;
                    const hitRate = totalTokens > 0 ? Math.round((hitTokens / totalTokens) * 100) : 0;
                    const cacheHitItem = document.createElement('div');
                    cacheHitItem.className = 'slot-detail-item';
                    cacheHitItem.innerHTML = `<span>Cache Hit Rate</span><strong>${hitTokens} / ${totalTokens} (${hitRate}%)</strong>`;
                    
                    card.appendChild(header);
                    card.appendChild(ctxItem);
                    card.appendChild(ctxTokensItem);
                    card.appendChild(tokensItem);
                    card.appendChild(cacheHitItem);

                    // Optional Speculative parameters
                    const specType = slot.params && slot.params["speculative.types"];
                    if (specType && specType !== "none") {
                        const specItem = document.createElement('div');
                        specItem.className = 'slot-detail-item';
                        specItem.innerHTML = `<span>Spec Mode</span><strong>${specType}</strong>`;
                        card.appendChild(specItem);
                    }
                    
                    slotsGridContainer.appendChild(card);
                });
            }

            // Update OOM Telemetry and Config suggestions
            updateTelemetryAndRecommendations(activeModelName);

        } catch (err) {
            console.error("Metrics Poller error: ", err);
        }
    }

    function startMonitorPolling() {
        if (!monitorIntervalId) {
            pollProxyStatus(); // immediate load
            // Visibility-aware: skip network churn while the page is hidden.
            monitorIntervalId = setInterval(() => { if (!document.hidden) pollProxyStatus(); }, 2000);
        }
    }

    function stopMonitorPolling() {
        if (monitorIntervalId) {
            clearInterval(monitorIntervalId);
            monitorIntervalId = null;
        }
    }

    let requestsIntervalId = null;
    let selectedRequestId = null;
    // Every full entry the monitor knows about, keyed by request_id. The server sends an entry
    // once and afterwards only what changed, so a phone can hold all the prompts without
    // downloading the whole history on every poll.
    const allRequestsMap = new Map();
    let requestsCursor = null;
    let requestsCompletedTotal = 0;
    let requestsHasMore = false;
    let requestsServerContext = null;
    const requestsDetailInFlight = new Set();
    // Request ids whose prompt is expanded in the list; a poll re-renders the rows, and an
    // expanded prompt should stay open across that.
    const requestsExpandedPrompts = new Set();
    let requestsPollInFlight = false;
    let requestsLoadedOnce = false;
    let requestsSearchTimer = null;
    let requestsSyncQuery = '';
    const REQUESTS_POLL_DESKTOP_MS = 2000;
    const REQUESTS_POLL_MOBILE_MS = 5000;
    const REQUESTS_FETCH_TIMEOUT_MS = 10000;

    function requestsPollIntervalMs() {
        try {
            if (window.matchMedia && window.matchMedia('(max-width: 768px)').matches) {
                return REQUESTS_POLL_MOBILE_MS;
            }
        } catch (err) {
            // matchMedia is missing on very old browsers; the desktop cadence is still correct.
        }
        return REQUESTS_POLL_DESKTOP_MS;
    }

    function requestsQuery() {
        const input = document.getElementById('requests-search-input');
        return input ? input.value.trim() : '';
    }

    function setRequestsStatus(message, kind = 'info') {
        const el = document.getElementById('requests-status');
        if (!el) return;
        el.textContent = message || '';
        el.classList.toggle('d-none', !message);
        el.style.color = kind === 'error' ? 'var(--color-danger)' : 'var(--text-muted)';
    }

    function startRequestsPolling() {
        if (requestsIntervalId) return;
        setupRequestsControls();
        // Before the first answer lands the lists say "Loading requests…" rather than looking
        // like an empty history.
        renderRequestsLists();
        pollRequestsStatus(); // immediate load
        scheduleNextRequestsPoll();
    }

    function scheduleNextRequestsPoll() {
        if (requestsIntervalId) clearTimeout(requestsIntervalId);
        requestsIntervalId = setTimeout(() => {
            requestsIntervalId = null;
            // Visibility-aware: skip network churn while the page is hidden.
            if (!document.hidden) pollRequestsStatus();
            scheduleNextRequestsPoll();
        }, requestsPollIntervalMs());
    }

    function stopRequestsPolling() {
        if (requestsIntervalId) {
            clearTimeout(requestsIntervalId);
            requestsIntervalId = null;
        }
        if (requestsSearchTimer) {
            clearTimeout(requestsSearchTimer);
            requestsSearchTimer = null;
        }
    }


    function showToast(message, type = 'info', opts = {}) {
        let stack = document.getElementById('alpaca-toast-stack');
        if (!stack) {
            stack = document.createElement('div');
            stack.id = 'alpaca-toast-stack';
            stack.setAttribute('aria-live', 'polite');
            document.body.appendChild(stack);
        }
        const toast = document.createElement('div');
        const kind = type === 'success' || type === 'error' ? type : 'info';
        toast.className = `alpaca-toast toast-${kind}`;
        toast.setAttribute('role', kind === 'error' ? 'alert' : 'status');
        const msgSpan = document.createElement('span');
        msgSpan.textContent = message;
        msgSpan.style.wordBreak = 'break-word';
        toast.appendChild(msgSpan);
        if (opts.actionLabel && typeof opts.onAction === 'function') {
            const actBtn = document.createElement('button');
            actBtn.className = 'btn btn-sm btn-ghost btn-auto';
            actBtn.textContent = opts.actionLabel;
            actBtn.style.flex = '0 0 auto';
            actBtn.addEventListener('click', () => { opts.onAction(); dismissToast(); });
            toast.appendChild(actBtn);
        }
        let dismissed = false;
        function dismissToast() {
            if (dismissed) return;
            dismissed = true;
            toast.style.opacity = '0';
            toast.style.transform = 'translateY(6px)';
            setTimeout(() => toast.remove(), 260);
        }
        stack.appendChild(toast);
        setTimeout(dismissToast, opts.duration || 3200);
    }

    // Bridge the closure-scoped toast to module-scope helpers: the Video
    // Studio block declares videoToast at module scope and reads it there.
    videoToast = showToast;


    function requestsFetchOptions(controller) {
        return controller ? { signal: controller.signal } : undefined;
    }

    function requestsAbortTimer(controller) {
        if (!controller) return null;
        return setTimeout(() => {
            try { controller.abort(); } catch (err) { /* the fetch already settled */ }
        }, REQUESTS_FETCH_TIMEOUT_MS);
    }

    function resetRequestsSync() {
        allRequestsMap.clear();
        requestsCursor = null;
        requestsCompletedTotal = 0;
        requestsHasMore = false;
        requestsLoadedOnce = false;
    }

    function countCompletedRequests() {
        let count = 0;
        allRequestsMap.forEach(entry => {
            if (entry && entry._role === 'completed') count += 1;
        });
        return count;
    }

    // Merge one poll's payload into the client-side map. A first page (or a new search) arrives
    // without `incremental` and replaces what we hold; a delta only carries new or changed
    // entries plus the ids that left the proxy's buffer.
    function mergeRequestsPayload(data, { advanceCursor = true } = {}) {
        const full = !data || data.incremental !== true;
        let changed = full;
        if (full) allRequestsMap.clear();

        const add = (entry, role) => {
            if (!entry || !entry.request_id) return;
            entry._role = role;
            allRequestsMap.set(entry.request_id, entry);
            changed = true;
        };
        (data.queued_requests || []).forEach(entry => add(entry, 'queued'));
        (data.active_requests || []).forEach(entry => add(entry, 'active'));
        (data.completed_requests || []).forEach(entry => add(entry, 'completed'));

        const removed = Array.isArray(data.removed_ids) ? data.removed_ids : [];
        removed.forEach(id => {
            if (allRequestsMap.delete(id)) changed = true;
        });
        if (removed.length) changed = true;

        if (advanceCursor && data.cursor) requestsCursor = data.cursor;
        if (Number.isFinite(data.completed_total)) requestsCompletedTotal = data.completed_total;
        requestsHasMore = countCompletedRequests() < requestsCompletedTotal;
        return changed;
    }

    async function pollRequestsStatus() {
        // One poll at a time. On a phone the previous download could still be running when the
        // next tick fired, and that pile-up is what left the panel blank.
        if (requestsPollInFlight) return;
        requestsPollInFlight = true;
        const controller = typeof AbortController === 'function' ? new AbortController() : null;
        const timeoutId = requestsAbortTimer(controller);
        try {
            const query = requestsQuery();
            if (query !== requestsSyncQuery) {
                // A different search is a different result set: start over instead of merging
                // matches into the entries the previous search left behind.
                requestsSyncQuery = query;
                resetRequestsSync();
            }
            const params = [];
            if (query) params.push(`q=${encodeURIComponent(query)}`);
            if (requestsCursor) params.push(`since=${encodeURIComponent(requestsCursor)}`);
            const url = params.length ? `/api/requests?${params.join('&')}` : '/api/requests';
            const res = await fetch(url, requestsFetchOptions(controller));
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();

            const changed = mergeRequestsPayload(data);
            requestsServerContext = data.server_context || requestsServerContext;
            requestsLoadedOnce = true;

            setRequestsStatus('');
            // Re-rendering 20 prompts is not free, so only touch the DOM when something moved.
            if (changed) renderRequestsLists();
            if (selectedRequestId) updateSelectedRequest();
        } catch (err) {
            // Never a blank panel: say it failed, and the next tick retries.
            setRequestsStatus("Couldn't load requests, retrying", 'error');
            console.error("Requests Poller error:", err);
        } finally {
            if (timeoutId) clearTimeout(timeoutId);
            requestsPollInFlight = false;
        }
    }

    // Fetch the page of history older than the oldest completed entry on screen.
    async function loadOlderRequests() {
        const completedDates = [];
        allRequestsMap.forEach(entry => {
            if (entry && entry._role === 'completed' && Number.isFinite(Number(entry.completed_at))) {
                completedDates.push(Number(entry.completed_at));
            }
        });
        if (!completedDates.length) return;
        const before = Math.min(...completedDates);
        const btn = document.getElementById('btn-load-older-requests');
        const label = btn ? btn.textContent : 'Load older';
        if (btn) {
            btn.disabled = true;
            btn.textContent = 'Loading…';
        }
        const controller = typeof AbortController === 'function' ? new AbortController() : null;
        const timeoutId = requestsAbortTimer(controller);
        try {
            const params = [`before=${encodeURIComponent(before)}`];
            if (requestsSyncQuery) params.push(`q=${encodeURIComponent(requestsSyncQuery)}`);
            const res = await fetch(`/api/requests?${params.join('&')}`, requestsFetchOptions(controller));
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            // Do not adopt this page's cursor: it was built for older entries and taking it
            // could skip a change that happened while this request was in flight.
            mergeRequestsPayload(data, { advanceCursor: false });
            renderRequestsLists();
        } catch (err) {
            console.error('Load older requests error:', err);
            setRequestsStatus("Couldn't load older requests, retrying", 'error');
        } finally {
            if (timeoutId) clearTimeout(timeoutId);
            if (btn) {
                btn.disabled = false;
                btn.textContent = label || 'Load older';
            }
        }
    }

    // The detail route is only a fallback now: entries normally arrive complete with the sync.
    async function loadRequestDetail(requestId) {
        if (!requestId || requestsDetailInFlight.has(requestId)) return;
        requestsDetailInFlight.add(requestId);
        const controller = typeof AbortController === 'function' ? new AbortController() : null;
        const timeoutId = requestsAbortTimer(controller);
        try {
            const res = await fetch(`/api/requests/${encodeURIComponent(requestId)}`, requestsFetchOptions(controller));
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const detail = await res.json();
            if (detail && detail.request_id === requestId) {
                const existing = allRequestsMap.get(requestId);
                if (existing && existing._role) detail._role = existing._role;
                allRequestsMap.set(requestId, detail);
            }
            if (selectedRequestId === requestId) updateInspectorDetails(detail);
        } catch (err) {
            console.error('Request detail error:', err);
            if (selectedRequestId === requestId) {
                const promptEl = document.getElementById('inspect-prompt');
                if (promptEl) promptEl.textContent = "Couldn't load this request's full text; retrying with the next poll.";
            }
        } finally {
            if (timeoutId) clearTimeout(timeoutId);
            requestsDetailInFlight.delete(requestId);
        }
    }

    function updateSelectedRequest() {
        const entry = allRequestsMap.get(selectedRequestId);
        if (!entry) return;
        updateInspectorDetails(entry);
    }

    function formatInitiatedTime(unixTimestamp) {
        const timezoneSelect = document.getElementById('requests-timezone-select');
        const selectedTz = timezoneSelect ? timezoneSelect.value : 'local';
        
        const date = new Date(unixTimestamp * 1000);
        
        const options = {
            year: 'numeric',
            month: '2-digit',
            day: '2-digit',
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
            hour12: false,
            hourCycle: 'h23'
        };
        
        if (selectedTz !== 'local') {
            options.timeZone = selectedTz;
        }
        
        try {
            const formatter = new Intl.DateTimeFormat('en-US', options);
            const parts = formatter.formatToParts(date);
            const partMap = {};
            parts.forEach(p => {
                partMap[p.type] = p.value;
            });
            return `${partMap.year}-${partMap.month}-${partMap.day} ${partMap.hour}:${partMap.minute}:${partMap.second}`;
        } catch (e) {
            // Fallback
            return date.toISOString().replace('T', ' ').substring(0, 19);
        }
    }

    function renderRequestsLists() {
        const activeContainer = document.getElementById('active-requests-list');
        const completedContainer = document.getElementById('completed-requests-list');
        const queuedContainer = document.getElementById('queued-requests-list');
        
        if (!activeContainer || !completedContainer) return;

        // Filtering happens on the server (`?q=`), which can look inside the full prompt. The
        // map holds each matching entry once; this only groups and orders them.
        const query = requestsSyncQuery;
        const queued = [];
        const active = [];
        const completed = [];
        allRequestsMap.forEach(entry => {
            if (!entry) return;
            if (entry._role === 'queued') queued.push(entry);
            else if (entry._role === 'active') active.push(entry);
            else completed.push(entry);
        });
        queued.sort((a, b) => (a.position || 0) - (b.position || 0));
        active.sort((a, b) => (a.started_at || 0) - (b.started_at || 0));
        completed.sort((a, b) => (a.completed_at || 0) - (b.completed_at || 0));

        const loading = !requestsLoadedOnce;
        const placeholder = (message) => `<div style="color:var(--text-muted);font-size:0.75rem;padding:0.5rem;text-align:center;background:#0f172a;border-radius:6px;">${message}</div>`;

        // Render Queued Requests: the work waiting behind a busy model or a running
        // benchmark. These are not active yet, so they carry a position or the reason
        // they are held instead of a running clock.
        const queuedCountEl = document.getElementById('queued-requests-count');
        if (queuedCountEl) queuedCountEl.textContent = String(queued.length);
        if (queuedContainer) {
            if (queued.length === 0) {
                queuedContainer.innerHTML = placeholder(loading ? 'Loading requests…' : 'Nothing waiting');
            } else {
                queuedContainer.innerHTML = '';
                queued.forEach(req => {
                    queuedContainer.appendChild(createRequestRow(req, false, true));
                });
            }
        }

        // Render Active Requests
        if (active.length === 0) {
            activeContainer.innerHTML = placeholder(loading ? 'Loading requests…' : 'No active requests');
        } else {
            activeContainer.innerHTML = '';
            active.forEach(req => {
                const item = createRequestRow(req, true);
                activeContainer.appendChild(item);
            });
        }
        
        // Render Completed Requests
        const completedCountEl = document.getElementById('completed-requests-count');
        if (completedCountEl) {
            if (loading || completed.length === 0) {
                completedCountEl.textContent = '';
            } else if (requestsCompletedTotal > completed.length) {
                completedCountEl.textContent = `(${completed.length} of ${requestsCompletedTotal})`;
            } else {
                completedCountEl.textContent = `(${completed.length})`;
            }
        }
        const loadOlderBtn = document.getElementById('btn-load-older-requests');
        if (loadOlderBtn) {
            loadOlderBtn.style.display = requestsHasMore ? 'inline-block' : 'none';
        }
        if (completed.length === 0) {
            const emptyMessage = query ? 'No requests match that search' : 'No requests in history';
            completedContainer.innerHTML = placeholder(loading ? 'Loading requests…' : emptyMessage);
        } else {
            completedContainer.innerHTML = '';
            // Newest first.
            const sortedCompleted = [...completed].reverse();
            sortedCompleted.forEach(req => {
                const item = createRequestRow(req, false);
                completedContainer.appendChild(item);
            });
        }
    }


    // Selecting a row paints the full entry at once: the sync already carries the prompt, so the
    // inspector does not wait on another request.
    function selectRequest(req) {
        selectedRequestId = req.request_id;
        const emptyEl = document.getElementById('request-inspector-empty');
        const detailsEl = document.getElementById('request-inspector-details');
        if (emptyEl) emptyEl.classList.add('d-none');
        if (detailsEl) detailsEl.classList.remove('d-none');
        const entry = allRequestsMap.get(req.request_id) || req;
        updateInspectorDetails(entry);
        // Only an entry without its text needs the detail route (e.g. one selected before its
        // first poll landed).
        if (!Object.prototype.hasOwnProperty.call(entry, 'prompt')
            && !Object.prototype.hasOwnProperty.call(entry, 'response')) {
            loadRequestDetail(req.request_id);
        }
    }

    function createRequestRow(req, isActive, isQueued = false) {
        const div = document.createElement('div');
        div.className = `request-item-row ${selectedRequestId === req.request_id ? 'active' : ''}`;
        div.style.cssText = `
            padding: 0.6rem;
            background: #0f172a;
            border: 1px solid ${selectedRequestId === req.request_id ? 'var(--color-primary)' : 'var(--border-color)'};
            border-radius: 6px;
            cursor: pointer;
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
            transition: all 0.2s ease;
        `;
        
        div.addEventListener('mouseenter', () => {
            if (selectedRequestId !== req.request_id) {
                div.style.borderColor = 'rgba(139, 92, 246, 0.4)';
            }
        });
        div.addEventListener('mouseleave', () => {
            if (selectedRequestId !== req.request_id) {
                div.style.borderColor = 'var(--border-color)';
            }
        });

        div.addEventListener('click', () => {
            document.querySelectorAll('.request-item-row').forEach(row => {
                row.classList.remove('active');
                row.style.borderColor = 'var(--border-color)';
            });
            div.classList.add('active');
            div.style.borderColor = 'var(--color-primary)';

            selectRequest(req);

            const detailsEl = document.getElementById('request-inspector-details');
            if (detailsEl && typeof detailsEl.scrollIntoView === 'function' && window.matchMedia && window.matchMedia('(max-width: 900px)').matches) {
                detailsEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });

        const headerDiv = document.createElement('div');
        headerDiv.style.cssText = 'display:flex; justify-content:space-between; align-items:center;';
        
        const typeBadge = document.createElement('span');
        typeBadge.className = `badge ${isActive ? 'badge-success' : 'badge-secondary'}`;
        typeBadge.style.fontSize = '0.6rem';
        typeBadge.style.padding = '0.1rem 0.3rem';
        typeBadge.textContent = req.type || 'unknown';

        // A queued request is waiting, not running: say which queue it is in and
        // where it sits, so a benchmark hold reads differently from a busy slot.
        if (isQueued) {
            typeBadge.className = 'badge badge-secondary';
            typeBadge.textContent = req.reason === 'benchmark'
                ? 'WAITING ON BENCHMARK'
                : `QUEUED ${req.position ? '#' + req.position : ''}`.trim();
            typeBadge.title = req.reason === 'benchmark'
                ? 'Held while a benchmark run owns the model'
                : 'Waiting for a free slot on this model';
            div.style.borderLeft = '3px solid var(--color-secondary, #f59e0b)';
        }

        if (req.online) {
            typeBadge.textContent = `ONLINE · ${req.type || 'online'}`;
            typeBadge.style.background = 'rgba(139, 92, 246, 0.25)';
            typeBadge.style.color = '#c4b5fd';
            typeBadge.style.border = '1px solid rgba(139, 92, 246, 0.5)';
            div.style.borderLeft = '3px solid rgba(139, 92, 246, 0.7)';
        }

        // Prompt-keeper KV-cache warmup marker: clearly distinguish 1-token cache
        // keepalive replays from normal user requests so single-token output isn't
        // mistaken for a truncated reply.
        const warmupBadge = document.createElement('span');
        if (req.prompt_keeper) {
            warmupBadge.className = 'badge';
            warmupBadge.style.cssText = 'font-size:0.6rem; padding:0.1rem 0.35rem; background:rgba(56,189,248,0.16); color:#7dd3fc; border:1px solid rgba(56,189,248,0.45);';
            warmupBadge.textContent = 'WARMUP';
            warmupBadge.title = 'Prompt-keeper KV-cache warmup (1-token replay)';
            div.style.borderLeft = '3px solid rgba(56, 189, 248, 0.6)';
        }

        // Failed request marker: red FAILED chip + accent border so empty-output
        // rows are instantly recognizable as errors, with the reason in the inspector.
        const failedBadge = document.createElement('span');
        if (!isActive && req.error) {
            failedBadge.className = 'badge badge-danger';
            failedBadge.style.fontSize = '0.6rem';
            failedBadge.style.padding = '0.1rem 0.35rem';
            failedBadge.textContent = 'FAILED';
            failedBadge.title = String(req.error);
            div.style.borderLeft = '3px solid var(--color-danger, #ef4444)';
        }

        const timeSpan = document.createElement('span');
        timeSpan.style.cssText = 'font-size: 0.65rem; color: var(--text-muted);';
        
        if (isQueued) {
            timeSpan.textContent = `Waiting: ${Math.max(0, Math.round(req.waiting_s || 0))}s`;
        } else if (isActive) {
            const elapsed = Math.round(Date.now() / 1000 - req.started_at);
            timeSpan.textContent = `Running: ${elapsed}s`;
        } else {
            timeSpan.textContent = `${req.duration_seconds || 0}s`;
        }

        const badgeGroup = document.createElement('div');
        badgeGroup.style.cssText = 'display:flex; align-items:center; gap:0.3rem; flex-wrap:wrap;';
        badgeGroup.appendChild(typeBadge);
        if (req.prompt_keeper) badgeGroup.appendChild(warmupBadge);
        if (!isActive && req.error) badgeGroup.appendChild(failedBadge);

        headerDiv.appendChild(badgeGroup);
        headerDiv.appendChild(timeSpan);

        const modelDiv = document.createElement('div');
        modelDiv.style.cssText = 'font-size: 0.75rem; font-weight: 600; color: white; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;';
        modelDiv.title = req.model || 'Unknown Model'; // full name in native tooltip
        modelDiv.textContent = truncateModelName(req.model) || 'Unknown Model';

        const idDiv = document.createElement('div');
        idDiv.style.cssText = 'font-size: 0.65rem; color: var(--text-muted); font-family: monospace;';
        idDiv.textContent = `ID: ${req.request_id}`;

        const detailsRow = document.createElement('div');
        detailsRow.style.cssText = 'display:flex; justify-content:space-between; align-items:center; font-size:0.65rem; color:var(--text-muted); margin-top:0.15rem;';
        
        const originSpan = document.createElement('span');
        originSpan.style.color = '#38bdf8';
        originSpan.style.fontWeight = '500';
        const originLabel = req.prompt_keeper
            ? (req.request_source && req.request_source !== 'unknown'
                ? `prompt-keeper (${req.request_source})`
                : 'prompt-keeper')
            : (req.request_source || 'unknown');
        originSpan.textContent = `Origin: ${originLabel}`;
        
        const metricsSpan = document.createElement('span');
        if (isQueued) {
            metricsSpan.textContent = req.priority ? `Priority: ${req.priority}` : '';
        } else if (req.tps) {
            metricsSpan.textContent = `${req.tps} tps | ${req.ttft_seconds || 0}s ttft`;
        } else {
            metricsSpan.textContent = '';
        }
        
        detailsRow.appendChild(originSpan);
        detailsRow.appendChild(metricsSpan);

        div.appendChild(headerDiv);
        div.appendChild(modelDiv);

        // Small preview thumbnail for image-generation requests in the Active Requests list.
        // List payloads carry image_count only (the base64 data lives in the detail
        // route), so fall back to a count chip rather than dropping the fact an image exists.
        if (req.type === 'image_generation' && req.images && req.images.length) {
            const first = req.images[0];
            const src = first.type === 'url' ? first.data : `data:image/png;base64,${first.data}`;
            const thumb = document.createElement('img');
            thumb.src = src;
            thumb.alt = 'preview';
            thumb.title = `Preview (${req.images.length} image(s))`;
            thumb.style.cssText = 'max-width:100%; max-height:90px; border-radius:6px; border:1px solid var(--border-color); margin-top:0.25rem; cursor:pointer;';
            thumb.addEventListener('click', (e) => {
                e.stopPropagation();
                window.open(src, '_blank');
            });
            div.appendChild(thumb);
        } else if (req.type === 'image_generation' && req.image_count) {
            const chip = document.createElement('div');
            chip.style.cssText = 'font-size:0.65rem; color:var(--text-muted); margin-top:0.25rem;';
            chip.textContent = `🖼 ${req.image_count} image(s)`;
            div.appendChild(chip);
        }

        div.appendChild(idDiv);

        // The prompt itself: the reason this screen exists. Long prompts start
        // collapsed so a list of them stays light on a phone, and the full text
        // is one tap away (the text is in the DOM either way).
        const promptText = req.prompt || req.prompt_preview || '';
        if (promptText) {
            const promptDiv = document.createElement('div');
            const expanded = requestsExpandedPrompts.has(req.request_id);
            promptDiv.style.cssText = 'font-size:0.7rem; color:var(--text-muted); line-height:1.35; margin-top:0.25rem; white-space:pre-wrap; overflow-wrap:anywhere; word-break:break-word;';
            if (!expanded) {
                promptDiv.style.maxHeight = '2.8em';
                promptDiv.style.overflow = 'hidden';
            }
            promptDiv.textContent = promptText;
            div.appendChild(promptDiv);
            if (promptText.length > 180) {
                const toggleBtn = document.createElement('button');
                toggleBtn.type = 'button';
                toggleBtn.className = 'req-prompt-toggle';
                toggleBtn.style.cssText = 'margin-top:0.2rem; padding:0.05rem 0.35rem; font-size:0.62rem; background:transparent; color:var(--color-primary); border:1px solid var(--border-color); border-radius:0.25rem; cursor:pointer;';
                toggleBtn.textContent = expanded ? 'Hide prompt' : 'Show full prompt';
                toggleBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const nowExpanded = !requestsExpandedPrompts.has(req.request_id);
                    if (nowExpanded) {
                        requestsExpandedPrompts.add(req.request_id);
                        promptDiv.style.maxHeight = 'none';
                        promptDiv.style.overflow = 'visible';
                    } else {
                        requestsExpandedPrompts.delete(req.request_id);
                        promptDiv.style.maxHeight = '2.8em';
                        promptDiv.style.overflow = 'hidden';
                    }
                    toggleBtn.textContent = nowExpanded ? 'Hide prompt' : 'Show full prompt';
                });
                div.appendChild(toggleBtn);
            }
        }

        const initTimeDiv = document.createElement('div');
        initTimeDiv.style.cssText = 'font-size: 0.65rem; color: var(--text-muted); display: flex; align-items: center; gap: 0.25rem; margin-top: 0.1rem;';
        initTimeDiv.innerHTML = `<span>🕒</span> <span>Initiated: ${formatInitiatedTime(req.started_at)}</span>`;
        div.appendChild(initTimeDiv);

        div.appendChild(detailsRow);
        const actionBtns = document.createElement('div');
        actionBtns.style.cssText = 'display:flex; gap:0.25rem; justify-content:flex-end; margin-top:0.25rem;';
        
        if (isActive) {
            const cancelBtn = document.createElement('button');
            cancelBtn.className = 'req-action-btn';
            cancelBtn.textContent = 'Cancel';
            cancelBtn.style.cssText = `
                font-size: 0.6rem;
                padding: 0.15rem 0.4rem;
                background: rgba(239,68,68,0.15);
                border: 1px solid rgba(239,68,68,0.3);
                border-radius: 4px;
                color: #fca5a5;
                cursor: pointer;
            `;
            cancelBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                cancelBtn.textContent = 'Cancelling...';
                cancelBtn.disabled = true;
                fetch('/api/requests/cancel', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({request_id: req.request_id})
                })
                .then(r => r.json())
                .then(data => {
                    if (data.error) {
                        showToast('Error: ' + data.error, 'error');
                        cancelBtn.textContent = 'Cancel';
                        cancelBtn.disabled = false;
                    } else {
                        showToast('Request cancelled', 'success');
                        pollRequestsStatus();
                    }
                })
                .catch(err => {
                    showToast('Cancel failed: ' + err.message, 'error');
                    cancelBtn.textContent = 'Cancel';
                    cancelBtn.disabled = false;
                });
            });
            actionBtns.appendChild(cancelBtn);
        } else {
            const resubmitBtn = document.createElement('button');
            resubmitBtn.className = 'req-action-btn';
            resubmitBtn.textContent = 'Resubmit';
            resubmitBtn.style.cssText = `
                font-size: 0.6rem;
                padding: 0.15rem 0.4rem;
                background: rgba(251,191,36,0.15);
                border: 1px solid rgba(251,191,36,0.3);
                border-radius: 4px;
                color: #fde68a;
                cursor: pointer;
            `;
            resubmitBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                resubmitBtn.textContent = 'Resubmitting...';
                resubmitBtn.disabled = true;
                fetch('/api/requests/resubmit/' + req.request_id, {
                    method: 'POST'
                })
                .then(r => r.json())
                .then(data => {
                    if (data.error) {
                        showToast('Error: ' + data.error, 'error');
                        resubmitBtn.textContent = 'Resubmit';
                        resubmitBtn.disabled = false;
                    } else {
                        showToast('Request resubmitted', 'success');
                        pollRequestsStatus();
                    }
                })
                .catch(err => {
                    showToast('Resubmit failed: ' + err.message, 'error');
                    resubmitBtn.textContent = 'Resubmit';
                    resubmitBtn.disabled = false;
                });
            });
            actionBtns.appendChild(resubmitBtn);
        }
        
        div.appendChild(actionBtns);


        return div;
    }

    function updateInspectorDetails(req) {
        const idEl = document.getElementById('inspect-id');
        const modelEl = document.getElementById('inspect-model');
        const typeEl = document.getElementById('inspect-type');
        const durationEl = document.getElementById('inspect-duration');
        const promptEl = document.getElementById('inspect-prompt');
        const thinkingContainer = document.getElementById('inspect-thinking-container');
        const thinkingEl = document.getElementById('inspect-thinking');
        const responseEl = document.getElementById('inspect-response');

        // List entries are summaries (no prompt/response/thinking); the detail
        // route supplies those. Until it lands, say so instead of pretending the
        // request was empty.
        // A detail fetch is only a fallback now: polls carry the full text.
        const pendingDetail = !Object.prototype.hasOwnProperty.call(req, 'prompt')
            && !Object.prototype.hasOwnProperty.call(req, 'response');
        
        const originEl = document.getElementById('inspect-origin');
        const ipEl = document.getElementById('inspect-ip');
        const ttftEl = document.getElementById('inspect-ttft');
        const tpsEl = document.getElementById('inspect-tps');

        if (idEl) idEl.textContent = req.request_id;
        if (modelEl) modelEl.textContent = req.model;
        
        const initiatedEl = document.getElementById('inspect-initiated');
        if (initiatedEl) initiatedEl.textContent = formatInitiatedTime(req.started_at);
        
        if (typeEl) typeEl.textContent = req.prompt_keeper ? `${req.type || 'unknown'} · warmup` : req.type;
        if (originEl) {
            originEl.textContent = req.prompt_keeper
                ? (req.request_source && req.request_source !== 'unknown'
                    ? `prompt-keeper (${req.request_source})`
                    : 'prompt-keeper')
                : (req.request_source || 'unknown');
        }
        const warmupNoteEl = document.getElementById('inspect-warmup-note');
        if (warmupNoteEl) {
            warmupNoteEl.classList.toggle('d-none', !req.prompt_keeper);
        }
        if (ipEl) ipEl.textContent = req.client_ip || 'unknown';
        const clientHostEl = document.getElementById('inspect-client-host');
        const hostIpsEl = document.getElementById('inspect-host-ip');
        const externalIpEl = document.getElementById('inspect-external-ip');
        if (clientHostEl) clientHostEl.textContent = req.client_host || '-';
        if (hostIpsEl) {
            hostIpsEl.textContent =
                requestsServerContext && Array.isArray(requestsServerContext.host_ips)
                    ? requestsServerContext.host_ips.join(', ')
                    : '-';
        }
        if (externalIpEl) externalIpEl.textContent = requestsServerContext?.external_ip || '-';
        if (ttftEl) ttftEl.textContent = req.ttft_seconds ? `${req.ttft_seconds}s` : '-';
        if (tpsEl) tpsEl.textContent = req.tps ? `${req.tps} tok/s` : '-';
        
        if (durationEl) {
            if (req.completed_at) {
                durationEl.textContent = `${req.duration_seconds}s (Finished)`;
                durationEl.style.color = 'var(--color-success)';
            } else {
                const elapsed = Math.round(Date.now() / 1000 - req.started_at);
                durationEl.textContent = `${elapsed}s (Active)`;
                durationEl.style.color = 'var(--color-secondary)';
            }
        }
        
        if (promptEl) promptEl.textContent = req.prompt || (pendingDetail ? 'Loading…' : '(Empty Prompt)');
        
        if (thinkingContainer && thinkingEl) {
            if (req.thinking) {
                thinkingContainer.classList.remove('d-none');
                const isNearBottomThinking = thinkingEl.scrollHeight - thinkingEl.clientHeight - thinkingEl.scrollTop < 40;
                thinkingEl.textContent = req.thinking;
                if (isNearBottomThinking || !req.completed_at) {
                    thinkingEl.scrollTop = thinkingEl.scrollHeight;
                }
            } else {
                thinkingContainer.classList.add('d-none');
                thinkingEl.textContent = '';
            }
        }
        
        if (responseEl) {
            if (pendingDetail) {
                responseEl.textContent = 'Loading…';
            } else if (req.type === 'image_generation' && req.images && req.images.length) {
                // Render a preview gallery of generated images (thumbnails, not full-size).
                let html = `<div style="display:flex; flex-wrap:wrap; gap:0.5rem;">`;
                req.images.forEach((img, i) => {
                    const src = img.type === 'url' ? img.data : `data:image/png;base64,${img.data}`;
                    html += `<img src="${src}" alt="generated ${i + 1}" title="Generated image ${i + 1}" ` +
                        `style="max-width:220px; max-height:220px; border-radius:6px; border:1px solid var(--border-color); cursor:pointer;" ` +
                        `onclick="window.open('${src}', '_blank')" />`;
                });
                html += `</div>`;
                responseEl.innerHTML = html;
            } else {
                const isNearBottom = responseEl.scrollHeight - responseEl.clientHeight - responseEl.scrollTop < 40;
                if (req.response) {
                    responseEl.textContent = req.response;
                } else if (req.error) {
                    // Failed request: surface WHY there is no output instead of a bare placeholder.
                    const reason = String(req.error).replace(/[<>&]/g, c => ({'<': '&lt;', '>': '&gt;', '&': '&amp;'}[c]));
                    responseEl.innerHTML =
                        `<div class="request-error-note" style="border:1px solid var(--color-danger, #ef4444); background:rgba(239,68,68,0.08); color:var(--color-danger, #f87171); border-radius:6px; padding:0.5rem 0.75rem; font-size:0.85rem;">` +
                        `<strong style="text-transform:uppercase; letter-spacing:0.04em;">Request failed</strong>` +
                        `<div style="margin-top:0.25rem; white-space:pre-wrap; word-break:break-word;">${reason}</div></div>`;
                } else {
                    responseEl.textContent = req.completed_at ? '(No Output)' : 'Generating output...';
                }
                if (isNearBottom || !req.completed_at) {
                    responseEl.scrollTop = responseEl.scrollHeight;
                }
            }
        }
    }

    let requestsControlsSetup = false;
    function setupRequestsControls() {
        const timezoneSelect = document.getElementById('requests-timezone-select');
        if (!timezoneSelect) return; // DOM not ready yet; retry next call

        // Populate options once. The guard resets if the select is ever found
        // empty again (e.g. markup replaced), so restore/listener are re-applied.
        if (timezoneSelect.options.length === 0) {
            requestsControlsSetup = false;
        }
        if (requestsControlsSetup && timezoneSelect.dataset.tzWired === '1') return;
        requestsControlsSetup = true;
        timezoneSelect.dataset.tzWired = '1';
        // Add default browser local timezone
        const localOption = document.createElement('option');
        localOption.value = 'local';
        localOption.textContent = `Local Time (${Intl.DateTimeFormat().resolvedOptions().timeZone})`;
        timezoneSelect.appendChild(localOption);

        // Add UTC option
        const utcOption = document.createElement('option');
        utcOption.value = 'UTC';
        utcOption.textContent = 'UTC';
        timezoneSelect.appendChild(utcOption);

        // Add all other supported timezones
        try {
            const timezones = Intl.supportedValuesOf('timeZone');
            timezones.forEach(tz => {
                if (tz !== 'UTC') { // Already added UTC
                    const opt = document.createElement('option');
                    opt.value = tz;
                    opt.textContent = tz;
                    timezoneSelect.appendChild(opt);
                }
            });
        } catch (e) {
            // Fallback common timezones if Intl.supportedValuesOf is not supported
            const fallbackTz = [
                "America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles",
                "Europe/London", "Europe/Paris", "Asia/Tokyo", "Asia/Shanghai", "Asia/Kolkata", "Australia/Sydney"
            ];
            fallbackTz.forEach(tz => {
                const opt = document.createElement('option');
                opt.value = tz;
                opt.textContent = tz;
                timezoneSelect.appendChild(opt);
            });
        }

        // Restore selection from localStorage; drop stale keys whose saved
        // value no longer matches any option so the select stays usable.
        const savedTz = localStorage.getItem('alpaca_requests_timezone');
        if (savedTz) {
            if ([...timezoneSelect.options].some(o => o.value === savedTz)) {
                timezoneSelect.value = savedTz;
            } else {
                localStorage.removeItem('alpaca_requests_timezone');
            }
        }

        // Delegated listener: matches by id so it keeps working even if the
        // select element is ever replaced after setup ran.
        document.addEventListener('change', (ev) => {
            if (!ev.target || ev.target.id !== 'requests-timezone-select') return;
            const sel = document.getElementById('requests-timezone-select');
            localStorage.setItem('alpaca_requests_timezone', sel ? sel.value : 'local');
            renderRequestsLists();
            if (selectedRequestId) {
                const selected = allRequestsMap.get(selectedRequestId);
                if (selected) updateInspectorDetails(selected);
            }
        });

        document.getElementById('btn-load-older-requests')?.addEventListener('click', () => {
            loadOlderRequests();
        });

        // The search box drives the server-side `?q=` filter, which looks inside
        // full prompts, not just the fields a card happens to show. Debounced so a
        // phone keyboard's per-key input events do not each start a poll.
        document.getElementById('requests-search-input')?.addEventListener('input', () => {
            if (requestsSearchTimer) clearTimeout(requestsSearchTimer);
            requestsSearchTimer = setTimeout(() => {
                requestsSearchTimer = null;
                pollRequestsStatus();
            }, 300);
        });

        // Coming back to a backgrounded tab should not wait out the interval.
        if (!setupRequestsControls.visibilityWired) {
            setupRequestsControls.visibilityWired = true;
            document.addEventListener('visibilitychange', () => {
                if (!document.hidden && requestsIntervalId) pollRequestsStatus();
            });
        }

        document.getElementById('btn-clear-requests')?.addEventListener('click', async () => {
            if (!confirm('Are you sure you want to clear completed requests history?')) {
                return;
            }
            try {
                const res = await fetch('/api/requests/clear', { method: 'POST' });
                if (res.ok) {
                    selectedRequestId = null;
                    const emptyEl = document.getElementById('request-inspector-empty');
                    const detailsEl = document.getElementById('request-inspector-details');
                    if (emptyEl) emptyEl.classList.remove('d-none');
                    if (detailsEl) detailsEl.classList.add('d-none');
                    pollRequestsStatus();
                }
            } catch (err) {
                console.error("Failed to clear requests history:", err);
            }
        });

        // Clipboard helper: navigator.clipboard only exists in secure contexts
        // (https/localhost). The dashboard is usually opened over plain HTTP
        // from another machine (e.g. a Mac on the LAN), where the API is
        // undefined - and Safari additionally requires focus/permission. So
        // always fall back to the textarea+execCommand path. Returns boolean.
        async function copyTextToClipboard(text) {
            const value = String(text ?? '');
            if (navigator.clipboard && window.isSecureContext) {
                try {
                    await navigator.clipboard.writeText(value);
                    return true;
                } catch (err) {
                    console.warn('Clipboard API failed, falling back:', err);
                }
            }
            try {
                const ta = document.createElement('textarea');
                ta.value = value;
                ta.setAttribute('readonly', '');
                ta.style.position = 'fixed';
                ta.style.top = '0';
                ta.style.opacity = '0';
                document.body.appendChild(ta);
                ta.focus();
                ta.select();
                ta.setSelectionRange(0, ta.value.length);
                const ok = document.execCommand('copy');
                ta.remove();
                // NOTE: Safari/WebKit returns undefined (not true) from
                // execCommand on success - only an explicit false means failure.
                return ok !== false;
            } catch (err) {
                console.error('Clipboard copy failed:', err);
                return false;
            }
        }

        function setupCopyButton(btnId, targetId) {
            document.getElementById(btnId)?.addEventListener('click', async () => {
                const el = document.getElementById(targetId);
                const btn = document.getElementById(btnId);
                if (!el || !btn) return;

                const ok = await copyTextToClipboard(el.textContent);
                const originalText = btn.textContent;
                btn.textContent = ok ? '✅ Copied!' : '❌ Copy failed';
                setTimeout(() => {
                    btn.textContent = originalText;
                }, 1500);
            });
        }

        setupCopyButton('btn-copy-prompt', 'inspect-prompt');
        setupCopyButton('btn-copy-thinking', 'inspect-thinking');
        setupCopyButton('btn-copy-response', 'inspect-response');

        document.getElementById('btn-copy-request-details')?.addEventListener('click', async () => {
            const req = allRequestsMap.get(selectedRequestId);
            if (!req) return;
            const cap = (text, max = 8000) => {
                const s = String(text ?? '');
                return s.length > max ? `${s.slice(0, max)}... [truncated]` : s;
            };
            const ctx = requestsServerContext || {};
            const copyOrigin = req.prompt_keeper
                ? (req.request_source && req.request_source !== 'unknown'
                    ? `prompt-keeper (${req.request_source})`
                    : 'prompt-keeper')
                : (req.request_source || 'unknown');
            const lines = [
                `Request ID: ${req.request_id}`,
                `Type: ${req.prompt_keeper ? `${req.type} (warmup, num_predict=1)` : req.type}`,
                `Model: ${req.model || '-'}`,
                `Initiated: ${formatInitiatedTime(req.started_at)}`,
                req.completed_at
                    ? `Duration: ${req.duration_seconds}s (Finished)`
                    : `Duration: ${Math.round(Date.now() / 1000 - (req.started_at || 0))}s (Active)`,
                `Origin: ${copyOrigin}`,
                `Client Host: ${req.client_host || '-'}`,
                `Client IP: ${req.client_ip || '-'}`,
                `Host IPs: ${(Array.isArray(ctx.host_ips) ? ctx.host_ips.join(', ') : '') || '-'}`,
                `External IP: ${ctx.external_ip || '-'}`,
                `TTFT: ${req.ttft_seconds ? `${req.ttft_seconds}s` : '-'}`,
                `TPS: ${req.tps ? `${req.tps} tok/s` : '-'}`,
            ];
            if (req.error) {
                lines.push(`Error: ${cap(req.error)}`);
            }
            lines.push('', '--- Prompt ---', cap(req.prompt || req.prompt_preview || '(Empty Prompt)'));
            if (req.thinking) {
                lines.push('', '--- Thinking ---', cap(req.thinking));
            }
            lines.push('', '--- Response ---', cap(req.response || '(No Response)'));
            const text = lines.join('\n');
            const ok = await copyTextToClipboard(text);
            showToast(
                ok ? 'Request details copied to clipboard' : 'Copy failed - select the text manually',
                ok ? 'success' : 'error'
            );
        });
    }

    // Fetch and display available models in configurations sidebar with lifecycle tracking
    async function loadModels() {
        try {
            logToTerminal("Fetching available models & benchmark tracking...");
            const [modelsRes, trackingRes, onlineRes, providersRes] = await Promise.allSettled([
                fetch('/api/models'),
                fetch('/api/models/tracking'),
                fetch('/api/models/online'),
                fetch('/api/online/providers')
            ]);

            const modelsData = modelsRes.status === 'fulfilled' ? await modelsRes.value.json() : { models: [] };
            const trackingData = trackingRes.status === 'fulfilled' ? await trackingRes.value.json() : { all_tracked: {}, counts: {} };
            const onlineData = onlineRes.status === 'fulfilled' ? await onlineRes.value.json() : { models: [] };
            if (providersRes.status === 'fulfilled' && providersRes.value.ok) {
                try {
                    const providerData = await providersRes.value.json();
                    configuredProviders = providerData.configured || {};
                } catch (_err) {
                    // Leave configuredProviders unchanged if the response is not JSON.
                }
            }

            availableModels = modelsData.models || [];
            const trackedMap = trackingData.all_tracked || {};
            // A model whose provider no longer has credentials is not offered any more.
            const onlineModels = (onlineData.models || []).filter(providerStillAvailable);

            modelCheckboxes.innerHTML = '';
            
            if (availableModels.length === 0 && onlineModels.length === 0) {
                modelCheckboxes.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">No models detected</div>`;
                return;
            }

            let newCount = 0;
            let benchCount = 0;

            function getTrackedMeta(modelId) {
                if (!modelId) return {};
                if (trackedMap[modelId]) return trackedMap[modelId];
                const clean = String(modelId).trim();
                const isOnline = isOnlineModelName(clean);

                if (isOnline) {
                    // For online models, strictly match online provider keys
                    const withoutPrefix = clean.includes(':') ? clean.substring(clean.indexOf(':') + 1) : clean;
                    for (const [k, v] of Object.entries(trackedMap)) {
                        if (!isOnlineModelName(k)) continue;
                        if (k === clean || k === withoutPrefix) return v;
                        if (k.includes(':') && k.substring(k.indexOf(':') + 1) === withoutPrefix) return v;
                    }
                    return {};
                }

                // For local models, strictly match local keys
                for (const [k, v] of Object.entries(trackedMap)) {
                    if (isOnlineModelName(k)) continue;
                    if (k === clean) return v;
                    if (k.replace(/--/g, ':') === clean.replace(/--/g, ':')) return v;
                    if (k.replace(/[:/.]/g, '_') === clean.replace(/[:/.]/g, '_')) return v;
                    if (k.replace(/:latest$/, '') === clean.replace(/:latest$/, '')) return v;
                }
                return {};
            }

            function createModelCheckboxItem(id, displayName, isOnline = false, isFree = false) {
                const meta = getTrackedMeta(id);
                const isBenchmarked = !!(meta.benchmark_count && meta.benchmark_count > 0);
                const isNew = !isBenchmarked;

                if (isNew) newCount++;
                if (isBenchmarked) benchCount++;

                const item = document.createElement('label');
                item.className = 'checkbox-item';
                item.setAttribute('data-status', isNew ? 'new' : 'benchmarked');

                const input = document.createElement('input');
                input.type = 'checkbox';
                input.value = id;
                input.checked = false;

                const parsed = parseModelDisplay(id);
                const readableName = isOnline
                    ? (parsed.shortName || displayName || id)
                    : (displayName || parsed.shortName);

                const span = document.createElement('span');
                span.className = 'checkbox-label model-checkbox-body';

                let badgesHtml = '';
                if (isOnline && parsed.providerLabel) {
                    badgesHtml += `<span class="model-provider-pill">${escapeHtml(parsed.providerLabel)}</span>`;
                }
                if (isFree) {
                    badgesHtml += '<span style="font-size:0.62rem; background:rgba(34,197,94,0.15); color:#22c55e; padding:1px 5px; border-radius:4px; font-weight:700;">FREE</span>';
                }
                if (isNew) {
                    badgesHtml += '<span style="font-size:0.62rem; background:rgba(16,185,129,0.15); color:#34d399; border:1px solid rgba(16,185,129,0.3); padding:1px 5px; border-radius:4px; font-weight:700;" title="Newly added model awaiting benchmark">🆕 NEW</span>';
                } else if (isBenchmarked) {
                    const score = meta.latest_score !== undefined && meta.latest_score !== null ? `${meta.latest_score}%` : 'Done';
                    badgesHtml += `<span class="badge-benchmarked-score" data-model="${escapeHtml(id)}" style="font-size:0.64rem; background:rgba(99,102,241,0.22); color:#a5b4fc; border:1px solid rgba(99,102,241,0.45); padding:1px 6px; border-radius:4px; font-weight:700; cursor:pointer; display:inline-flex; align-items:center; gap:2px; transition:all 0.15s ease-in-out;" title="Click to view latest test results for ${escapeHtml(readableName)} (${meta.benchmark_count}x runs | Last: ${escapeHtml(meta.last_benchmarked_at || 'Unknown')})">📊 ${score} ↗</span>`;
                }
                badgesHtml += `<span class="badge-manage-delete" data-model="${escapeHtml(id)}" role="button" tabindex="0" title="Delete ${escapeHtml(readableName)} and/or its benchmark data">🗑 Delete</span>`;

                span.innerHTML = `<span class="model-checkbox-name" title="${escapeHtml(id)}">${escapeHtml(readableName)}</span><span class="model-checkbox-badges">${badgesHtml}</span>`;

                const badgeEl = span.querySelector('.badge-benchmarked-score');
                if (badgeEl) {
                    badgeEl.addEventListener('mouseenter', () => {
                        badgeEl.style.background = 'rgba(99,102,241,0.45)';
                        badgeEl.style.borderColor = '#818cf8';
                        badgeEl.style.color = '#ffffff';
                        badgeEl.style.transform = 'scale(1.05)';
                    });
                    badgeEl.addEventListener('mouseleave', () => {
                        badgeEl.style.background = 'rgba(99,102,241,0.22)';
                        badgeEl.style.borderColor = 'rgba(99,102,241,0.45)';
                        badgeEl.style.color = '#a5b4fc';
                        badgeEl.style.transform = 'none';
                    });
                    badgeEl.addEventListener('click', (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        navigateToModelTests(id);
                    });
                }

                const manageDeleteBadge = span.querySelector('.badge-manage-delete');
                if (manageDeleteBadge) {
                    const triggerDeleteModal = (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        openDeleteModelModal({
                            modelId: id,
                            displayName: readableName,
                            isOnline,
                            hasBenchmarks: isBenchmarked,
                            benchmarkCount: Number(meta.benchmark_count || 0),
                        });
                    };
                    manageDeleteBadge.addEventListener('click', triggerDeleteModal);
                    manageDeleteBadge.addEventListener('keydown', (e) => {
                        if (e.key === 'Enter' || e.key === ' ') triggerDeleteModal(e);
                    });
                }

                item.appendChild(input);
                item.appendChild(span);
                return item;
            }

            // Local Models
            availableModels.forEach((model) => {
                const item = createModelCheckboxItem(model, model, false, false);
                modelCheckboxes.appendChild(item);
            });

            // Online Models (both active selected and any past benchmarked online models)
            const activeOnlineIds = new Set(onlineModels.map((m) => m.id));
            const pastOnlineModels = [];
            for (const [trackedId, tMeta] of Object.entries(trackedMap)) {
                if (
                    isOnlineModelName(trackedId) &&
                    providerStillAvailable(trackedId) &&
                    !activeOnlineIds.has(trackedId) &&
                    !tMeta.hidden_from_selection &&
                    tMeta.benchmark_count > 0
                ) {
                    pastOnlineModels.push({
                        id: trackedId,
                        name: trackedId,
                        label: trackedId,
                        free: false,
                    });
                }
            }

            const allDisplayOnline = [...onlineModels, ...pastOnlineModels];
            if (allDisplayOnline.length > 0) {
                const sep = document.createElement('div');
                sep.className = 'online-models-separator';
                sep.style.fontSize = '0.7rem';
                sep.style.fontWeight = '700';
                sep.style.color = 'var(--color-primary)';
                sep.style.margin = '0.75rem 0 0.35rem 0';
                sep.style.textTransform = 'uppercase';
                sep.style.letterSpacing = '0.05em';
                sep.textContent = '- Online Provider Models -';
                modelCheckboxes.appendChild(sep);

                allDisplayOnline.forEach((m) => {
                    const item = createModelCheckboxItem(m.id, m.label || m.name, true, !!m.free);
                    modelCheckboxes.appendChild(item);
                });
            }

            // Update UI count badges
            const totalModels = availableModels.length + allDisplayOnline.length;
            const cntAll = document.getElementById('cnt-models-all');
            const cntNew = document.getElementById('cnt-models-new');
            const cntBench = document.getElementById('cnt-models-benchmarked');
            if (cntAll) cntAll.textContent = totalModels;
            if (cntNew) cntNew.textContent = newCount;
            if (cntBench) cntBench.textContent = benchCount;
            
            populateModelSwitcher(availableModels);
            logToTerminal(`Discovered ${availableModels.length} local + ${onlineModels.length} online models (${newCount} new, ${benchCount} benchmarked)`, 'success');
        } catch (err) {
            logToTerminal(`Failed to discover models: ${err.message}`, 'error');
        }
    }

    // Fetch and display available tests in configurations sidebar
    async function loadTests() {
        try {
            logToTerminal("Fetching available test cases...");
            const res = await fetch('/api/tests');
            const data = await res.json();
            
            const tests = data.tests || [];
            testCheckboxes.innerHTML = '';
            
            if (tests.length === 0) {
                testCheckboxes.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">No test cases detected</div>`;
                return;
            }

            tests.forEach((test) => {
                const item = document.createElement('label');
                item.className = 'checkbox-item';
                
                const input = document.createElement('input');
                input.type = 'checkbox';
                input.value = test.id;
                input.checked = true;
                
                const span = document.createElement('span');
                span.className = 'checkbox-label';
                span.textContent = `${test.category.toUpperCase()}: ${test.label}`;
                
                item.appendChild(input);
                item.appendChild(span);
                testCheckboxes.appendChild(item);
            });

            await applyResumeDeselect();

            logToTerminal(`Loaded ${tests.length} benchmark test cases`, 'success');
        } catch (err) {
            logToTerminal(`Failed to load tests: ${err.message}`, 'error');
        }
    }

    // Populate the benchmark GROUP multi-select from the backend's universal grader.
    async function loadBenchmarkGroups() {
        if (!groupCheckboxes) return;
        try {
            const res = await fetch('/api/benchmark/groups', { signal: AbortSignal.timeout(5000) });
            if (!res.ok) throw new Error(`status ${res.status}`);
            const data = await res.json();
            const groups = Array.isArray(data) ? data : (data.groups || []);
            const groupLabels = {
                frontier_diagnostics: 'Frontier Diagnostics',
                quick_benchmark: `⚡ Quick Benchmark (${(data.quick_benchmark || []).length} all-round tests)`,
                vision: '👁 Vision (image input)',
            };
            groupCheckboxes.innerHTML = '';
            if (groups.length === 0) {
                groupCheckboxes.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">No groups available</div>`;
                return;
            }
            groups.forEach((grp) => {
                const item = document.createElement('label');
                item.className = 'checkbox-item';
                const input = document.createElement('input');
                input.type = 'checkbox';
                input.value = grp;
                input.checked = false; // default: run all groups
                const span = document.createElement('span');
                span.className = 'checkbox-label';
                span.textContent = groupLabels[grp] || grp.replace(/_/g, ' ');
                item.appendChild(input);
                item.appendChild(span);
                groupCheckboxes.appendChild(item);
            });
            logToTerminal(`Loaded ${groups.length} benchmark groups`, 'success');
        } catch (err) {
            logToTerminal(`Failed to load benchmark groups: ${err.message}`, 'error');
            groupCheckboxes.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">Could not load groups</div>`;
        }
    }

    // Pre-deselect tests already completed for the selected model(s) when Resume is on.
    // Completed = present in the model's per-model result file (pass or fail). Re-checking
    // a test (or turning Resume off) re-includes it for a (re)run that overwrites it.
    async function applyResumeDeselect() {
        const resumeChk = document.getElementById('chk-resume');
        if (!resumeChk || !resumeChk.checked) return;
        const selected = getSelectedModels();
        if (selected.length !== 1) return; // only meaningful for a single-model run
        const model = selected[0];
        try {
            const res = await fetch(`/api/benchmarks/completed?model=${encodeURIComponent(model)}`);
            if (!res.ok) return;
            const data = await res.json();
            const done = new Set(data.completed || []);
            if (done.size === 0) return;
            let deselected = 0;
            testCheckboxes.querySelectorAll('input[type="checkbox"]').forEach((box) => {
                if (done.has(box.value)) {
                    box.checked = false;
                    deselected++;
                }
            });
            if (deselected > 0) {
                logToTerminal(`Resume: pre-deselected ${deselected} already-completed tests for ${model}`, 'info');
            }
        } catch (err) {
            /* non-fatal: resume still enforced server-side */
        }
    }

    function wireResumeDeselect() {
        const resumeChk = document.getElementById('chk-resume');
        if (resumeChk) {
            resumeChk.addEventListener('change', () => {
                if (resumeChk.checked) {
                    applyResumeDeselect();
                } else {
                    // Re-enable every test when resume is turned off.
                    testCheckboxes.querySelectorAll('input[type="checkbox"]').forEach((box) => { box.checked = true; });
                }
            });
            // Re-apply whenever the model selection changes.
            modelCheckboxes.querySelectorAll('input[type="checkbox"]').forEach((box) => {
                box.addEventListener('change', () => applyResumeDeselect());
            });
        }
    }
    function escapeHtml(s) {
        return String(s == null ? '' : s)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function gradeForScore(score) {
        if (score === undefined || score === null || Number.isNaN(Number(score))) return '-';
        const p = Number(score);
        if (p >= 90) return 'A';
        if (p >= 80) return 'B';
        if (p >= 70) return 'C';
        if (p >= 60) return 'D';
        return 'F';
    }

    let ALL_TESTS = [];
    let TEST_BROWSER_FILTER = { q: '', kind: 'all', status: 'all', model: '', date_from: '', date_to: '' };

    const TEST_KIND_ICON = { text: '📝', image: '🖼️', html: '🌐', node: '⚡', multistep: '🕹️', shared_llm: '🧠' };

    // Effective last-run date (YYYY-MM-DD) for a test: per-model when a model
    // filter is active, otherwise the test's overall last run. '' when never run.
    function _testRunDate(t, modelFilter) {
        let run = t.last_run || '';
        if (modelFilter) {
            const tested = (t.models_tested || []);
            const lastRuns = t.models_last_run || {};
            const hit = tested.find(m => m === modelFilter || m.includes(modelFilter) || modelFilter.includes(m));
            if (!hit) return '';
            run = lastRuns[hit] || '';
        }
        return String(run || '').slice(0, 10);
    }

    function _testMatchesFilter(t) {
        const q = (TEST_BROWSER_FILTER.q || '').trim().toLowerCase();
        const kind = TEST_BROWSER_FILTER.kind || 'all';
        const status = TEST_BROWSER_FILTER.status || 'all';
        const modelFilter = TEST_BROWSER_FILTER.model || '';
        const dateFrom = TEST_BROWSER_FILTER.date_from || '';
        const dateTo = TEST_BROWSER_FILTER.date_to || '';
        if (kind !== 'all' && (t.kind || 'text').toLowerCase() !== kind) return false;
        if (status === 'tested' && (!t.models_tested_count || t.models_tested_count === 0)) return false;
        if (status === 'untested' && (t.models_tested_count > 0)) return false;
        if (status === 'outdated' && !t.is_out_of_date) return false;
        if (modelFilter) {
            const tested = (t.models_tested || []);
            const hit = tested.some(m => m === modelFilter || m.includes(modelFilter) || modelFilter.includes(m));
            if (!hit) return false;
        }
        if (dateFrom || dateTo) {
            const d = _testRunDate(t, modelFilter);
            if (!d) return false;
            if (dateFrom && d < dateFrom) return false;
            if (dateTo && d > dateTo) return false;
        }
        if (!q) return true;
        return (
            (t.label || '').toLowerCase().includes(q) ||
            (t.id || '').toLowerCase().includes(q) ||
            (t.category || '').toLowerCase().includes(q)
        );
    }

    function _testCardHtml(t) {
        const kind = (t.kind || 'text').toLowerCase();
        const icon = TEST_KIND_ICON[kind] || '📝';
        const atts = t.attachments || [];
        const attBadges = atts.length
            ? `<span class="test-card-att">📎 ${atts.length}</span>`
            : '';

        let runsBadge = '';
        if (t.models_tested_count > 0) {
            const passedInfo = `${t.models_passed_count}/${t.models_tested_count} passed`;
            runsBadge = `<span class="test-card-runs tested" title="Tested on ${t.models_tested_count} model(s): ${escapeHtml((t.models_tested || []).join(', '))}">⚡ ${t.models_tested_count} model${t.models_tested_count === 1 ? '' : 's'} (${passedInfo})</span>`;
        } else {
            runsBadge = `<span class="test-card-runs none" title="Not tested on any models yet">⚪ No runs</span>`;
        }

        const outdatedBadge = t.is_out_of_date
            ? `<span class="test-card-outdated" title="Test was updated since previous benchmark runs (${escapeHtml((t.out_of_date_models || []).join(', '))})">⚠️ Outdated</span>`
            : '';

        const ratingsHtml = _testCardRatingsHtml(t);

        const lastRunDate = String(t.last_run || '').slice(0, 10);
        const lastRunHtml = lastRunDate
            ? `<div class="test-card-lastrun" title="Last run: ${escapeHtml(String(t.last_run))}">📅 ${escapeHtml(lastRunDate)}</div>`
            : '';
        const runBtnHtml = kind === 'shared_llm'
            ? `<span class="test-card-suite" title="SharedLLM suite task - open to view stats and rerun">🧠 Suite</span>`
            : `<button class="test-card-run-btn" title="Run the winning model's code in an expanded window / terminal">▶ Run</button>`;

        return `<div class="test-card" data-test-id="${t.id}" role="button" tabindex="0">
            <div class="test-card-top">
                <span class="kind-badge kind-${kind}">${icon} ${kind}</span>
                ${attBadges}
                ${outdatedBadge}
            </div>
            <div class="test-card-label" title="${escapeHtml(t.label)}">${escapeHtml(t.label)}</div>
            ${lastRunHtml}
            ${ratingsHtml}
            <div class="test-card-footer">
                <div class="test-card-cat">${escapeHtml((t.category || '').toUpperCase())}</div>
                ${runsBadge}
                ${runBtnHtml}
                <button class="test-card-delete-btn history-delete-btn" title="Remove this test from the browser (does not delete files)">✕</button>
            </div>
        </div>`;
    }

    function _testCardRatingsHtml(t) {
        const tested = t.models_tested || [];
        const scores = t.models_scores || {};
        if (!tested.length) return '';
        const saved = _loadHumanRatings(t.id) || {};
        const tokens = t.models_tokens || {};
        const latencies = t.models_latency || {};
        const speeds = t.models_speed || {};
        const passed = t.models_passed || [];
        // A "physical" score is a concrete benchmark score that clears the
        // passing bar - only then is a model genuinely the winner. If no model
        // has passed (all attempts failed the expectations / lint / run), the
        // benchmark is still "undefeated": show that state instead of crowning
        // a winner that doesn't exist.
        const winners = tested.filter((m) => passed.includes(m));
        if (!winners.length) {
            const bestScore = tested
                .map((m) => ({ m, s: Number(scores[m]) || 0 }))
                .sort((a, b) => b.s - a.s)[0];
            const bestTxt = bestScore ? `${Math.round(bestScore.s)}` : '-';
            return `<div class="test-card-ratings">
                <div class="top-rated undefeated" title="No model has passed this benchmark yet - it's still undefeated">
                    <span class="top-rated-label">🛡️ Unbeaten</span>
                    <span class="top-rated-score">best attempt ${bestTxt}</span>
                </div>
            </div>`;
        }
        // Winning model: highest total points - benchmark score plus the
        // human star bonus (30/star, 15/half star, 150 for all five).
        // Unrated models rank on their plain benchmark score.
        const best = winners.slice().sort((a, b) =>
            _modelTotalPoints(b, scores, saved) - _modelTotalPoints(a, scores, saved)
        )[0];
        const bestScore = scores[best] != null ? Math.round(Number(scores[best])) : '-';
        const starCount = saved[best] || 0;
        const totalPts = _modelTotalPoints(best, scores, saved);
        const starsHtml = starCount > 0
            ? `<span class="top-rated-human" title="Human rating: ${starCount}/5 (+${_starPoints(starCount)} pts)">${_starDisplayHtml(starCount)}</span>`
            : `<span class="top-rated-human unrated" title="No human rating yet">☆☆☆☆☆</span>`;
        const scoreHtml = starCount > 0
            ? `<span class="top-rated-score" title="${bestScore} code + ${_starPoints(starCount)} star points = ${totalPts} ranking points">${totalPts} pts</span>`
            : `<span class="top-rated-score" title="Benchmark score (no human rating yet)">score ${bestScore}</span>`;
        const specParts = [];
        if (tokens[best] != null && Number.isFinite(Number(tokens[best]))) {
            specParts.push(`⚡ ${Number(tokens[best]).toLocaleString()} tok`);
        }
        const timeSec = latencies[best] != null ? Number(latencies[best]) : null;
        if (timeSec != null && Number.isFinite(timeSec)) {
            specParts.push(`⏱ ${timeSec >= 60 ? (timeSec / 60).toFixed(1) + 'm' : timeSec.toFixed(1) + 's'}`);
        }
        if (speeds[best] != null && Number.isFinite(Number(speeds[best]))) {
            specParts.push(`🚀 ${Number(speeds[best]).toFixed(1)} tok/s`);
        }
        const specsHtml = specParts.length
            ? `<span class="top-rated-specs">${specParts.join(' · ')}</span>`
            : '';
        return `<div class="test-card-ratings">
            <div class="top-rated" title="Winning model: ${escapeHtml(best)} - click to preview/rate/view all models">
                <span class="top-rated-label">🏆 ${escapeHtml(truncateModelName(best))}</span>
                ${scoreHtml}
                ${starsHtml}
            </div>
            ${specsHtml}
        </div>`;
    }

    // Server-backed human ratings: canonical store is GET/POST /api/ratings
    // (data/human_ratings.json on the host). localStorage is only an offline
    // mirror so ratings survive across browsers/machines.
    let SERVER_RATINGS_CACHE = null; // null = not yet fetched; {} = fetched
    let SERVER_RATINGS_PROMISE = null;

    async function fetchServerRatings() {
        if (SERVER_RATINGS_PROMISE) return SERVER_RATINGS_PROMISE;
        SERVER_RATINGS_PROMISE = (async () => {
            try {
                const res = await fetch('/api/ratings');
                if (!res.ok) throw new Error(`HTTP ${res.status}`);
                const j = await res.json();
                const srv = (j && j.ratings && typeof j.ratings === 'object') ? j.ratings : {};
                SERVER_RATINGS_CACHE = srv;
                // Merge in any local-only ratings that haven't been pushed yet
                // (e.g. rated while offline) and keep localStorage in sync.
                try {
                    const raw = localStorage.getItem('alpaca_human_ratings');
                    if (raw) {
                        const localAll = JSON.parse(raw) || {};
                        let merged = false;
                        for (const [tid, models] of Object.entries(localAll)) {
                            if (!SERVER_RATINGS_CACHE[tid]) { SERVER_RATINGS_CACHE[tid] = {}; merged = true; }
                            for (const [m, v] of Object.entries(models)) {
                                if (!(m in SERVER_RATINGS_CACHE[tid])) {
                                    SERVER_RATINGS_CACHE[tid][m] = v;
                                    merged = true;
                                }
                            }
                        }
                        if (merged) {
                            // Keep server in sync opportunistically (per-entry push)
                            for (const [tid2, models2] of Object.entries(localAll)) {
                                for (const [m2, v2] of Object.entries(models2)) {
                                    if (srv[tid2] && (m2 in srv[tid2])) continue;
                                    fetch('/api/ratings', {
                                        method: 'POST',
                                        headers: { 'Content-Type': 'application/json' },
                                        body: JSON.stringify({ testId: tid2, model: m2, rating: v2 })
                                    }).catch(() => {});
                                }
                            }
                        }
                    }
                } catch (_) {}
                try { localStorage.setItem('alpaca_human_ratings', JSON.stringify(SERVER_RATINGS_CACHE)); } catch (_) {}
                // Re-render any visible rating surfaces
                if (typeof renderRatingsBoard === 'function') try { renderRatingsBoard(); } catch (_) {}
                if (typeof renderTestBrowser === 'function' && Array.isArray(ALL_TESTS) && ALL_TESTS.length) try { renderTestBrowser(); } catch (_) {}
                // If a preview modal is open, refresh its rating rows
                if (ACTIVE_PREVIEW && ACTIVE_PREVIEW.testId && typeof renderTestPreviewRatings === 'function') {
                    const t = ALL_TESTS.find(x => x.id === ACTIVE_PREVIEW.testId);
                    if (t) try { renderTestPreviewRatings(t); } catch (_) {}
                }
                return SERVER_RATINGS_CACHE;
            } catch (e) {
                try {
                    const raw = localStorage.getItem('alpaca_human_ratings');
                    SERVER_RATINGS_CACHE = raw ? (JSON.parse(raw) || {}) : {};
                } catch (_) { SERVER_RATINGS_CACHE = {}; }
                return SERVER_RATINGS_CACHE;
            }
        })();
        return SERVER_RATINGS_PROMISE;
    }
    // Kick off a load early so the first card render already has server data
    // when possible; failures fall back to localStorage transparently.
    fetchServerRatings();

    function _loadHumanRatings(testId) {
        if (SERVER_RATINGS_CACHE !== null) {
            return SERVER_RATINGS_CACHE[testId] || {};
        }
        try {
            const raw = localStorage.getItem('alpaca_human_ratings');
            if (!raw) return {};
            const all = JSON.parse(raw);
            return all[testId] || {};
        } catch (e) {
            return {};
        }
    }

    // Human star ratings convert into ranking points on top of the benchmark
    // (code) score: each full star is worth 30 points, a half star 15, so all
    // 5 stars add up to 150. A model's ranking total for a benchmark is its
    // benchmark score plus its star points; unrated models simply keep their
    // raw code score.
    const STAR_POINTS_PER_STAR = 30;

    function _starPoints(stars) {
        return Math.round((Number(stars) || 0) * STAR_POINTS_PER_STAR);
    }

    function _modelTotalPoints(model, scores, ratings) {
        const codeScore = Number(scores ? scores[model] : 0) || 0;
        return Math.round(codeScore) + _starPoints(ratings ? ratings[model] : 0);
    }

    // Run the winning model's generated code from a Test Browser card directly,
    // mirroring the featured "winner" action inside the preview modal: HTML/JS UI
    // opens in a new browser window, non-HTML UI launches the sandbox viewer,
    // and CLI code runs in the terminal. Rerunning a benchmark is done from the
    // preview modal ("Rerun for selected models") where the stats table lives.
    async function runWinningFromCard(t, anchorBtn) {
        const originalLabel = anchorBtn.textContent;
        anchorBtn.disabled = true;
        anchorBtn.innerHTML = '<span class="loader"></span>';
        try {
            const res = await fetch(`/api/tests/${encodeURIComponent(t.id)}/responses`);
            if (!res.ok) throw new Error('Failed to load stored results');
            const data = await res.json();
            const responses = Array.isArray(data) ? data : (data.responses || []);
            const scores = t.models_scores || {};
            // Same ranking as the card winner: benchmark score + star bonus.
            const savedRatings = _loadHumanRatings(t.id) || {};
            let winnerName = null;
            (t.models_tested || []).forEach((m) => {
                if (winnerName === null) winnerName = m;
                else if (_modelTotalPoints(m, scores, savedRatings) > _modelTotalPoints(winnerName, scores, savedRatings)) winnerName = m;
            });
            const winnerRow = winnerName === null || !responses.length
                ? null
                : responses.find((r) => r.model === winnerName) || responses[0];
            if (!winnerRow || !winnerRow.response) {
                showToast('No stored result to run for this benchmark yet.', 'error');
                return;
            }
            const isUi = t.type === 'ui';
            const isHtml = !!winnerRow.is_html;
            if (isHtml) {
                openExpandedRunner(winnerRow.response, winnerRow.model, winnerRow.thinking);
            } else if (isUi) {
                openUiViewer(winnerRow.response, winnerRow.model, winnerRow.thinking);
            } else {
                openExpandedRunner(winnerRow.response, winnerRow.model, winnerRow.thinking);
            }
        } catch (err) {
            showToast(`Failed to run winning result: ${err.message}`, 'error');
        } finally {
            anchorBtn.disabled = false;
            anchorBtn.textContent = originalLabel;
        }
    }

    function _saveHumanRating(testId, model, val) {
        try {
            if (SERVER_RATINGS_CACHE === null) SERVER_RATINGS_CACHE = {};
            if (!SERVER_RATINGS_CACHE[testId]) SERVER_RATINGS_CACHE[testId] = {};
            if (val === 0 || val == null) {
                delete SERVER_RATINGS_CACHE[testId][model];
                if (Object.keys(SERVER_RATINGS_CACHE[testId]).length === 0) delete SERVER_RATINGS_CACHE[testId];
            } else {
                SERVER_RATINGS_CACHE[testId][model] = val;
            }
            localStorage.setItem('alpaca_human_ratings', JSON.stringify(SERVER_RATINGS_CACHE));
        } catch (e) { /* storage unavailable - ignore */ }
        // Fire-and-forget sync to the server so other browsers see it
        try {
            fetch('/api/ratings', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ testId: testId, model: model, rating: val })
            }).catch(() => {});
        } catch (_) {}
    }

    function _loadAllHumanRatings() {
        if (SERVER_RATINGS_CACHE !== null) return SERVER_RATINGS_CACHE;
        try {
            const raw = localStorage.getItem('alpaca_human_ratings');
            return raw ? JSON.parse(raw) || {} : {};
        } catch (e) {
            return {};
        }
    }

    // Render 5 star slots with fractional fill (0.0-5.0 in 0.5 steps).
    // Each slot draws an SVG star twice: a gray base plus a gold overlay
    // clipped with clip-path inset, so a 0.5 rating is an exact half star
    // (font-metrics independent - text-clipping rendered ~2/3 instead).
    const STAR_SVG_PATH = 'M12 2.2l2.98 6.04 6.67.97-4.83 4.7 1.14 6.64L12 17.42l-5.96 3.13 1.14-6.64-4.83-4.7 6.67-.97z';

    function _starDisplayHtml(rating, interactive) {
        const r = Math.max(0, Math.min(5, Number(rating) || 0));
        const slots = [];
        for (let pos = 1; pos <= 5; pos++) {
            const frac = Math.max(0, Math.min(1, r - (pos - 1)));
            const attrs = interactive
                ? ' role="button" tabindex="0" title="Rate 1-5 (click left half for .5)"'
                : '';
            slots.push(
                `<span class="star-slot" data-pos="${pos}"${attrs} aria-label="${r}/5">` +
                    `<svg class="star-svg" viewBox="0 0 24 24" aria-hidden="true">` +
                        `<path class="star-bg" d="${STAR_SVG_PATH}"></path>` +
                        (frac > 0
                            ? `<path class="star-fill" style="clip-path:inset(0 ${(100 - frac * 100).toFixed(2)}% 0 0)" d="${STAR_SVG_PATH}"></path>`
                            : '') +
                    `</svg>` +
                `</span>`
            );
        }
        return slots.join('');
    }

    // Wire click/keyboard interaction on .star-slot elements inside a container.
    // Clicking the left half of a star sets that star minus 0.5; the right half
    // sets the full star. onChange receives the new rating (0.5 increments).
    function _bindStarSlots(container, onChange) {
        container.querySelectorAll('.star-slot').forEach((slot) => {
            const pos = Number(slot.dataset.pos);
            const set = (val) => onChange(Math.max(0, Math.min(5, val)));
            const click = (e) => {
                e.stopPropagation();
                const rect = slot.getBoundingClientRect();
                const half = (e.clientX - rect.left) < rect.width / 2;
                set(half ? pos - 0.5 : pos);
            };
            slot.addEventListener('click', click);
            slot.addEventListener('keydown', (e) => {
                if (e.key === 'ArrowLeft') { e.preventDefault(); set(pos - 0.5); }
                else if (e.key === 'ArrowRight') { e.preventDefault(); set(pos); }
                else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); set(pos); }
            });
        });
    }

    // Active preview-modal context: stored so a rating change can re-rank and
    // re-render the featured winning result (and its screenshot) in place.
    let ACTIVE_PREVIEW = null; // { testId, responses }

    function renderTestPreviewRatings(t) {
        const el = document.getElementById('test-preview-ratings');
        if (!el) return;
        const tested = t.models_tested || [];
        const scores = t.models_scores || {};
        if (!tested.length) {
            el.innerHTML = '';
            return;
        }
        const saved = _loadHumanRatings(t.id) || {};
        // Rank by total points (benchmark score + star bonus, 30/star).
        // Unrated models keep their plain benchmark score.
        const ranked = tested.slice().sort((a, b) =>
            _modelTotalPoints(b, scores, saved) - _modelTotalPoints(a, scores, saved));
        const rows = ranked.map((m, rIdx) => {
            const rating = saved[m] || 0;
            const score = scores[m] != null ? `${Math.round(Number(scores[m]))}` : '-';
            const starPts = _starPoints(rating);
            const totalPts = _modelTotalPoints(m, scores, saved);
            const stars = _starDisplayHtml(rating, true);
            const rank = rIdx === 0 ? '🥇' : rIdx === 1 ? '🥈' : rIdx === 2 ? '🥉' : `${rIdx + 1}`;
            const ptsHtml = rating > 0
                ? `<span class="rating-score" title="${score} code + ${starPts} star points">${totalPts} pts</span>`
                : `<span class="rating-score" title="Benchmark score (no human rating yet)">${score}</span>`;
            return `<div class="rating-row" data-model="${escapeHtml(m)}">
                <span class="rating-rank">${rank}</span>
                <span class="rating-model" title="${escapeHtml(m)}">${escapeHtml(m)}</span>
                <span class="rating-stars">${stars}</span>
                ${ptsHtml}
            </div>`;
        }).join('');

        el.innerHTML = `<div class="modal-section-title">Human Aesthetic Rating <span style="color:var(--text-muted);font-size:0.72rem;font-weight:400;">(per model · 30 pts/star - rated models rank on code score + stars)</span></div>
            <div class="rating-list">${rows}</div>`;
        el.querySelectorAll('.rating-row').forEach((row) => {
            const model = row.dataset.model;
            _bindStarSlots(row, (val) => {
                _saveHumanRating(t.id, model, val);
                renderTestPreviewRatings(t);
                // Stars can flip the #1 - refresh the featured winning
                // result (and its screenshot) inside the open dialog.
                if (ACTIVE_PREVIEW && ACTIVE_PREVIEW.testId === t.id) {
                    renderFeaturedWinner(t, ACTIVE_PREVIEW.responses);
                }
                renderRatingsBoard();
                renderTestBrowser();
            });
        });
    }

    // Build / rebuild the featured "🏆 Winning result" block of the preview
    // modal. Winner = highest total points (code score + star bonus), the
    // same ranking shown on the test card. secOverride lets the initial
    // render target a not-yet-attached section.
    function renderFeaturedWinner(t, responses, secOverride) {
        const sec = secOverride || document.querySelector('#test-preview-overlay .model-outputs-section');
        if (!sec) return;
        const prev = sec.querySelector('.winner-result');
        if (prev) prev.remove();
        const passedList = t.models_passed || [];
        const scores = t.models_scores || {};
        const savedRatings = _loadHumanRatings(t.id) || {};
        const candidates = (t.models_tested || []).filter((m) => passedList.includes(m));
        if (!candidates.length) candidates.push(...(t.models_tested || []));
        let winnerName = null;
        candidates.forEach((m) => {
            if (winnerName === null) winnerName = m;
            else if (_modelTotalPoints(m, scores, savedRatings) > _modelTotalPoints(winnerName, scores, savedRatings)) winnerName = m;
        });
        const winnerRow = (winnerName === null || !responses.length)
            ? null
            : (responses.find((r) => r.model === winnerName) || responses[0]);
        const hasPassingWinner = winnerRow && passedList.includes(winnerRow.model);
        if (!winnerRow) return;
        const isUi = t.type === 'ui';
        const isHtml = !!winnerRow.is_html;
        const starPts = _starPoints(savedRatings[winnerRow.model]);
        const winnerWrap = document.createElement('div');
        winnerWrap.className = hasPassingWinner ? 'winner-result' : 'winner-result undefeated';
        winnerWrap.dataset.winnerModel = winnerRow.model;
        const winnerTitle = document.createElement('div');
        winnerTitle.className = 'test-preview-note';
        winnerTitle.textContent = hasPassingWinner
            ? `🏆 Winning result: ${winnerRow.model}` +
                (winnerRow.score != null
                    ? ` (${Math.round(Number(winnerRow.score))} code` + (starPts > 0 ? ` + ${starPts}★ = ${_modelTotalPoints(winnerRow.model, scores, savedRatings)} pts` : '') + ')'
                    : '') +
                (isUi ? ` - ${isHtml ? 'HTML/JS UI' : 'UI'} result` : ' - CLI result')
            : `🛡️ Unbeaten - no model has passed this benchmark yet (best attempt: ${winnerRow.model})`;
        winnerWrap.appendChild(winnerTitle);
        const winnerBar = document.createElement('div');
        winnerBar.className = 'att-run-bar';
        const winRun = document.createElement('button');
        winRun.className = 'btn-run-code';
        if (isHtml) {
            winRun.textContent = '▶ Play (expanded)';
            winRun.addEventListener('click', () => openExpandedRunner(winnerRow.response, winnerRow.model, winnerRow.thinking));
        } else if (isUi) {
            winRun.textContent = '🖥 View UI (expanded)';
            winRun.addEventListener('click', () => openUiViewerExpanded(winnerRow.response, winnerRow.model, winnerRow.thinking));
        } else {
            winRun.textContent = '▶ Run (terminal)';
            winRun.addEventListener('click', () => openExpandedRunner(winnerRow.response, winnerRow.model, winnerRow.thinking));
        }
        winnerBar.appendChild(winRun);
        // Publish works for any displayable winner: playable HTML freezes
        // as-is; desktop apps (pygame et al., fenced code) freeze as code +
        // screenshot. Pure-prose answers get no button.
        const _hasCode = /```/.test(String(winnerRow.response || ''));
        if (winnerRow.response && String(winnerRow.response).trim() && (isHtml || isUi || _hasCode)) {
            const winPub = document.createElement('button');
            winPub.className = 'btn btn-secondary btn-sm';
            winPub.style.cssText = 'padding: 4px 12px; font-size: 0.75rem; cursor:pointer; margin-left:0.5rem;';
            winPub.textContent = '🕹 Publish to Arcade';
            winPub.title = 'Freeze this winning game to the public arcade (own copy survives benchmark/model deletion)';
            winPub.addEventListener('click', async (e) => {
                e.stopPropagation();
                await publishGameToArcade(winnerRow.model, t.id, {
                    score: winnerRow.score,
                    prompt: t.prompt,
                    run_date: winnerRow.last_run,
                });
            });
            winnerBar.appendChild(winPub);
        }
        if (winnerRow.last_run) {
            const winDate = document.createElement('span');
            winDate.style.marginLeft = '0.5rem';
            winDate.style.color = 'var(--text-muted)';
            winDate.style.fontSize = '0.72rem';
            winDate.textContent = `ran ${String(winnerRow.last_run).replace('T', ' ').slice(0, 16)}`;
            winnerBar.appendChild(winDate);
        }
        winnerWrap.appendChild(winnerBar);
        if (isUi && winnerRow.screenshot) {
            const shot = document.createElement('img');
            shot.className = 'test-preview-screenshot';
            shot.src = `data:image/png;base64,${winnerRow.screenshot}`;
            shot.alt = `${winnerRow.model} screenshot`;
            shot.title = 'Click to expand';
            shot.addEventListener('click', () => openScreenshotLightbox(`data:image/png;base64,${winnerRow.screenshot}`));
            winnerWrap.appendChild(shot);
            const shotHint = document.createElement('div');
            shotHint.className = 'test-preview-note';
            shotHint.style.fontSize = '0.68rem';
            shotHint.style.color = 'var(--text-muted)';
            shotHint.textContent = 'Click the screenshot to open it in an expanded window.';
            winnerWrap.appendChild(shotHint);
        } else if (winnerRow.code_output) {
            const outPre = document.createElement('pre');
            outPre.className = 'code-display-block test-preview-code';
            outPre.textContent = winnerRow.code_output.slice(0, 4000) +
                (winnerRow.code_output.length > 4000 ? '\n… (truncated)' : '');
            winnerWrap.appendChild(outPre);
        }
        sec.insertBefore(winnerWrap, sec.firstChild);
    }
    function renderRatingsBoard() {
        const board = document.getElementById('test-ratings-board');
        if (!board) return;
        const all = _loadAllHumanRatings();
        const catAcc = {};  // category -> { model -> {sum, count, scoreSum} }
        let ratedAny = false;

        ALL_TESTS.forEach((t) => {
            const perTest = all[t.id];
            if (!perTest) return;
            const cat = (t.category || 'other').toUpperCase();
            const scores = t.models_scores || {};
            Object.entries(perTest).forEach(([model, val]) => {
                const r = Number(val);
                if (!r) return;
                ratedAny = true;
                if (!catAcc[cat]) catAcc[cat] = {};
                if (!catAcc[cat][model]) catAcc[cat][model] = { sum: 0, count: 0, scoreSum: 0 };
                catAcc[cat][model].sum += r;
                catAcc[cat][model].count += 1;
                const sc = Number(scores[model]);
                if (!Number.isNaN(sc)) catAcc[cat][model].scoreSum += sc;
            });
        });

        if (!ratedAny) {
            board.innerHTML = `<h4>🏆 Top Rated</h4>
                <div class="ratings-board-overall"><span class="overall-label">No human ratings yet</span>
                <span class="overall-count">Click the ★ stars on any test card to rate each model's output.</span></div>`;
            return;
        }

        const catWinners = Object.entries(catAcc).map(([cat, models]) => {
            const best = Object.entries(models)
                .map(([model, a]) => ({
                    model,
                    rating: a.sum / a.count,
                    score: a.count ? a.scoreSum / a.count : null,
                    count: a.count,
                }))
                .sort((x, y) => y.rating - x.rating || (y.score || 0) - (x.score || 0))[0];
            return { cat, ...best };
        }).sort((a, b) => b.rating - a.rating || (b.score || 0) - (a.score || 0));

        const overall = (() => {
            const agg = {};
            Object.values(catAcc).forEach((models) => {
                Object.entries(models).forEach(([model, a]) => {
                    if (!agg[model]) agg[model] = { sum: 0, count: 0, scoreSum: 0 };
                    agg[model].sum += a.sum;
                    agg[model].count += a.count;
                    agg[model].scoreSum += a.scoreSum;
                });
            });
            return Object.entries(agg).map(([model, a]) => ({
                model,
                rating: a.sum / a.count,
                score: a.count ? a.scoreSum / a.count : null,
                count: a.count,
            })).sort((x, y) => y.rating - x.rating || (y.score || 0) - (x.score || 0))[0];
        })();

        const starsFor = (rating) => _starDisplayHtml(rating);
        const scoreFor = (s) => (s != null ? `${Math.round(s)}` : '-');

        board.innerHTML = `<h4>🏆 Top Rated</h4>
            <div class="ratings-board-overall">
                <span class="overall-label">🏆 Overall: ${escapeHtml(truncateModelName(overall.model))}</span>
                <span class="top-rated-score">score ${scoreFor(overall.score)}</span>
                <span class="top-rated-human">${starsFor(overall.rating)} (${overall.rating.toFixed(1)})</span>
                <span class="overall-count">${overall.count} rated across ${catWinners.length} categories</span>
            </div>
            <div class="ratings-board-cats">
                ${catWinners.map((w) => `<div class="ratings-board-cat">
                    <span class="ratings-board-cat-name">${escapeHtml(w.cat)}</span>
                    <span class="ratings-board-cat-entry">
                        <span class="top-rated-label" title="${escapeHtml(w.model)}">${escapeHtml(truncateModelName(w.model))}</span>
                        <span class="top-rated-score">score ${scoreFor(w.score)}</span>
                        <span class="top-rated-human">${starsFor(w.rating)}</span>
                    </span>
                </div>`).join('')}
            </div>`;
    }

    function renderTestBrowser() {
        const grid = document.getElementById('test-browser-grid');
        if (!grid) return;
        const filtered = ALL_TESTS.filter(_testMatchesFilter);
        const countEl = document.getElementById('test-browser-count');
        if (countEl) countEl.textContent = `${filtered.length} test${filtered.length === 1 ? '' : 's'}`;
        renderRatingsBoard();
        if (!filtered.length) {
            grid.innerHTML = `<div class="empty-state">No tests match your filter.</div>`;
            return;
        }
        grid.innerHTML = filtered.map(_testCardHtml).join('');
        grid.querySelectorAll('.test-card').forEach((card) => {
            const id = card.dataset.testId;
            card.addEventListener('click', (e) => {
                if (e.target.closest('.test-card-run-btn')) return;
                openTestPreview(id);
            });
            card.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    openTestPreview(id);
                }
            });
            const runBtn = card.querySelector('.test-card-run-btn');
            if (runBtn) {
                runBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    e.preventDefault();
                    const t = ALL_TESTS.find((x) => x.id === id);
                    if (t) runWinningFromCard(t, runBtn);
                });
            }
            const deleteBtn = card.querySelector('.test-card-delete-btn');
            if (deleteBtn) {
                deleteBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    e.preventDefault();
                    if (!confirm(`Remove test "${escapeHtml(card.querySelector('.test-card-label').textContent)}" from the browser view?`)) return;
                    // Remove from DOM and from ALL_TESTS so it stays removed after filter changes
                    card.remove();
                    const idx = ALL_TESTS.findIndex((x) => x.id === id);
                    if (idx >= 0) ALL_TESTS.splice(idx, 1);
                    // Refresh count and re-render filters without the removed item
                    const stillFiltered = ALL_TESTS.filter(_testMatchesFilter);
                    const countEl = document.getElementById('test-browser-count');
                    if (countEl) countEl.textContent = `${stillFiltered.length} test${stillFiltered.length === 1 ? '' : 's'}`;
                });
            }
        });
    }

    async function loadTestBrowser() {
        const grid = document.getElementById('test-browser-grid');
        if (!grid) return;
        grid.innerHTML = `<div class="loading-spinner">Loading tests…</div>`;
        try {
            const res = await fetch('/api/tests');
            const data = await res.json();
            ALL_TESTS = data.tests || [];
            populateTestModelSelect();
            renderTestBrowser();
        } catch (err) {
            grid.innerHTML = `<div class="empty-state">Failed to load tests: ${escapeHtml(err.message)}</div>`;
        }
    }

    function populateTestModelSelect() {
        const sel = document.getElementById('test-model-select');
        if (!sel) return;
        const models = new Set();
        ALL_TESTS.forEach(t => (t.models_tested || []).forEach(m => models.add(m)));
        const sorted = [...models].sort((a, b) => a.localeCompare(b));
        const current = TEST_BROWSER_FILTER.model || '';
        sel.innerHTML = '<option value="">All Models</option>' + sorted.map(m => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join('');
        if (current && sorted.includes(current)) sel.value = current;
    }

    // Execute a code attachment (node/js) in a throwaway sandboxed iframe and pipe
    // its console output back into outEl. This is what makes the Test Browser "run"
    // complete code artifacts in the card, not just preview them statically.
    // --- Code sandbox terminal -------------------------------------------------
    // Text-based languages (Python/Node) run in a short-lived Docker container
    // (alpaca-sandbox image) streamed over SocketIO, giving a small interactive
    // terminal where multiple inputs/outputs can be exercised. HTML stays as a
    // live iframe.
    function detectLang(code) {
        const low = (code || '').toLowerCase();
        const py = (low.match(/def\s|import\s|print\(|self\./g) || []).length;
        const js = (low.match(/console\.log|function\s|=>|require\(|document\./g) || []).length;
        if (py === 0 && js === 0) return 'python';
        return py >= js ? 'python' : 'node';
    }

    let _termBuilt = false;
    let _termOut = null;
    let _termInput = null;
    let _termLang = null;
    let _termOpen = false;
    // Readline-style input history shared by every terminal session:
    // Enter executes + clears, ArrowUp/ArrowDown walk through past inputs
    // (unsent draft is preserved), like a real shell.
    const _termHistory = [];
    let _termHistIdx = -1; // -1 = live input line, otherwise index into _termHistory
    let _termDraft = '';

    function buildTerminal() {
        if (_termBuilt) return;
        const overlay = document.createElement('div');
        overlay.id = 'sandbox-terminal-overlay';
        overlay.className = 'overlay-hidden';
        const panel = document.createElement('div');
        panel.className = 'sandbox-terminal-panel';
        const bar = document.createElement('div');
        bar.className = 'sandbox-terminal-bar';
        const title = document.createElement('span');
        title.className = 'sandbox-terminal-title';
        title.textContent = 'Terminal';
        _termLang = document.createElement('span');
        _termLang.className = 'sandbox-terminal-lang';
        const stopBtn = document.createElement('button');
        stopBtn.className = 'btn-run-code';
        stopBtn.textContent = 'Stop';
        stopBtn.addEventListener('click', () => { socket.emit('sandbox_kill'); appendTerm('\n[stopped]\n'); });
        const closeBtn = document.createElement('button');
        closeBtn.className = 'btn-run-code';
        closeBtn.textContent = 'Close';
        closeBtn.addEventListener('click', () => closeTerminal());
        bar.appendChild(title);
        bar.appendChild(_termLang);
        bar.appendChild(stopBtn);
        bar.appendChild(closeBtn);
        _termOut = document.createElement('pre');
        _termOut.className = 'sandbox-terminal-out';
        _termInput = document.createElement('input');
        _termInput.className = 'sandbox-terminal-in';
        _termInput.type = 'text';
        _termInput.placeholder = 'Type input and press Enter (multiple interactions supported)';
        _termInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                const v = _termInput.value;
                if (v.trim() !== '') _termHistory.push(v);
                _termHistIdx = -1;
                _termDraft = '';
                _termInput.value = '';
                appendTerm('> ' + v + '\n');
                socket.emit('sandbox_input', { text: v + '\n' });
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                if (!_termHistory.length) return;
                if (_termHistIdx === -1) {
                    _termDraft = _termInput.value;
                    _termHistIdx = _termHistory.length - 1;
                } else if (_termHistIdx > 0) {
                    _termHistIdx -= 1;
                }
                _termInput.value = _termHistory[_termHistIdx];
            } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                if (_termHistIdx === -1) return;
                _termHistIdx += 1;
                if (_termHistIdx >= _termHistory.length) {
                    _termHistIdx = -1;
                    _termInput.value = _termDraft;
                    _termDraft = '';
                } else {
                    _termInput.value = _termHistory[_termHistIdx];
                }
            }
        });
        panel.appendChild(bar);
        panel.appendChild(_termOut);
        panel.appendChild(_termInput);
        overlay.appendChild(panel);
        document.body.appendChild(overlay);
        _termBuilt = true;
    }

    function appendTerm(text, isErr) {
        if (!_termOut) return;
        const span = document.createElement('span');
        span.textContent = text;
        if (isErr) span.style.color = '#ff7b72';
        _termOut.appendChild(span);
        _termOut.scrollTop = _termOut.scrollHeight;
    }

    // Pull the real code out of a model response. Model outputs are frequently
    // wrapped in markdown prose with a fenced code block; running the whole
    // response as code fails. Extract the fenced block (longest match wins),
    // falling back to the raw text when no fence is present.
    function extractRunnableCode(text) {
        const fences = [...text.matchAll(/```[^\n]*\n([\s\S]*?)```/g)];
        if (fences.length) {
            let best = '';
            for (const f of fences) {
                if (f[1].trim().length > best.length) best = f[1].trim();
            }
            return best;
        }
        return text;
    }

    // Pull the actual HTML document out of a model response. Model responses
    // frequently wrap the page in prose, markdown fences and stray comments
    // (e.g. "Here's the code:" or ```html fences); dumping that raw text into
    // an iframe srcdoc makes the page render with the preamble visible and the
    // markup in quirks mode. This finds the block that contains the real
    // <!doctype/<html> (or falls back to a <script>/<canvas> block) and trims
    // everything before the document start and after </html>.
    function extractHtmlDocument(text) {
        if (!text) return '';
        const fences = [...text.matchAll(/```[^\n]*\n([\s\S]*?)```/g)];
        let candidates = fences.map((f) => f[1].trim());
        if (!candidates.length) candidates = [text];
        let doc = candidates.find((c) => /<!doctype|<\s*html[\s>]/i.test(c)) || '';
        if (!doc) doc = candidates.find((c) => /<script|<\s*canvas/i.test(c)) || '';
        if (!doc) return '';
        const start = doc.search(/<!doctype|<\s*html[\s>]/i);
        if (start > 0) doc = doc.slice(start);
        const end = doc.search(/<\/html>[\s\S]*$/i);
        if (end >= 0) doc = doc.slice(0, end + 7);
        return doc.trim();
    }

    // Categories whose model responses typically contain runnable code/UI output.
    const CODE_UI_CATEGORIES = ['coding', 'gamedev', 'appdev', 'webdev', 'debugging', 'cpp', 'java', 'linux_admin', 'database'];

    function isCodeUiCategory(cat) {
        return CODE_UI_CATEGORIES.includes(cat);
    }

    // Infer which sandbox language to serve a response under.
    function inferServeLang(category, response) {
        if (category === 'webdev') return 'html';
        if (/\bdef\s|\bimport\s/.test(response)) return 'python';
        if (/console\.log|\bfunction\s/.test(response)) return 'node';
        return 'python';
    }

    // Graphical (X11) code - pygame/tkinter etc. - must be served through the noVNC
    // UI path (Xvfb + websockify), not serve_app, which expects an HTTP server on the
    // published port. serve_app on such code leaves nothing listening -> connection refused.
    function isGraphicalUiCode(response) {
        return /import\s+pygame|\bfrom\s+pygame\b|import\s+tkinter|\bfrom\s+tkinter\b|pygame\.init\s*\(|import\s+arcade|\bimport\s+pyglet/.test(response);
    }

    // Build a "Serve & View" button that launches the extracted code on a port and
    // opens it in a new browser tab. Also wires a Stop control bound to the container id.
    function createServeButton(response, category) {
        const btn = document.createElement('button');
        btn.className = 'btn btn-secondary btn-sm serve-view-btn';
        btn.textContent = '▶ Serve & View';
        btn.style.cssText = 'padding: 3px 10px; font-size: 0.7rem; cursor:pointer;';
        btn.addEventListener('click', async (e) => {
            e.stopPropagation();
            const code = extractRunnableCode(response || '');
            if (!code.trim()) {
                showToast('No runnable code found in response', 'error');
                return;
            }
            const lang = inferServeLang(category, code);
            btn.disabled = true;
            btn.textContent = '⏳ Serving...';
            try {
                const graphical = isGraphicalUiCode(code);
                if (graphical) {
                    // Pygame / other X11 apps: launch under Xvfb and stream via noVNC launcher.
                    const res = await fetch('/api/sandbox/serve_ui', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ code: code, lang: 'python' })
                    });
                    const data = await res.json();
                    if (!res.ok || data.error) {
                        throw new Error(data.error || `status ${res.status}`);
                    }
                    const launcherUrl = `/ui/launcher/${data.container_id}`;
                    showToast(`UI streaming on ${launcherUrl}`, 'success');
                    window.open(launcherUrl, '_blank');
                    addServeStopControl(btn, data.container_id);
                } else {
                    const res = await fetch('/api/sandbox/serve', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ code: code, lang: lang })
                    });
                    const data = await res.json();
                    if (!res.ok || data.error) {
                        throw new Error(data.error || `status ${res.status}`);
                    }
                    // Tunnel the app through the dashboard origin (port 5000) so it works
                    // from the LAN, a VPN, or an external/forwarded hostname alike - never
                    // assume a direct-to-sandbox-port URL (those are random and unreachable
                    // off the local machine).
                    const serveUrl = `/serve/${data.container_id}/`;
                    showToast(`Serving on ${serveUrl}`, 'success');
                    window.open(serveUrl, '_blank');
                    addServeStopControl(btn, data.container_id);
                }
            } catch (err) {
                showToast(`Serve failed: ${err.message}`, 'error');
            } finally {
                btn.disabled = false;
                btn.textContent = '▶ Serve & View';
            }
        });
        return btn;
    }

    function addServeStopControl(btn, containerId) {
        const parent = btn.parentNode;
        if (!parent) return;
        const existing = parent.querySelector('.serve-stop-btn');
        if (existing) existing.remove();
        const stopBtn = document.createElement('button');
        stopBtn.className = 'btn btn-danger btn-sm serve-stop-btn';
        stopBtn.textContent = '■ Stop';
        stopBtn.style.cssText = 'padding: 3px 10px; font-size: 0.7rem; cursor:pointer;';
        stopBtn.addEventListener('click', async (e) => {
            e.stopPropagation();
            try {
                const res = await fetch('/api/sandbox/stop_serve', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ container_id: containerId })
                });
                const data = await res.json();
                showToast(data.stopped ? 'Server stopped' : (`Stop failed: ${data.error || ''}`), data.stopped ? 'success' : 'error');
            } catch (err) {
                showToast(`Stop error: ${err.message}`, 'error');
            }
            stopBtn.remove();
        });
        parent.appendChild(stopBtn);
    }

    function openTerminal(code, langHint, initialInput) {
        buildTerminal();
        _termOut.textContent = '';
        const lang = langHint || detectLang(code);
        _termLang.textContent = lang;
        const ov = document.getElementById('sandbox-terminal-overlay');
        ov.classList.remove('overlay-hidden');
        ov.classList.add('open');
        _termOpen = true;
        _termInput.focus();
        socket.emit('sandbox_run', { code: code, lang: lang, input: initialInput || '' });
    }

    function closeTerminal() {
        const ov = document.getElementById('sandbox-terminal-overlay');
        if (ov) {
            ov.classList.add('overlay-hidden');
            ov.classList.remove('open');
        }
        _termOpen = false;
        socket.emit('sandbox_kill');
    }

    socket.on('sandbox_started', (d) => {
        if (_termLang && d && d.lang) _termLang.textContent = d.lang;
        appendTerm('[connected - ' + (d ? d.lang : '') + ' sandbox ready]\n');
    });
    socket.on('sandbox_out', (txt) => { appendTerm(txt || ''); });
    socket.on('sandbox_error', (txt) => { appendTerm('\n[error] ' + (txt || '') + '\n', true); });
    socket.on('sandbox_done', () => { appendTerm('\n[process exited]\n'); });

    // Run a model-produced response (finished code) directly in the browser. HTML/3js
    // renders live in a sandboxed iframe; node/js executes in a sandbox and streams its
    // console output. This satisfies "any finished code that is complete should be able
    // to be ran" for benchmark outputs, not just static test attachments.
    function openResponseRunner(responseText, label, thinkingText) {
        const overlay = document.getElementById('test-preview-overlay');
        const title = document.getElementById('test-preview-title');
        const meta = document.getElementById('test-preview-meta');
        const promptEl = document.getElementById('test-preview-prompt');
        const stage = document.getElementById('test-preview-stage');
        const expectedEl = document.getElementById('test-preview-expected');
        const downloadBtn = document.getElementById('btn-download-test');
        title.textContent = '▶ Run: ' + (label || 'response');
        meta.innerHTML = '<span class="kind-badge kind-node">RUN</span>';
        promptEl.textContent = 'Model-produced code (runnable in browser):';
        expectedEl.textContent = '';
        stage.innerHTML = '';
        const txt = responseText || '';
        const thinking = thinkingText || '';
        if (thinking) {
            const thWrap = document.createElement('div');
            thWrap.className = 'att-run-wrap thinking-wrap';
            const thBar = document.createElement('div');
            thBar.className = 'att-run-bar';
            const thBtn = document.createElement('button');
            thBtn.className = 'btn-run-code';
            thBtn.textContent = '🧠 Show thinking';
            const thPre = document.createElement('pre');
            thPre.className = 'code-display-block thinking-block';
            thPre.style.display = 'none';
            thPre.textContent = thinking;
            thBtn.addEventListener('click', () => {
                const hidden = thPre.style.display === 'none';
                thPre.style.display = hidden ? 'block' : 'none';
                thBtn.textContent = hidden ? '🧠 Hide thinking' : '🧠 Show thinking';
            });
            thBar.appendChild(thBtn);
            thWrap.appendChild(thBar);
            thWrap.appendChild(thPre);
            stage.appendChild(thWrap);
        }
        const isHtml = /<!doctype|<html|<script/i.test(txt);
        if (isHtml) {
            const note = document.createElement('div');
            note.className = 'test-preview-note';
            note.textContent = '▶ Running live HTML/3js output';
            stage.appendChild(note);
            const htmlDoc = extractHtmlDocument(txt) || extractRunnableCode(txt);
            const frame = document.createElement('iframe');
            frame.className = 'test-preview-iframe';
            frame.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-popups');
            frame.srcdoc = htmlDoc;
            stage.appendChild(frame);
            const openTabBtn = document.createElement('button');
            openTabBtn.className = 'btn btn-secondary btn-sm';
            openTabBtn.textContent = '↗ Open in new tab';
            openTabBtn.style.marginTop = '0.5rem';
            openTabBtn.addEventListener('click', () => {
                const blob = new Blob([htmlDoc], { type: 'text/html' });
                const url = URL.createObjectURL(blob);
                window.open(url, '_blank');
                setTimeout(() => URL.revokeObjectURL(url), 60000);
            });
            stage.appendChild(openTabBtn);
        } else {
            const wrap = document.createElement('div');
            wrap.className = 'att-run-wrap';
            const bar = document.createElement('div');
            bar.className = 'att-run-bar';
            const runBtn = document.createElement('button');
            runBtn.className = 'btn-run-code';
            runBtn.textContent = '▶ Run';
            const uiBtn = document.createElement('button');
            uiBtn.className = 'btn-run-code';
            uiBtn.style.marginLeft = '0.5rem';
            uiBtn.textContent = '🖥 View UI';
            const out = document.createElement('div');
            out.className = 'code-run-output';
            out.textContent = 'Output appears here after Run.';
            const pre = document.createElement('pre');
            pre.className = 'code-display-block test-preview-code';
            const code = extractRunnableCode(txt);
            pre.textContent = code;
            const stdin = document.createElement('textarea');
            stdin.className = 'code-input-stdin';
            stdin.placeholder = 'Input (stdin) - one line per prompt()/input() call';
            stdin.rows = 2;
            bar.appendChild(runBtn);
            bar.appendChild(uiBtn);
            wrap.appendChild(bar);
            wrap.appendChild(stdin);
            wrap.appendChild(pre);
            wrap.appendChild(out);
            stage.appendChild(wrap);
            runBtn.addEventListener('click', () => openTerminal(code, null, stdin.value));
            uiBtn.addEventListener('click', () => openUiViewer(code, label, thinking));
        }
        if (downloadBtn) {
            downloadBtn.onclick = () => {
                const blob = new Blob([txt], { type: 'text/plain' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = (label || 'response') + '.txt';
                a.click();
                URL.revokeObjectURL(url);
            };
        }
        overlay.classList.add('open');
    }

    // Open a model-produced result in an ACTUAL expanded window. HTML/3js games
    // are opened as a blob in a new browser window (fully playable, larger);
    // CLI/code results launch the full-screen sandbox terminal instead of the
    // in-modal preview. This backs the "▶ Play (expanded)" / "▶ Run (expanded)"
    // actions on the Test Browser winner/response rows.
    function openExpandedRunner(responseText, label, thinkingText) {
        const txt = responseText || '';
        const isHtml = /<!doctype|<html|<script/i.test(txt);
        if (isHtml) {
            const htmlDoc = extractHtmlDocument(txt) || extractRunnableCode(txt);
            const blob = new Blob([htmlDoc], { type: 'text/html' });
            const url = URL.createObjectURL(blob);
            const win = window.open(url, '_blank');
            setTimeout(() => URL.revokeObjectURL(url), 60000);
            if (!win) showToast('Popup blocked - allow popups for this site.', 'error');
        } else {
            const code = extractRunnableCode(txt);
            openTerminal(code, null, '');
        }
    }

    // Open a UI result directly in a new browser tab via the noVNC launcher,
    // without replacing the current Test Browser preview. This is the user-
    // facing "⤢ View UI (expanded)" action on each model row / winner block:
    // it serves the code to a fresh sandbox container and then opens
    // /ui/launcher/<id> in a new tab so the full noVNC desktop is visible.
    function openUiViewerExpanded(responseText, label, thinkingText) {
        const code = extractRunnableCode(responseText || '');
        if (!code.trim()) {
            showToast('No runnable UI code found in response', 'error');
            return;
        }
        showToast('Launching UI in new tab…', 'info');
        fetch('/api/sandbox/serve_ui', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ code: code, lang: 'python' })
        })
            .then((r) => r.json().then((j) => ({ ok: r.ok, j })))
            .then(({ ok, j }) => {
                if (!ok || j.error) throw new Error(j.error || 'serve_ui failed');
                const url = `/ui/launcher/${j.container_id}`;
                const win = window.open(url, '_blank');
                if (!win) showToast('Popup blocked - allow popups for this site.', 'error');
            })
            .catch((e) => showToast(`UI launch failed: ${e.message}`, 'error'));
    }

    function openUiViewer(responseText, label, thinkingText) {
        const overlay = document.getElementById('test-preview-overlay');
        const title = document.getElementById('test-preview-title');
        const meta = document.getElementById('test-preview-meta');
        const promptEl = document.getElementById('test-preview-prompt');
        const stage = document.getElementById('test-preview-stage');
        const expectedEl = document.getElementById('test-preview-expected');
        const downloadBtn = document.getElementById('btn-download-test');
        // Remember which test preview we came from so "Back to models" can
        // restore it - this fixes "no way to go back without closing modal".
        const _prevTestId = ACTIVE_PREVIEW ? ACTIVE_PREVIEW.testId : null;
        title.textContent = '🖥 UI Launcher: ' + (label || 'app');
        meta.innerHTML = '<span class="kind-badge kind-node">UI</span>';
        promptEl.textContent = 'Model-produced UI code running live in a sandbox container (noVNC). Use the tools below to troubleshoot.';
        expectedEl.textContent = '';
        stage.innerHTML = '';
        if (_prevTestId) {
            const backBtn = document.createElement('button');
            backBtn.className = 'btn btn-secondary btn-sm';
            backBtn.textContent = '← Back to models';
            backBtn.title = 'Return to the test preview (all models) without closing the modal';
            backBtn.style.marginBottom = '0.75rem';
            backBtn.addEventListener('click', () => openTestPreview(_prevTestId));
            stage.appendChild(backBtn);
        }
        const txt = responseText || '';
        if (thinkingText) {
            const thWrap = document.createElement('div');
            thWrap.className = 'att-run-wrap thinking-wrap';
            const thBar = document.createElement('div');
            thBar.className = 'att-run-bar';
            const thBtn = document.createElement('button');
            thBtn.className = 'btn-run-code';
            thBtn.textContent = '🧠 Show thinking';
            const thPre = document.createElement('pre');
            thPre.className = 'code-display-block thinking-block';
            thPre.style.display = 'none';
            thPre.textContent = thinkingText;
            thBtn.addEventListener('click', () => {
                const hidden = thPre.style.display === 'none';
                thPre.style.display = hidden ? 'block' : 'none';
                thBtn.textContent = hidden ? '🧠 Hide thinking' : '🧠 Show thinking';
            });
            thBar.appendChild(thBtn);
            thWrap.appendChild(thBar);
            thWrap.appendChild(thPre);
            stage.appendChild(thWrap);
        }
        const code = extractRunnableCode(txt);
        const note = document.createElement('div');
        note.className = 'test-preview-note';
        note.textContent = '▶ Starting X11 app in sandbox (Xvfb + x11vnc + websockify)…';
        stage.appendChild(note);
        const status = document.createElement('div');
        status.className = 'code-run-output';
        status.textContent = 'Contacting sandbox…';
        stage.appendChild(status);
        const frame = document.createElement('iframe');
        frame.className = 'test-preview-iframe ui-live-iframe';
        frame.setAttribute('allowfullscreen', 'true');
        frame.setAttribute('allow', 'fullscreen');
        frame.style.display = 'none';
        stage.appendChild(frame);

        const toolRow = document.createElement('div');
        toolRow.className = 'ui-toolbar';
        stage.appendChild(toolRow);
        const termPanel = document.createElement('div');
        termPanel.className = 'ui-tool-panel';
        termPanel.style.display = 'none';
        stage.appendChild(termPanel);
        const logPanel = document.createElement('div');
        logPanel.className = 'ui-tool-panel';
        logPanel.style.display = 'none';
        stage.appendChild(logPanel);
        const shotPanel = document.createElement('div');
        shotPanel.className = 'ui-tool-panel';
        shotPanel.style.display = 'none';
        stage.appendChild(shotPanel);

        const modalContainer = overlay.querySelector('.modal-container');
        const expandBtn = document.createElement('button');
        expandBtn.className = 'btn-run-code ui-tool-btn';
        expandBtn.textContent = '⛶ Expand';
        expandBtn.title = 'Open the noVNC stream in a new tab (full screen)';
        expandBtn.style.display = 'none';
        expandBtn.addEventListener('click', () => {
            if (containerId) {
                window.open(`/ui/launcher/${containerId}`, '_blank');
            }
        });
        toolRow.appendChild(expandBtn);

        const pre = document.createElement('pre');
        pre.className = 'code-display-block test-preview-code';
        pre.textContent = code;
        stage.appendChild(pre);

        const stopBtn = document.createElement('button');
        stopBtn.className = 'btn-run-code';
        stopBtn.style.display = 'none';
        stopBtn.textContent = '⏹ Stop UI';
        stage.appendChild(stopBtn);

        let containerId = null;
        const uiFetch = (path, body) =>
            fetch(path, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body),
            }).then((r) => r.json().then((j) => ({ ok: r.ok, j })));

        const mkTool = (text, titleAttr, handler) => {
            const b = document.createElement('button');
            b.className = 'btn-run-code ui-tool-btn';
            b.textContent = text;
            b.title = titleAttr || '';
            b.addEventListener('click', handler);
            toolRow.appendChild(b);
            return b;
        };
        const showPanel = (panel) => {
            [termPanel, logPanel, shotPanel].forEach((p) => { p.style.display = p === panel ? 'block' : 'none'; });
        };

        fetch('/api/sandbox/serve_ui', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ code: code, lang: 'python' }),
        })
            .then((r) => r.json().then((j) => ({ ok: r.ok, j })))
            .then(({ ok, j }) => {
                if (!ok || j.error) throw new Error(j.error || 'serve_ui failed');
                containerId = j.container_id;
                note.textContent = '▶ Live X11 app streaming below (noVNC).';
                status.textContent = 'Connected. Interact via mouse/keyboard in the window.';
                frame.style.display = 'block';
                frame.src = `/serve/${j.container_id}/vnc.html?autoconnect=true&resize=scale&path=/serve/ws/${j.container_id}/websockify`;
                stopBtn.style.display = 'inline-block';
                expandBtn.style.display = 'inline-block';

                mkTool('💻 Terminal', 'Run shell commands inside the container', () => showPanel(termPanel));
                mkTool('📜 App Log', 'Show app stdout/exit code', () => showPanel(logPanel));
                mkTool('📷 Screenshot', 'Capture the current Xvfb framebuffer', () => showPanel(shotPanel));
                mkTool('🔄 Restart App', 'Kill and relaunch the app', () => {
                    status.textContent = 'Restarting app…';
                    uiFetch('/api/sandbox/ui/restart', { container_id: containerId })
                        .then(({ ok, j }) => {
                            if (!ok || j.error) throw new Error(j.error || 'restart failed');
                            status.textContent = 'App relaunched.';
                        })
                        .catch((e) => { status.textContent = `Restart failed: ${e.message}`; });
                });

                const cmdInput = document.createElement('input');
                cmdInput.className = 'ui-term-input';
                cmdInput.placeholder = 'e.g. ls /tmp; cat /tmp/ui_stdout.txt; DISPLAY=:99 xdpyinfo | head';
                cmdInput.addEventListener('keydown', (ev) => {
                    if (ev.key === 'Enter') cmdRunBtn.click();
                });
                const cmdRunBtn = mkTool('▶ Run', 'Execute the command', () => {
                    const cmd = cmdInput.value.trim();
                    if (!cmd) return;
                    const outPre = termPanel.querySelector('pre.ui-term-out');
                    outPre.textContent += `\n$ ${cmd}\n`;
                    outPre.scrollTop = outPre.scrollHeight;
                    uiFetch('/api/sandbox/ui/exec', { container_id: containerId, command: cmd })
                        .then(({ ok, j }) => {
                            if (!ok || j.error) throw new Error(j.error || 'exec failed');
                            outPre.textContent += (j.output || '(no output)') + '\n';
                            outPre.scrollTop = outPre.scrollHeight;
                        })
                        .catch((e) => { outPre.textContent += `[error] ${e.message}\n`; });
                });
                cmdRunBtn.disabled = true;
                cmdInput.disabled = true;
                const outPre = document.createElement('pre');
                outPre.className = 'code-display-block ui-term-out';
                outPre.textContent = '# sandbox terminal (runs as sandbox user, DISPLAY=:99)\n';
                termPanel.appendChild(cmdInput);
                termPanel.appendChild(cmdRunBtn);
                termPanel.appendChild(outPre);
                cmdInput.disabled = false;
                cmdRunBtn.disabled = false;
                cmdInput.focus();

                const logPre = document.createElement('pre');
                logPre.className = 'code-display-block ui-term-out';
                logPre.textContent = '# app runtime state\n';
                logPanel.appendChild(logPre);
                const logBtn = mkTool('🔄 Refresh Log', '', () => {
                    uiFetch('/api/sandbox/ui/status', { container_id: containerId })
                        .then(({ ok, j }) => {
                            if (!ok || j.error) throw new Error(j.error || 'status failed');
                            logPre.textContent =
                                `running: ${j.running}\n` +
                                `app_pid: ${j.app_pid || 'n/a'}\n` +
                                `app_exitcode: ${j.app_exitcode === null ? 'still running' : j.app_exitcode}\n` +
                                `\n--- stdout (tail) ---\n${j.stdout_tail || '(no output)'}`;
                        })
                        .catch((e) => { logPre.textContent += `\n[error] ${e.message}\n`; });
                });

                const shotImg = document.createElement('img');
                shotImg.className = 'test-preview-image ui-shot-img';
                shotPanel.appendChild(shotImg);
                const shotBtn = mkTool('📷 Capture', '', () => {
                    shotImg.removeAttribute('src');
                    uiFetch('/api/sandbox/ui/screenshot', { container_id: containerId })
                        .then(({ ok, j }) => {
                            if (!ok || j.error) throw new Error(j.error || 'screenshot failed');
                            if (!j.image) throw new Error('no image returned');
                            shotImg.src = 'data:image/png;base64,' + j.image;
                        })
                        .catch((e) => { shotPanel.insertAdjacentHTML('beforeend', `<div class="code-run-output">[error] ${escapeHtml(e.message)}</div>`); });
                });
            })
            .catch((e) => {
                status.textContent = `UI launch failed: ${e.message}`;
            });
        stopBtn.addEventListener('click', () => {
            stopBtn.disabled = true;
            if (containerId) {
                fetch('/api/sandbox/stop_serve', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ container_id: containerId }),
                }).catch(() => {});
            }
            status.textContent = 'UI stopped.';
            frame.style.display = 'none';
            expandBtn.style.display = 'none';
        });
        if (downloadBtn) {
            downloadBtn.onclick = () => {
                const blob = new Blob([txt], { type: 'text/plain' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = (label || 'response') + '.txt';
                a.click();
                URL.revokeObjectURL(url);
            };
        }
        overlay.classList.add('open');
    }

    function openTestPreview(testId) {
        const t = ALL_TESTS.find((x) => x.id === testId);
        if (!t) return;
        const kind = (t.kind || 'text').toLowerCase();
        const icon = TEST_KIND_ICON[kind] || '📝';
        const overlay = document.getElementById('test-preview-overlay');
        const title = document.getElementById('test-preview-title');
        const meta = document.getElementById('test-preview-meta');
        const promptEl = document.getElementById('test-preview-prompt');
        const stage = document.getElementById('test-preview-stage');
        const expectedEl = document.getElementById('test-preview-expected');
        const downloadBtn = document.getElementById('btn-download-test');
        const outdatedAlert = document.getElementById('test-preview-outdated-alert');
        const runsDetails = document.getElementById('test-preview-runs-details');

        title.textContent = `${icon} ${t.label || t.id}`;

        if (outdatedAlert) {
            if (t.is_out_of_date) {
                outdatedAlert.classList.remove('d-none');
                outdatedAlert.innerHTML = `<strong>⚠️ Test Definition Modified (Results Out of Date)</strong>` +
                    `<p>This test definition was modified after benchmarks were recorded on ${t.out_of_date_count || 'some'} model(s) (${escapeHtml((t.out_of_date_models || []).join(', '))}). Re-running the benchmark for these models will evaluate against the current test specification.</p>`;
            } else {
                outdatedAlert.classList.add('d-none');
            }
        }

        if (runsDetails) {
            if (t.models_tested_count > 0) {
                runsDetails.classList.remove('d-none');
                const modelList = (t.models_tested || []).map((m) => {
                    const passed = (t.models_passed || []).includes(m);
                    return `<span class="test-runs-pill ${passed ? 'passed' : 'failed'}">${passed ? '✓' : '✗'} ${escapeHtml(m)}</span>`;
                }).join(' ');
                runsDetails.innerHTML = `<div><strong>Tested on ${t.models_tested_count} model${t.models_tested_count === 1 ? '' : 's'}:</strong>${t.last_run ? ` <span style="color:var(--text-muted); margin-left:0.5rem;">(Last run: ${escapeHtml(t.last_run)})</span>` : ''}</div>` +
                    `<div style="display:flex; flex-wrap:wrap; gap:0.4rem; margin-top:0.35rem;">${modelList}</div>`;
            } else {
                runsDetails.classList.remove('d-none');
                runsDetails.innerHTML = `<span style="color:var(--text-muted);">⚪ This test has not been executed on any models yet.</span>`;
            }
        }

        renderTestPreviewRatings(t);

        const statsEl = document.getElementById('test-preview-stats');
        if (statsEl) {
            const tested = t.models_tested || [];
            if (tested.length === 0) {
                statsEl.classList.add('d-none');
                statsEl.innerHTML = '';
            } else {
                statsEl.classList.remove('d-none');
                const scores = t.models_scores || {};
                const lint = t.models_lint || {};
                const lastRun = t.models_last_run || {};
                const passedList = t.models_passed || [];
                const runCount = t.models_run_count || {};
                const failCount = t.models_fail_count || {};
                const tokens = t.models_tokens || {};
                const latencies = t.models_latency || {};
                const speeds = t.models_speed || {};
                const breakdowns = t.models_breakdown || {};
                // Rank order: total points (benchmark score + star bonus,
                // 30/star) - unrated models keep their plain code score.
                const savedRatings = _loadHumanRatings(t.id) || {};
                const rankedTested = tested.slice().sort((a, b) =>
                    _modelTotalPoints(b, scores, savedRatings) - _modelTotalPoints(a, scores, savedRatings));
                const rows = rankedTested.map((m, rIdx) => {
                    const sc = scores[m];
                    const scoreTxt = (sc === undefined || sc === null) ? '-' : `${Math.round(sc)}`;
                    const rating = savedRatings[m] || 0;
                    const starPts = _starPoints(rating);
                    const totalPts = _modelTotalPoints(m, scores, savedRatings);
                    const ptsCell = rating > 0
                        ? `<span title="${scoreTxt} code + ${starPts} star points">${totalPts} pts</span>`
                        : `<span title="Benchmark score (no human rating yet)">${scoreTxt === '-' ? '-' : `${totalPts} pts`}</span>`;
                    const rank = rIdx === 0 ? '🥇' : rIdx === 1 ? '🥈' : rIdx === 2 ? '🥉' : `${rIdx + 1}`;                    const passed = passedList.includes(m);
                    const lp = lint[m];
                    let lintCell;
                    if (lp === true) lintCell = '<span class="test-stats-lint-ok">✓ passed</span>';
                    else if (lp === false) lintCell = '<span class="test-stats-lint-fail">✗ FAILED</span>';
                    else lintCell = '<span style="color:var(--text-muted);">not run / unknown</span>';
                    const lr = lastRun[m];
                    const dateCell = lr
                        ? `<span title="${escapeHtml(String(lr))}" style="color:var(--text-muted);white-space:nowrap;">${escapeHtml(String(lr).replace('T', ' ').slice(0, 16))}</span>`
                        : '<span style="color:var(--text-muted);white-space:nowrap;">-</span>';
                    const rcount = runCount[m] != null ? Number(runCount[m]) : 1;
                    const fcount = failCount[m] != null ? Number(failCount[m]) : (passed ? 0 : 1);
                    const tcount = tokens[m] != null ? Number(tokens[m]) : null;
                    const timeSec = latencies[m] != null ? Number(latencies[m]) : null;
                    const tokPerSec = speeds[m] != null ? Number(speeds[m]) : null;
                    const tokensCell = (tcount !== null && Number.isFinite(tcount))
                        ? `<span title="${tcount.toLocaleString()} tokens generated">${tcount.toLocaleString()}</span>`
                        : '<span style="color:var(--text-muted);">-</span>';
                    const timeCell = (timeSec !== null && Number.isFinite(timeSec))
                        ? `<span title="${timeSec.toFixed(1)}s to finish">${timeSec >= 60 ? (timeSec / 60).toFixed(1) + 'm' : timeSec.toFixed(1) + 's'}</span>`
                        : '<span style="color:var(--text-muted);">-</span>';
                    const speedCell = (tokPerSec !== null && Number.isFinite(tokPerSec) && tokPerSec > 0)
                        ? `${tokPerSec.toFixed(1)} tok/s`
                        : '<span style="color:var(--text-muted);">-</span>';
                    // Score breakdown panel (why this score): execution outcome,
                    // functional check, code quality notes, watermark, error.
                    const bd = breakdowns[m] || {};
                    const yesno = (v) => (v === true ? '✓' : v === false ? '✗' : '-');
                    const bdScore = (bd.score !== undefined && bd.score !== null) ? `${Math.round(Number(bd.score))}/100` : '-';
                    const bdGrade = (bd.score !== undefined && bd.score !== null) ? gradeForScore(Number(bd.score)) : '-';
                    const bdFp = bd.functional_pass;
                    const bdRan = bd.code_ran;
                    const bdNotes = Array.isArray(bd.code_quality_notes) && bd.code_quality_notes.length
                        ? bd.code_quality_notes.map((n) => `<li>${escapeHtml(n)}</li>`).join('')
                        : '<li>-</li>';
                    const bdWater = Array.isArray(bd.watermark_flags) && bd.watermark_flags.length
                        ? bd.watermark_flags.map((f) => `<li>${escapeHtml(f)}</li>`).join('')
                        : '<li>none detected</li>';
                    const bdErr = (bd.error || '').trim();
                    // Rubric per-criterion results (scoring rubric from the test's
                    // "rubric" field merged with the engine default). Each entry is
                    // {label, passed, points, checks}.
                    const rubric = bd.rubric || {};
                    const crits = Array.isArray(rubric.criteria) ? rubric.criteria : [];
                    const rubricPassed = crits.filter((c) => c.passed).length;
                    const rubricScore = (rubric.score !== undefined && rubric.score !== null) ? `${Math.round(Number(rubric.score))}%` : '-';
                    const rubricHtml = crits.length
                        ? `<details class="test-stats-rubric">
                            <summary><span class="ttl">Scoring rubric</span> <span class="val">${rubricPassed}/${crits.length} criteria <em>(${rubricScore})</em></span></summary>
                            <ul>
                                ${crits.map((c) => `<li class="${c.passed ? 'rubric-ok' : 'rubric-miss'}">${c.passed ? '✓' : '✗'} <strong>${escapeHtml(c.label)}</strong> <span class="val">${Number(c.points) || 0} pts</span></li>`).join('')}
                            </ul>
                        </details>`
                        : '';
                    const bdQScore = (bd.code_quality !== undefined && bd.code_quality !== null)
                        ? `${Math.round(Number(bd.code_quality))}/100${bd.code_quality_lang ? ` (${escapeHtml(bd.code_quality_lang)})` : ''}`
                        : '-';
                    const bdCS = (bd.code_score !== undefined && bd.code_score !== null) ? `${Math.round(Number(bd.code_score))}` : '-';
                    const detailRow = `<tr class="test-stats-detail-row" id="stats-detail-${rIdx}" style="display:none;">
                        <td colspan="11">
                            <div class="test-stats-detail">
                                <div class="test-stats-detail-grid">
                                    <div><span class="ttl">Final score</span><span class="val">${bdScore} <em>(${bdGrade})</em></span></div>
                                    <div><span class="ttl">Code ran</span><span class="val">${yesno(bdRan)}</span></div>
                                    <div><span class="ttl">Functional pass</span><span class="val">${yesno(bdFp)}</span></div>
                                    <div><span class="ttl">Lint / compile</span><span class="val">${yesno(bd.lint_passed)}</span></div>
                                    <div><span class="ttl">Run score</span><span class="val">${bdCS}</span></div>
                                    <div><span class="ttl">Code quality</span><span class="val">${bdQScore}</span></div>
                                    <div><span class="ttl">AI watermark</span><span class="val">${bd.watermark !== undefined && bd.watermark !== null ? Math.round(Number(bd.watermark)) : '-'}</span></div>
                                </div>
                                <div class="test-stats-detail-col"><span class="ttl">Code-quality notes</span>
                                    <ul>${bdNotes}</ul>
                                </div>
                                <div class="test-stats-detail-col"><span class="ttl">Watermark flags</span>
                                    <ul>${bdWater}</ul>
                                </div>
                                ${rubricHtml ? `<div class="test-stats-detail-col">${rubricHtml}</div>` : ''}
                                ${bdErr ? `<div class="test-stats-detail-col test-stats-detail-err"><span class="ttl">Error / notes</span><span class="val">${escapeHtml(bdErr)}</span></div>` : ''}
                            </div>
                        </td>
                    </tr>`;
                    return `<tr class="test-stats-main-row">
                        <td><input type="checkbox" class="test-stats-rerun" value="${escapeHtml(m)}" checked title="Tick to include this model in a rerun"></td>
                        <td class="test-stats-model">${rank} ${escapeHtml(m)}</td>
                        <td class="${passed ? 'test-stats-pass' : 'test-stats-fail'}">${passed ? '✓ Pass' : '✗ Fail'}</td>
                        <td><button class="btn-stats-score" type="button" title="Why this score? Click for breakdown" data-detail="${rIdx}">${scoreTxt} ${scoreTxt !== '-' ? 'ⓘ' : ''}</button></td>
                        <td>${ptsCell}</td>
                        <td>${lintCell}</td>
                        <td><span title="${rcount} run(s), ${fcount} failed">${rcount}<span style="color:var(--text-muted);"> / ${fcount} fail</span></span></td>
                        <td>${tokensCell}</td>
                        <td>${timeCell}</td>
                        <td>${speedCell}</td>
                        <td>${dateCell}</td>
                    </tr>${detailRow}`;
                }).join('');
                // Model weaknesses: aggregate rubric criteria across every model's
                // breakdown and rank the most-missed criteria, so the panel shows
                // which requested features models commonly fail to deliver.
                const gapCounts = new Map();
                const gapTotal = new Map();
                Object.values(breakdowns).forEach((bd) => {
                    const crits = (bd.rubric && Array.isArray(bd.rubric.criteria)) ? bd.rubric.criteria : [];
                    crits.forEach((c) => {
                        gapTotal.set(c.label, (gapTotal.get(c.label) || 0) + 1);
                        if (!c.passed) gapCounts.set(c.label, (gapCounts.get(c.label) || 0) + 1);
                    });
                });
                const gaps = [...gapCounts.entries()]
                    .map(([label, miss]) => ({ label, miss, total: gapTotal.get(label) || 0 }))
                    .filter((g) => g.miss > 0)
                    .sort((a, b) => (b.miss / b.total) - (a.miss / a.total) || b.miss - a.miss)
                    .slice(0, 6);
                const gapsHtml = gaps.length
                    ? `<div class="test-stats-gaps">
                        <div class="modal-section-title" style="margin-bottom:0.4rem;">Common rubric gaps <span style="color:var(--text-muted);font-size:0.72rem;font-weight:400;">(most-missed criteria across models)</span></div>
                        <ul>${gaps.map((g) => `<li class="${g.miss === g.total ? 'rubric-miss' : ''}"><strong>${escapeHtml(g.label)}</strong> - missed by ${g.miss}/${g.total} model${g.miss === 1 ? '' : 's'}</li>`).join('')}</ul>
                    </div>`
                    : '';
                const rerunNote = kind === 'shared_llm'
                    ? '(pass/fail per model; tick models then use the rerun button above)'
                    : '(ranked by points - code score + 30/star bonus; tick models to rerun)';
                const rerunStatsBtnHtml = kind === 'shared_llm'
                    ? ''
                    : `<button id="btn-rerun-stats" class="btn btn-secondary btn-sm" title="Re-run this benchmark for the models ticked above" style="float:right;margin-top:-0.2rem;">🔄 Rerun selected</button>`;
                const scoreHeader = kind === 'shared_llm' ? 'Score' : 'Code Score';
                statsEl.innerHTML = `<div class="modal-section-title">Per-Model Stats <span style="color:var(--text-muted);font-size:0.72rem;font-weight:400;">${rerunNote}</span>
                    ${rerunStatsBtnHtml}</div>
                    <table class="test-stats-table">
                        <thead><tr><th>Rerun</th><th>Model</th><th>Pass</th><th>${scoreHeader}</th><th>Points</th><th>Lint / Compile</th><th>Runs <span style="font-weight:400;color:var(--text-muted);">(fails)</span></th><th>Tokens</th><th>Time</th><th>Speed</th><th>Run Date</th></tr></thead>
                        <tbody>${rows}</tbody>
                    </table>
                    ${gapsHtml}`;
            }
        }

        const rerunBtn = document.getElementById('btn-rerun-test');
        if (rerunBtn) {
            if (kind === 'shared_llm') {
                rerunBtn.textContent = '🧠 Rerun in SharedLLM';
                rerunBtn.title = 'Run this task through the SharedLLM suite for the selected models';
                rerunBtn.onclick = () => rerunSharedLLMTaskFromBrowser(t.id);
            } else {
                rerunBtn.textContent = '🔄 Rerun for selected models';
                rerunBtn.title = 'Re-run this benchmark for the models currently selected in the sidebar';
                rerunBtn.onclick = () => rerunTestFromBrowser(t.id);
            }
        }
        const rerunStatsBtn = document.getElementById('btn-rerun-stats');
        if (rerunStatsBtn) {
            rerunStatsBtn.onclick = () => rerunTestFromBrowser(t.id);
        }
        statsEl.querySelectorAll('.btn-stats-score').forEach((btn) => {
            btn.addEventListener('click', () => {
                const row = document.getElementById(`stats-detail-${btn.dataset.detail}`);
                if (row) {
                    const hidden = row.style.display === 'none' || !row.style.display;
                    row.style.display = hidden ? '' : 'none';
                }
            });
        });

        meta.innerHTML = `<span class="kind-badge kind-${kind}">${kind}</span>` +
            `<span class="test-meta-cat">${escapeHtml((t.category || '').toUpperCase())}</span>` +
            (t.type ? `<span class="test-meta-type">${escapeHtml(t.type)}</span>` : '');
        promptEl.textContent = t.prompt || '(no prompt)';

        stage.innerHTML = '';
        const atts = t.attachments || [];
        if (kind === 'image' && atts.length) {
            const note = document.createElement('div');
            note.className = 'test-preview-note';
            note.textContent = 'Source image (attachment) - shown to confirm it is a readable image';
            stage.appendChild(note);
            atts.forEach((a) => {
                const img = document.createElement('img');
                img.className = 'test-preview-image';
                img.src = `/api/tests/${encodeURIComponent(t.id)}/attachment/${encodeURIComponent(a.name)}`;
                img.alt = a.name;
                stage.appendChild(img);
            });
        } else if (kind === 'html' && atts.length) {
            const note = document.createElement('div');
            note.className = 'test-preview-note';
            note.textContent = '▶ Running live HTML/3js preview';
            stage.appendChild(note);
            const frame = document.createElement('iframe');
            frame.className = 'test-preview-iframe';
            frame.setAttribute('sandbox', 'allow-scripts');
            frame.srcdoc = '';
            stage.appendChild(frame);
            fetch(`/api/tests/${encodeURIComponent(t.id)}/attachment/${encodeURIComponent(atts[0].name)}`)
                .then((r) => r.text())
                .then((txt) => { frame.srcdoc = txt; })
                .catch(() => {});
        } else if (atts.length) {
            // code attachments (node/js): show source plus a Run button that executes
            // the code in a sandbox and streams its console output back into the card.
            atts.forEach((a) => {
                const wrap = document.createElement('div');
                wrap.className = 'att-run-wrap';
                const bar = document.createElement('div');
                bar.className = 'att-run-bar';
                const runBtn = document.createElement('button');
                runBtn.className = 'btn-run-code';
                runBtn.textContent = '▶ Run';
                const out = document.createElement('div');
                out.className = 'code-run-output';
                out.textContent = 'Output appears here after Run.';
                const pre = document.createElement('pre');
                pre.className = 'code-display-block test-preview-code';
                pre.textContent = `Loading ${a.name}…`;
                const stdin = document.createElement('textarea');
                stdin.className = 'code-input-stdin';
                stdin.placeholder = 'Input (stdin) - one line per prompt()/input() call';
                stdin.rows = 2;
                bar.appendChild(runBtn);
                wrap.appendChild(bar);
                wrap.appendChild(stdin);
                wrap.appendChild(pre);
                wrap.appendChild(out);
                stage.appendChild(wrap);
                fetch(`/api/tests/${encodeURIComponent(t.id)}/attachment/${encodeURIComponent(a.name)}`)
                    .then((r) => r.text())
                    .then((txt) => {
                        pre.textContent = txt;
                        runBtn.addEventListener('click', () => openTerminal(txt, null, stdin.value));
                    })
                    .catch((e) => { pre.textContent = `Failed to load ${a.name}: ${e.message}`; });
            });
        } else if (kind === 'shared_llm') {
            stage.innerHTML = `<div class="test-preview-note">🧠 SharedLLM suite task - use the rerun button below to run it for the selected models.</div>`;
        } else {
            stage.innerHTML = `<div class="empty-state">This test has no attachments to preview.</div>`;
        }

        // Model-produced outputs (e.g. games the model wrote): every response is
        // downloadable, and web-based ones (HTML/3js) are playable in the card.
        fetch(`/api/tests/${encodeURIComponent(t.id)}/responses`)
            .then((r) => r.json())
            .then((data) => {
                const responses = data.responses || [];
                if (!responses.length) return;
                const sec = document.createElement('div');
                sec.className = 'model-outputs-section';
                const h = document.createElement('div');
                h.className = 'test-preview-note';
                h.textContent = `Model-produced outputs (${responses.length}): download, or play if web-based`;
                sec.appendChild(h);

                // Featured: the winning model's result (same total-points
                // ranking as the card - stars included). Re-rendered in place
                // when a rating flips the #1.
                ACTIVE_PREVIEW = { testId: t.id, responses };
                renderFeaturedWinner(t, responses, sec);

                responses.forEach((resp) => {
                    const row = document.createElement('div');
                    row.className = 'att-run-wrap';
                    const bar = document.createElement('div');
                    bar.className = 'att-run-bar';
                    const isUi = t.type === 'ui';
                    const isHtml = !!resp.is_html;
                    const lbl = document.createElement('span');
                    lbl.className = 'model-output-label';
                    lbl.textContent = `${resp.model}${resp.passed === false ? ' (failed)' : ''} - ${resp.response_len} chars`;
                    if (isHtml) {
                        const playBtn = document.createElement('button');
                        playBtn.className = 'btn-run-code';
                        playBtn.textContent = '▶ Play';
                        playBtn.addEventListener('click', () => openResponseRunner(resp.response, resp.model, resp.thinking));
                        bar.appendChild(playBtn);
                    } else if (isUi) {
                        const runBtn = document.createElement('button');
                        runBtn.className = 'btn-run-code';
                        runBtn.textContent = '▶ Run UI';
                        runBtn.addEventListener('click', () => openResponseRunner(resp.response, resp.model, resp.thinking));
                        bar.appendChild(runBtn);
                        const uiBtn = document.createElement('button');
                        uiBtn.className = 'btn-run-code';
                        uiBtn.style.marginLeft = '0.5rem';
                        uiBtn.textContent = '🖥 View UI';
                        uiBtn.addEventListener('click', () => openUiViewer(resp.response, resp.model, resp.thinking));
                        bar.appendChild(uiBtn);
                    } else {
                        const runBtn = document.createElement('button');
                        runBtn.className = 'btn-run-code';
                        runBtn.textContent = '▶ Run (terminal)';
                        runBtn.addEventListener('click', () => openResponseRunner(resp.response, resp.model, resp.thinking));
                        bar.appendChild(runBtn);
                    }
                    const expandBtn = document.createElement('button');
                    expandBtn.className = 'btn-run-code';
                    expandBtn.style.marginLeft = '0.5rem';
                    if (isHtml) {
                        expandBtn.textContent = '⤢ Play (expanded)';
                        expandBtn.addEventListener('click', () => openExpandedRunner(resp.response, resp.model, resp.thinking));
                    } else if (isUi) {
                        expandBtn.textContent = '⤢ View UI (expanded)';
                        expandBtn.addEventListener('click', () => openUiViewerExpanded(resp.response, resp.model, resp.thinking));
                    } else {
                        expandBtn.textContent = '⤢ Run (terminal)';
                        expandBtn.addEventListener('click', () => openExpandedRunner(resp.response, resp.model, resp.thinking));
                    }
                    bar.appendChild(expandBtn);
                    const dlBtn = document.createElement('button');
                    dlBtn.className = 'btn-run-code';
                    dlBtn.style.marginLeft = '0.5rem';
                    dlBtn.textContent = '⬇ Download';
                    dlBtn.addEventListener('click', () => {
                        const blob = new Blob([resp.response], { type: 'text/plain' });
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement('a');
                        a.href = url;
                        a.download = `${t.id}_${resp.model.replace(/[^a-z0-9]/gi, '_')}.txt`;
                        a.click();
                        URL.revokeObjectURL(url);
                    });
                    bar.appendChild(dlBtn);
                    bar.appendChild(lbl);
                    const pre = document.createElement('pre');
                    pre.className = 'code-display-block test-preview-code';
                    pre.textContent = resp.response;
                    row.appendChild(bar);
                    row.appendChild(pre);
                    sec.appendChild(row);
                });
                stage.appendChild(sec);
            })
            .catch(() => {});

        expectedEl.textContent = t.expected ? `Expected: ${t.expected}` : '';
        downloadBtn.onclick = () => {
            window.location.href = `/api/tests/${encodeURIComponent(t.id)}/download`;
        };
        overlay.classList.add('open');
    }

    function closeTestPreview() {
        const overlay = document.getElementById('test-preview-overlay');
        if (overlay) overlay.classList.remove('open');
    }

    async function rerunTestFromBrowser(testId) {
        // Prefer models ticked in the card's stats table; fall back to the
        // sidebar model checklist so the button also works without a prior run.
        const checkedBoxes = document.querySelectorAll('#test-preview-stats .test-stats-rerun:checked');
        const models = Array.from(checkedBoxes).map((cb) => cb.value);
        if (models.length === 0) {
            const sidebarModels = getSelectedModels();
            if (sidebarModels.length === 0) {
                showToast('Please tick at least one model in the stats panel, or select one in the sidebar.', 'error');
                return;
            }
            models.push(...sidebarModels);
        }
        const btn = document.getElementById('btn-rerun-test');
        if (btn) {
            btn.disabled = true;
            btn.innerHTML = `<span class="loader"></span> Starting...`;
        }
        try {
            const payload = {
                models: models,
                use_proxy: (typeof benchmarkMode === 'undefined' ? true : benchmarkMode === 'proxy'),
                test_ids: [testId],
                resume: false,
            };
            const res = await fetch('/api/run', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            if (res.status === 409) {
                const data = await res.json();
                showToast(data.error, 'error');
                return;
            }
            if (!res.ok) {
                const errorText = await res.text();
                throw new Error(errorText || 'Server error starting benchmark');
            }
            const resData = await res.json().catch(() => null);
            if (resData && resData.status === 'No outdated benchmarks') {
                showToast(resData.message || 'All benchmark definitions are up to date.', 'success');
                return;
            }
            logToTerminal(`Re-running benchmark "${testId}" for models: ${models.join(', ')}...`, 'info', 'general');
            showToast(`Benchmark "${testId}" started for ${models.length} model${models.length === 1 ? '' : 's'}.`, 'success');
            closeTestPreview();
            switchTab('general');
            setRunnerState('running');
        } catch (err) {
            logToTerminal(`Failed to start benchmark: ${err.message}`, 'error', 'general');
            showToast(`Failed to start benchmark: ${err.message}`, 'error');
        } finally {
            if (btn) {
                btn.disabled = false;
                btn.innerHTML = '🔄 Rerun for selected models';
            }
        }
    }

    async function rerunSharedLLMTaskFromBrowser(testId) {
        // Prefer models ticked in the card's stats table; fall back to the
        // sidebar model checklist so the button also works without a prior run.
        const checkedBoxes = document.querySelectorAll('#test-preview-stats .test-stats-rerun:checked');
        const models = Array.from(checkedBoxes).map((cb) => cb.value);
        if (models.length === 0) {
            const sidebarModels = getSelectedModels();
            if (sidebarModels.length === 0) {
                showToast('Please tick at least one model in the stats panel, or select one in the sidebar.', 'error');
                return;
            }
            models.push(...sidebarModels);
        }
        const btn = document.getElementById('btn-rerun-test');
        if (btn) {
            btn.disabled = true;
            btn.innerHTML = `<span class="loader"></span> Starting...`;
        }
        try {
            const payload = {
                models: models,
                use_proxy: (typeof benchmarkMode === 'undefined' ? true : benchmarkMode === 'proxy'),
                test_ids: [testId],
                repeats: 1,
            };
            const res = await fetch('/api/run/shared_llm', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            if (res.status === 409) {
                const data = await res.json();
                showToast(data.error, 'error');
                return;
            }
            if (!res.ok) {
                const errorText = await res.text();
                throw new Error(errorText || 'Server error starting SharedLLM benchmark');
            }
            logToTerminal(`Re-running SharedLLM task "${testId}" for models: ${models.join(', ')}...`, 'info', 'shared');
            showToast(`SharedLLM task "${testId}" started for ${models.length} model${models.length === 1 ? '' : 's'}.`, 'success');
            closeTestPreview();
            switchTab('shared');
            setRunnerState('running');
        } catch (err) {
            logToTerminal(`Failed to start SharedLLM benchmark: ${err.message}`, 'error', 'shared');
            showToast(`Failed to start SharedLLM benchmark: ${err.message}`, 'error');
        } finally {
            if (btn) {
                btn.disabled = false;
                btn.textContent = '🧠 Rerun in SharedLLM';
            }
        }
    }

    // Wire up Test Browser toolbar + preview modal
    (function wireTestBrowser() {
        const search = document.getElementById('test-search');
        if (search) {
            search.addEventListener('input', (e) => {
                TEST_BROWSER_FILTER.q = e.target.value;
                renderTestBrowser();
            });
        }
        const filters = document.getElementById('test-kind-filters');
        if (filters) {
            filters.querySelectorAll('.kind-filter').forEach((btn) => {
                btn.addEventListener('click', () => {
                    filters.querySelectorAll('.kind-filter').forEach((b) => b.classList.remove('active'));
                    btn.classList.add('active');
                    TEST_BROWSER_FILTER.kind = btn.dataset.kind;
                    renderTestBrowser();
                });
            });
        }
        const statusFilters = document.getElementById('test-status-filters');
        if (statusFilters) {
            statusFilters.querySelectorAll('.kind-filter').forEach((btn) => {
                btn.addEventListener('click', () => {
                    statusFilters.querySelectorAll('.kind-filter').forEach((b) => b.classList.remove('active'));
                    btn.classList.add('active');
                    TEST_BROWSER_FILTER.status = btn.dataset.status;
                    renderTestBrowser();
                });
            });
        }
        const modelSelect = document.getElementById('test-model-select');
        if (modelSelect) {
            modelSelect.addEventListener('change', (e) => {
                TEST_BROWSER_FILTER.model = e.target.value;
                renderTestBrowser();
            });
        }
        const dateFrom = document.getElementById('test-date-from');
        if (dateFrom) {
            dateFrom.addEventListener('change', (e) => {
                TEST_BROWSER_FILTER.date_from = e.target.value;
                renderTestBrowser();
            });
        }
        const dateTo = document.getElementById('test-date-to');
        if (dateTo) {
            dateTo.addEventListener('change', (e) => {
                TEST_BROWSER_FILTER.date_to = e.target.value;
                renderTestBrowser();
            });
        }
        const dateClear = document.getElementById('test-date-clear');
        if (dateClear) {
            dateClear.addEventListener('click', () => {
                TEST_BROWSER_FILTER.date_from = '';
                TEST_BROWSER_FILTER.date_to = '';
                if (dateFrom) dateFrom.value = '';
                if (dateTo) dateTo.value = '';
                renderTestBrowser();
            });
        }
        const closeBtn = document.getElementById('test-preview-close');
        if (closeBtn) closeBtn.addEventListener('click', closeTestPreview);
        const overlay = document.getElementById('test-preview-overlay');
        if (overlay) {
            overlay.addEventListener('click', (e) => {
                if (e.target === overlay) closeTestPreview();
            });
        }
        // Close whichever modal/overlay is topmost on Escape, and lock body scroll while any modal is open
        const syncModalScrollLock = () => {
            if (!document.body) return;
            const anyOpen = !!document.querySelector('.modal-overlay.open, #sandbox-terminal-overlay.open');
            document.body.classList.toggle('modal-open', anyOpen);
            if (anyOpen && window.alpacaResponsive) {
                if (typeof window.alpacaResponsive.closeDrawer === 'function') window.alpacaResponsive.closeDrawer();
                if (typeof window.alpacaResponsive.closeViewsSheet === 'function') window.alpacaResponsive.closeViewsSheet();
            }
        };
        if (typeof MutationObserver !== 'undefined' && document.body) {
            const mo = new MutationObserver(syncModalScrollLock);
            document.querySelectorAll('.modal-overlay, #sandbox-terminal-overlay').forEach((el) => {
                mo.observe(el, { attributes: true, attributeFilter: ['class'] });
            });
        }
        document.querySelectorAll('.quick-select span').forEach(el => {
            el.setAttribute('tabindex', '0');
            el.setAttribute('role', 'button');
            el.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    el.click();
                }
            });
        });
        document.addEventListener('keydown', (e) => {
            if (e.key !== 'Escape') return;
            const lightbox = document.getElementById('screenshot-lightbox');
            if (lightbox && lightbox.classList.contains('open')) {
                lightbox.classList.remove('open');
                return;
            }
            const term = document.getElementById('sandbox-terminal-overlay');
            if (term && term.classList.contains('open')) {
                term.classList.remove('open');
                return;
            }
            const tp = document.getElementById('test-preview-overlay');
            if (tp && tp.classList.contains('open')) {
                closeTestPreview();
                return;
            }
            for (const id of ['online-models-modal', 'api-keys-modal', 'search-pull-overlay', 'modal-overlay']) {
                const el = document.getElementById(id);
                if (el && el.classList.contains('open')) {
                    el.classList.remove('open');
                    return;
                }
            }
        });
    })();

    async function loadSharedTests() {
        const container = document.getElementById('shared-test-checkboxes');
        if (!container) return;
        try {
            const res = await fetch('/api/tests/shared_llm');
            const data = await res.json();
            const tests = data.tests || [];
            container.innerHTML = '';

            if (tests.length === 0) {
                container.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">No SharedLLM tasks found</div>`;
                return;
            }

            tests.forEach((test) => {
                const item = document.createElement('label');
                item.className = 'checkbox-item';

                const input = document.createElement('input');
                input.type = 'checkbox';
                input.value = test.id;
                input.checked = true;

                const span = document.createElement('span');
                span.className = 'checkbox-label';
                span.textContent = `${test.category}: ${test.label}`;

                item.appendChild(input);
                item.appendChild(span);
                container.appendChild(item);
            });
        } catch (err) {
            container.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">Failed to load tasks</div>`;
        }
    }

    async function loadMultistepWorkflows() {
        const container = document.getElementById('multistep-workflow-checkboxes');
        if (!container) return;
        try {
            const res = await fetch('/api/tests/multistep');
            const data = await res.json();
            const workflows = data.tests || [];
            container.innerHTML = '';

            if (workflows.length === 0) {
                container.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">No MultiStep workflows found</div>`;
                return;
            }

            workflows.forEach((wf) => {
                const item = document.createElement('label');
                item.className = 'checkbox-item';

                const input = document.createElement('input');
                input.type = 'checkbox';
                input.value = wf.id;
                input.checked = true;

                const span = document.createElement('span');
                span.className = 'checkbox-label';
                span.textContent = `${wf.category}: ${wf.label} (${wf.steps} steps)` + (wf.description ? ` - ${wf.description}` : '');

                item.appendChild(input);
                item.appendChild(span);
                container.appendChild(item);
            });
        } catch (err) {
            container.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">Failed to load workflows</div>`;
        }
    }

    // Load past reports list and auto-restore comparison view on refresh
    async function loadHistory() {
        try {
            const res = await fetch('/api/results');
            const data = await res.json();
            
            historyList.innerHTML = '';
            const results = data.results || [];
            
            if (results.length === 0) {
                historyList.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;text-align:center;padding:1rem;">No past runs found</div>`;
                currentResults = [];
                currentSharedResults = [];
                TREND_DATA.general = [];
                TREND_DATA.shared = [];
                updateOverviewMetrics({ results: [] });
                renderChartsFromData([]);
                renderDetailsSection([]);
                updateSharedOverviewMetrics({ results: [] });
                renderSharedChartsFromData([]);
                renderSharedDetailsSection([]);
                const snapBarEmpty = document.getElementById('snapshot-mode-bar');
                if (snapBarEmpty) snapBarEmpty.classList.add('d-none');
                renderTrendChart('general');
                renderTrendChart('shared');
                populateDiffSelects([]);
                return;
            }

            // Auto-restore: merge ALL saved results into the comparison views so the
            // full cross-run comparison is visible immediately after a page refresh.
            // This mirrors what the live benchmark runner does as results stream in.
            const generalResults = [];
            const sharedResults  = [];
            let latestGeneralData = null;
            let latestSharedData  = null;
            TREND_DATA.general = [];
            TREND_DATA.shared = [];

            await Promise.all(results.map(async (result) => {
                try {
                    const dr = await fetch(`/api/results/${result.filename}`);
                    const detail = await dr.json();
                    // Run snapshots (not per-model aggregates) feed the trend charts:
                    // each file is a point-in-time run with its own timestamp.
                    if (!result.per_model && result.generated_at) {
                        const label = result.generated_at.replace('T', ' ').slice(0, 16);
                        (detail.results || []).forEach(modelRecord => {
                            const bucket = result.type === 'shared_llm' ? TREND_DATA.shared : TREND_DATA.general;
                            const row = result.type === 'shared_llm' ? computeSharedRow(modelRecord) : computeGeneralRow(modelRecord);
                            bucket.push({ label, filename: result.filename, model: modelRecord.model, score: row.score });
                        });
                    }
                    if (result.type === 'shared_llm') {
                        (detail.results || []).forEach(modelRecord => {
                            const existing = sharedResults.find(r => r.model === modelRecord.model);
                            if (result.per_model) {
                                // Per-model files are authoritative: overwrite stale run-file data
                                if (existing) sharedResults[sharedResults.indexOf(existing)] = modelRecord;
                                else sharedResults.push(modelRecord);
                            } else if (!existing) {
                                sharedResults.push(modelRecord);
                            }
                        });
                        if (!latestSharedData || result.filename > (latestSharedData._filename || '')) {
                            latestSharedData = { ...detail, _filename: result.filename };
                        }
                    } else {
                        (detail.results || []).forEach(modelRecord => {
                            const existing = generalResults.find(r => r.model === modelRecord.model);
                            if (result.per_model) {
                                // Per-model files are authoritative: overwrite stale run-file data
                                if (existing) generalResults[generalResults.indexOf(existing)] = modelRecord;
                                else generalResults.push(modelRecord);
                            } else if (!existing) {
                                generalResults.push(modelRecord);
                            }
                        });
                        if (!latestGeneralData || result.filename > (latestGeneralData._filename || '')) {
                            latestGeneralData = { ...detail, _filename: result.filename };
                        }
                    }
                } catch (_) { /* skip unreadable files */ }
            }));

            currentResults = generalResults;
            updateOverviewMetrics({ results: generalResults });
            renderChartsFromData(generalResults);
            renderDetailsSection(generalResults);
            if (generalResults.length > 0) {
                logToTerminal(`Restored ${generalResults.length} general benchmark model(s) from history`, 'success');
            }

            currentSharedResults = sharedResults;
            updateSharedOverviewMetrics({ ...(latestSharedData || {}), results: sharedResults });
            renderSharedChartsFromData(sharedResults);
            renderSharedDetailsSection(sharedResults);
            if (sharedResults.length > 0) {
                logToTerminal(`Restored ${sharedResults.length} SharedLLM benchmark model(s) from history`, 'success');
            }

            // Merged view active again -> hide single-run banner and refresh trends.
            const snapBar = document.getElementById('snapshot-mode-bar');
            if (snapBar) snapBar.classList.add('d-none');
            renderTrendChart('general');
            renderTrendChart('shared');
            populateDiffSelects(results.filter(r => !r.per_model));

            results.forEach(result => {
                // Per-model files are an internal storage detail; only show run snapshots in history.
                if (result.per_model) {
                    return;
                }
                const item = document.createElement('div');
                item.className = 'history-item active'; // all files contribute to merged view
                
                const title = document.createElement('div');
                title.className = 'history-title';
                title.textContent = result.filename.replace('benchmarks_', '').replace('shared_llm_', '').replace('.json', '');
                
                const meta = document.createElement('div');
                meta.className = 'history-meta';
                
                const runTypeBadge = result.type === 'shared_llm' ? 'SharedLLM' : result.type === 'multistep' ? 'Multi-Step' : 'General';
                const typeText = document.createElement('span');
                typeText.textContent = `${runTypeBadge} (${result.benchmark_type.toUpperCase()})`;
                
                const dateText = document.createElement('span');
                dateText.textContent = result.generated_at ? result.generated_at.split('T')[0] : '';
                
                meta.appendChild(typeText);
                meta.appendChild(dateText);
                
                const badges = document.createElement('div');
                badges.className = 'history-models-badges';
                result.models.forEach(model => {
                    const badge = document.createElement('span');
                    badge.className = 'model-mini-badge';
                    const parsedBadge = parseModelDisplay(model);
                    badge.textContent = parsedBadge.shortName || model;
                    badge.title = model;
                    badges.appendChild(badge);
                });
                
                item.appendChild(title);
                item.appendChild(meta);
                item.appendChild(badges);
                
                // Add Delete button
                item.style.position = 'relative';
                const deleteBtn = document.createElement('span');
                deleteBtn.textContent = 'Delete';
                deleteBtn.className = 'history-delete-btn';
                deleteBtn.style.cssText = 'position: absolute; right: 8px; top: 8px; z-index: 100; text-transform: uppercase;';
                deleteBtn.title = 'Delete result file';
                deleteBtn.addEventListener('click', async (e) => {
                    e.stopPropagation();
                    if (!confirm(`Are you sure you want to permanently delete result file "${result.filename}"?`)) {
                        return;
                    }
                    try {
                        const deleteRes = await fetch(`/api/results/${result.filename}`, { method: 'DELETE' });
                        if (deleteRes.ok) {
                            logToTerminal(`Deleted result file ${result.filename}`, 'success');
                            showToast(`Deleted result file ${result.filename}`, 'success');
                            await loadHistory();
                            await loadModels();
                            if (typeof loadTestBrowser === 'function') loadTestBrowser();
                        } else {
                            const errData = await deleteRes.json();
                            logToTerminal(errData.error || "Failed to delete result file", "error");
                            showToast(errData.error || "Failed to delete result file", "error");
                        }
                    } catch (err) {
                        logToTerminal(`Error deleting result file: ${err.message}`, "error");
                        showToast(`Error deleting result file: ${err.message}`, "error");
                    }
                });
                item.appendChild(deleteBtn);
                
                item.addEventListener('click', () => {
                    document.querySelectorAll('.history-item').forEach(el => el.classList.remove('active'));
                    item.classList.add('active');
                    loadBenchmarkDetail(result.filename, result.type);
                });
                
                historyList.appendChild(item);
            });
        } catch (err) {
            logToTerminal(`Error fetching history list: ${err.message}`, 'error');
        }
    }

    // Wire "Show All Runs" (restore merged multi-run view from single-run snapshot mode)
    const btnShowAllRuns = document.getElementById('btn-show-all-runs');
    if (btnShowAllRuns) {
        btnShowAllRuns.addEventListener('click', () => loadHistory());
    }

    // Wire run-to-run diff
    const btnDiffRuns = document.getElementById('btn-diff-runs');
    if (btnDiffRuns) {
        btnDiffRuns.addEventListener('click', runDiff);
    }

    // Wire Clear All History button
    const btnClearAllHistory = document.getElementById('btn-clear-all-history');
    if (btnClearAllHistory) {        btnClearAllHistory.addEventListener('click', async (e) => {
            e.stopPropagation();
            if (!confirm('Are you sure you want to permanently clear ALL benchmark history reports, result files, and artifacts across all models? This cannot be undone.')) {
                return;
            }
            try {
                const res = await fetch('/api/benchmarks/clear', { method: 'POST' });
                const data = await res.json();
                if (res.ok) {
                    logToTerminal(data.message || 'All benchmark data cleared.', 'success');
                    showToast(data.message || 'All benchmark data cleared.', 'success');
                    await loadHistory();
                    await loadModels();
                    if (typeof loadTestBrowser === 'function') loadTestBrowser();
                    if (typeof loadRoutingMatrix === 'function') await loadRoutingMatrix();
                } else {
                    logToTerminal(`Failed to clear benchmarks: ${data.error || 'Unknown error'}`, 'error');
                    showToast(`Failed to clear benchmarks: ${data.error || 'Unknown error'}`, 'error');
                }
            } catch (err) {
                logToTerminal(`Clear all benchmarks error: ${err.message}`, 'error');
                showToast(`Clear error: ${err.message}`, 'error');
            }
        });
    }

    // Load details of selected file
    async function loadBenchmarkDetail(filename, type) {
        try {
            logToTerminal(`Loading benchmark file: ${filename}...`);
            const res = await fetch(`/api/results/${filename}`);
            const data = await res.json();

            // Single-run snapshot mode: banner tells the user the merged view is
            // replaced and offers one-click restore.
            const snapBar = document.getElementById('snapshot-mode-bar');
            if (snapBar) {
                document.getElementById('snapshot-mode-filename').textContent = filename;
                snapBar.classList.remove('d-none');
            }

            if (type === 'shared_llm' || type === 'multistep') {
                currentSharedResults = data.results || [];
                logToTerminal(
                    `Loaded ${type === 'multistep' ? 'Multi-Step' : 'SharedLLM'} results for ${currentSharedResults.length} models`,
                    'success'
                );
                switchTab('shared');
                updateSharedOverviewMetrics(data);
                renderSharedChartsFromData(currentSharedResults);
                renderSharedDetailsSection(currentSharedResults);
            } else {
                currentResults = data.results || [];
                logToTerminal(`Loaded general results for ${currentResults.length} models`, 'success');
                switchTab('general');
                updateOverviewMetrics(data);
                renderChartsFromData(currentResults);
                renderDetailsSection(currentResults);
            }
        } catch (err) {
            logToTerminal(`Error loading benchmark details: ${err.message}`, 'error');
        }
    }

    // Line chart of per-model score across run snapshots (oldest -> newest).
    // Lines drawn by default; the rest stay in the legend, one click away. With
    // every model drawn (22+) the legend took most of the card and the plot was
    // a sliver.
    const TREND_VISIBLE_MODELS = 8;

    function renderTrendChart(kind) {
        const canvas = document.getElementById(`${kind}-trend-chart`);
        const empty = document.getElementById(`${kind}-trend-empty`);
        if (!canvas || typeof Chart === 'undefined') return;
        const entries = TREND_DATA[kind] || [];
        if (entries.length === 0) {
            if (empty) {
                empty.textContent = 'No run history yet.';
                empty.classList.remove('d-none');
            }
            return;
        }
        if (empty) empty.classList.add('d-none');

        const labels = [...new Set(entries.map(e => e.label))].sort();
        const models = [...new Set(entries.map(e => e.model))].map(m => ({
            model: m,
            last: entries.filter(e => e.model === m).sort((a, b) => b.label.localeCompare(a.label))[0].score,
        })).sort((a, b) => b.last - a.last);

        if (TREND_CHARTS[kind]) { TREND_CHARTS[kind].destroy(); }
        TREND_CHARTS[kind] = new Chart(canvas.getContext('2d'), {
            type: 'line',
            data: {
                labels,
                datasets: models.map((m, i) => {
                    const color = TREND_COLORS[i % TREND_COLORS.length];
                    const byLabel = Object.fromEntries(
                        entries.filter(e => e.model === m.model).map(e => [e.label, e.score])
                    );
                    return {
                        label: m.model,
                        data: labels.map(l => byLabel[l] !== undefined ? byLabel[l] : null),
                        borderColor: color,
                        backgroundColor: color + '33',
                        hidden: i >= TREND_VISIBLE_MODELS,
                        // Not joined across runs a model was not in: a line
                        // between distant runs invented a trend that was not
                        // measured.
                        spanGaps: false,
                        tension: 0.25,
                        pointRadius: 4,
                        pointHoverRadius: 6,
                    };
                }),
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { beginAtZero: true, max: 100, title: { display: true, text: 'Score' } },
                    x: { ticks: { maxRotation: 45, minRotation: 30, font: { size: 10 } } },
                },
                plugins: { legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 10 } } } },
            },
        });
    }

    // Run-to-run diff: pick two snapshots, show per-model score deltas.
    function populateDiffSelects(runResults) {
        const selA = document.getElementById('diff-run-a');
        const selB = document.getElementById('diff-run-b');
        if (!selA || !selB) return;
        const runs = runResults.filter(r => r.type !== 'shared_llm');
        const opts = runs.map(r => {
            const d = r.generated_at ? ` (${r.generated_at.slice(0, 10)})` : '';
            return `<option value="${escapeHtml(r.filename)}">${escapeHtml(r.filename.replace('benchmarks_', '').replace('.json', ''))}${d}</option>`;
        }).join('');
        selA.innerHTML = opts;
        selB.innerHTML = opts;
        if (runs.length > 1) selB.selectedIndex = 1; // default: latest vs previous
    }

    async function runDiff() {
        const fa = document.getElementById('diff-run-a')?.value;
        const fb = document.getElementById('diff-run-b')?.value;
        const out = document.getElementById('diff-results');
        if (!fa || !fb || !out) return;
        out.innerHTML = '<div style="color:var(--text-muted);font-size:0.8rem;">Comparing…</div>';
        try {
            const [da, db] = await Promise.all([
                fetch(`/api/results/${fa}`).then(r => r.json()),
                fetch(`/api/results/${fb}`).then(r => r.json()),
            ]);
            const rowsA = new Map((da.results || []).map(m => [m.model, computeGeneralRow(m).score]));
            const rowsB = new Map((db.results || []).map(m => [m.model, computeGeneralRow(m).score]));
            const models = [...new Set([...rowsA.keys(), ...rowsB.keys()])];
            const html = `<table class="diff-table"><thead><tr>
                <th>Model</th><th>${escapeHtml(fa.replace('benchmarks_', '').replace('.json', ''))}</th>
                <th>${escapeHtml(fb.replace('benchmarks_', '').replace('.json', ''))}</th><th>Δ</th></tr></thead><tbody>` +
                models.map(m => {
                    const a = rowsA.get(m), b = rowsB.get(m);
                    const d = (a != null && b != null) ? b - a : null;
                    const delta = d == null ? '<span class="muted">-</span>'
                        : `<span class="${d > 0 ? 'delta-up' : d < 0 ? 'delta-down' : 'muted'}">${d > 0 ? '▲ +' : d < 0 ? '▼ ' : '± '}${d}</span>`;
                    return `<tr><td class="model-cell" title="${escapeHtml(m)}">${escapeHtml(truncateModelName(m))}</td>
                        <td>${a != null ? a : '<span class="muted">-</span>'}</td>
                        <td>${b != null ? b : '<span class="muted">-</span>'}</td><td>${delta}</td></tr>`;
                }).join('') + '</tbody></table>';
            out.innerHTML = html;
        } catch (err) {
            out.innerHTML = `<div style="color:var(--color-danger);font-size:0.8rem;">Diff failed: ${escapeHtml(err.message)}</div>`;
        }
    }

    // Direct Navigation to Model's Latest Test Results
    async function navigateToModelTests(modelId) {
        logToTerminal(`Navigating to latest test results for "${modelId}"...`);
        
        // 1. Check if model is in currentSharedResults
        const inShared = currentSharedResults.find(r => r.model === modelId || r.model.includes(modelId) || modelId.includes(r.model));
        if (inShared) {
            switchTab('shared');
            renderSharedDetailsSection(currentSharedResults, inShared.model);
            const targetSection = document.getElementById('shared-model-tabs') || document.querySelector('#view-shared .results-details-section');
            if (targetSection) {
                targetSection.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
            return;
        }

        // 2. Check if model is in currentResults (General)
        const inGeneral = currentResults.find(r => r.model === modelId || r.model.includes(modelId) || modelId.includes(r.model));
        if (inGeneral) {
            switchTab('general');
            renderDetailsSection(currentResults, inGeneral.model);
            const targetSection = document.getElementById('model-tabs') || document.querySelector('#view-general .results-details-section');
            if (targetSection) {
                targetSection.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
            return;
        }

        // 3. Search history list for the most recent result file containing this model
        try {
            const res = await fetch('/api/results');
            const historyData = await res.json();
            const results = historyData.results || [];
            
            const matchingFile = results.find(r => (r.models || []).some(m => m === modelId || m.includes(modelId) || modelId.includes(m)));
            if (matchingFile) {
                await loadBenchmarkDetail(matchingFile.filename, matchingFile.type);
                if (matchingFile.type === 'shared_llm') {
                    switchTab('shared');
                    const target = currentSharedResults.find(r => r.model === modelId || r.model.includes(modelId) || modelId.includes(r.model));
                    if (target) renderSharedDetailsSection(currentSharedResults, target.model);
                    const targetSection = document.getElementById('shared-model-tabs') || document.querySelector('#view-shared .results-details-section');
                    if (targetSection) targetSection.scrollIntoView({ behavior: 'smooth', block: 'center' });
                } else {
                    switchTab('general');
                    const target = currentResults.find(r => r.model === modelId || r.model.includes(modelId) || modelId.includes(r.model));
                    if (target) renderDetailsSection(currentResults, target.model);
                    const targetSection = document.getElementById('model-tabs') || document.querySelector('#view-general .results-details-section');
                    if (targetSection) targetSection.scrollIntoView({ behavior: 'smooth', block: 'center' });
                }
                return;
            }
        } catch (err) {
            console.error('Error navigating to model tests:', err);
        }

        // Fallback: switch to SharedLLM tab
        switchTab('shared');
    }

    // Calculate General Overview card metrics
    function updateOverviewMetrics(fullData) {
        const results = getFilteredResults(fullData.results || [], 'general');
        if (results.length === 0) {
            metricTps.textContent = '0 tok/s';
            metricTtft.textContent = '0 ms';
            metricSuccess.textContent = '0%';
            metricCount.textContent = '0 Models';
            return;
        }

        let totalTps = 0, tpsCount = 0;
        let totalTtft = 0, ttftCount = 0;
        let totalPassed = 0, totalRun = 0;

        results.forEach(m => {
            const categories = ['coding', 'reasoning', 'instruction', 'creative', 'home_automation', 'gamedev', 'appdev', 'linux_admin', 'webdev', 'database', 'cpp', 'java', 'debugging', 'logic', 'retrogames', 'mobilegames', 'threedprint', 'languages', 'tvdev', 'uiux', 'office', 'life', 'biblical', 'metacog'];
            categories.forEach(cat => {
                const catData = m[`category_${cat}`];
                if (catData) {
                    totalPassed += catData.tests_passed || 0;
                    totalRun += catData.tests_run || 0;
                    if (catData.avg_tokens_per_sec > 0) {
                        totalTps += catData.avg_tokens_per_sec;
                        tpsCount++;
                    }
                    if (catData.avg_ttft_ms > 0) {
                        totalTtft += catData.avg_ttft_ms;
                        ttftCount++;
                    }
                }
            });
        });

        const avgTps = tpsCount > 0 ? (totalTps / tpsCount).toFixed(1) : '0';
        const avgTtft = ttftCount > 0 ? (totalTtft / ttftCount).toFixed(0) : '0';
        const successRate = totalRun > 0 ? ((totalPassed / totalRun) * 100).toFixed(0) : '0';

        metricTps.textContent = `${avgTps} tok/s`;
        metricTtft.textContent = `${avgTtft} ms`;
        metricSuccess.textContent = `${successRate}%`;
        metricCount.textContent = `${results.length} Models`;
    }

    // Calculate SharedLLM Overview card metrics
    function updateSharedOverviewMetrics(fullData) {
        const results = getFilteredResults(fullData.results || [], 'shared');
        if (results.length === 0) {
            sharedMetricFastpath.textContent = '0 ms';
            sharedMetricLibrarian.textContent = '0%';
            sharedMetricRaven.textContent = '0%';
            sharedMetricCount.textContent = '0 Models';
            return;
        }

        let fastPathTotalLat = 0, fastPathCount = 0;
        let toolSuccessCount = 0, toolTotalCount = 0;
        let codeGenAstSuccess = 0, codeGenCount = 0;

        results.forEach(m => {
            m.tasks.forEach(task => {
                if (task.test_id === 'fast_path') {
                    if (task.success) {
                        fastPathTotalLat += task.latency;
                        fastPathCount++;
                    }
                } else if (task.test_id === 'tool_use') {
                    toolTotalCount++;
                    if (task.success) toolSuccessCount++;
                } else if (task.test_id === 'code_gen') {
                    codeGenCount++;
                    if (task.success) codeGenAstSuccess++;
                }
            });
        });

        const fastPathLat = fastPathCount > 0 ? Math.round((fastPathTotalLat / fastPathCount) * 1000) : 0;
        const toolRate = toolTotalCount > 0 ? Math.round((toolSuccessCount / toolTotalCount) * 100) : 0;
        const ravenRate = codeGenCount > 0 ? Math.round((codeGenAstSuccess / codeGenCount) * 100) : 0;

        sharedMetricFastpath.textContent = `${fastPathLat} ms`;
        sharedMetricLibrarian.textContent = `${toolRate}%`;
        sharedMetricRaven.textContent = `${ravenRate}%`;
        sharedMetricCount.textContent = `${results.length} Models`;
    }

    // Model comparison filter (graphs & stats) uses the isOnlineModelName()
    // defined near the top of this closure.

    function getFilteredResults(results, type) {
        if (!results || !filterInitialized[type]) return results;
        const sel = filterSelection[type];
        if (!sel || sel.size === 0) return [];
        return results.filter(r => sel.has(r.model));
    }

    function setFilterGroupState(type, group, state) {
        const btn = document.querySelector(`.model-filter-group[data-filter-type="${type}"][data-group="${group}"]`);
        if (!btn) return;
        btn.classList.remove('mf-active', 'mf-partial');
        if (state === 'active') btn.classList.add('mf-active');
        else if (state === 'partial') btn.classList.add('mf-partial');
    }

    function updateFilterGroupState(type) {
        const all = filterAllModels[type] || [];
        const sel = filterSelection[type] || new Set();
        const local = all.filter(m => !isOnlineModelName(m));
        const online = all.filter(m => isOnlineModelName(m));
        const groupState = (list) => {
            if (list.length === 0) return 'none';
            if (list.every(m => sel.has(m))) return 'active';
            if (list.some(m => sel.has(m))) return 'partial';
            return 'none';
        };
        setFilterGroupState(type, 'all', groupState(all));
        setFilterGroupState(type, 'local', groupState(local));
        setFilterGroupState(type, 'online', groupState(online));
        const countEl = document.getElementById(`model-filter-count-${type}`);
        if (countEl) {
            countEl.textContent = all.length > 0 ? `${sel.size} / ${all.length} models shown` : '';
        }
    }

    function addFilterCheckbox(model, type, container) {
        const label = document.createElement('label');
        label.className = 'checkbox-item';
        label.style.cssText = 'padding:0.15rem 0.5rem;margin:0;border-radius:4px;font-size:0.72rem;display:inline-flex;align-items:center;gap:0.3rem;';

        const input = document.createElement('input');
        input.type = 'checkbox';
        input.checked = true;
        filterCheckboxInputs[type][model] = input;

        input.addEventListener('change', () => {
            if (input.checked) filterSelection[type].add(model);
            else filterSelection[type].delete(model);
            updateFilterGroupState(type);
            onModelFilterChange(type);
        });

        const isOnline = isOnlineModelName(model);
        const parsed = parseModelDisplay(model);
        const span = document.createElement('span');
        span.textContent = parsed.shortName || model;
        span.title = model;
        span.style.overflowWrap = 'anywhere';
        if (isOnline) span.style.color = '#c4b5fd';

        const badge = document.createElement('span');
        badge.textContent = isOnline ? (parsed.providerLabel || 'ONLINE').toUpperCase() : 'LOCAL';
        badge.style.cssText = `font-size:0.58rem;font-weight:700;padding:1px 5px;border-radius:4px;flex-shrink:0;${
            isOnline ? 'background:rgba(139,92,246,0.2);color:#c4b5fd;' : 'background:rgba(6,182,212,0.15);color:#67e8f9;'
        }`;

        label.appendChild(input);
        label.appendChild(span);
        label.appendChild(badge);
        container.appendChild(label);
    }

    function ensureFilterModels(results, type) {
        const container = document.getElementById(`model-filter-models-${type}`);
        if (!container) return;
        const all = filterAllModels[type];
        const sel = filterSelection[type];
        const present = new Set((results || []).map(r => r.model).filter(Boolean));
        let changed = false;

        // Prune models whose benchmark data was deleted so stale chips don't linger
        for (let i = all.length - 1; i >= 0; i--) {
            const m = all[i];
            if (!present.has(m)) {
                all.splice(i, 1);
                sel.delete(m);
                const input = filterCheckboxInputs[type]?.[m];
                if (input && input.parentElement) input.parentElement.remove();
                if (filterCheckboxInputs[type]) delete filterCheckboxInputs[type][m];
                changed = true;
            }
        }

        if (present.size === 0) {
            filterInitialized[type] = false;
            if (!container.querySelector('.model-filter-placeholder')) {
                container.innerHTML = '<span class="model-filter-placeholder card-sub">No benchmark results loaded.</span>';
            }
            updateFilterGroupState(type);
            return;
        }

        const known = new Set(all);
        (results || []).forEach(r => {
            if (r && r.model && !known.has(r.model)) {
                known.add(r.model);
                all.push(r.model);
                sel.add(r.model);
                changed = true;
                const placeholder = container.querySelector('.model-filter-placeholder');
                if (placeholder) placeholder.remove();
                addFilterCheckbox(r.model, type, container);
            }
        });

        if (!filterInitialized[type] && all.length > 0) {
            filterInitialized[type] = true;
            changed = true;
        }
        if (changed) updateFilterGroupState(type);
    }

    function syncFilterCheckboxUI(type) {
        Object.entries(filterCheckboxInputs[type] || {}).forEach(([model, input]) => {
            input.checked = filterSelection[type].has(model);
        });
    }

    function onModelFilterChange(type) {
        if (type === 'shared') {
            updateSharedOverviewMetrics({ results: currentSharedResults });
            renderSharedChartsFromData(currentSharedResults);
        } else {
            updateOverviewMetrics({ results: currentResults });
            renderChartsFromData(currentResults);
        }
    }

    // Render General Charts
    function renderChartsFromData(results) {
        ensureFilterModels(results, 'general');
        results = getFilteredResults(results, 'general');
        renderGeneralLeaderboard(results);
        if (results.length === 0) {
            tpsChart.data.datasets = [];
            ttftChart.data.datasets = [];
            categoryChart.data.datasets = [];
            tpsChart.update();
            ttftChart.update();
            categoryChart.update();
            return;
        }
        const models = results.map(r => r.model);
        const displayNames = models.map(model => truncateModelName(model));

        // TPS chart - one dataset per model so legend renders model names cleanly
        const tpsDatasets = results.map((r, idx) => {
            let totalTps = 0, tpsCount = 0;
            const categories = ['coding', 'reasoning', 'instruction', 'creative', 'home_automation', 'gamedev', 'appdev', 'linux_admin', 'webdev', 'database', 'cpp', 'java', 'debugging', 'logic', 'retrogames', 'mobilegames', 'threedprint', 'languages', 'tvdev', 'uiux', 'office', 'life', 'biblical', 'metacog'];
            categories.forEach(cat => {
                const catData = r[`category_${cat}`];
                if (catData && catData.avg_tokens_per_sec > 0) {
                    totalTps += catData.avg_tokens_per_sec;
                    tpsCount++;
                }
            });
            const avgTps = tpsCount > 0 ? (totalTps / tpsCount) : 0;
            return {
                label: displayNames[idx],
                originalLabel: r.model,
                data: [avgTps],
                backgroundColor: modelColor(idx, 0.6),
                borderColor: modelColor(idx, 1),
                borderWidth: 1,
                borderRadius: 4
            };
        });
        tpsChart.data.labels = [''];
        tpsChart.data.originalLabels = [''];
        tpsChart.data.datasets = tpsDatasets;
        tpsChart.update();

        // TTFT chart - one dataset per model
        const ttftDatasets = results.map((r, idx) => {
            let totalTtft = 0, ttftCount = 0;
            const categories = ['coding', 'reasoning', 'instruction', 'creative', 'home_automation', 'gamedev', 'appdev', 'linux_admin', 'webdev', 'database', 'cpp', 'java', 'debugging', 'logic', 'retrogames', 'mobilegames', 'threedprint', 'languages', 'tvdev', 'uiux', 'office', 'life', 'biblical', 'metacog'];
            categories.forEach(cat => {
                const catData = r[`category_${cat}`];
                if (catData && catData.avg_ttft_ms > 0) {
                    totalTtft += catData.avg_ttft_ms;
                    ttftCount++;
                }
            });
            const avgTtft = ttftCount > 0 ? (totalTtft / ttftCount) : 0;
            return {
                label: displayNames[idx],
                originalLabel: r.model,
                data: [avgTtft],
                backgroundColor: modelColor(idx, 0.6),
                borderColor: modelColor(idx, 1),
                borderWidth: 1,
                borderRadius: 4
            };
        });
        ttftChart.data.labels = [''];
        ttftChart.data.originalLabels = [''];
        ttftChart.data.datasets = ttftDatasets;
        ttftChart.update();

        // Category success rate chart - one dataset per model, 5 categories
        const datasets = [];
        results.forEach((r, idx) => {
            const categories = ['coding', 'reasoning', 'instruction', 'creative', 'home_automation', 'gamedev', 'appdev', 'linux_admin', 'webdev', 'database', 'cpp', 'java', 'debugging', 'logic', 'retrogames', 'mobilegames', 'threedprint', 'languages', 'tvdev', 'uiux', 'office', 'life', 'biblical', 'metacog'];
            const data = categories.map(c => {
                const catData = r[`category_${c}`];
                if (!catData) return 0;
                return catData.tests_run > 0 ? ((catData.tests_passed / catData.tests_run) * 100) : 0;
            });
            const displayName = truncateModelName(r.model);
            datasets.push({
                label: displayName,
                originalLabel: r.model,
                data: data,
                backgroundColor: modelColor(idx, 0.7),
                borderRadius: 4,
                borderWidth: 0
            });
        });

        categoryChart.data.datasets = datasets;
        categoryChart.update();
    }

    // Render SharedLLM Charts
    function renderSharedChartsFromData(results) {
        ensureFilterModels(results, 'shared');
        results = getFilteredResults(results, 'shared');
        renderSharedLeaderboard(results);
        if (results.length === 0) {
            sharedLatencyChart.data.datasets.forEach(d => d.data = []);
            sharedAstChart.data.datasets = [];
            sharedLatencyChart.update();
            sharedAstChart.update();
            return;
        }
        const models = results.map(r => r.model);
        
        // 1. Latency Chart per tier
        const fastpathLats = [];
        const librarianLats = [];
        const ravenLats = [];
        const troubleshootLats = [];
        const mediaDocsLats = [];
        const chainingLats = [];
        
        results.forEach(m => {
            const getAvgLat = (catMatcher) => {
                const matching = (m.tasks || []).filter(t => catMatcher(t.test_category || '', t.test_id || ''));
                if (matching.length === 0) return 0;
                const sum = matching.reduce((acc, cur) => acc + (cur.latency || 0), 0);
                return +(sum / matching.length).toFixed(2);
            };

            fastpathLats.push(getAvgLat((cat) => cat.includes('FastPath')));
            librarianLats.push(getAvgLat((cat) => cat.includes('Librarian')));
            ravenLats.push(getAvgLat((cat) => cat.includes('Raven Code')));
            troubleshootLats.push(getAvgLat((cat) => cat.includes('Troubleshoot') || cat.includes('Planning')));
            mediaDocsLats.push(getAvgLat((cat) => cat.includes('Media') || cat.includes('Word Processing')));
            chainingLats.push(getAvgLat((cat) => cat.includes('Chaining')));
        });

        const displayModels = models.map(m => truncateModelName(m));

        sharedLatencyChart.data.labels = displayModels;
        sharedLatencyChart.data.originalLabels = models;
        sharedLatencyChart.data.datasets[0].data = fastpathLats;
        sharedLatencyChart.data.datasets[1].data = librarianLats;
        sharedLatencyChart.data.datasets[2].data = ravenLats;
        if (sharedLatencyChart.data.datasets[3]) sharedLatencyChart.data.datasets[3].data = troubleshootLats;
        if (sharedLatencyChart.data.datasets[4]) sharedLatencyChart.data.datasets[4].data = mediaDocsLats;
        if (sharedLatencyChart.data.datasets[5]) sharedLatencyChart.data.datasets[5].data = chainingLats;
        sharedLatencyChart.update();

        // 2. AST compliance rates
        const datasets = [];

        results.forEach((m, idx) => {
            let syntaxCount = 0, schemaCount = 0, contractCount = 0, totalPassCount = 0;
            const tasks = m.tasks || [];
            const totalTasks = tasks.length || 1;

            tasks.forEach(t => {
                const v = t.validation || {};
                if (t.success || v.valid_syntax || v.valid_json || v.valid_patch_format || v.has_headings) syntaxCount++;
                if (t.success || v.has_model || v.has_class || v.has_required_keys || v.has_table) schemaCount++;
                if (t.success || v.correct_intent || v.has_func || v.tool_match || v.needle_found) contractCount++;
                if (t.success) totalPassCount++;
            });

            const syntaxPct = Math.round((syntaxCount / totalTasks) * 100);
            const schemaPct = Math.round((schemaCount / totalTasks) * 100);
            const contractPct = Math.round((contractCount / totalTasks) * 100);
            const overallPct = Math.round((totalPassCount / totalTasks) * 100);

            datasets.push({
                label: truncateModelName(m.model),
                originalLabel: m.model,
                data: [syntaxPct, schemaPct, contractPct, overallPct],
                backgroundColor: modelColor(idx, 0.75),
                borderRadius: 4
            });
        });

        sharedAstChart.data.datasets = datasets;
        sharedAstChart.update();
    }

    // Benchmark Leaderboard
    // Sortable, color-coded comparison table inspired by common OSS LLM
    // benchmark dashboards (leaderboard table, score classes, best-value
    // highlighting).
    const LEADERBOARD_SORTS = {};

    // Procedurally generate a distinct color per model index so charts and
    // leaderboards stay legible with dozens of benchmarked models (no fixed
    // palette caps). Golden-angle hue spacing avoids adjacent similar hues.
    function modelColor(idx, alpha) {
        const hue = (idx * 137.508) % 360;
        const sat = 68 + ((idx * 7) % 20);
        const light = 58 + ((idx * 5) % 14);
        return `hsla(${hue.toFixed(0)}, ${sat}%, ${light}%, ${alpha})`;
    }

    function scoreClass(score) {
        if (score >= 80) return 'score-good';
        if (score >= 60) return 'score-mid';
        return 'score-bad';
    }

    function scoreBar(score, maxScore) {
        const pct = maxScore > 0 ? Math.max(0, Math.min(100, (score / maxScore) * 100)) : 0;
        let cls = 'lb-bar-bad';
        if (pct >= 80) cls = 'lb-bar-good';
        else if (pct >= 55) cls = 'lb-bar-mid';
        return `<span class="mini-scorebar ${cls}" style="width:${Math.max(18, pct)}px;"></span>`;
    }

    function rankBadge(idx) {
        if (idx === 0) return '<td class="rank-cell rank-gold">🥇</td>';
        if (idx === 1) return '<td class="rank-cell rank-silver">🥈</td>';
        if (idx === 2) return '<td class="rank-cell rank-bronze">🥉</td>';
        return `<td class="rank-cell">${idx + 1}</td>`;
    }

    function computeGeneralRow(m) {
        const cats = ['coding', 'reasoning', 'instruction', 'creative', 'home_automation', 'gamedev', 'appdev', 'linux_admin', 'webdev', 'database', 'cpp', 'java', 'debugging', 'logic', 'retrogames', 'mobilegames', 'threedprint', 'languages', 'tvdev', 'uiux', 'office', 'life', 'biblical', 'metacog'];
        let passed = 0, run = 0, tpsSum = 0, tpsN = 0, ttftSum = 0, ttftN = 0, tokSum = 0, tokN = 0;
        cats.forEach(cat => {
            const cd = m[`category_${cat}`];
            if (!cd) return;
            passed += cd.tests_passed || 0;
            run += cd.tests_run || 0;
            if (cd.avg_tokens_per_sec > 0) { tpsSum += cd.avg_tokens_per_sec; tpsN++; }
            if (cd.avg_ttft_ms > 0) { ttftSum += cd.avg_ttft_ms; ttftN++; }
            if (cd.avg_tokens_generated > 0) { tokSum += cd.avg_tokens_generated; tokN++; }
        });
        const success = run > 0 ? (passed / run) * 100 : 0;
        const tps = tpsN > 0 ? tpsSum / tpsN : 0;
        const ttft = ttftN > 0 ? ttftSum / ttftN : 0;
        const tokens = tokN > 0 ? tokSum / tokN : 0;
        const score = Math.round((success * 0.8) + (Math.min(100, tps / 10) * 0.2));
        return { model: m.model, score, success, tps, ttft, tokens, tests: run };
    }

    function computeSharedRow(m) {
        const tasks = m.tasks || [];
        let passed = 0, latSum = 0, latN = 0, tokSum = 0, tokN = 0;
        tasks.forEach(t => {
            if (t.success) passed++;
            if (typeof t.latency === 'number') { latSum += t.latency; latN++; }
            if (t.tokens_generated > 0) { tokSum += t.tokens_generated; tokN++; }
        });
        const success = tasks.length > 0 ? (passed / tasks.length) * 100 : 0;
        const latency = latN > 0 ? latSum / latN : 0;
        const tokens = tokN > 0 ? tokSum / tokN : 0;
        return { model: m.model, score: Math.round(success), success, latency, tokens, tests: tasks.length };
    }

    function bindLeaderboardSorts(tableEl, bodyEl, rows) {
        const setSort = (th) => {
            const key = th.dataset.sort;
            const dir = LEADERBOARD_SORTS[key] === 'asc' ? 'desc' : 'asc';
            LEADERBOARD_SORTS[key] = dir;
            tableEl.querySelectorAll('th.sortable').forEach(h => {
                h.classList.remove('sorted-asc', 'sorted-desc');
            });
            th.classList.add(dir === 'asc' ? 'sorted-asc' : 'sorted-desc');
            const sorted = [...rows].sort((a, b) => {
                let av = a[key], bv = b[key];
                if (key === 'rank' || key === 'model') {
                    return dir === 'asc' ? String(av).localeCompare(String(bv)) : String(bv).localeCompare(String(av));
                }
                av = Number(av) || 0; bv = Number(bv) || 0;
                return dir === 'asc' ? av - bv : bv - av;
            });
            renderLeaderboardRows(bodyEl, sorted, key);
        };
        tableEl.querySelectorAll('th.sortable').forEach(th => {
            th.addEventListener('click', () => setSort(th));
        });
    }

    function renderGeneralLeaderboard(results) {
        const body = document.getElementById('general-leaderboard-body');
        const table = document.getElementById('general-leaderboard');
        if (!body || !table) return;
        if (!results || results.length === 0) {
            body.innerHTML = '<tr class="empty-state"><td colspan="9">No benchmark results loaded.</td></tr>';
            return;
        }
        const rows = results.map(computeGeneralRow);
        bindLeaderboardSorts(table, body, rows);
        renderLeaderboardRows(body, rows, 'score', true);
    }

    function renderSharedLeaderboard(results) {
        const body = document.getElementById('shared-leaderboard-body');
        const table = document.getElementById('shared-leaderboard');
        if (!body || !table) return;
        if (!results || results.length === 0) {
            body.innerHTML = '<tr class="empty-state"><td colspan="8">No SharedLLM benchmark results loaded.</td></tr>';
            return;
        }
        const rows = results.map(computeSharedRow);
        bindLeaderboardSorts(table, body, rows);
        renderLeaderboardRows(body, rows, 'score', false);
    }

    // Per-leaderboard selection sets (model name -> row data) and view mode
    const LB_SELECTION = { general: new Map(), shared: new Map() };
    const LB_MODE = { general: 'top', shared: 'top' }; // 'top' (default) | 'all'
    const LB_TOP_N = 10;

    function lbViewMode(isGeneral) { return isGeneral ? LB_MODE.general : LB_MODE.shared; }

    function lbRowsForBody(rows, isGeneral) {
        const mode = lbViewMode(isGeneral);
        return mode === 'all' ? rows : rows.slice(0, LB_TOP_N);
    }

    function lbSelectionKey(isGeneral) { return isGeneral ? 'general' : 'shared'; }

    function updateLbCompareBar(isGeneral) {
        const key = lbSelectionKey(isGeneral);
        const bar = document.getElementById(`${key}-lb-compare-bar`);
        const countEl = document.getElementById(`${key}-lb-compare-count`);
        const goBtn = document.getElementById(`${key}-lb-compare-go`);
        const n = LB_SELECTION[key].size;
        if (bar) bar.style.display = n > 0 ? 'flex' : 'none';
        if (countEl) countEl.textContent = `${n} selected`;
        if (goBtn) goBtn.textContent = `⇄ Compare (${n})`;
    }

    function renderLeaderboardComparePanel(isGeneral) {
        const key = lbSelectionKey(isGeneral);
        const panel = document.getElementById(`${key}-lb-compare-panel`);
        if (!panel) return;
        const selected = [...LB_SELECTION[key].values()];
        if (selected.length === 0) { panel.innerHTML = ''; return; }

        // Determine best value per metric for winner highlighting
        const metrics = isGeneral
            ? ['score', 'success', 'tps', 'ttft', 'tokens']
            : ['score', 'success', 'latency', 'tokens'];
        const best = {};
        metrics.forEach(m => {
            const lowerBetter = (m === 'ttft' || m === 'latency');
            let val = lowerBetter ? Infinity : -Infinity;
            selected.forEach(r => {
                const v = Number(r[m]) || 0;
                if (v <= 0) return;
                if (lowerBetter ? v < val : v > val) val = v;
            });
            best[m] = val;
        });
        const topScore = Math.max(...selected.map(r => Number(r.score) || 0), 0);

        const label = (m) => ({
            score: 'Score', success: isGeneral ? 'Success %' : 'Pass %', tps: 'Tokens/s',
            ttft: 'TTFT (ms)', tokens: 'Avg Tokens', latency: 'Avg Latency (s)'
        })[m];
        const fmt = (m, v) => {
            v = Number(v) || 0;
            if (m === 'score' || m === 'success') return `${Math.round(v)}`;
            if (m === 'ttft') return `${Math.round(v)} ms`;
            if (m === 'latency') return `${v.toFixed(2)}s`;
            return v > 0 ? v.toFixed(1) : '-';
        };
        panel.innerHTML = `<div class="compare-grid">${selected.map(r => {
            const isWinner = Number(r.score) === topScore && topScore > 0;
            const cells = metrics.map(m => {
                const v = Number(r[m]) || 0;
                const isBest = v > 0 && v === best[m];
                return `<div class="compare-metric">
                    <span class="m-label">${label(m)}</span>
                    <span class="m-value ${isBest ? 'best-value' : ''}">${fmt(m, v)}</span>
                </div>`;
            }).join('');
            return `<div class="compare-card ${isWinner ? 'winner' : ''}">
                <div class="compare-card-header">
                    <span class="model-cell" title="${escapeHtml(r.model)}">${escapeHtml(truncateModelName(r.model))}</span>
                    ${isWinner ? '<span class="compare-winner-badge">🏆 Best</span>' : ''}
                </div>
                ${cells}
            </div>`;
        }).join('')}</div>${selected.length >= 2
            ? `<div class="radar-wrapper chart-wrapper"><canvas id="${key}-radar-chart"></canvas></div>`
            : ''}`;
        renderCompareRadar(isGeneral, key, selected);
    }

    // Radar/spider profile of per-category success % for the compared models.
    function renderCompareRadar(isGeneral, key, selected) {
        const canvas = document.getElementById(`${key}-radar-chart`);
        if (!canvas || typeof Chart === 'undefined' || selected.length < 2) return;
        const source = isGeneral ? currentResults : currentSharedResults;
        const profiles = selected.map(r =>
            source.find(rec => rec.model === r.model)
        ).filter(Boolean);
        if (profiles.length < 2) return;

        // Category -> success% extraction.
        let axes = [];
        const values = [];
        if (isGeneral) {
            const catKeys = [...new Set(profiles.flatMap(p => Object.keys(p).filter(k => k.startsWith('category_'))))];
            axes = catKeys.map(k => k.replace('category_', '').replace(/_/g, ' '));
            profiles.forEach(p => {
                values.push(catKeys.map(k => {
                    const cd = p[k];
                    return cd && cd.tests_run > 0 ? Math.round((cd.tests_passed / cd.tests_run) * 100) : 0;
                }));
            });
        } else {
            const catSet = new Set();
            profiles.forEach(p => (p.tasks || []).forEach(t => { if (t.category) catSet.add(t.category); }));
            axes = [...catSet].map(c => String(c).replace(/_/g, ' '));
            profiles.forEach(p => {
                const byCat = {};
                (p.tasks || []).forEach(t => {
                    if (!t.category) return;
                    byCat[t.category] = byCat[t.category] || { run: 0, passed: 0 };
                    byCat[t.category].run++;
                    if (t.success) byCat[t.category].passed++;
                });
                values.push(axes.map((_, i) => {
                    const c = [...catSet][i];
                    const b = byCat[c];
                    return b && b.run > 0 ? Math.round((b.passed / b.run) * 100) : 0;
                }));
            });
        }
        if (axes.length < 3) return; // radar needs at least a triangle

        const id = `${key}-radar-chart`;
        if (RADAR_CHARTS[id]) RADAR_CHARTS[id].destroy();
        RADAR_CHARTS[id] = new Chart(canvas.getContext('2d'), {
            type: 'radar',
            data: {
                labels: axes,
                datasets: profiles.map((p, i) => ({
                    label: truncateModelName(p.model),
                    data: values[i],
                    borderColor: TREND_COLORS[i % TREND_COLORS.length],
                    backgroundColor: TREND_COLORS[i % TREND_COLORS.length] + '22',
                    pointRadius: 2,
                    borderWidth: 2,
                })),
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: { r: { min: 0, max: 100, ticks: { stepSize: 25, font: { size: 9 } }, pointLabels: { font: { size: 9 } } } },
                plugins: { legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 10 } } } },
            },
        });
    }

    function renderLeaderboardRows(body, rows, sortKey, isGeneral) {
        const ordered = [...rows].sort((a, b) => (Number(b[sortKey]) || 0) - (Number(a[sortKey]) || 0));
        const visibleRows = lbRowsForBody(ordered, isGeneral);
        const maxScore = Math.max(...ordered.map(r => r.score), 1);
        const maxTps = Math.max(...ordered.map(r => r.tps), 1);
        const maxTokens = Math.max(...ordered.map(r => r.tokens), 1);

        // Best (or for TTFT/latency: lowest) value per column for highlighting
        let bestTps = maxTps, bestTokens = maxTokens;
        let bestTtft = Infinity, bestLatency = Infinity;
        ordered.forEach(r => {
            if (r.ttft > 0 && r.ttft < bestTtft) bestTtft = r.ttft;
            if (r.latency > 0 && r.latency < bestLatency) bestLatency = r.latency;
        });

        const key = lbSelectionKey(isGeneral);
        body.innerHTML = visibleRows.map((r, idx) => {
            const score = Math.round(r.score);
            const checked = LB_SELECTION[key].has(r.model) ? 'checked' : '';
            const scoreTxt = isGeneral
                ? `${scoreBar(score, maxScore)}${score}`
                : `${score}%`;
            const tpsTxt = isGeneral
                ? `${r.tps > 0 ? r.tps.toFixed(1) : '-'}`
                : '';
            const ttftTxt = isGeneral && r.ttft > 0 ? r.ttft.toFixed(0) : (isGeneral ? '-' : '');
            const latencyTxt = !isGeneral ? (r.latency > 0 ? r.latency.toFixed(2) : '-') : '';
            const successTxt = `${r.success.toFixed(0)}%`;
            const tokensTxt = r.tokens > 0 ? r.tokens.toFixed(0) : '-';
            const testsTxt = r.tests;

            const tpsCls = r.tps >= bestTps && r.tps > 0 ? 'best-value' : '';
            const tokensCls = r.tokens >= bestTokens && r.tokens > 0 ? 'best-value' : '';
            const ttftCls = r.ttft === bestTtft && r.ttft > 0 ? 'best-value' : '';
            const latencyCls = r.latency === bestLatency && r.latency > 0 ? 'best-value' : '';

            const cells = isGeneral
                ? `<td class="metric-cell ${tpsCls}">${tpsTxt}</td>
                   <td class="metric-cell ${ttftCls}">${ttftTxt}</td>
                   <td class="metric-cell">${successTxt}</td>
                   <td class="metric-cell ${tokensCls}">${tokensTxt}</td>
                   <td class="metric-cell">${testsTxt}</td>`
                : `<td class="metric-cell">${successTxt}</td>
                   <td class="metric-cell ${latencyCls}">${latencyTxt}</td>
                   <td class="metric-cell ${tokensCls}">${tokensTxt}</td>
                   <td class="metric-cell">${testsTxt}</td>`;

            const parsedModel = parseModelDisplay(r.model);
            const providerPill = parsedModel.providerLabel
                ? `<span class="model-provider-pill">${escapeHtml(parsedModel.providerLabel)}</span>`
                : '';

            return `<tr class="lb-row ${checked ? 'selected' : ''}" data-model="${r.model.replace(/"/g, '&quot;')}" data-score="${score}">
                <td class="lb-check-col"><input type="checkbox" class="lb-check" data-model="${r.model.replace(/"/g, '&quot;')}" ${checked}></td>
                ${rankBadge(idx)}
                <td class="model-cell" title="${escapeHtml(r.model)}"><span class="model-cell-name">${escapeHtml(parsedModel.shortName || r.model)}</span>${providerPill}</td>
                <td class="score-cell ${scoreClass(score)}">${scoreTxt}</td>
                ${cells}
            </tr>`;
        }).join('');

        const selected = body.querySelectorAll('.lb-check');
        selected.forEach(cb => {
            cb.addEventListener('change', () => {
                const model = cb.dataset.model;
                if (cb.checked) {
                    const row = ordered.find(o => o.model === model);
                    if (row) LB_SELECTION[key].set(model, row);
                } else {
                    LB_SELECTION[key].delete(model);
                }
                const tr = cb.closest('tr');
                if (tr) tr.classList.toggle('selected', cb.checked);
                updateLbCompareBar(isGeneral);
                renderLeaderboardComparePanel(isGeneral);
            });
        });

        body.querySelectorAll('tr.lb-row').forEach(row => {
            row.addEventListener('click', (e) => {
                if (e.target.closest('.lb-check')) return;
                body.querySelectorAll('tr.lb-row').forEach(tr => tr.classList.remove('selected'));
                row.classList.add('selected');
                const model = row.dataset.model;
                if (isOnlineModelName(model)) return;
                const evt = new CustomEvent('leaderboard:select', { detail: { model, isGeneral } });
                document.dispatchEvent(evt);
            });
        });
    }

    // Render General Details section
    function renderDetailsSection(results, activeModelName = null) {
        modelTabs.innerHTML = '';
        detailedResultsBody.innerHTML = '';

        if (results.length === 0) {
            detailedResultsBody.innerHTML = `<tr><td colspan="10" style="text-align:center;color:var(--text-muted);">No detailed data available.</td></tr>`;
            return;
        }

        let activeIdx = 0;
        if (activeModelName) {
            const foundIdx = results.findIndex(m => m.model === activeModelName || m.model.includes(activeModelName) || activeModelName.includes(m.model));
            if (foundIdx !== -1) activeIdx = foundIdx;
        }

        results.forEach((modelData, idx) => {
            const opt = document.createElement('option');
            opt.value = modelData.model;
            opt.textContent = truncateModelName(modelData.model);
            if (idx === activeIdx) opt.selected = true;
            modelTabs.appendChild(opt);
        });

        const onSelect = () => {
            const sel = results.find(m => m.model === modelTabs.value);
            if (!sel) return;
            renderModelDetailedTable(sel);
            renderResultsSummary(sel);
        };

        modelTabs.addEventListener('change', onSelect);
        renderModelDetailedTable(results[activeIdx]);
        renderResultsSummary(results[activeIdx]);
    }

    // Render the overall + per-group benchmark summary for a single model record.
    function renderResultsSummary(modelData) {
        const card = document.getElementById('results-summary-card');
        const overallEl = document.getElementById('results-overall');
        const groupBody = document.getElementById('results-group-scores');
        const modelLabel = document.getElementById('results-summary-model');
        if (!card || !overallEl || !groupBody) return;

        const hasSummary = !!modelData &&
            ((modelData.overall_score !== undefined && modelData.overall_score !== null) ||
             (modelData.group_scores && modelData.group_scores.length > 0));
        if (!hasSummary) {
            card.style.display = 'none';
            return;
        }

        card.style.display = '';
        if (modelLabel) modelLabel.textContent = modelData.model ? `Model: ${modelData.model}` : '';

        // Overall card
        overallEl.innerHTML = '';
        const oCard = document.createElement('div');
        oCard.className = 'overall-score-card';
        const letterEl = document.createElement('div');
        const letterVal = modelData.overall_letter || '-';
        letterEl.className = `overall-letter letter-${String(letterVal).toLowerCase()}`;
        letterEl.textContent = letterVal;
        const infoEl = document.createElement('div');
        infoEl.className = 'overall-info';
        const scoreEl = document.createElement('div');
        scoreEl.className = 'overall-score-value';
        scoreEl.textContent = `${modelData.overall_score != null ? modelData.overall_score : '-'}%`;
        const starsEl = document.createElement('div');
        starsEl.className = 'overall-stars';
        starsEl.textContent = modelData.overall_stars || '';
        infoEl.appendChild(scoreEl);
        infoEl.appendChild(starsEl);
        oCard.appendChild(letterEl);
        oCard.appendChild(infoEl);
        overallEl.appendChild(oCard);

        // Per-group table (sorted by group name for easy comparison)
        groupBody.innerHTML = '';
        const groups = (modelData.group_scores || []).slice()
            .sort((a, b) => String(a.group).localeCompare(String(b.group)));
        if (groups.length === 0) {
            groupBody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--text-muted);">No group scores recorded.</td></tr>`;
            return;
        }
        groups.forEach(g => {
            const tr = document.createElement('tr');
            const tdG = document.createElement('td');
            tdG.textContent = String(g.group).replace(/_/g, ' ');
            const tdS = document.createElement('td');
            tdS.textContent = `${g.score != null ? g.score : '-'}%`;
            const tdL = document.createElement('td');
            tdL.className = `group-letter letter-${String(g.letter || '-').toLowerCase()}`;
            tdL.textContent = g.letter || '-';
            const tdSt = document.createElement('td');
            tdSt.className = 'group-stars';
            tdSt.textContent = g.stars || '';
            const tdP = document.createElement('td');
            tdP.textContent = `${g.tests_passed != null ? g.tests_passed : 0} / ${g.tests_run != null ? g.tests_run : 0}`;
            tr.appendChild(tdG);
            tr.appendChild(tdS);
            tr.appendChild(tdL);
            tr.appendChild(tdSt);
            tr.appendChild(tdP);
            groupBody.appendChild(tr);
        });
    }

    function setDetailedRating(tdRating, ratingKey, modelName, val) {
        _saveHumanRating(ratingKey, modelName, val);
        tdRating.innerHTML = _starDisplayHtml(val, true);
        _bindStarSlots(tdRating, (v) => setDetailedRating(tdRating, ratingKey, modelName, v));
        if (typeof renderRatingsBoard === 'function') renderRatingsBoard();
        if (typeof renderTestBrowser === 'function') renderTestBrowser();
    }

    function renderModelDetailedTable(modelData) {
        detailedResultsBody.innerHTML = '';
        const categories = ['coding', 'reasoning', 'instruction', 'creative', 'home_automation', 'gamedev', 'appdev', 'linux_admin', 'webdev', 'database', 'cpp', 'java', 'debugging', 'logic', 'retrogames', 'mobilegames', 'threedprint', 'languages', 'tvdev', 'uiux', 'office', 'life', 'biblical', 'metacog'];
        let hasRows = false;

        categories.forEach(catKey => {
            const catStats = modelData[`category_${catKey}`];
            if (!catStats || !catStats.tests) return;

            catStats.tests.forEach(test => {
                hasRows = true;
                const tr = document.createElement('tr');
                
                const tdCat = document.createElement('td');
                tdCat.className = 'td-category';
                tdCat.textContent = catKey.replace('_', ' ');
                
                const tdLabel = document.createElement('td');
                tdLabel.textContent = test.test_label;
                
                const tdStatus = document.createElement('td');
                const badge = document.createElement('span');
                badge.className = `td-badge ${test.skipped ? 'skip' : test.success ? 'success' : 'fail'}`;
                badge.textContent = test.skipped ? 'Skipped' : test.success ? 'Success' : 'Fail';
                if (test.skipped) badge.title = test.error || 'Skipped';
                tdStatus.appendChild(badge);

                const tdScore = document.createElement('td');
                tdScore.style.fontWeight = '600';
                if (test.tries_results && test.tries_results.length > 1) {
                    tdScore.textContent = (test.score !== undefined && test.score !== null) ? `${test.score}` : '-';
                    const triesInfo = document.createElement('div');
                    triesInfo.style.fontSize = '0.75rem';
                    triesInfo.style.color = 'var(--text-muted)';
                    triesInfo.style.fontWeight = '400';
                    triesInfo.style.marginTop = '0.15rem';
                    const median = test.code_score_median != null ? test.code_score_median.toFixed(0) : '-';
                    const best = test.code_score_best != null ? test.code_score_best.toFixed(0) : '-';
                    triesInfo.textContent = `tries: ${test.tries_results.length} | median: ${median} | best: ${best}`;
                    tdScore.appendChild(triesInfo);
                } else {
                    tdScore.textContent = (test.score !== undefined && test.score !== null) ? `${test.score}` : '-';
                }

                const tdLastRun = document.createElement('td');
                tdLastRun.style.color = 'var(--text-muted)';
                tdLastRun.textContent = test.last_run ? test.last_run.replace('T', ' ') : '-';

                const tdLat = document.createElement('td');
                let latVal = test.eval_duration && test.prompt_eval_duration ? (test.eval_duration + test.prompt_eval_duration) / 1e9 : test.latency;
                tdLat.textContent = latVal ? `${latVal.toFixed(2)}s` : '-';

                const tdSpeed = document.createElement('td');
                if (test.success && test.tokens_generated > 0) {
                    const duration = test.eval_duration && test.prompt_eval_duration ? (test.eval_duration + test.prompt_eval_duration) / 1e9 : test.latency;
                    const tps = duration > 0 ? (test.tokens_generated / duration) : 0;
                    tdSpeed.textContent = `${tps.toFixed(1)} tok/s`;
                } else {
                    tdSpeed.textContent = '-';
                }

                const tdView = document.createElement('td');
                const promptLink = document.createElement('span');
                promptLink.className = 'prompt-text';
                promptLink.textContent = 'View Prompt & Response';
                promptLink.addEventListener('click', () => {
                    const errorMsg = test.error ? `Error: ${test.error}` : 'No response.';
                    openModal(test.prompt || '(no prompt recorded)', test.response || errorMsg, test.thinking);
                });
                tdView.appendChild(promptLink);

                const runLink = document.createElement('span');
                runLink.className = 'prompt-text';
                runLink.textContent = '▶ Run code';
                runLink.style.marginLeft = '0.6rem';
                runLink.addEventListener('click', () => {
                    if (!test.response) { showToast('No response to run.', 'error'); return; }
                    openResponseRunner(test.response, test.test_label, test.thinking);
                });
                tdView.appendChild(runLink);

                // Artifacts column: screenshot thumbnail + Serve & View for code/UI tests.
                const tdArt = document.createElement('td');
                tdArt.style.cssText = 'display:flex; gap:0.4rem; align-items:center; flex-wrap:wrap;';
                if (test.screenshot) {
                    const img = document.createElement('img');
                    img.src = `data:image/png;base64,${test.screenshot}`;
                    img.className = 'screenshot-thumb';
                    img.title = 'Click to enlarge';
                    img.addEventListener('click', (e) => {
                        e.stopPropagation();
                        openScreenshotLightbox(img.src);
                    });
                    tdArt.appendChild(img);
                }
                if (isCodeUiCategory(catKey) && test.response && extractRunnableCode(test.response).trim()) {
                    tdArt.appendChild(createServeButton(test.response, catKey));
                }

                // Human rating stars - same store/key as the Test Browser card
                // (localStorage 'alpaca_human_ratings' -> testId -> model -> 1..5),
                // so a rating given here shows on the card and vice versa.
                const tdRating = document.createElement('td');
                tdRating.className = 'rating-stars detail-rating';
                tdRating.style.cursor = 'pointer';
                const ratingKey = test.test_id || test.id || test.test_label;
                const saved = _loadHumanRatings(ratingKey) || {};
                const modelName = modelData.model;
                const curRating = saved[modelName] || 0;
                tdRating.setAttribute('data-test', ratingKey);
                tdRating.setAttribute('data-model', modelName);
                tdRating.innerHTML = _starDisplayHtml(curRating, true);
                _bindStarSlots(tdRating, (v) => setDetailedRating(tdRating, ratingKey, modelName, v));

                tr.appendChild(tdCat);
                tr.appendChild(tdLabel);
                tr.appendChild(tdStatus);
                tr.appendChild(tdScore);
                tr.appendChild(tdLastRun);
                tr.appendChild(tdLat);
                tr.appendChild(tdSpeed);
                tr.appendChild(tdView);
                tr.appendChild(tdArt);
                tr.appendChild(tdRating);
                
                let expandedRow = null;
                tr.style.cursor = 'pointer';
                tr.addEventListener('click', (e) => {
                    if (e.target.classList.contains('prompt-text')) return;
                    if (e.target.classList.contains('screenshot-thumb')) return;
                    if (e.target.classList.contains('serve-view-btn')) return;
                    if (e.target.classList.contains('serve-stop-btn')) return;
                    if (e.target.classList.contains('star') || e.target.closest('.star-slot') || e.target.closest('.detail-rating')) return;
                    
                    if (expandedRow) {
                        expandedRow.remove();
                        expandedRow = null;
                        tr.classList.remove('expanded-parent');
                    } else {
                        expandedRow = document.createElement('tr');
                        expandedRow.className = 'expanded-row';
                        const tdFull = document.createElement('td');
                        tdFull.colSpan = 10;
                        tdFull.style.cssText = 'background: rgba(15, 23, 42, 0.4); padding: 1rem; border-bottom: 1px solid rgba(255, 255, 255, 0.04);';
                        
                        const flex = document.createElement('div');
                        flex.style.cssText = 'display:flex; flex-direction:column; gap:0.5rem;';
                        
                        const title = document.createElement('div');
                        title.style.cssText = 'font-weight: 600; font-size: 0.75rem; color: var(--color-primary);';
                        title.textContent = 'Inline Result Preview:';
                        
                        const codeBlock = document.createElement('pre');
                        codeBlock.style.cssText = 'margin: 0; background: rgba(9, 15, 29, 0.95); border: 1px solid rgba(255, 255, 255, 0.05); padding: 0.75rem; border-radius: 6px; font-family: monospace; font-size: 0.75rem; overflow-x: auto; white-space: pre-wrap; word-break: break-word; color: #e2e8f0; max-height: 300px;';
                        codeBlock.textContent = test.response || test.error || 'No response recorded';

                        flex.appendChild(title);
                        flex.appendChild(codeBlock);

                        // Sandbox run output (code_ran / code_output / code_error) if present.
                        if (test.code_output || test.code_error || test.code_ran !== undefined) {
                            const ranNote = document.createElement('div');
                            ranNote.style.cssText = 'font-size:0.68rem; color:var(--text-muted);';
                            ranNote.textContent = `Code executed: ${test.code_ran ? 'yes' : 'no'}${test.code_score != null ? ` | code score: ${test.code_score}` : ''}`;
                            const sbTitle = document.createElement('div');
                            sbTitle.style.cssText = 'font-weight:600; font-size:0.72rem; color: var(--color-secondary); margin-top:0.25rem;';
                            sbTitle.textContent = 'Sandbox Output:';
                            const sbPre = document.createElement('pre');
                            sbPre.className = 'sandbox-output-pre';
                            sbPre.style.cssText = 'margin:0; background: rgba(9,15,29,0.95); border:1px solid rgba(255,255,255,0.05); padding:0.6rem; border-radius:6px; font-family:monospace; font-size:0.72rem; white-space:pre-wrap; word-break:break-word; color:#cbd5e1; max-height:200px; overflow:auto;';
                            sbPre.textContent = [test.code_output || '', test.code_error || ''].filter(Boolean).join('\n') || '(no output captured)';
                            flex.appendChild(ranNote);
                            flex.appendChild(sbTitle);
                            flex.appendChild(sbPre);
                        }

                        // Inline rendered HTML preview for webdev responses.
                        if (catKey === 'webdev' && test.response) {
                            const htmlCode = extractHtmlDocument(test.response) || extractRunnableCode(test.response);
                            if (htmlCode && /<!doctype|<html|<script/i.test(htmlCode)) {
                                const htmlNote = document.createElement('div');
                                htmlNote.style.cssText = 'font-weight:600; font-size:0.72rem; color: var(--color-secondary); margin-top:0.25rem;';
                                htmlNote.textContent = 'Inline Rendered Preview (webdev):';
                                const frame = document.createElement('iframe');
                                frame.className = 'test-preview-iframe';
                                frame.setAttribute('sandbox', 'allow-scripts');
                                frame.srcdoc = htmlCode;
                                flex.appendChild(htmlNote);
                                flex.appendChild(frame);
                            }
                        }

                        addArtifactButtons(flex, modelData.model, test.test_id, test.response, test);
                        tdFull.appendChild(flex);
                        expandedRow.appendChild(tdFull);
                        
                        tr.parentNode.insertBefore(expandedRow, tr.nextSibling);
                        tr.classList.add('expanded-parent');
                    }
                });
                
                detailedResultsBody.appendChild(tr);
            });
        });

        if (!hasRows) {
            detailedResultsBody.innerHTML = `<tr><td colspan="10" style="text-align:center;color:var(--text-muted);">No test logs for this model</td></tr>`;
        }
    }

    // Render SharedLLM Details Section
    function renderSharedDetailsSection(results, activeModelName = null) {
        sharedModelTabs.innerHTML = '';
        sharedDetailedResultsBody.innerHTML = '';

        if (results.length === 0) {
            sharedDetailedResultsBody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);">No detailed data available.</td></tr>`;
            return;
        }

        let activeIdx = 0;
        if (activeModelName) {
            const foundIdx = results.findIndex(m => m.model === activeModelName || m.model.includes(activeModelName) || activeModelName.includes(m.model));
            if (foundIdx !== -1) activeIdx = foundIdx;
        }

        results.forEach((modelData, idx) => {
            const opt = document.createElement('option');
            opt.value = modelData.model;
            opt.textContent = truncateModelName(modelData.model);
            if (idx === activeIdx) opt.selected = true;
            sharedModelTabs.appendChild(opt);
        });

        const onSelect = () => {
            const sel = results.find(m => m.model === sharedModelTabs.value);
            if (!sel) return;
            renderSharedModelDetailedTable(sel);
        };

        sharedModelTabs.addEventListener('change', onSelect);
        renderSharedModelDetailedTable(results[activeIdx]);
    }

    function renderSharedModelDetailedTable(modelData) {
        sharedDetailedResultsBody.innerHTML = '';
        
        if (!modelData.tasks) {
            sharedDetailedResultsBody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);">No detailed task data for this model.</td></tr>`;
            return;
        }

        modelData.tasks.forEach(task => {
            const tr = document.createElement('tr');
            
            const tdCat = document.createElement('td');
            tdCat.className = 'td-category';
            tdCat.textContent = task.test_category;
            
            const tdLabel = document.createElement('td');
            tdLabel.textContent = task.test_label;
            
            const tdStatus = document.createElement('td');
            const badge = document.createElement('span');
            badge.className = `td-badge ${task.success ? 'success' : 'fail'}`;
            badge.textContent = task.success ? 'Pass' : 'Fail';
            tdStatus.appendChild(badge);

            const tdLat = document.createElement('td');
            const latency = typeof task.latency === 'number' ? task.latency : 0;
            tdLat.textContent = `${latency.toFixed(2)}s`;

            const tdTemps = document.createElement('td');
            const temps = task.temps || {};
            if (temps.peak_cpu_c !== undefined && temps.peak_cpu_c !== null) {
                const cpuC = Math.round(temps.peak_cpu_c);
                const gpuC = temps.peak_gpu_c !== undefined && temps.peak_gpu_c !== null ? Math.round(temps.peak_gpu_c) : '-';
                tdTemps.textContent = temps.aborted ? `⛔ ${cpuC}°/${gpuC}°` : `${cpuC}°/${gpuC}°`;
                if (temps.aborted) tdTemps.style.color = 'var(--color-danger)';
            } else {
                tdTemps.textContent = '-';
            }

            // Custom Payload descriptions
            const tdPayload = document.createElement('td');
            const val = task.validation || {};
            
            if (task.test_id.startsWith('fast_path')) {
                tdPayload.textContent = `Intent: "${val.actual || ''}" (${val.correct_intent ? '✓ Match' : '✗ Expected: ' + (val.expected || '')})`;
            } else if (task.test_id.startsWith('tool_')) {
                tdPayload.textContent = `JSON: ${val.valid_json ? '✓' : '✗'} | Tool: "${val.parsed?.tool || 'None'}"`;
            } else if (task.test_id.startsWith('code_')) {
                const checks = document.createElement('div');
                checks.className = 'ast-check-list';
                
                const synBadge = document.createElement('span');
                synBadge.className = `ast-check-badge ${val.valid_syntax ? 'checked' : 'failed'}`;
                synBadge.textContent = val.valid_syntax ? '✓ Syntax' : '✗ Syntax';
                checks.appendChild(synBadge);

                if (val.has_class !== undefined) {
                    const classBadge = document.createElement('span');
                    classBadge.className = `ast-check-badge ${val.has_class ? 'checked' : 'failed'}`;
                    classBadge.textContent = val.has_class ? '✓ Class' : '✗ No Class';
                    checks.appendChild(classBadge);
                }
                if (val.has_acquire !== undefined) {
                    const acqBadge = document.createElement('span');
                    acqBadge.className = `ast-check-badge ${val.has_acquire ? 'checked' : 'failed'}`;
                    acqBadge.textContent = val.has_acquire ? '✓ acquire()' : '✗ acquire()';
                    checks.appendChild(acqBadge);
                }
                if (val.has_model !== undefined) {
                    const modelBadge = document.createElement('span');
                    modelBadge.className = `ast-check-badge ${val.has_model ? 'checked' : 'failed'}`;
                    modelBadge.textContent = val.has_model ? '✓ Pydantic' : '✗ No Model';
                    checks.appendChild(modelBadge);
                }
                if (val.has_func !== undefined) {
                    const funcBadge = document.createElement('span');
                    funcBadge.className = `ast-check-badge ${val.has_func ? 'checked' : 'failed'}`;
                    funcBadge.textContent = val.has_func ? '✓ Function' : '✗ No Function';
                    checks.appendChild(funcBadge);
                }
                tdPayload.appendChild(checks);
            } else if (task.test_id.startsWith('troubleshoot') || task.test_id.startsWith('chaining') || task.test_id.startsWith('media') || task.test_id.startsWith('raven')) {
                if (val.valid_patch_format !== undefined) {
                    tdPayload.textContent = `Unified Git Diff: ${val.valid_patch_format ? '✓ Valid Patch' : '✗ Invalid Patch Header'}`;
                } else if (val.valid_json) {
                    tdPayload.textContent = `Structured Schema: ✓ Complete (${Object.keys(val.parsed || {}).length} keys)`;
                } else {
                    tdPayload.textContent = `Validation: ${task.success ? '✓ Passed' : '✗ Incomplete'}`;
                }
            } else if (task.test_id.startsWith('wordproc')) {
                if (val.has_headings !== undefined) {
                    tdPayload.textContent = `Markdown: ${val.has_headings ? '✓ Headings' : '✗ Headings'} | ${val.has_table ? '✓ Table' : '✗ Table'}`;
                } else {
                    tdPayload.textContent = `Validation: ${task.success ? '✓ Passed' : '✗ Incomplete'}`;
                }
            } else if (task.test_id.startsWith('needle')) {
                tdPayload.textContent = `Secret Token: ${val.needle_found ? '✓ Found: ' + (val.expected || '') : '✗ Not Found'}`;
            } else if (task.test_category === 'multistep_gamedev' || task.artifact_url) {
                const bits = [];
                if (typeof task.score === 'number') bits.push(`Score: ${task.score.toFixed(1)}/100`);
                if (task.steps_completed !== undefined) bits.push(`Steps: ${task.steps_completed}/${task.steps_total}`);
                if (val.ui_render) {
                    bits.push(val.ui_render.ran ? '✓ Renders' : `✗ Render${val.ui_render.error ? ': ' + val.ui_render.error : ''}`);
                }
                tdPayload.textContent = bits.join(' | ') || `Status: ${task.success ? '✓ Pass' : '✗ Fail'}`;
            } else {
                tdPayload.textContent = `Status: ${task.success ? '✓ Pass' : '✗ Fail'}`;
            }

            const tdView = document.createElement('td');
            if (task.artifact_url) {
                const fullLink = document.createElement('span');
                fullLink.className = 'prompt-text';
                fullLink.style.marginRight = '0.75rem';
                fullLink.textContent = '🎮 View Full Game';
                fullLink.title = 'Open the complete generated HTML document';
                fullLink.addEventListener('click', () => window.open(task.artifact_url, '_blank'));
                tdView.appendChild(fullLink);
            }
            const promptLink = document.createElement('span');
            promptLink.className = 'prompt-text';
            promptLink.textContent = 'View Code / Payload';
            promptLink.addEventListener('click', async () => {
                const details = task.error ? `Error: ${task.error}` : '';
                let body = task.response || details;
                // Older snapshots stored only the last ~4000 chars of the
                // generated document; when the full artifact exists on disk,
                // fetch it so the payload modal shows the COMPLETE code.
                if (task.artifact_url) {
                    try {
                        const res = await fetch(task.artifact_url);
                        if (res.ok) body = await res.text();
                    } catch (e) { /* keep inline excerpt on failure */ }
                }
                openModal(task.prompt, body);
            });
            tdView.appendChild(promptLink);

            tr.appendChild(tdCat);
            tr.appendChild(tdLabel);
            tr.appendChild(tdStatus);
            tr.appendChild(tdLat);
            tr.appendChild(tdTemps);
            tr.appendChild(tdPayload);
            tr.appendChild(tdView);
            
            let expandedRow = null;
            tr.style.cursor = 'pointer';
            tr.addEventListener('click', (e) => {
                if (e.target.classList.contains('prompt-text')) return;
                
                if (expandedRow) {
                    expandedRow.remove();
                    expandedRow = null;
                    tr.classList.remove('expanded-parent');
                } else {
                    expandedRow = document.createElement('tr');
                    expandedRow.className = 'expanded-row';
                    const tdFull = document.createElement('td');
                    tdFull.colSpan = 6;
                    tdFull.style.cssText = 'background: rgba(15, 23, 42, 0.4); padding: 1rem; border-bottom: 1px solid rgba(255, 255, 255, 0.04);';
                    
                    const flex = document.createElement('div');
                    flex.style.cssText = 'display:flex; flex-direction:column; gap:0.5rem;';
                    
                    const title = document.createElement('div');
                    title.style.cssText = 'font-weight: 600; font-size: 0.75rem; color: var(--color-primary);';
                    title.textContent = 'Inline Result Preview:';
                    
                    const codeBlock = document.createElement('pre');
                    codeBlock.style.cssText = 'margin: 0; background: rgba(9, 15, 29, 0.95); border: 1px solid rgba(255, 255, 255, 0.05); padding: 0.75rem; border-radius: 6px; font-family: monospace; font-size: 0.75rem; overflow-x: auto; white-space: pre-wrap; word-break: break-word; color: #e2e8f0; max-height: 300px;';
                    codeBlock.textContent = task.response || task.error || 'No response recorded';

                    flex.appendChild(title);
                    if (task.artifact_url) {
                        const note = document.createElement('div');
                        note.style.cssText = 'font-size: 0.75rem; color: var(--text-muted);';
                        note.innerHTML = 'Preview below is an excerpt - <a href="' + task.artifact_url + '" target="_blank">open the FULL generated document</a>';
                        flex.appendChild(note);
                    }
                    flex.appendChild(codeBlock);
                    addArtifactButtons(flex, modelData.model, task.test_id, task.response, task);
                    tdFull.appendChild(flex);
                    expandedRow.appendChild(tdFull);
                    
                    tr.parentNode.insertBefore(expandedRow, tr.nextSibling);
                    tr.classList.add('expanded-parent');
                }
            });
            
            sharedDetailedResultsBody.appendChild(tr);
        });
    }

    // Trigger General Benchmarks
    btnRun.addEventListener('click', () => triggerBenchmark('/api/run'));

    if (btnRunFrontierAll) {
        btnRunFrontierAll.addEventListener('click', async () => {
            btnRunFrontierAll.disabled = true;
            try {
                await Promise.all([loadModels(), loadTests(), loadBenchmarkGroups()]);
                selectAllBtn.click();
                selectAllTestsBtn.click();
                let frontierFound = false;
                groupCheckboxes?.querySelectorAll('input[type="checkbox"]').forEach(box => {
                    box.checked = box.value === 'frontier_diagnostics';
                    if (box.checked) frontierFound = true;
                });
                if (!frontierFound) {
                    showToast('Frontier Diagnostics group is unavailable.', 'error');
                    return;
                }
                await triggerBenchmark('/api/run');
            } finally {
                if (!btnRun.disabled) btnRunFrontierAll.disabled = false;
            }
        });
    }

    // One-group runs on the models the user picked. Unlike Run Frontier All they
    // do not select every model: a vision run on a text-only model only loads it
    // to have the images rejected (the result is "skipped"), which costs a model
    // swap per model for nothing.
    async function runGroupOnSelected(button, group, missingMsg) {
        button.disabled = true;
        try {
            await Promise.all([loadTests(), loadBenchmarkGroups()]);
            if (getSelectedModels().length === 0) {
                showToast('Select the models to run first.', 'error');
                return;
            }
            selectAllTestsBtn.click();
            let found = false;
            groupCheckboxes?.querySelectorAll('input[type="checkbox"]').forEach(box => {
                box.checked = box.value === group;
                if (box.checked) found = true;
            });
            if (!found) {
                showToast(missingMsg, 'error');
                return;
            }
            await triggerBenchmark('/api/run');
        } finally {
            if (!btnRun.disabled) button.disabled = false;
        }
    }
    if (btnRunQuick) {
        btnRunQuick.addEventListener('click', () => runGroupOnSelected(btnRunQuick, 'quick_benchmark', 'Quick Benchmark group is unavailable.'));
    }
    if (btnRunVision) {
        btnRunVision.addEventListener('click', () => runGroupOnSelected(btnRunVision, 'vision', 'Vision group is unavailable.'));
    }

    // Trigger Outdated-Only Benchmarks: re-run just the tests whose
    // definitions have changed since each model's last run.
    btnRunOutdated.addEventListener('click', () => triggerBenchmark('/api/run', { outdatedOnly: true }));

    // Trigger SharedLLM Benchmarks
    btnRunShared.addEventListener('click', () => triggerBenchmark('/api/run/shared_llm'));

    // Trigger MultiStep (agentic) Benchmarks
    // Guarded: a stale cached template without the button must not break global init.
    if (btnRunMultistep) {
        btnRunMultistep.addEventListener('click', () => triggerBenchmark('/api/run/multistep', { multistep: true }));
    }

    async function triggerBenchmark(endpoint, options = {}) {
        const selected = getSelectedModels();
        if (selected.length === 0) {
            showToast('Please select at least one model to benchmark.', 'error');
            return;
        }

            const isShared = endpoint.endsWith('shared_llm');
            const isMultistep = endpoint.endsWith('multistep');
            if (options.outdatedOnly && isShared) {
                showToast('Outdated re-runs apply to General benchmarks only.', 'error');
                return;
            }
            const selectedTests = options.testIds && options.testIds.length
                ? options.testIds
                : (isMultistep ? getSelectedMultistepWorkflows() : (isShared ? getSelectedSharedTests() : getSelectedTests()));
            const selectedGroups = isShared || isMultistep ? [] : getSelectedGroups();
            if (isMultistep && selectedTests.length === 0) {
                showToast('Please select at least one MultiStep workflow to run.', 'error');
                return;
            }
            if (isShared && selectedTests.length === 0) {
                showToast('Please select at least one SharedLLM task to run.', 'error');
                return;
            }
            // A group selection is a valid scope on its own (no individual tests needed).
            if (!isShared && !isMultistep && selectedTests.length === 0 && selectedGroups.length === 0) {
                showToast('Please select at least one test case or benchmark group to run.', 'error');
                return;
            }

        btnRun.disabled = true;
        btnRunShared.disabled = true;
        btnRunMultistep.disabled = true;
        btnRunOutdated.disabled = true;
        if (btnRunFrontierAll) btnRunFrontierAll.disabled = true;
            [btnRunQuick, btnRunVision].forEach((b) => { if (b) b.disabled = true; });

        if (isMultistep) {
            btnRunMultistep.innerHTML = `<span class="loader"></span> Starting...`;
        } else if (isShared) {
            btnRunShared.innerHTML = `<span class="loader"></span> Starting...`;
        } else if (options.outdatedOnly) {
            btnRunOutdated.innerHTML = `<span class="loader"></span> Starting...`;
        } else {
            btnRun.innerHTML = `<span class="loader"></span> Starting...`;
        }

        const termTarget = isShared || isMultistep ? 'shared' : 'general';
        
        try {
            logToTerminal(`Initiating benchmark for models: ${selected.join(', ')}...`, 'info', termTarget);
            
            const payload = {
                models: selected,
                use_proxy: (benchmarkMode === 'proxy')
            };
            if (!isShared && !isMultistep) {
                if (options.outdatedOnly) {
                    payload.outdated_only = true;
                }
                // Benchmark GROUPS: only send when the user explicitly chose some.
                // Omitting (or emptying) tells the backend to run ALL groups.
                if (selectedGroups.length > 0) {
                    payload.groups = selectedGroups;
                }
                // Resume is on by default: when "run all" is intended (every test
                // checkbox checked) we omit test_ids so the backend skips already
                // completed tests. Only send test_ids when a non-empty subset is
                // selected; an empty test selection (e.g. after clicking "None" to
                // run by Benchmark Groups alone) must NOT send test_ids: [].
                const resumeChk = document.getElementById('chk-resume');
                payload.resume = resumeChk ? resumeChk.checked : true;
                // Advanced tier (long-running / complex tests) is opt-in so the
                // default run stays fast and runs every standard test.
                const advChk = document.getElementById('chk-advanced');
                payload.tiers = (advChk && advChk.checked) ? ['standard', 'advanced'] : ['standard'];
                if (!options.outdatedOnly) {
                    const totalTests = testCheckboxes.querySelectorAll('input[type="checkbox"]').length || 0;
                    if (selectedTests.length > 0 && selectedTests.length < totalTests) {
                        payload.test_ids = selectedTests;
                    }
                }
            } else if (isMultistep) {
                // Only pass workflow_ids if not all workflows selected (backend treats null as "all")
                const allWorkflows = document.getElementById('multistep-workflow-checkboxes')
                    ?.querySelectorAll('input[type="checkbox"]').length || 0;
                if (selectedTests.length < allWorkflows) {
                    payload.workflow_ids = selectedTests;
                }
            } else {
                // Only pass test_ids if not all tasks selected (backend treats null as "all")
                const allSharedTasks = document.getElementById('shared-test-checkboxes')
                    ?.querySelectorAll('input[type="checkbox"]').length || 0;
                if (selectedTests.length < allSharedTasks) {
                    payload.test_ids = selectedTests;
                }
            }
            const res = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            if (res.status === 409) {
                const data = await res.json();
                showToast(data.error, 'error');
                setRunnerState('idle');
                return;
            }

            if (!res.ok) {
                const errorText = await res.text();
                throw new Error(errorText || 'Server error starting benchmark');
            }

            const resData = await res.json().catch(() => null);
            if (options.outdatedOnly && resData && resData.status === 'No outdated benchmarks') {
                showToast(resData.message || 'All benchmark definitions are up to date.', 'success');
                logToTerminal(resData.message || 'All benchmark definitions are up to date - nothing to redo.', 'info', termTarget);
                setRunnerState('idle');
                return;
            }

            logToTerminal("Benchmark pipeline initialized successfully.", 'success', termTarget);
            setRunnerState('running');
            
            // Ensure SocketIO is connected before switching tabs to receive progress events
            if (socket.connected) {
                if (isShared || isMultistep) {
                    switchTab('shared');
                } else {
                    switchTab('general');
                }
            } else {
                // Wait for socket connection with timeout
                let attempts = 0;
                const maxAttempts = 50; // 5 seconds
                await new Promise((resolve) => {
                    const checkSocket = setInterval(() => {
                        attempts++;
                        if (socket.connected || attempts >= maxAttempts) {
                            clearInterval(checkSocket);
                            resolve();
                        }
                    }, 100);
                });
                if (isShared || isMultistep) {
                    switchTab('shared');
                } else {
                    switchTab('general');
                }
            }
        } catch (err) {
            logToTerminal(`Failed to start benchmark: ${err.message}`, 'error', termTarget);
            setRunnerState('idle');
        }
    }

    // Cancel Active Run
    btnCancel.addEventListener('click', async () => {
        btnCancel.disabled = true;
        btnCancel.textContent = 'Stopping...';
        
        try {
            logToTerminal("Sending cancel request...", "warn");
            logToTerminal("Sending cancel request...", "warn", "shared");
            const res = await fetch('/api/cancel', { method: 'POST' });
            if (!res.ok) {
                const data = await res.json();
                logToTerminal(`Cancellation error: ${data.error}`, "error");
                btnCancel.disabled = false;
                btnCancel.textContent = 'Cancel Run';
            }
        } catch (err) {
            logToTerminal(`Network error sending cancel: ${err.message}`, 'error');
            btnCancel.disabled = false;
            btnCancel.textContent = 'Cancel Run';
        }
    });

    // Force Kill Active Run
    if (btnKill) {
        btnKill.addEventListener('click', async () => {
            if (!confirm('Force-kill the benchmark process? The current run stops immediately; partial results remain on disk.')) {
                return;
            }
            btnKill.disabled = true;
            btnKill.textContent = 'Killing...';
            try {
                logToTerminal('Sending force-kill request...', 'warn');
                logToTerminal('Sending force-kill request...', 'warn', 'shared');
                const res = await fetch('/api/benchmark/kill', { method: 'POST' });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    logToTerminal(`Kill failed: ${data.error || res.statusText}`, 'error');
                    btnKill.disabled = false;
                    btnKill.textContent = '☠ Kill';
                    return;
                }
                if (data.container_killed === false) {
                    logToTerminal('Worker container kill unavailable; kill marker sent.', 'warn');
                }
                logToTerminal(`Benchmark killed (run ${data.run_id}).`, 'warn');
                logToTerminal(`Benchmark killed (run ${data.run_id}).`, 'warn', 'shared');
                showToast('Benchmark process killed. Partial results remain on disk.', 'warning');
                setRunnerState('idle');
            } catch (err) {
                logToTerminal(`Network error sending kill: ${err.message}`, 'error');
                btnKill.disabled = false;
                btnKill.textContent = '☠ Kill';
            }
        });
    }

    function setRunnerState(state) {
        if (state === 'running') {
            runnerStatusBadge.className = 'badge badge-warning';
            runnerStatusBadge.innerHTML = `<span class="badge-dot"></span> RUNNING`;
            btnRun.disabled = true;
            btnRunShared.disabled = true;
            btnRunMultistep.disabled = true;
            btnRunOutdated.disabled = true;
            if (btnRunFrontierAll) btnRunFrontierAll.disabled = true;
            [btnRunQuick, btnRunVision].forEach((b) => { if (b) b.disabled = true; });
            btnCancel.disabled = false;
            if (btnKill) btnKill.disabled = false;
            progressCard.classList.remove('d-none');

            progressPercent.textContent = '0%';
            progressBarFill.style.width = '0%';
            progressText.textContent = 'Initializing test run...';
        } else {
            runnerStatusBadge.className = 'badge badge-success';
            runnerStatusBadge.innerHTML = `<span class="badge-dot"></span> IDLE`;
            btnRun.disabled = false;
            btnRunShared.disabled = false;
            btnRunMultistep.disabled = false;
            btnRunOutdated.disabled = false;
            if (btnRunFrontierAll) btnRunFrontierAll.disabled = false;
            [btnRunQuick, btnRunVision].forEach((b) => { if (b) b.disabled = false; });
            btnRun.innerHTML = 'Run General';
            btnRunShared.innerHTML = 'Run SharedLLM';
            btnRunMultistep.innerHTML = '🛩 Run MultiStep';
            btnRunOutdated.innerHTML = 'Run Outdated';
            btnCancel.disabled = true;
            btnCancel.textContent = 'Cancel Run';
            if (btnKill) {
                btnKill.disabled = true;
                btnKill.textContent = '☠ Kill';
            }
            progressCard.classList.add('d-none');
        }
    }

    function syncRunnerState(data) {
        if (data.status === 'running') {
            setRunnerState('running');
            const completed = data.tests_completed || 0;
            const total = data.total_tests || 1;
            const pct = Math.round((completed / total) * 100);
            
            progressPercent.textContent = `${pct}%`;
            progressBarFill.style.width = `${pct}%`;
            progressText.textContent = `Running: ${data.current_model || 'Loading'}...`;
            
            statusModel.textContent = data.current_model || '-';
            statusTest.textContent = data.current_test || '-';
            statusCategory.textContent = data.current_category ? data.current_category.replace('_', ' ') : '-';
            
            if (data.results && data.results.length > 0) {
                if (data.type === 'shared_llm') {
                    currentSharedResults = data.results;
                    renderSharedChartsFromData(currentSharedResults);
                    renderSharedDetailsSection(currentSharedResults);
                    updateSharedOverviewMetrics(data);
                } else {
                    currentResults = data.results;
                    renderChartsFromData(currentResults);
                    renderDetailsSection(currentResults);
                    updateOverviewMetrics(data);
                }
            }
        } else {
            setRunnerState('idle');
        }
    }

    // Socket Event Handling
    socket.on('connect', () => {
        connectionStatusBadge.className = 'badge badge-success';
        connectionStatusBadge.innerHTML = `<span class="badge-dot"></span> Socket Connected`;
        logToTerminal("Socket.IO client connected.", "success");
        logToTerminal("Socket.IO client connected.", "success", "shared");
    });

    socket.on('disconnect', () => {
        connectionStatusBadge.className = 'badge badge-danger';
        connectionStatusBadge.innerHTML = `<span class="badge-dot"></span> Disconnected`;
        logToTerminal("Socket.IO client disconnected.", "error");
        logToTerminal("Socket.IO client disconnected.", "error", "shared");
        setRunnerState('idle');
    });

    socket.on('sync_status', (data) => {
        syncRunnerState(data);
    });

    // REST fallback: SocketIO events can be missed (mid-run page load,
    // reconnect gaps, long single tests with no progress events). Polling
    // /api/status keeps the runner badge/progress truthful regardless.
    async function pollRunStatus() {
        try {
            const res = await fetch('/api/status');
            if (!res.ok) return;
            syncRunnerState(await res.json());
        } catch (e) { /* offline - the socket badge already shows it */ }
    }
    setInterval(() => { if (!document.hidden) pollRunStatus(); }, 15000);

    socket.on('benchmark_start', (data) => {
        const term = data.type === 'shared_llm' ? 'shared' : 'general';
        const numModels = data.total_models !== undefined ? data.total_models : (data.models ? data.models.length : 0);
        logToTerminal(`Benchmark started: ${data.total_tests} tests across ${numModels} models.`, "info", term);
        setRunnerState('running');
        
        if (data.type === 'shared_llm') {
            sharedLatencyChart.data.labels = [];
            sharedLatencyChart.data.datasets.forEach(d => d.data = []);
            sharedLatencyChart.update();
            
            sharedAstChart.data.datasets = [];
            sharedAstChart.update();
            
            sharedDetailedResultsBody.innerHTML = `<tr><td colspan="7" style="text-align:center;">Waiting for first validation results...</td></tr>`;
            currentSharedResults = [];
        } else {
            tpsChart.data.labels = [];
            tpsChart.data.datasets[0].data = [];
            tpsChart.update();
            
            ttftChart.data.labels = [];
            ttftChart.data.datasets[0].data = [];
            ttftChart.update();
            
            categoryChart.data.datasets = [];
            categoryChart.update();
            
            detailedResultsBody.innerHTML = `<tr><td colspan="6" style="text-align:center;">Waiting for first test results...</td></tr>`;
            currentResults = [];
        }
    });

    socket.on('model_start', (data) => {
        statusModel.textContent = data.model;
    });

    socket.on('test_start', (data) => {
        statusTest.textContent = data.test_label;
        statusCategory.textContent = data.category;
    });

    socket.on('benchmark_step', (data) => {
        // Multi-step agentic workflows: one line per conversation turn.
        logToTerminal(data.message || 'next turn…', "info", "shared");
        if (typeof showToast === 'function') {
            showToast(data.message || 'Next turn…', 'info', 1500);
        }
    });

    socket.on('test_complete', (data) => {
        const res = data.result;
        const pct = data.progress.percentage;
        progressPercent.textContent = `${pct}%`;
        progressBarFill.style.width = `${pct}%`;

        // Live failure display: surface any failing test immediately in the terminal.
        if (res && res.success === false) {
            const why = res.error || 'incorrect result';
            logToTerminal(`FAIL  ${data.model} / [${data.category}] ${data.test_id}: ${why}`, "error", "general");
            if (typeof showToast === 'function') {
                showToast(`Failed: ${data.test_id}`, 'error', 1500);
            }
        }
    });

    socket.on('model_complete', (data) => {
        const isShared = !data.results.category_coding; // SharedLLM has a task list instead of category mappings
        const term = isShared ? 'shared' : 'general';
        logToTerminal(`Model ${data.model} benchmarking complete!`, "success", term);
        
        if (isShared) {
            const idx = currentSharedResults.findIndex(r => r.model === data.model);
            if (idx !== -1) currentSharedResults[idx] = data.results;
            else currentSharedResults.push(data.results);
            
            renderSharedChartsFromData(currentSharedResults);
            renderSharedDetailsSection(currentSharedResults);
            updateSharedOverviewMetrics({ results: currentSharedResults });
        } else {
            const idx = currentResults.findIndex(r => r.model === data.model);
            if (idx !== -1) currentResults[idx] = data.results;
            else currentResults.push(data.results);
            
            renderChartsFromData(currentResults);
            renderDetailsSection(currentResults);
            updateOverviewMetrics({ results: currentResults });
        }
    });

    socket.on('benchmark_complete', (data) => {
        const isShared = data.benchmark_version.startsWith('SharedLLM');
        const term = isShared ? 'shared' : 'general';
        
        if (data.status === 'cancelled') {
            logToTerminal(`Benchmark pipeline cancelled. Completed results saved.`, "warn", term);
        } else {
            logToTerminal(`Benchmark complete! Final report written to ${data.saved_as}`, "success", term);
        }
        
        setRunnerState('idle');
        loadHistory();
        if (typeof loadTestBrowser === 'function') loadTestBrowser();
        // Run-flow clarity: surface results from any tab (audit: results materialize
        // only in General/Shared while the user may be anywhere).
        showToast(
            data.status === 'cancelled' ? 'Benchmark cancelled - partial results saved.' : 'Benchmark complete - results saved.',
            data.status === 'cancelled' ? 'info' : 'success',
            { actionLabel: 'View Results', onAction: () => switchTab(isShared ? 'shared' : 'general'), duration: 8000 }
        );
    });

    socket.on('benchmark_cancelled', (data) => {
        logToTerminal(`Benchmark run cancelled: ${data.message}`, "warn");
        logToTerminal(`Benchmark run cancelled: ${data.message}`, "warn", "shared");
        setRunnerState('idle');
    });

    socket.on('benchmark_error', (data) => {
        logToTerminal(`Critical runner error: ${data.error}`, "error");
        logToTerminal(`Critical runner error: ${data.error}`, "error", "shared");
        showToast(`Runner Error: ${data.error}`, 'error');
        setRunnerState('idle');
    });

    // Profile presets variables
    let modelProfiles = {};

    // settings_scan.py results: what each profile's settings were measured at.
    async function loadSettingsScans() {
        const box = document.getElementById('settings-scan-results');
        if (!box) return;
        try {
            const data = await fetch('/api/settings-scans', { signal: AbortSignal.timeout(10000) }).then(r => r.json());
            const models = data.models || [];
            if (!models.length) {
                box.innerHTML = '<div style="color:var(--text-muted);font-size:0.8rem;">No settings scans yet. Run <code>settings_scan.py</code> on the server.</div>';
                return;
            }
            const num = (v, unit = '') => (v === null || v === undefined || v === '') ? '-' : `${Math.round(Number(v) * 10) / 10}${unit}`;
            const rows = models.map((m) => {
                const w = m.winner;
                const status = w ? `<span class="td-badge success">Winner</span>`
                    : m.failed ? `<span class="td-badge fail" title="${escapeHtml(m.failed)}">Failed</span>`
                    : `<span class="td-badge skip">In progress</span>`;
                const probes = (m.probes || []).map((p) => `<tr>
                        <td>${escapeHtml(p.phase)}</td>
                        <td style="font-family:monospace;font-size:0.72rem;">${escapeHtml(p.label || '')}</td>
                        <td>${num(p.tps)}</td><td>${num(p.prompt_tps)}</td><td>${num(p.vram_peak_mb, ' MB')}</td>
                        <td>${p.valid ? '✓' : `<span title="${escapeHtml(p.validity_error || p.error || '')}">✗</span>`}</td>
                    </tr>`).join('');
                const best = (m.probes || []).find((p) => p.label === (w && w.label)) || {};
                return `<tr>
                    <td><strong>${escapeHtml(m.model.replace(/--latest$/, ''))}</strong></td>
                    <td>${status}</td>
                    <td style="font-family:monospace;font-size:0.72rem;">${escapeHtml(w ? w.label : '')}</td>
                    <td>${num(w && w.tps)}</td>
                    <td>${num(best.prompt_tps)}</td>
                    <td>${num(w && w.vram_peak_mb, ' MB')}</td>
                    <td>${escapeHtml(w && w.verified_at ? w.verified_at.replace('T', ' ') : '')}</td>
                    <td>${probes ? `<details><summary>${(m.probes || []).length} configs</summary>
                        <table class="diff-table" style="margin-top:0.4rem;"><thead><tr><th>Phase</th><th>Config</th><th>Decode t/s</th><th>Prefill t/s</th><th>Peak VRAM</th><th>Valid</th></tr></thead><tbody>${probes}</tbody></table>
                    </details>` : '-'}</td>
                </tr>`;
            }).join('');
            box.innerHTML = `<table class="diff-table"><thead><tr>
                <th>Model</th><th>Status</th><th>Winning config</th><th>Decode t/s</th><th>Prefill t/s</th><th>Peak VRAM</th><th>Verified</th><th>Probes</th>
            </tr></thead><tbody>${rows}</tbody></table>`;
        } catch (e) {
            box.innerHTML = `<div style="color:var(--color-danger);font-size:0.8rem;">Could not load settings scans: ${escapeHtml(e.message)}</div>`;
        }
    }

    function loadModelProfiles() {
        loadSettingsScans();
        const select = document.getElementById('profile-section-select');
        const cardsGrid = document.getElementById('profile-cards-grid');
        if (!select) return;
        select.innerHTML = '<option value="">Loading profiles...</option>';
        if (cardsGrid) cardsGrid.innerHTML = '<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">Loading profiles...</div>';

        fetch('/api/profiles')
            .then(res => res.json())
            .then(data => {
                if (data.error) {
                    logToTerminal("Error loading profiles: " + data.error, "error");
                    select.innerHTML = '<option value="">Error loading profiles</option>';
                    if (cardsGrid) cardsGrid.innerHTML = `<div style="color:var(--color-danger);font-size:0.8rem;padding:0.5rem;">Error: ${data.error}</div>`;
                    return;
                }
                modelProfiles = data.profiles || {};
                select.innerHTML = '';

                const placeholder = document.createElement('option');
                placeholder.value = '';
                placeholder.textContent = '-- Select a profile --';
                select.appendChild(placeholder);

                Object.keys(modelProfiles).forEach(section => {
                    const opt = document.createElement('option');
                    opt.value = section;
                    opt.textContent = section === '*' ? '[*] Defaults' : section;
                    select.appendChild(opt);
                });

                // Render profile cards
                if (cardsGrid) {
                    cardsGrid.innerHTML = '';
                    const sections = Object.keys(modelProfiles);
                    if (sections.length === 0) {
                        cardsGrid.innerHTML = '<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">No profiles found in models.ini</div>';
                        return;
                    }
                    sections.forEach(section => {
                        const s = modelProfiles[section];
                        const isDefault = section === '*';
                        const label = isDefault ? '[*] Global Defaults' : section.replace(/--/g, ' / ');

                        const specBadge = s['spec-type'] && s['spec-type'] !== 'none'
                            ? `<span style="background:rgba(139,92,246,0.25);color:#a78bfa;padding:1px 6px;border-radius:4px;font-size:0.65rem;">${s['spec-type']}</span>` : '';
                        const flashBadge = s['flash-attn'] === 'on' || s['flash-attn'] === 'true'
                            ? `<span style="background:rgba(34,211,238,0.2);color:#22d3ee;padding:1px 6px;border-radius:4px;font-size:0.65rem;">FA✓</span>` : '';
                        
                        // Backend classification badge
                        const isSd = s['backend'] === 'stable-diffusion';
                        const backendBadge = isSd
                            ? `<span style="background:rgba(236,72,153,0.2);color:#f472b6;padding:1px 6px;border-radius:4px;font-size:0.65rem;font-weight:600;">🎨 Image SD</span>`
                            : `<span style="background:rgba(59,130,246,0.2);color:#60a5fa;padding:1px 6px;border-radius:4px;font-size:0.65rem;font-weight:600;">💬 Text LLM</span>`;

                        const card = document.createElement('div');
                        card.setAttribute('tabindex', '0');
                        card.setAttribute('role', 'button');
                        card.style.cssText = `background:var(--bg-card);border:1px solid var(--border-color);border-radius:8px;padding:0.85rem;cursor:pointer;transition:border-color 0.2s,box-shadow 0.2s;`;
                        card.innerHTML = `
                            <div style="font-size:0.72rem;font-weight:600;color:${isDefault ? '#f59e0b' : 'var(--color-primary)'};margin-bottom:0.5rem;word-break:break-all;line-height:1.3;">${label}</div>
                            <div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:0.5rem;">${backendBadge}${specBadge}${flashBadge}</div>
                            <div style="display:grid;grid-template-columns:1fr 1fr;gap:2px 8px;font-size:0.68rem;">
                                ${s['ctx-size'] ? `<span style="color:var(--text-muted);">CTX</span><span style="color:white;">${Number(s['ctx-size']).toLocaleString()}</span>` : ''}
                                ${s['n-gpu-layers'] ? `<span style="color:var(--text-muted);">GPU Layers</span><span style="color:white;">${s['n-gpu-layers']}</span>` : ''}
                                ${s['cache-type-k'] ? `<span style="color:var(--text-muted);">KV-K</span><span style="color:white;">${s['cache-type-k']}</span>` : ''}
                                ${s['cache-type-v'] ? `<span style="color:var(--text-muted);">KV-V</span><span style="color:white;">${s['cache-type-v']}</span>` : ''}
                                ${s['n-cpu-moe'] ? `<span style="color:var(--text-muted);">MoE CPU</span><span style="color:white;">${s['n-cpu-moe']}</span>` : ''}
                            </div>`;
                        card.addEventListener('mouseenter', () => { card.style.borderColor = 'var(--color-primary)'; card.style.boxShadow = '0 0 0 1px rgba(139, 92, 246, 0.35)'; });
                        card.addEventListener('mouseleave', () => { card.style.borderColor = 'var(--border-color)'; card.style.boxShadow = 'none'; });
                        const selectProfileCard = () => {
                            select.value = section;
                            select.dispatchEvent(new Event('change'));
                            // Scroll to editor
                            const form = document.getElementById('profile-edit-form');
                            if (form) form.scrollIntoView({ behavior: 'smooth', block: 'start' });
                        };
                        card.addEventListener('click', selectProfileCard);
                        card.addEventListener('keydown', (e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                                e.preventDefault();
                                selectProfileCard();
                            }
                        });
                        cardsGrid.appendChild(card);
                    });
                }
            })
            .catch(err => {
                console.error("Fetch profiles error:", err);
                select.innerHTML = '<option value="">Failed to connect to backend</option>';
                if (cardsGrid) cardsGrid.innerHTML = '<div style="color:var(--color-danger);font-size:0.8rem;padding:0.5rem;">Failed to connect to backend</div>';
            });
    }

    const profileSectionSelect = document.getElementById('profile-section-select');
    const profileEditForm = document.getElementById('profile-edit-form');
    const btnRestartServices = document.getElementById('btn-restart-services');
    let cachedCompanions = null;

    if (profileSectionSelect && profileEditForm) {
        profileSectionSelect.addEventListener('change', () => {
            const section = profileSectionSelect.value;
            const badgeEl = document.getElementById('profile-backend-badge');
            if (!section) {
                profileEditForm.reset();
                if (badgeEl) badgeEl.style.display = 'none';
                return;
            }
            
            const settings = modelProfiles[section] || {};

            // Dynamic warning and information badge based on backend type
            if (badgeEl) {
                if (settings['backend'] === 'stable-diffusion') {
                    badgeEl.style.display = 'block';
                    badgeEl.innerHTML = `
                        <div style="background:rgba(236,72,153,0.1); border:1px solid rgba(236,72,153,0.25); color:#f472b6; padding:0.6rem; border-radius:6px; font-size:0.75rem; line-height:1.4;">
                            <strong>🎨 Stable Diffusion Profile</strong><br>
                            Only <strong>GPU Layers</strong> (offloaded transformer layers) and <strong>CPU Threads</strong> (under MoE threads) apply to this model backend. Other settings are ignored.
                        </div>
                    `;
                } else if (section === '*') {
                    badgeEl.style.display = 'block';
                    badgeEl.innerHTML = `
                        <div style="background:rgba(245,158,11,0.1); border:1px solid rgba(245,158,11,0.25); color:#fbbf24; padding:0.6rem; border-radius:6px; font-size:0.75rem; line-height:1.4;">
                            <strong>⚙️ Global Default Presets</strong><br>
                            These parameters apply to all llama.cpp models unless overridden in their specific model profiles.
                        </div>
                    `;
                } else {
                    badgeEl.style.display = 'block';
                    badgeEl.innerHTML = `
                        <div style="background:rgba(59,130,246,0.1); border:1px solid rgba(59,130,246,0.25); color:#60a5fa; padding:0.6rem; border-radius:6px; font-size:0.75rem; line-height:1.4;">
                            <strong>💬 llama.cpp Language Model Profile</strong><br>
                            All parameters below are configurable for the llama.cpp inference engine.
                        </div>
                    `;
                }
            }
            
            const globalDefaults = modelProfiles['*'] || {};
            const isSd = settings['backend'] === 'stable-diffusion';

            // Show the field group that matches the model backend.
            const llmFields = document.getElementById('llm-fields');
            const sdFields = document.getElementById('sd-fields');
            if (llmFields) llmFields.style.display = isSd ? 'none' : 'block';
            if (sdFields) sdFields.style.display = isSd ? 'block' : 'none';

            const setNumberInput = (name, key, fallbackDesc) => {
                const input = profileEditForm.elements[name];
                if (!input) return;
                const sectionVal = settings[key];
                const globalVal = globalDefaults[key];

                if (sectionVal !== undefined && sectionVal !== null && sectionVal !== '') {
                    input.value = sectionVal;
                    input.placeholder = '';
                } else if (globalVal !== undefined && globalVal !== null && globalVal !== '' && section !== '*') {
                    input.value = '';
                    input.placeholder = `${globalVal} (Inherited)`;
                } else {
                    input.value = '';
                    input.placeholder = fallbackDesc;
                }
            };

            const setSelectInput = (name, key, fallbackVal) => {
                const select = profileEditForm.elements[name];
                if (!select) return;
                const sectionVal = settings[key];
                const globalVal = globalDefaults[key];

                if (sectionVal !== undefined && sectionVal !== null && sectionVal !== '') {
                    select.value = sectionVal;
                } else if (globalVal !== undefined && globalVal !== null && globalVal !== '' && section !== '*') {
                    select.value = globalVal;
                } else {
                    select.value = fallbackVal;
                }
            };

            setNumberInput('ctx-size', 'ctx-size', '4096 (Default)');
            setNumberInput('n-gpu-layers', 'n-gpu-layers', isSd ? '40 (Default)' : '99 (Default)');
            
            setSelectInput('cache-type-k', 'cache-type-k', 'f16');
            setSelectInput('cache-type-v', 'cache-type-v', 'f16');
            setSelectInput('flash-attn', 'flash-attn', 'on');
            setSelectInput('kv-unified', 'kv-unified', 'true');
            setSelectInput('spec-type', 'spec-type', 'none');

            setNumberInput('spec-draft-n-max', 'spec-draft-n-max', '0 (Disabled)');
            setNumberInput('spec-draft-n-min', 'spec-draft-n-min', '0 (Default)');
            setNumberInput('n-cpu-moe', 'n-cpu-moe', isSd ? 'Auto (nproc - 2)' : '0 (all experts on GPU)');
            setNumberInput('moe-cache-mib', 'moe-cache-mib', '0 (Disabled)');
            setNumberInput('moe-cache-cpu-share', 'moe-cache-cpu-share', '0 (Upload every miss)');
            setNumberInput('temperature', 'temperature', '0.6 (Recommended)');

            // Throughput and prompt-cache knobs (llama.cpp server args)
            setNumberInput('batch-size', 'batch-size', '2048 (Default)');
            setNumberInput('ubatch-size', 'ubatch-size', '512 (Default)');
            setNumberInput('cache-reuse', 'cache-reuse', '0 (Disabled)');
            setSelectInput('reasoning-effort', 'reasoning-effort', '');
            const levelsEl = profileEditForm.elements['reasoning-effort-levels'];
            if (levelsEl) {
                const rawLevels = settings['reasoning-effort-levels'];
                levelsEl.value = Array.isArray(rawLevels) ? rawLevels.join(', ') : (rawLevels || '');
            }
            setSelectInput('swa-full', 'swa-full', '');
            setSelectInput('split-mode', 'split-mode', '');

            // Thinking & reasoning (per-model, applied to every benchmark on this model)
            setNumberInput('reasoning-budget', 'reasoning-budget', '2048 (Recommended for heavy tests)');
            setSelectInput('thinking', 'thinking', 'auto');

            // Sampling knobs (llama.cpp sampler options)
            setNumberInput('top-k', 'top-k', '40 (0 = disabled)');
            setNumberInput('top-p', 'top-p', '0.95');
            setNumberInput('min-p', 'min-p', '0.05');
            setNumberInput('typical-p', 'typical-p', '1.0 (disabled)');
            setNumberInput('repeat-last-n', 'repeat-last-n', '64 (0 = disabled)');
            setNumberInput('repeat-penalty', 'repeat-penalty', '1.1');
            setNumberInput('presence-penalty', 'presence-penalty', '0.6');
            setNumberInput('frequency-penalty', 'frequency-penalty', '0.3');
            setNumberInput('seed', 'seed', 'Random (empty)');

            // SD / image model fields
            setSelectInput('model_family', 'model_family', 'qwen-image');
            setNumberInput('gpu_layers', 'gpu_layers', '40 (Default)');
            const setTextInput = (name, key) => {
                const el = profileEditForm.elements[name];
                if (!el) return;
                const v = settings[key];
                el.value = (v !== undefined && v !== null) ? v : '';
            };
            setTextInput('extra_args', 'extra_args');
            setNumberInput('threads', 'threads', 'Auto (nproc - 2)');
            setSelectInput('cache-mode', 'cache-mode', '');
            setTextInput('cache-option', 'cache-option');

            // SD companion models come from a dropdown populated with the
            // companion files discovered on disk (VAE / LLM / CLIP / T5XXL).
            const populateCompanion = (name, key) => {
                const sel = profileEditForm.elements[name];
                if (!sel) return;
                const cur = settings[key] || '';
                let opts = '<option value="">&lt;none&gt;</option>';
                (cachedCompanions || []).forEach(c => {
                    const selAttr = (c === cur) ? ' selected' : '';
                    opts += `<option value="${c}"${selAttr}>${c}</option>`;
                });
                sel.innerHTML = opts;
            };
            if (isSd) {
                if (cachedCompanions === null) {
                    fetch('/api/companions')
                        .then(r => r.json())
                        .then(d => {
                            cachedCompanions = (d.companions || []);
                            populateCompanion('vae', 'vae');
                            populateCompanion('llm', 'llm');
                            populateCompanion('llm_vision', 'llm_vision');
                            populateCompanion('clip_l', 'clip_l');
                            populateCompanion('t5xxl', 't5xxl');
                        })
                        .catch(() => {});
                } else {
                    populateCompanion('vae', 'vae');
                    populateCompanion('llm', 'llm');
                    populateCompanion('clip_l', 'clip_l');
                    populateCompanion('t5xxl', 't5xxl');
                }
            }
        });

        // Build the settings payload from the visible field group, including the
        // model backend so the server knows where to persist (models.ini vs the
        // image-model .profile.json overlay).
        const buildProfileSettings = (section) => {
            const isSd = (modelProfiles[section] || {})['backend'] === 'stable-diffusion';
            let settings, backend = 'llama.cpp';
            if (isSd) {
                backend = 'stable-diffusion';
                const get = (name) => {
                    const el = profileEditForm.elements[name];
                    return el ? (el.value || null) : null;
                };
                settings = {
                    'model_family': get('model_family'),
                    'gpu_layers': get('gpu_layers'),
                    'vae': get('vae'),
                    'llm': get('llm'),
                    'llm_vision': get('llm_vision'),
                    'clip_l': get('clip_l'),
                    't5xxl': get('t5xxl'),
                    'extra_args': get('extra_args'),
                    'threads': get('threads'),
                    'cache-mode': get('cache-mode'),
                    'cache-option': get('cache-option')
                };
            } else {
                const elVal = (name, fallback) => {
                    const el = profileEditForm.elements[name];
                    if (!el) return null;
                    const v = el.value;
                    return (v !== undefined && v !== null && v !== '') ? v : null;
                };
                // 'auto' for thinking means "let the budget decide" -> unset (null)
                const thinkingRaw = elVal('thinking', null);
                settings = {
                    'ctx-size': elVal('ctx-size'),
                    'n-gpu-layers': elVal('n-gpu-layers'),
                    'cache-type-k': profileEditForm.elements['cache-type-k'].value,
                    'cache-type-v': profileEditForm.elements['cache-type-v'].value,
                    'flash-attn': profileEditForm.elements['flash-attn'].value,
                    'kv-unified': profileEditForm.elements['kv-unified'].value,
                    'spec-type': profileEditForm.elements['spec-type'].value,
                    'spec-draft-n-max': elVal('spec-draft-n-max'),
                    'spec-draft-n-min': elVal('spec-draft-n-min'),
                    'n-cpu-moe': elVal('n-cpu-moe'),
                    'moe-cache-mib': elVal('moe-cache-mib'),
                    'moe-cache-cpu-share': elVal('moe-cache-cpu-share'),
                    'batch-size': elVal('batch-size'),
                    'ubatch-size': elVal('ubatch-size'),
                    'cache-reuse': elVal('cache-reuse'),
                    'reasoning-effort': profileEditForm.elements['reasoning-effort'].value,
                    'reasoning-effort-levels': (() => {
                        const raw = elVal('reasoning-effort-levels');
                        if (!raw) return null;
                        const parts = raw.split(',').map(s => s.trim()).filter(Boolean);
                        return parts.length ? parts : null;
                    })(),
                    'swa-full': profileEditForm.elements['swa-full'].value,
                    'split-mode': profileEditForm.elements['split-mode'].value,
                    'temperature': elVal('temperature'),
                    'reasoning-budget': elVal('reasoning-budget'),
                    'thinking': (thinkingRaw && thinkingRaw !== 'auto') ? thinkingRaw : null,
                    'top-k': elVal('top-k'),
                    'top-p': elVal('top-p'),
                    'min-p': elVal('min-p'),
                    'typical-p': elVal('typical-p'),
                    'repeat-last-n': elVal('repeat-last-n'),
                    'repeat-penalty': elVal('repeat-penalty'),
                    'presence-penalty': elVal('presence-penalty'),
                    'frequency-penalty': elVal('frequency-penalty'),
                    'seed': elVal('seed')
                };
            }
            Object.keys(settings).forEach(key => {
                if (settings[key] === null || settings[key] === '') {
                    delete settings[key];
                }
            });
            return { settings, backend };
        };

        profileEditForm.addEventListener('submit', (e) => {
            e.preventDefault();
            const section = profileSectionSelect.value;
            if (!section) {
                showToast('Please select a model profile section to save.', 'error');
                return;
            }

            const { settings, backend } = buildProfileSettings(section);

            fetch('/api/profiles/save', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ section, settings, backend })
            })
            .then(res => res.json())
            .then(data => {
                if (data.error) {
                    showToast('Failed to save settings: ' + data.error, 'error');
                } else {
                    modelProfiles[section] = Object.assign({}, modelProfiles[section], settings);
                    showToast('Settings saved successfully!', 'success');
                }
            })
            .catch(err => {
                console.error("Save profile error:", err);
                showToast('Failed to save profile settings', 'error');
            });
        });

        if (btnRestartServices) {
            btnRestartServices.addEventListener('click', () => {
                const section = profileSectionSelect.value;
                if (!section) {
                    showToast('Please select a model profile section first.', 'error');
                    return;
                }
                
                const confirmed = confirm('Are you sure you want to save the settings and restart the backend services (llama-server and alpaca-proxy)? This will temporarily interrupt any active inference sessions.');
                if (!confirmed) return;
                
                // Construct settings from form fields
                const { settings, backend } = buildProfileSettings(section);
                
                btnRestartServices.disabled = true;
                btnRestartServices.textContent = '🔄 Restarting Backend...';
                
                fetch('/api/profiles/save', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ section, settings, backend })
                })
                .then(res => res.json())
                .then(data => {
                    if (data.error) {
                        throw new Error(data.error);
                    }
                    modelProfiles[section] = Object.assign({}, modelProfiles[section], settings);
                    
                    // Trigger container restart
                    return fetch('/api/proxy/restart', { method: 'POST' });
                })
                .then(res => res.json())
                .then(data => {
                    if (data.error) {
                        showToast('Restart command failed: ' + data.error, 'error');
                    } else {
                        showToast('Backend restart sequence initiated. Reloading system monitor in 5 seconds...', 'success');
                        setTimeout(() => {
                            window.location.reload();
                        }, 5000);
                    }
                })
                .catch(err => {
                    console.error("Save and restart error:", err);
                    showToast('Failed to save settings or restart backend: ' + err.message, 'error');
                })
                .finally(() => {
                    btnRestartServices.disabled = false;
                    btnRestartServices.textContent = '🔄 Save & Restart Backend';
                });
            });
        }
    }

    // Wire Create Profile
    const btnCreateProfile = document.getElementById('btn-create-profile');
    if (btnCreateProfile) {
        btnCreateProfile.addEventListener('click', () => {
            const name = prompt('Enter a name for the new profile section:');
            if (!name) return;
            const sanitized = name.trim().replace(/[^A-Za-z0-9._-]/g, '-');
            if (!sanitized) {
                showToast('Invalid profile name.', 'error');
                return;
            }
            
            if (modelProfiles[sanitized]) {
                showToast(`Profile section [${sanitized}] already exists.`, 'error');
                profileSectionSelect.value = sanitized;
                profileSectionSelect.dispatchEvent(new Event('change'));
                return;
            }
            
            fetch('/api/profiles/save', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ section: sanitized, settings: {} })
            })
            .then(res => res.json())
            .then(data => {
                if (data.error) {
                    showToast('Failed to create profile: ' + data.error, 'error');
                } else {
                    modelProfiles[sanitized] = {};
                    
                    const select = document.getElementById('profile-section-select');
                    const opt = document.createElement('option');
                    opt.value = sanitized;
                    opt.textContent = sanitized;
                    select.appendChild(opt);
                    select.value = sanitized;
                    
                    profileSectionSelect.dispatchEvent(new Event('change'));
                    showToast(`Profile section [${sanitized}] created successfully!`, 'success');
                }
            })
            .catch(err => {
                console.error("Create profile error:", err);
                showToast('Failed to create profile section', 'error');
            });
        });
    }

    // Wire Delete Profile
    const btnDeleteProfile = document.getElementById('btn-delete-profile');
    if (btnDeleteProfile) {
        btnDeleteProfile.addEventListener('click', () => {
            const section = profileSectionSelect.value;
            if (!section) {
                showToast('Please select a profile section to delete.', 'error');
                return;
            }
            if (section === '*') {
                showToast('Cannot delete global defaults section [*].', 'error');
                return;
            }
            if (!confirm(`Are you sure you want to delete profile section [${section}]? This cannot be undone.`)) {
                return;
            }
            
            fetch('/api/profiles/delete', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ section })
            })
            .then(res => res.json())
            .then(data => {
                if (data.error) {
                    showToast('Failed to delete profile: ' + data.error, 'error');
                } else {
                    delete modelProfiles[section];
                    
                    const option = profileSectionSelect.querySelector(`option[value="${section}"]`);
                    if (option) option.remove();
                    profileSectionSelect.value = '';
                    profileSectionSelect.dispatchEvent(new Event('change'));
                    
                    showToast(`Profile section [${section}] deleted successfully!`, 'success');
                }
            })
            .catch(err => {
                console.error("Delete profile error:", err);
                showToast('Failed to delete profile section', 'error');
            });
        });
    }

    if (btnRestartServices) {
        btnRestartServices.addEventListener('click', () => {
            if (!confirm('Are you sure you want to save current settings and restart backend services? Active requests will be interrupted.')) {
                return;
            }
            
            const section = profileSectionSelect ? profileSectionSelect.value : null;
            if (section && profileEditForm) {
                const settings = {
                    'ctx-size': profileEditForm.elements['ctx-size'].value || null,
                    'n-gpu-layers': profileEditForm.elements['n-gpu-layers'].value || null,
                    'cache-type-k': profileEditForm.elements['cache-type-k'].value,
                    'cache-type-v': profileEditForm.elements['cache-type-v'].value,
                    'flash-attn': profileEditForm.elements['flash-attn'].value,
                    'kv-unified': profileEditForm.elements['kv-unified'].value,
                    'spec-type': profileEditForm.elements['spec-type'].value,
                    'spec-draft-n-max': profileEditForm.elements['spec-draft-n-max'].value || null,
                    'n-cpu-moe': profileEditForm.elements['n-cpu-moe'].value || null,
                    'temperature': profileEditForm.elements['temperature'].value || null
                };
                
                Object.keys(settings).forEach(key => {
                    if (settings[key] === null || settings[key] === '') {
                        delete settings[key];
                    }
                });
                
                fetch('/api/profiles/save', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ section, settings })
                })
                .then(res => res.json())
                .then(data => {
                    if (data.error) {
                        console.error("Save profile failed before restart:", data.error);
                    }
                    triggerRestart();
                })
                .catch(err => {
                    console.error("Save profile failed before restart:", err);
                    triggerRestart();
                });
            } else {
                triggerRestart();
            }
        });
    }

    function triggerRestart() {
        const overlay = document.getElementById('restart-overlay');
        const s1 = document.getElementById('restart-status-1');
        const s2 = document.getElementById('restart-status-2');
        const s3 = document.getElementById('restart-status-3');

        if (overlay) {
            s1.textContent = '⌛';
            s2.textContent = '⌛';
            s3.textContent = '⌛';
            overlay.classList.add('open');
        }

        fetch('/api/proxy/restart', { method: 'POST' })
            .then(res => res.json().then(data => ({ ok: res.ok, data })))
            .then(({ ok, data }) => {
                if (s1) s1.textContent = ok ? '✅' : '❌';
                if (!ok) {
                    // The server tells us exactly which step failed and why.
                    // Polling for an offline->online transition that is never
                    // going to happen just burns 90s and then blames the user.
                    if (overlay) overlay.classList.remove('open');
                    showToast(data.message || data.error || 'Restart failed.', 'error');
                    startMonitorPolling();
                    return;
                }
                startRestartPolling();
            })
            .catch(err => {
                // No response at all: the dashboard itself was likely
                // restarted underneath us, so give it a moment and re-check
                // rather than reporting a hard failure.
                console.error("Restart error:", err);
                if (s1) s1.textContent = '✅';
                startRestartPolling();
            });
    }

    function startRestartPolling() {
        const s2 = document.getElementById('restart-status-2');
        const s3 = document.getElementById('restart-status-3');
        const overlay = document.getElementById('restart-overlay');
        
        let wentOffline = false;
        let checks = 0;
        
        stopMonitorPolling();
        
        const interval = setInterval(async () => {
            checks++;
            try {
                const res = await fetch('/api/proxy/status');
                const data = await res.json();
                
                if (!data.online) {
                    wentOffline = true;
                    if (s2) s2.textContent = '✅';
                } else if (wentOffline) {
                    if (s3) s3.textContent = '✅';
                    clearInterval(interval);
                    setTimeout(() => {
                        if (overlay) overlay.classList.remove('open');
                        loadModelProfiles();
                        startMonitorPolling();
                    }, 1000);
                } else if (checks > 8) {
                    wentOffline = true;
                    if (s2) s2.textContent = '✅';
                }
            } catch (err) {
                wentOffline = true;
                if (s2) s2.textContent = '✅';
            }
            
            if (checks > 45) {
                clearInterval(interval);
                if (overlay) overlay.classList.remove('open');
                showToast('Restart sequence timed out or connection lost. Please refresh the page manually.', 'error');
                startMonitorPolling();
            }
        }, 2000);
    }

    // Model Switcher Functions
    let currentModelName = null;
    
    async function updateCurrentModel() {
        try {
            const res = await fetch('/api/proxy/status');
            const data = await res.json();
            const loaded = (data.runtime && data.runtime.loaded_models) || [];
            const loading = (data.runtime && data.runtime.loading_models) || [];
            
            if (data.online && loaded.length > 0) {
                currentModelName = loaded[0].name;
                let statusHTML = `<span style="color:var(--color-success);">Currently loaded: <strong>${currentModelName}</strong></span>`;
                if (loading.length > 0) {
                    statusHTML += ` <span style="color:var(--color-secondary); font-size:0.85rem; margin-left:0.5rem; animation: pulse 1.5s infinite;">(Switching to: ${loading[0].name}...)</span>`;
                }
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = statusHTML;
                }
            } else if (data.online && loading.length > 0) {
                currentModelName = null;
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-secondary); animation: pulse 1.5s infinite;">Attempting to load: <strong>${loading[0].name}</strong> (${loading[0].elapsed_seconds}s)</span>`;
                }
            } else {
                currentModelName = null;
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--text-muted);">No model currently loaded</span>`;
                }
            }
        } catch (err) {
            console.error("Failed to get current model:", err);
        }
    }
    
    async function switchToModel(modelName) {
        if (!modelName) {
            if (modelSwitcherStatus) {
                modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">No model selected</span>`;
            }
            return;
        }
        
        if (modelSwitcherStatus) {
            modelSwitcherStatus.innerHTML = `<span style="color:var(--color-secondary);">Loading ${modelName}...</span>`;
        }
        
        try {
            const res = await fetch('/api/models/switch', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({model: modelName})
            });
            
            const data = await res.json();
            
            if (res.ok) {
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-success);">✅ ${data.status}: ${modelName}</span>`;
                }
                await updateCurrentModel();
                logToTerminal(`Model switched to: ${modelName}`, 'success');
            } else {
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">❌ ${escapeHtml(data.error || 'Failed to switch model')}</span>`;
                }
                logToTerminal(`Model switch failed: ${data.error}`, 'error');
            }
        } catch (err) {
            if (modelSwitcherStatus) {
                modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">❌ ${escapeHtml(err.message)}</span>`;
            }
            logToTerminal(`Model switch error: ${err.message}`, 'error');
        }
    }
    
    async function unloadCurrentModel() {
        if (!currentModelName) {
            if (modelSwitcherStatus) {
                modelSwitcherStatus.innerHTML = `<span style="color:var(--color-warning);">No model currently loaded</span>`;
            }
            return;
        }
        
        if (!confirm(`Unload model "${currentModelName}"?`)) {
            return;
        }
        
        if (modelSwitcherStatus) {
            modelSwitcherStatus.innerHTML = `<span style="color:var(--color-secondary);">Unloading ${escapeHtml(currentModelName)}...</span>`;
        }
        
        try {
            const res = await fetch('/api/models/unload', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({model: currentModelName})
            });
            
            const data = await res.json();
            
            if (res.ok) {
                const unloadedModel = currentModelName;
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-success);">✅ Unloaded: ${unloadedModel}</span>`;
                }
                currentModelName = null;
                logToTerminal(`Model unloaded: ${unloadedModel}`, 'success');
            } else {
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">❌ ${data.error || 'Failed to unload model'}</span>`;
                }
            }
        } catch (err) {
            if (modelSwitcherStatus) {
                modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">❌ ${err.message}</span>`;
            }
            logToTerminal(`Unload error: ${err.message}`, 'error');
        }
    }
    
    async function clearVram() {
        if (!confirm("Are you sure you want to FORCE clear VRAM? This will unload all active models and restart the llama-server.")) {
            return;
        }
        
        if (modelSwitcherStatus) {
            modelSwitcherStatus.innerHTML = `<span style="color:var(--color-secondary);">Clearing VRAM & restarting llama-server...</span>`;
        }
        
        try {
            const res = await fetch('/api/vram/clear', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'}
            });
            
            const data = await res.json();
            
            if (res.ok) {
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-success);">✅ VRAM Cleared successfully</span>`;
                }
                currentModelName = null;
                logToTerminal(`VRAM Cleared successfully: ${data.message}`, 'success');
            } else {
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">❌ ${data.error || 'Failed to clear VRAM'}</span>`;
                }
                logToTerminal(`VRAM Clear failure: ${data.error || 'Unknown error'}`, 'error');
            }
        } catch (err) {
            if (modelSwitcherStatus) {
                modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">❌ ${err.message}</span>`;
            }
            logToTerminal(`VRAM Clear error: ${err.message}`, 'error');
        }
    }

    async function deleteModel(modelName) {
        if (!modelName) {
            showToast("Please select a model to delete.", 'error');
            return;
        }
        // Online models live with their provider - route to the selection/
        // benchmark removal flow instead of the local disk-delete path.
        if (typeof isOnlineModelName === 'function' && isOnlineModelName(modelName)) {
            const hasBenchmarks =
                (Array.isArray(currentResults) && currentResults.some(r => r.model === modelName)) ||
                (Array.isArray(currentSharedResults) && currentSharedResults.some(r => r.model === modelName));
            await removeOnlineModel(modelName, modelName, hasBenchmarks);
            return;
        }
        if (!confirm(`Are you sure you want to permanently delete model "${modelName}"?\nThis will remove the manifest and all unshared blobs from disk. This action cannot be undone!`)) {
            return;
        }

        const normModel = (n) => String(n || '').trim().replace(/--/g, ':').replace(/:latest$/, '');
        const targetNorm = normModel(modelName);
        const sidebarTrackedBench = Array.from(document.querySelectorAll('#model-checkboxes .checkbox-item[data-status="benchmarked"] input[type="checkbox"]'))
            .some(inp => normModel(inp.value) === targetNorm);
        const hasBenchmarks =
            sidebarTrackedBench ||
            (Array.isArray(currentResults) && currentResults.some(r => normModel(r.model) === targetNorm)) ||
            (Array.isArray(currentSharedResults) && currentSharedResults.some(r => normModel(r.model) === targetNorm));
        let removeBenchmarks = false;
        if (hasBenchmarks) {
            removeBenchmarks = confirm(`Model "${modelName}" has saved benchmark results.\n\nOK = also delete its benchmark results\nCancel = delete the model but keep its benchmark history`);
        }

        if (modelSwitcherStatus) {
            modelSwitcherStatus.innerHTML = `<span style="color:var(--color-secondary);">Deleting ${modelName}...</span>`;
        }

        try {
            const res = await fetch('/api/models/delete', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ model: modelName, remove_benchmarks: removeBenchmarks })
            });

            const data = await res.json();

            if (res.ok) {
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-success);">✅ Model "${modelName}" deleted successfully</span>`;
                }
                logToTerminal(`Model "${modelName}" deleted successfully.`, 'success');
                showToast(`Model "${modelName}" deleted successfully.`, 'success');

                if (currentModelName === modelName) {
                    currentModelName = null;
                }

                await loadModels();
                
                if (removeBenchmarks) {
                    if (typeof loadHistory === 'function') {
                        await loadHistory();
                    }
                    if (typeof loadTestBrowser === 'function') {
                        loadTestBrowser();
                    }
                }
                
                if (typeof loadRoutingMatrix === 'function') {
                    loadRoutingMatrix();
                }
            } else {
                if (modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">❌ ${data.error || 'Failed to delete model'}</span>`;
                }
                logToTerminal(`Model delete failure: ${data.error || 'Unknown error'}`, 'error');
                showToast(`Failed to delete model: ${data.error || 'Unknown error'}`, 'error');
            }
        } catch (err) {
            if (modelSwitcherStatus) {
                modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">❌ ${err.message}</span>`;
            }
            logToTerminal(`Model delete error: ${err.message}`, 'error');
            showToast(`Model delete error: ${err.message}`, 'error');
        }
    }

    // Unified Delete Model / Benchmark Data Modal (supports all 3 actions for Local & Online models)
    const deleteModelModal = document.getElementById('delete-model-modal');
    const deleteModelModalClose = document.getElementById('delete-model-modal-close');
    const deleteModalModelName = document.getElementById('delete-modal-model-name');
    const deleteModalModelBadge = document.getElementById('delete-modal-model-badge');
    const deleteModalBenchMeta = document.getElementById('delete-modal-bench-meta');
    const deleteModalOptions = document.getElementById('delete-modal-options');
    const btnDelOptBenchmarks = document.getElementById('btn-del-opt-benchmarks');
    const deleteOptBenchmarksDesc = document.getElementById('delete-opt-benchmarks-desc');
    const btnDelOptModelOnly = document.getElementById('btn-del-opt-model-only');
    const deleteOptModelTitle = document.getElementById('delete-opt-model-title');
    const deleteOptModelDesc = document.getElementById('delete-opt-model-desc');
    const btnDelOptBoth = document.getElementById('btn-del-opt-both');
    const deleteOptBothDesc = document.getElementById('delete-opt-both-desc');
    const deleteModalConfirmStep = document.getElementById('delete-modal-confirm-step');
    const deleteConfirmSummary = document.getElementById('delete-confirm-summary');
    const btnDelConfirmBack = document.getElementById('btn-del-confirm-back');
    const btnDelConfirmExec = document.getElementById('btn-del-confirm-exec');
    const deleteModalStatus = document.getElementById('delete-modal-status');
    const btnDelOptCancel = document.getElementById('btn-del-opt-cancel');

    let deleteModalContext = null;
    let deleteModalPendingMode = null;
    let deleteModalBusy = false;

    function closeDeleteModelModal() {
        if (deleteModalBusy) return;
        if (deleteModelModal) deleteModelModal.classList.remove('open');
        deleteModalContext = null;
        deleteModalPendingMode = null;
    }

    function showDeleteModalOptionsStep() {
        deleteModalPendingMode = null;
        if (deleteModalOptions) deleteModalOptions.style.display = 'flex';
        if (deleteModalConfirmStep) deleteModalConfirmStep.style.display = 'none';
        if (deleteModalStatus) deleteModalStatus.style.display = 'none';
    }

    function openDeleteModelModal({ modelId, displayName, isOnline = false, hasBenchmarks = false, benchmarkCount = 0 }) {
        if (!modelId) {
            showToast('Please select a model to delete.', 'error');
            return;
        }
        const parsed = parseModelDisplay(modelId);
        const label = displayName || parsed.shortName || modelId;

        // Cross-check currently loaded benchmark results as well as tracker state
        const normModel = (n) => String(n || '').trim().replace(/--/g, ':').replace(/:latest$/, '');
        const targetNorm = normModel(modelId);
        const inLoadedResults =
            (Array.isArray(currentResults) && currentResults.some(r => normModel(r.model) === targetNorm)) ||
            (Array.isArray(currentSharedResults) && currentSharedResults.some(r => normModel(r.model) === targetNorm));
        const effectiveHasBench = Boolean(hasBenchmarks || inLoadedResults);

        deleteModalContext = {
            modelId,
            displayName: label,
            isOnline: Boolean(isOnline),
            hasBenchmarks: effectiveHasBench,
            benchmarkCount: Number(benchmarkCount || 0),
        };
        deleteModalPendingMode = null;
        deleteModalBusy = false;

        if (deleteModalModelName) deleteModalModelName.textContent = label;
        if (deleteModalModelBadge) {
            if (isOnline) {
                deleteModalModelBadge.textContent = parsed.providerLabel ? `ONLINE · ${parsed.providerLabel}` : 'ONLINE MODEL';
                deleteModalModelBadge.className = 'model-provider-pill';
            } else {
                deleteModalModelBadge.textContent = 'LOCAL MODEL';
                deleteModalModelBadge.className = 'model-provider-pill local-pill';
            }
        }
        if (deleteModalBenchMeta) {
            if (effectiveHasBench) {
                const countLabel = benchmarkCount > 0 ? `${benchmarkCount} saved benchmark run(s)` : 'Saved benchmark results present';
                deleteModalBenchMeta.textContent = `${countLabel} · Choose what to delete below`;
            } else {
                deleteModalBenchMeta.textContent = 'No saved benchmark runs detected · Choose an action below';
            }
        }

        if (btnDelOptBenchmarks) {
            btnDelOptBenchmarks.disabled = !effectiveHasBench;
        }
        if (deleteOptBenchmarksDesc) {
            if (!effectiveHasBench) {
                deleteOptBenchmarksDesc.textContent = 'No saved benchmark data found for this model.';
            } else if (isOnline) {
                deleteOptBenchmarksDesc.textContent = 'Purges all saved benchmark results & charts. Keeps the online model in your target list.';
            } else {
                deleteOptBenchmarksDesc.textContent = 'Purges all saved benchmark results & charts. Keeps the local model files on disk.';
            }
        }

        if (deleteOptModelTitle) {
            deleteOptModelTitle.textContent = isOnline
                ? 'Remove Online Model Only (Keep Benchmarks)'
                : 'Delete Local Model Only (Keep Benchmarks)';
        }
        if (deleteOptModelDesc) {
            deleteOptModelDesc.textContent = isOnline
                ? 'Removes this model from your online selection list. Keeps its historical benchmark scores & leaderboard rows.'
                : 'Permanently deletes local model files, unshared blobs, and router preset from disk. Keeps historical benchmark scores.';
        }
        if (deleteOptBothDesc) {
            deleteOptBothDesc.textContent = isOnline
                ? 'Removes this model from your online selection AND permanently deletes all saved benchmark results.'
                : 'Permanently deletes local model files from disk AND purges all saved benchmark results & charts.';
        }

        showDeleteModalOptionsStep();
        if (deleteModelModal) deleteModelModal.classList.add('open');
    }

    function promptDeleteModalConfirm(mode) {
        if (!deleteModalContext || deleteModalBusy) return;
        deleteModalPendingMode = mode;
        const { displayName, isOnline } = deleteModalContext;
        let summaryHtml = '';
        let execLabel = 'Confirm Delete';
        if (mode === 'benchmarks') {
            summaryHtml = `<strong>Delete benchmark data only</strong> for <code>${escapeHtml(displayName)}</code>?<br>All saved benchmark results, charts, and leaderboard entries will be permanently removed. The ${isOnline ? 'online model selection' : 'local model on disk'} will be kept.`;
            execLabel = 'Delete Benchmarks Only';
        } else if (mode === 'model_only') {
            summaryHtml = isOnline
                ? `<strong>Remove online model only</strong> for <code>${escapeHtml(displayName)}</code>?<br>It will be removed from your Target Models list, while its historical benchmark results stay intact.`
                : `<strong>Permanently delete local model</strong> <code>${escapeHtml(displayName)}</code> from disk?<br>Its manifest, unshared weights/blobs, and router preset will be deleted. Historical benchmark results will be kept.`;
            execLabel = isOnline ? 'Remove Model Only' : 'Delete Local Model';
        } else {
            summaryHtml = isOnline
                ? `<strong>Remove online model AND delete all benchmark data</strong> for <code>${escapeHtml(displayName)}</code>?<br>This removes it from your selection and permanently wipes its benchmark history.`
                : `<strong>Permanently delete local model AND all benchmark data</strong> for <code>${escapeHtml(displayName)}</code>?<br>This deletes model files from disk and permanently wipes its benchmark history.`;
            execLabel = 'Delete Both';
        }
        if (deleteConfirmSummary) deleteConfirmSummary.innerHTML = summaryHtml;
        if (btnDelConfirmExec) btnDelConfirmExec.textContent = execLabel;
        if (deleteModalOptions) deleteModalOptions.style.display = 'none';
        if (deleteModalConfirmStep) deleteModalConfirmStep.style.display = 'flex';
        if (deleteModalStatus) deleteModalStatus.style.display = 'none';
    }

    async function executeModelDeleteAction(mode) {
        if (!deleteModalContext || deleteModalBusy) return;
        const { modelId, displayName, isOnline } = deleteModalContext;
        deleteModalBusy = true;

        const setModalStatus = (html) => {
            if (deleteModalStatus) {
                deleteModalStatus.innerHTML = html;
                deleteModalStatus.style.display = 'block';
            }
        };
        if (btnDelConfirmExec) btnDelConfirmExec.disabled = true;
        if (btnDelConfirmBack) btnDelConfirmBack.disabled = true;
        if (btnDelOptCancel) btnDelOptCancel.disabled = true;

        const actionLabel = mode === 'benchmarks'
            ? 'Deleting benchmark data'
            : mode === 'model_only'
                ? (isOnline ? 'Removing online model' : 'Deleting local model from disk')
                : (isOnline ? 'Removing online model & benchmark data' : 'Deleting local model & benchmark data');
        setModalStatus(`<span style="color:var(--color-secondary);">⏳ ${escapeHtml(actionLabel)} for <strong>${escapeHtml(displayName)}</strong>...</span>`);
        if (!isOnline && mode !== 'benchmarks' && modelSwitcherStatus) {
            modelSwitcherStatus.innerHTML = `<span style="color:var(--color-secondary);">Deleting ${escapeHtml(displayName)}...</span>`;
        }

        try {
            let res;
            let data;
            if (isOnline) {
                res = await fetch('/api/online/models/remove', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model: modelId,
                        remove_model: mode === 'model_only' || mode === 'both',
                        remove_benchmarks: mode === 'benchmarks' || mode === 'both',
                    }),
                });
                data = await res.json();
            } else if (mode === 'benchmarks') {
                res = await fetch(`/api/benchmarks/model/${encodeURIComponent(modelId)}`, {
                    method: 'DELETE',
                });
                data = await res.json();
            } else {
                res = await fetch('/api/models/delete', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model: modelId,
                        remove_benchmarks: mode === 'both',
                    }),
                });
                data = await res.json();
            }

            const ok = res.ok && (!isOnline || data.success !== false);
            if (ok) {
                let msg = '';
                if (mode === 'benchmarks') {
                    const prunedCount = Number((data.benchmark_results_removed || data).snapshots_pruned || 0);
                    msg = `Benchmark data deleted for "${displayName}" (${prunedCount} snapshot(s) updated); model kept.`;
                } else if (mode === 'model_only') {
                    msg = isOnline
                        ? `Removed online model "${displayName}" from selection; benchmark history kept.`
                        : `Deleted local model "${displayName}" from disk; benchmark history kept.`;
                } else {
                    msg = isOnline
                        ? `Removed online model "${displayName}" and deleted its benchmark data.`
                        : `Deleted local model "${displayName}" and all saved benchmark data.`;
                }

                if (!isOnline && mode !== 'benchmarks') {
                    if (currentModelName === modelId) currentModelName = null;
                    if (modelSwitcherStatus) {
                        modelSwitcherStatus.innerHTML = `<span style="color:var(--color-success);">✅ ${escapeHtml(msg)}</span>`;
                    }
                }
                logToTerminal(msg, 'success');
                showToast(msg, 'success');

                deleteModalBusy = false;
                closeDeleteModelModal();

                await loadModels();
                if (mode === 'benchmarks' || mode === 'both') {
                    if (typeof loadHistory === 'function') await loadHistory();
                    if (typeof loadTestBrowser === 'function') loadTestBrowser();
                }
                if (typeof loadRoutingMatrix === 'function') loadRoutingMatrix();
            } else {
                const errText = (data && data.error) || 'Delete request failed';
                setModalStatus(`<span style="color:var(--color-danger);">❌ ${escapeHtml(errText)}</span>`);
                if (!isOnline && mode !== 'benchmarks' && modelSwitcherStatus) {
                    modelSwitcherStatus.innerHTML = `<span style="color:var(--color-danger);">❌ ${escapeHtml(errText)}</span>`;
                }
                logToTerminal(`Delete failed for "${displayName}": ${errText}`, 'error');
                showToast(`Delete failed: ${errText}`, 'error');
            }
        } catch (err) {
            setModalStatus(`<span style="color:var(--color-danger);">❌ ${escapeHtml(err.message)}</span>`);
            logToTerminal(`Delete error for "${displayName}": ${err.message}`, 'error');
            showToast(`Delete error: ${err.message}`, 'error');
        } finally {
            deleteModalBusy = false;
            if (btnDelConfirmExec) btnDelConfirmExec.disabled = false;
            if (btnDelConfirmBack) btnDelConfirmBack.disabled = false;
            if (btnDelOptCancel) btnDelOptCancel.disabled = false;
        }
    }

    if (deleteModelModalClose) deleteModelModalClose.addEventListener('click', closeDeleteModelModal);
    if (btnDelOptCancel) btnDelOptCancel.addEventListener('click', closeDeleteModelModal);
    if (deleteModelModal) {
        deleteModelModal.addEventListener('click', (e) => {
            if (e.target === deleteModelModal) closeDeleteModelModal();
        });
    }
    if (btnDelOptBenchmarks) btnDelOptBenchmarks.addEventListener('click', () => promptDeleteModalConfirm('benchmarks'));
    if (btnDelOptModelOnly) btnDelOptModelOnly.addEventListener('click', () => promptDeleteModalConfirm('model_only'));
    if (btnDelOptBoth) btnDelOptBoth.addEventListener('click', () => promptDeleteModalConfirm('both'));
    if (btnDelConfirmBack) btnDelConfirmBack.addEventListener('click', showDeleteModalOptionsStep);
    if (btnDelConfirmExec) {
        btnDelConfirmExec.addEventListener('click', () => {
            if (deleteModalPendingMode) executeModelDeleteAction(deleteModalPendingMode);
        });
    }
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && deleteModelModal && deleteModelModal.classList.contains('open')) {
            closeDeleteModelModal();
        }
    });

    /**
     * Bulk-remove all saved benchmark results for a model that is NOT being
     * deleted from disk. The model itself stays (manifest, blobs, router link);
     * only its benchmark history (per-model result files + merged latest
     * snapshot entry + tracker record) is purged, so it reverts to "new" in
     * the tracking UI and can be re-benchmarked later.
     */
    async function deleteModelBenchmarks(modelId, displayName) {
        if (!modelId) {
            showToast("Please select a model to clear.", 'error');
            return;
        }
        if (!confirm(`Delete all saved benchmark results for "${displayName}"?\n\nThe model itself is kept on disk - only its benchmark history is removed. This action cannot be undone.`)) {
            return;
        }

        try {
            const res = await fetch(`/api/benchmarks/model/${encodeURIComponent(modelId)}`, {
                method: 'DELETE'
            });
            const data = await res.json();

            if (res.ok) {
                const prunedCount = Number(data.snapshots_pruned || 0);
                logToTerminal(`Benchmark history cleared for "${displayName}" (${prunedCount} snapshot(s) updated).`, 'success');
                showToast(`Benchmark history cleared for "${displayName}"`, 'success');
                await loadModels();
                if (typeof loadHistory === 'function') {
                    await loadHistory();
                }
                if (typeof loadTestBrowser === 'function') {
                    loadTestBrowser();
                }
                if (typeof loadRoutingMatrix === 'function') {
                    await loadRoutingMatrix();
                }
            } else {
                logToTerminal(`Failed to clear benchmarks for "${displayName}": ${data.error || 'Unknown error'}`, 'error');
                showToast(`Failed to clear benchmarks: ${data.error || 'Unknown error'}`, 'error');
            }
        } catch (err) {
            logToTerminal(`Benchmark clear error: ${err.message}`, 'error');
            showToast(`Benchmark clear error: ${err.message}`, 'error');
        }
    }

    async function removeOnlineModel(modelId, displayName, hasBenchmarks) {
        if (!modelId) {
            showToast("Please select an online model to remove.", 'error');
            return;
        }
        // One question, both jobs. Deleting only half of it is what left a dead model in
        // the list: the selection entry went but the results stayed, so it came back as a
        // "previously benchmarked" row, or the results stayed and nothing could run them.
        if (!confirm(`Delete online model "${displayName}" and its benchmark results?\n\nThe model leaves your selection and its saved benchmark history is deleted. This cannot be undone.`)) {
            return;
        }
        const removeModelEntry = true;
        const removeBenchmarks = true;

        try {
            const res = await fetch('/api/online/models/remove', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ model: modelId, remove_model: removeModelEntry, remove_benchmarks: removeBenchmarks })
            });
            const data = await res.json();

            if (res.ok && data.success) {
                const parts = [];
                parts.push(data.model_removed ? 'removed from selection' : 'was not in selection');
                parts.push('benchmark history deleted');
                logToTerminal(`Online model "${displayName}": ${parts.join(' + ')}.`, 'success');
                showToast(`"${displayName}": ${parts.join(' + ')}.`, 'success');

                await loadModels();
                if (typeof loadHistory === 'function') {
                    await loadHistory();
                }
                if (typeof loadTestBrowser === 'function') {
                    loadTestBrowser();
                }
                if (typeof loadRoutingMatrix === 'function') {
                    loadRoutingMatrix();
                }
            } else {
                logToTerminal(`Failed to remove online model "${displayName}": ${data.error || 'Unknown error'}`, 'error');
                showToast(`Failed to remove online model: ${data.error || 'Unknown error'}`, 'error');
            }
        } catch (err) {
            logToTerminal(`Online model remove error: ${err.message}`, 'error');
            showToast(`Online model remove error: ${err.message}`, 'error');
        }
    }

    // TELEMETRY AND AUTO-TUNING INTEGRATION
    async function updateTelemetryAndRecommendations(modelName) {
        if (!modelName || modelName === 'None') {
            const modelBadge = document.getElementById('optimization-model-badge');
            if (modelBadge) modelBadge.textContent = 'None';
            const suggestionsEl = document.getElementById('optimization-suggestions');
            if (suggestionsEl) suggestionsEl.textContent = 'No active model running. Load a model to inspect telemetry recommendations.';
            const applyBtn = document.getElementById('btn-apply-optimizations');
            if (applyBtn) applyBtn.classList.add('d-none');
            const badge = document.getElementById('optimization-status-badge');
            if (badge) {
                badge.className = 'badge badge-secondary';
                badge.textContent = 'Idle';
            }
            
            if (memoryCreepChart) {
                memoryCreepChart.data.labels = [];
                memoryCreepChart.data.datasets[0].data = [];
                memoryCreepChart.data.datasets[1].data = [];
                memoryCreepChart.update();
            }
            return;
        }
        
        try {
            const strategy = document.getElementById('tuning-strategy-select')?.value || 'performance';
            
            // 1. Fetch History
            const histRes = await fetch(`/api/telemetry/history?model=${encodeURIComponent(modelName)}&limit=50`);
            const histData = await histRes.json();
            
            if (histData.history && histData.history.length > 0) {
                const timestamps = histData.history.map(p => {
                    const t = new Date(p.timestamp);
                    return t.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
                });
                const ramData = histData.history.map(p => p.system.ram_used_pct);
                const vramData = histData.history.map(p => {
                    const gpus = p.gpus || [];
                    return gpus.length > 0 ? gpus[0].vram_used_pct : 0;
                });
                
                if (memoryCreepChart) {
                    memoryCreepChart.data.labels = timestamps;
                    memoryCreepChart.data.datasets[0].data = ramData;
                    memoryCreepChart.data.datasets[1].data = vramData;
                    memoryCreepChart.update();
                }
            } else {
                if (memoryCreepChart) {
                    memoryCreepChart.data.labels = [];
                    memoryCreepChart.data.datasets[0].data = [];
                    memoryCreepChart.data.datasets[1].data = [];
                    memoryCreepChart.update();
                }
            }
            
            // 2. Fetch Recommendations
            const recRes = await fetch(`/api/telemetry/recommendations?model=${encodeURIComponent(modelName)}&strategy=${strategy}`);
            const recData = await recRes.json();
            
            const modelBadge = document.getElementById('optimization-model-badge');
            const statusBadge = document.getElementById('optimization-status-badge');
            const suggestionsEl = document.getElementById('optimization-suggestions');
            const applyBtn = document.getElementById('btn-apply-optimizations');
            
            if (modelBadge) modelBadge.textContent = truncateModelName(modelName);
            
            if (recData.status === 'insufficient_data') {
                if (statusBadge) {
                    statusBadge.className = 'badge badge-warning';
                    statusBadge.textContent = 'Collecting Data';
                }
                if (suggestionsEl) suggestionsEl.textContent = recData.explanation || 'Collecting telemetry... waiting for more data points.';
                if (applyBtn) applyBtn.classList.add('d-none');
                currentRecommendations = null;
            } else {
                currentRecommendations = recData.recommendations || {};
                
                // Status badge
                if (statusBadge) {
                    if (recData.status === 'critical') {
                        statusBadge.className = 'badge badge-danger';
                        statusBadge.textContent = 'Critical (OOM Risk)';
                    } else if (recData.status === 'warning') {
                        statusBadge.className = 'badge badge-warning';
                        statusBadge.textContent = 'Warning (High Usage)';
                    } else {
                        statusBadge.className = 'badge badge-success';
                        statusBadge.textContent = 'Optimal';
                    }
                }
                
                // Suggestions description
                if (suggestionsEl) {
                    if (recData.detected_issues && recData.detected_issues.length > 0 && Object.keys(currentRecommendations).length > 0) {
                        let html = `<strong style="color:white; display:block; margin-bottom:0.25rem;">Detected Issues:</strong>`;
                        html += `<ul style="margin: 0 0 0.5rem 1rem; padding: 0;">`;
                        recData.detected_issues.forEach(issue => {
                            html += `<li>${issue}</li>`;
                        });
                        html += `</ul>`;
                        html += `<strong style="color:white; display:block; margin-bottom:0.25rem;">Actions:</strong><br>`;
                        html += recData.explanation;
                        suggestionsEl.innerHTML = html;
                    } else {
                        suggestionsEl.textContent = recData.explanation || 'System resource usage is within safe operating margins.';
                    }
                }
                
                // Show/hide apply button
                if (applyBtn) {
                    if (Object.keys(currentRecommendations).length > 0) {
                        applyBtn.classList.remove('d-none');
                    } else {
                        applyBtn.classList.add('d-none');
                    }
                }
            }
        } catch (err) {
            console.error("Error updating telemetry/recommendations:", err);
        }
    }

    async function applyTuningOptimizations() {
        const activeModelName = currentModelName;
        if (!activeModelName) {
            showToast("No active model loaded.", "error");
            return;
        }
        
        if (!currentRecommendations || Object.keys(currentRecommendations).length === 0) {
            showToast("No recommendations to apply.", "warning");
            return;
        }
        
        try {
            const res = await fetch('/api/telemetry/recommendations/apply', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model: activeModelName,
                    recommendations: currentRecommendations
                })
            });
            const data = await res.json();
            if (res.ok) {
                showToast(data.message || "Tuning configurations applied successfully!", "success");
                updateTelemetryAndRecommendations(activeModelName);
            } else {
                showToast(data.error || "Failed to apply configurations.", "error");
            }
        } catch (err) {
            console.error("Error applying tuning configurations:", err);
            showToast("Failed to apply configurations.", "error");
        }
    }

    // CAPABILITY ROUTING MATRIX INTEGRATION
    async function loadRoutingMatrix() {
        try {
            // 1. Fetch available models
            const modelsRes = await fetch('/api/models');
            const modelsData = await modelsRes.json();
            availableModels = modelsData.models || [];
            
            // 2. Fetch routing matrix mappings
            const matrixRes = await fetch('/api/routing/matrix');
            const matrixData = await matrixRes.json();
            
            renderRoutingMatrix(matrixData);
        } catch (err) {
            console.error("Error loading routing matrix:", err);
        }
    }
    
    function renderRoutingMatrix(matrix) {
        const tbody = document.getElementById('routing-matrix-body');
        if (!tbody) return;
        tbody.innerHTML = '';

        const entries = Object.entries(matrix || {});
        if (entries.length === 0) {
            const tr = document.createElement('tr');
            tr.innerHTML = `<td colspan="7" style="text-align:center; color:var(--text-muted); font-size:0.8rem; padding:1.5rem;">No routing matrix configured. Load models and save to populate.</td>`;
            tbody.appendChild(tr);
            return;
        }
        
        entries.forEach(([taskKey, config]) => {
            const tr = document.createElement('tr');
            
            // Task Key
            const tdTask = document.createElement('td');
            tdTask.style.fontWeight = 'bold';
            tdTask.style.color = 'white';
            tdTask.textContent = taskKey.split('_').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
            
            // Description
            const tdDesc = document.createElement('td');
            tdDesc.style.fontSize = '0.7rem';
            tdDesc.style.color = 'var(--text-muted)';
            tdDesc.textContent = config.description || '';
            
            // Model selector
            const tdModel = document.createElement('td');
            const select = document.createElement('select');
            select.className = 'routing-model-select';
            select.dataset.task = taskKey;
            select.style.cssText = 'background:#0f172a; color:white; border:1px solid var(--border-color); padding:0.3rem; border-radius:6px; font-size:0.75rem; width:100%;';
            
            availableModels.forEach(m => {
                const opt = document.createElement('option');
                opt.value = m;
                opt.textContent = truncateModelName(m);
                if (m === config.model) {
                    opt.selected = true;
                }
                select.appendChild(opt);
            });
            tdModel.appendChild(select);
            
            // Min TPS
            const tdMinTps = document.createElement('td');
            const inputTps = document.createElement('input');
            inputTps.type = 'number';
            inputTps.step = '0.1';
            inputTps.min = '0';
            inputTps.className = 'routing-tps-input';
            inputTps.dataset.task = taskKey;
            inputTps.value = config.min_tps || 0;
            inputTps.style.cssText = 'background:#0f172a; color:white; border:1px solid var(--border-color); padding:0.3rem; border-radius:6px; font-size:0.75rem; width:60px; text-align:center;';
            tdMinTps.appendChild(inputTps);
            
            // Max TTFT
            const tdMaxTtft = document.createElement('td');
            const inputTtft = document.createElement('input');
            inputTtft.type = 'number';
            inputTtft.min = '0';
            inputTtft.className = 'routing-ttft-input';
            inputTtft.dataset.task = taskKey;
            inputTtft.value = config.max_ttft_ms || 0;
            inputTtft.style.cssText = 'background:#0f172a; color:white; border:1px solid var(--border-color); padding:0.3rem; border-radius:6px; font-size:0.75rem; width:70px; text-align:center;';
            tdMaxTtft.appendChild(inputTtft);
            
            // Reasoning Required
            const tdReasoning = document.createElement('td');
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.className = 'routing-reasoning-checkbox';
            checkbox.dataset.task = taskKey;
            checkbox.checked = !!config.reasoning_required;
            checkbox.style.cssText = 'width: 16px; height: 16px; cursor: pointer;';
            tdReasoning.style.textAlign = 'center';
            tdReasoning.appendChild(checkbox);
            
            // Live Status
            const tdStatus = document.createElement('td');
            tdStatus.style.fontSize = '0.7rem';
            tdStatus.id = `routing-status-${taskKey}`;
            tdStatus.textContent = 'Checking benchmarks...';
            
            tr.appendChild(tdTask);
            tr.appendChild(tdDesc);
            tr.appendChild(tdModel);
            tr.appendChild(tdMinTps);
            tr.appendChild(tdMaxTtft);
            tr.appendChild(tdReasoning);
            tr.appendChild(tdStatus);
            tbody.appendChild(tr);
            
            updateRoutingStatus(taskKey, config.model);
            
            // Re-fetch status when target model changes
            select.addEventListener('change', () => {
                updateRoutingStatus(taskKey, select.value);
            });
        });
    }
    
    async function updateRoutingStatus(taskKey, modelName) {
        const td = document.getElementById(`routing-status-${taskKey}`);
        if (!td) return;
        if (!modelName) {
            td.innerHTML = `<span style="color:var(--text-muted);">No model selected</span>`;
            return;
        }
        
        try {
            const res = await fetch(`/api/telemetry/recommendations?model=${encodeURIComponent(modelName)}`);
            const data = await res.json();
            
            if (data.baseline_comparison && data.baseline_comparison.baseline_tps) {
                const tps = data.baseline_comparison.baseline_tps;
                const ttft = data.baseline_comparison.baseline_ttft_ms;
                td.innerHTML = `<span style="color:#10b981; font-weight:600;">⚡ Bench: ${tps} TPS</span><br><span style="color:#fbbf24; font-weight:600;">🕒 TTFT: ${ttft}ms</span>`;
            } else {
                td.innerHTML = `<span style="color:var(--text-muted);">No benchmark baseline</span>`;
            }
        } catch (err) {
            td.innerHTML = `<span style="color:var(--color-danger);">Error</span>`;
        }
    }
    
    async function saveRoutingMatrix() {
        const matrix = {};
        const rows = document.querySelectorAll('#routing-matrix-body tr');
        
        rows.forEach(tr => {
            const select = tr.querySelector('.routing-model-select');
            const inputTps = tr.querySelector('.routing-tps-input');
            const inputTtft = tr.querySelector('.routing-ttft-input');
            const checkbox = tr.querySelector('.routing-reasoning-checkbox');
            
            if (select) {
                const taskKey = select.dataset.task;
                const description = tr.cells[1].textContent;
                
                matrix[taskKey] = {
                    model: select.value,
                    description: description,
                    min_tps: parseFloat(inputTps.value) || 0,
                    max_ttft_ms: parseInt(inputTtft.value) || 0,
                    reasoning_required: checkbox.checked
                };
            }
        });
        
        try {
            const res = await fetch('/api/routing/matrix', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(matrix)
            });
            const data = await res.json();
            if (res.ok) {
                showToast("Routing matrix updated successfully!", "success");
                loadRoutingMatrix();
            } else {
                showToast(data.error || "Failed to update routing matrix.", "error");
            }
        } catch (err) {
            console.error("Error saving routing matrix:", err);
            showToast("Failed to save routing matrix.", "error");
        }
    }

    function populateModelSwitcher(models) {
        if (!modelSwitcherSelect) return;
        
        modelSwitcherSelect.innerHTML = '';
        
        if (!models || models.length === 0) {
            const option = document.createElement('option');
            option.value = '';
            option.textContent = 'No models available';
            modelSwitcherSelect.appendChild(option);
            return;
        }
        
        models.forEach(model => {
            const option = document.createElement('option');
            option.value = model;
            option.textContent = model;
            modelSwitcherSelect.appendChild(option);
        });
    }
    
    if (btnSwitchModel) {
        btnSwitchModel.addEventListener('click', () => {
            const selectedModel = modelSwitcherSelect?.value;
            switchToModel(selectedModel);
        });
    }
    
    if (btnUnloadCurrent) {
        btnUnloadCurrent.addEventListener('click', unloadCurrentModel);
    }
    
    const btnClearVram = document.getElementById('btn-clear-vram');
    if (btnClearVram) {
        btnClearVram.addEventListener('click', clearVram);
    }

    const btnDeleteModel = document.getElementById('btn-delete-model');
    if (btnDeleteModel) {
        btnDeleteModel.addEventListener('click', () => {
            const selectedModel = modelSwitcherSelect?.value;
            if (!selectedModel) {
                showToast("Please select a model to delete.", 'error');
                return;
            }
            const normModel = (n) => String(n || '').trim().replace(/--/g, ':').replace(/:latest$/, '');
            const targetNorm = normModel(selectedModel);
            const sidebarTrackedBench = Array.from(document.querySelectorAll('#model-checkboxes .checkbox-item[data-status="benchmarked"] input[type="checkbox"]'))
                .some(inp => normModel(inp.value) === targetNorm);
            openDeleteModelModal({
                modelId: selectedModel,
                displayName: selectedModel,
                isOnline: isOnlineModelName(selectedModel),
                hasBenchmarks: sidebarTrackedBench,
                benchmarkCount: 0,
            });
        });
    }

    const tuningStrategySelect = document.getElementById('tuning-strategy-select');
    if (tuningStrategySelect) {
        tuningStrategySelect.addEventListener('change', () => {
            const activeModelName = currentModelName;
            if (activeModelName) {
                updateTelemetryAndRecommendations(activeModelName);
            }
        });
    }
    
    const btnApplyOptimizations = document.getElementById('btn-apply-optimizations');
    if (btnApplyOptimizations) {
        btnApplyOptimizations.addEventListener('click', applyTuningOptimizations);
    }

    // RESOURCE ANALYSIS
    // Declared out here, not inside analyzeAllModels: the delegated listener
    // below is a statement of THIS closure, so a name declared in the nested
    // function is not in its scope. Declaring it inside threw
    // "resultsEl is not defined" at DOMContentLoaded, which aborted the rest
    // of the handler - no model list, no proxy monitor, no tabs.
    const resultsEl = document.getElementById('resource-analysis-results');

    async function analyzeAllModels() {
        const btn = document.getElementById('btn-analyze-all');
        const strategy = document.getElementById('analysis-strategy-select')?.value || 'performance';

        if (!btn || !resultsEl) return;
        btn.disabled = true;
        btn.textContent = 'Analyzing...';
        resultsEl.innerHTML = `<div style="text-align:center;padding:2rem;color:var(--text-muted);">⏳ Running resource analysis across all models...</div>`;

        try {
            const res = await fetch(`/api/analyze/all?strategy=${strategy}`);
            const data = await res.json();

            if (data.error) {
                resultsEl.innerHTML = `<div style="color:var(--color-danger);padding:1rem;">❌ ${data.error}</div>`;
                return;
            }

            const { results, models_analyzed, models_skipped } = data;

            if (!results || results.length === 0) {
                resultsEl.innerHTML = `<div style="text-align:center;padding:2rem;color:var(--text-muted);">No telemetry data found. Ensure models have been run with telemetry active.</div>`;
                return;
            }

            const statusColors = { ok: 'var(--color-success)', warning: 'var(--color-warning)', critical: 'var(--color-danger)' };
            const statusIcons = { ok: '✅', warning: '⚠️', critical: '🔴' };

            let html = `<div style="margin-bottom:0.75rem;font-size:0.7rem;color:var(--text-muted);">Analyzed <strong style="color:var(--text-primary)">${models_analyzed}</strong> models. Skipped: ${models_skipped.join(', ') || 'none'}.</div>`;

            results.forEach(r => {
                const statusColor = statusColors[r.status] || 'var(--text-muted)';
                const statusIcon = statusIcons[r.status] || '✅';
                const hasRecs = r.recommendations && Object.keys(r.recommendations).length > 0;
                const vram = r.vram_summary;
                const ram = r.ram_summary;

                // VRAM bar
                const vramPct = Math.min(100, vram.max_pct || 0);
                const vramBarColor = vramPct > 85 ? 'var(--color-danger)' : vramPct > 60 ? 'var(--color-warning)' : 'var(--color-success)';

                html += `
                <div style="border:1px solid var(--border-color);border-radius:8px;padding:0.75rem;margin-bottom:0.75rem;background:rgba(255,255,255,0.02);">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                        <span style="font-weight:600;color:var(--text-primary);font-family:monospace;font-size:0.78rem;">${r.model_alias}</span>
                        <span style="color:${statusColor};font-size:0.7rem;">${statusIcon} ${r.status.toUpperCase()}</span>
                    </div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.4rem;margin-bottom:0.5rem;font-size:0.68rem;">
                        <div>
                            <div style="color:var(--text-muted);margin-bottom:2px;">VRAM: ${vram.used_mb}MB / ${vram.total_mb}MB (${vramPct}%)</div>
                            <div style="background:var(--border-color);border-radius:4px;height:6px;overflow:hidden;">
                                <div style="width:${vramPct}%;height:100%;background:${vramBarColor};border-radius:4px;transition:width 0.3s;"></div>
                            </div>
                        </div>
                        <div>
                            <div style="color:var(--text-muted);margin-bottom:2px;">RAM Peak: ${ram.max_pct}% &nbsp;|&nbsp; GPU Util: ${r.gpu_util_pct?.max || 0}%</div>
                            <div style="color:var(--text-muted);">VRAM Headroom: <strong style="color:var(--text-primary)">${vram.headroom_mb}MB free</strong></div>
                        </div>
                    </div>
                    ${r.detected_issues && r.detected_issues[0] !== 'No resource utilization issues detected.' ? `
                    <div style="color:${statusColor};font-size:0.68rem;margin-bottom:0.4rem;">⚠ ${r.detected_issues[0]}</div>` : ''}
                    ${hasRecs ? `
                    <div style="background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);border-radius:6px;padding:0.5rem;margin-top:0.4rem;">
                        <div style="color:var(--color-primary);font-weight:600;font-size:0.68rem;margin-bottom:0.3rem;">💡 Suggested Settings:</div>
                        <div style="font-family:monospace;font-size:0.67rem;color:var(--text-secondary);margin-bottom:0.4rem;">${Object.entries(r.recommendations).map(([k,v]) => `${k} = ${v}`).join(' &nbsp;|&nbsp; ')}</div>
                        <div style="font-size:0.67rem;color:var(--text-muted);margin-bottom:0.5rem;line-height:1.4;">${r.explanation}</div>
                        <button class="btn btn-primary js-apply-analysis" style="padding:0.25rem 0.6rem;font-size:0.65rem;margin:0;"
                            data-model="${r.model_alias}"
                            data-recs="${JSON.stringify(r.recommendations).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;')}">
                            Apply to Profile
                        </button>
                    </div>` : `<div style="color:var(--color-success);font-size:0.68rem;">✅ No optimizations needed. Settings are well-configured.</div>`}
                </div>`;
            });

            resultsEl.innerHTML = html;
        } catch (err) {
            resultsEl.innerHTML = `<div style="color:var(--color-danger);padding:1rem;">❌ Analysis failed: ${err.message}</div>`;
        } finally {
            btn.disabled = false;
            btn.textContent = 'Analyze All Models';
        }
    }

    // Delegated so it survives the results list being re-rendered, and so no
    // recommendation value has to survive a round trip through an HTML
    // attribute into an inline handler. `applyAnalysisRec` itself is module
    // scope now (see below) - inside this closure it was unreachable from the
    // old inline onclick and threw ReferenceError on every click.
    //
    // Guarded: an unguarded addEventListener on a getElementById result is a
    // null dereference at load time, and an exception here aborts the whole
    // DOMContentLoaded handler - the tab then renders with no models, no proxy
    // status and no working controls, while the server looks perfectly healthy.
    if (resultsEl) {
        resultsEl.addEventListener('click', ev => {
            const btn = ev.target.closest('.js-apply-analysis');
            if (!btn || !resultsEl.contains(btn)) return;
            let recommendations = {};
            try {
                recommendations = JSON.parse(btn.dataset.recs || '{}');
            } catch (err) {
                showToast(`❌ Could not read the recommendations: ${err.message}`, 'error');
                return;
            }
            applyAnalysisRec(btn.dataset.model, recommendations);
        });
    }

    const btnAnalyzeAll = document.getElementById('btn-analyze-all');
    if (btnAnalyzeAll) {
        btnAnalyzeAll.addEventListener('click', analyzeAllModels);
    }

    // MODEL ERROR LOG
    const ERROR_TYPE_STYLES = {
        context_overflow: { color: '#f97316', label: 'CTX OVERFLOW' },
        oom:              { color: '#ef4444', label: 'OOM' },
        slot_unavailable: { color: '#eab308', label: 'SLOT BUSY' },
        connection_error: { color: '#8b5cf6', label: 'CONN ERROR' },
        inference_error:  { color: '#64748b', label: 'INFERENCE' },
        bad_request:      { color: '#06b6d4', label: 'BAD REQUEST' },
        model_not_found:  { color: '#ec4899', label: 'NOT FOUND' },
        upstream_error:   { color: '#f43f5e', label: 'UPSTREAM' },
    };

    async function loadErrorLog() {
        const listEl = document.getElementById('error-log-list');
        const summaryEl = document.getElementById('error-log-summary');
        const filterType = document.getElementById('error-log-filter-type')?.value || '';
        if (!listEl) return;

        try {
            const params = new URLSearchParams({ limit: 100 });
            if (filterType) params.set('error_type', filterType);
            const res = await fetch(`/api/errors?${params}`);
            const data = await res.json();

            if (data.error) {
                listEl.innerHTML = `<div style="color:var(--color-danger);padding:0.75rem;">⚠ ${data.error}</div>`;
                return;
            }

            const errors = data.errors || [];
            const counts = data.error_type_counts || {};

            // Summary badges
            if (summaryEl) {
                summaryEl.innerHTML = Object.entries(counts).map(([type, cnt]) => {
                    const style = ERROR_TYPE_STYLES[type] || { color: '#64748b', label: type.toUpperCase() };
                    return `<span style="background:${style.color}22;border:1px solid ${style.color}55;color:${style.color};padding:0.15rem 0.5rem;border-radius:4px;font-size:0.65rem;font-weight:600;">${style.label} &times;${cnt}</span>`;
                }).join('') || '<span style="color:var(--text-muted);">No errors</span>';
            }

            if (errors.length === 0) {
                listEl.innerHTML = `<div style="color:var(--text-muted);text-align:center;padding:1.5rem;">No errors recorded${filterType ? ` for type "${filterType}"` : ''}.</div>`;
                return;
            }

            listEl.innerHTML = errors.map(e => {
                const style = ERROR_TYPE_STYLES[e.error_type] || { color: '#64748b', label: (e.error_type || 'unknown').toUpperCase() };
                const ts = e.timestamp || '';
                const model = e.model || 'unknown';
                const msg = (e.message || '').replace(/</g, '&lt;').replace(/>/g, '&gt;');
                const extras = [];
                if (e.n_prompt_tokens) extras.push(`prompt_tokens: ${e.n_prompt_tokens.toLocaleString()}`);
                if (e.n_ctx) extras.push(`ctx_size: ${e.n_ctx.toLocaleString()}`);
                if (e.http_status) extras.push(`HTTP ${e.http_status}`);
                return `
                <div style="display:flex;gap:0.6rem;align-items:flex-start;padding:0.5rem 0;border-bottom:1px solid rgba(255,255,255,0.04);">
                    <span style="background:${style.color}22;border:1px solid ${style.color}55;color:${style.color};padding:0.1rem 0.4rem;border-radius:4px;font-size:0.6rem;font-weight:700;white-space:nowrap;margin-top:1px;">${style.label}</span>
                    <div style="flex:1;min-width:0;">
                        <div style="display:flex;gap:0.5rem;align-items:center;margin-bottom:0.2rem;">
                            <span style="color:var(--text-primary);font-family:monospace;font-size:0.7rem;font-weight:600;">${model}</span>
                            <span style="color:var(--text-muted);font-size:0.62rem;">${ts}</span>
                            ${extras.map(x => `<span style="color:var(--text-muted);font-size:0.62rem;background:rgba(255,255,255,0.05);padding:0 0.3rem;border-radius:3px;">${x}</span>`).join('')}
                        </div>
                        <div style="color:var(--text-secondary);font-size:0.68rem;line-height:1.35;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:100%;" title="${msg}">${msg}</div>
                    </div>
                </div>`;
            }).join('');

        } catch (err) {
            if (listEl) listEl.innerHTML = `<div style="color:var(--color-danger);padding:0.75rem;">Failed to load error log: ${err.message}</div>`;
        }
    }

    // Auto-refresh error log every 30s when on Monitor tab
    let errorLogInterval = null;
    document.addEventListener('tabChanged', (e) => {
        if (e.detail === 'monitor') {
            if (!errorLogInterval) {
                loadErrorLog();
                // Visibility-aware: skip network churn while the page is hidden.
                errorLogInterval = setInterval(() => { if (!document.hidden) loadErrorLog(); }, 30000);
            }
        } else {
            if (errorLogInterval) {
                clearInterval(errorLogInterval);
                errorLogInterval = null;
            }
        }
    });

    const btnRefreshErrors = document.getElementById('btn-refresh-errors');
    if (btnRefreshErrors) btnRefreshErrors.addEventListener('click', loadErrorLog);

    const errorFilterType = document.getElementById('error-log-filter-type');
    if (errorFilterType) errorFilterType.addEventListener('change', loadErrorLog);

    const btnClearErrors = document.getElementById('btn-clear-errors');
    if (btnClearErrors) {
        btnClearErrors.addEventListener('click', async () => {
            try {
                await fetch('/api/errors/clear', { method: 'POST' });
                await loadErrorLog();
                showToast('Error log cleared', 'success');
            } catch (err) {
                showToast(`Failed to clear: ${err.message}`, 'error');
            }
        });
    }

    // Load error log on initial monitor tab view
    loadErrorLog();

    const btnSaveRoutingMatrix = document.getElementById('btn-save-routing-matrix');
    if (btnSaveRoutingMatrix) {
        btnSaveRoutingMatrix.addEventListener('click', saveRoutingMatrix);
    }
    
    // Periodically update current model in switcher (skips while tab hidden)
    setInterval(() => { if (!document.hidden) updateCurrentModel(); }, 5000);

    // MODEL DISCOVERY SEARCH AND PULL INTEGRATION
    const btnOpenSearchModal = document.getElementById('btn-open-search-modal');
    const searchPullOverlay = document.getElementById('search-pull-overlay');
    const searchPullClose = document.getElementById('search-pull-close');
    const modelSearchQuery = document.getElementById('model-search-query');
    const modelSearchSource = document.getElementById('model-search-source');
    const btnRunModelSearch = document.getElementById('btn-run-model-search');
    const searchLoading = document.getElementById('search-loading');
    const searchResultsContainer = document.getElementById('search-results-container');
    const hfFilesContainer = document.getElementById('hf-files-container');
    const hfFilesTitle = document.getElementById('hf-files-title');
    const hfFilesList = document.getElementById('hf-files-list');
    const btnBackToSearch = document.getElementById('btn-back-to-search');
    const pullProgressContainer = document.getElementById('pull-progress-container');
    const pullModelName = document.getElementById('pull-model-name');
    const pullStatusBadge = document.getElementById('pull-status-badge');
    const pullConsoleLog = document.getElementById('pull-console-log');
    const btnPullStop = document.getElementById('btn-pull-stop');
    const btnPullCancel = document.getElementById('btn-pull-cancel');
    const modelSearchType = document.getElementById('model-search-type');
    const searchResultCount = document.getElementById('search-result-count');

    let currentHfRepo = "";

    if (btnOpenSearchModal) {
        btnOpenSearchModal.addEventListener('click', () => {
            if (searchPullOverlay) searchPullOverlay.classList.add('open');
            if (modelSearchQuery) {
                modelSearchQuery.value = '';
                modelSearchQuery.focus();
            }
            if (searchResultsContainer) {
                searchResultsContainer.innerHTML = `<div style="text-align:center; color:var(--text-muted); font-size:0.85rem; padding:2rem;">Search for models above to discover from Ollama Library and Hugging Face.</div>`;
            }
            if (hfFilesContainer) hfFilesContainer.classList.add('d-none');
            if (pullProgressContainer) pullProgressContainer.classList.add('d-none');
            loadActivePulls();
        });
    }

    if (searchPullClose) {
        searchPullClose.addEventListener('click', () => {
            if (searchPullOverlay) searchPullOverlay.classList.remove('open');
        });
    }

    if (searchPullOverlay) {
        searchPullOverlay.addEventListener('click', (e) => {
            if (e.target === searchPullOverlay) {
                searchPullOverlay.classList.remove('open');
            }
        });
    }

    if (btnBackToSearch) {
        btnBackToSearch.addEventListener('click', () => {
            if (hfFilesContainer) hfFilesContainer.classList.add('d-none');
            if (searchResultsContainer) searchResultsContainer.classList.remove('d-none');
        });
    }

    async function executeModelSearch() {
        const query = modelSearchQuery?.value.trim();
        if (!query) {
            showToast("Please enter a search query.", 'error');
            return;
        }

        if (searchLoading) searchLoading.classList.remove('d-none');
        if (searchResultsContainer) searchResultsContainer.innerHTML = '';
        if (hfFilesContainer) hfFilesContainer.classList.add('d-none');
        if (searchResultCount) searchResultCount.textContent = '';

        try {
            const res = await fetch('/api/models/search', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    query: query,
                    source: modelSearchSource?.value || 'all',
                    type: modelSearchType?.value || 'all'
                })
            });

            const data = await res.json();
            if (searchLoading) searchLoading.classList.add('d-none');

            if (!res.ok) {
                if (searchResultsContainer) {
                    searchResultsContainer.innerHTML = `<div style="text-align:center; color:var(--color-danger); padding:1rem;">${data.error || 'Failed to search models'}</div>`;
                }
                return;
            }

            const results = data.results || [];
            if (searchResultCount) searchResultCount.textContent = `${results.length} result${results.length !== 1 ? 's' : ''}`;

            if (results.length === 0) {
                if (searchResultsContainer) {
                    searchResultsContainer.innerHTML = `<div style="text-align:center; color:var(--text-muted); padding:2rem;">No matching models found. Try a different query or type filter.</div>`;
                }
                return;
            }

            if (searchResultsContainer) {
                searchResultsContainer.style.cssText = 'display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 280px), 1fr)); gap: 1rem; padding: 0.25rem; max-height: 350px; overflow-y: auto;';
                searchResultsContainer.innerHTML = '';

                results.forEach(item => {
                    const isSd = item.type === 'stable-diffusion';

                    // Card base - tinted differently for SD vs LLM
                    const card = document.createElement('div');
                    card.style.cssText = isSd
                        ? 'background: rgba(234, 88, 12, 0.07); border: 1px solid rgba(234, 88, 12, 0.18); border-radius: 10px; padding: 1rem; display: flex; flex-direction: column; justify-content: space-between; gap: 0.75rem; transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;'
                        : 'background: rgba(30, 41, 59, 0.45); border: 1px solid rgba(255, 255, 255, 0.07); border-radius: 10px; padding: 1rem; display: flex; flex-direction: column; justify-content: space-between; gap: 0.75rem; transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;';

                    const hoverBorder = isSd ? 'rgba(251, 146, 60, 0.4)' : 'rgba(139, 92, 246, 0.3)';
                    const hoverShadow = isSd
                        ? '0 8px 20px rgba(0,0,0,0.3), 0 0 10px rgba(234,88,12,0.15)'
                        : '0 8px 20px rgba(0,0,0,0.3), 0 0 10px rgba(139,92,246,0.1)';
                    card.addEventListener('mouseenter', () => {
                        card.style.transform = 'translateY(-2px)';
                        card.style.borderColor = hoverBorder;
                        card.style.boxShadow = hoverShadow;
                    });
                    card.addEventListener('mouseleave', () => {
                        card.style.transform = 'none';
                        card.style.borderColor = isSd ? 'rgba(234,88,12,0.18)' : 'rgba(255,255,255,0.07)';
                        card.style.boxShadow = 'none';
                    });

                    // Header: name + badges
                    const header = document.createElement('div');
                    header.style.cssText = 'display: flex; justify-content: space-between; align-items: flex-start; gap: 0.5rem;';

                    const titleWrapper = document.createElement('div');
                    titleWrapper.style.cssText = 'display: flex; flex-direction: column; min-width: 0; flex: 1; gap: 0.25rem;';

                    const nameSpan = document.createElement('span');
                    nameSpan.style.cssText = 'color: white; font-weight: 600; font-size: 0.85rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; display: block;';
                    nameSpan.textContent = item.name;
                    nameSpan.title = item.name;
                    titleWrapper.appendChild(nameSpan);

                    // Type badge (LLM or Stable Diffusion)
                    const typeBadge = document.createElement('span');
                    if (isSd) {
                        typeBadge.style.cssText = 'background: rgba(234,88,12,0.15); color: #fb923c; border: 1px solid rgba(234,88,12,0.3); font-size: 0.6rem; padding: 0.1rem 0.35rem; border-radius: 20px; font-weight: 600; display: inline-flex; align-items: center; gap: 0.2rem; width: fit-content;';
                        typeBadge.innerHTML = '🎨 Stable Diffusion';
                    } else {
                        typeBadge.style.cssText = 'background: rgba(99,102,241,0.12); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.25); font-size: 0.6rem; padding: 0.1rem 0.35rem; border-radius: 20px; font-weight: 600; display: inline-flex; align-items: center; gap: 0.2rem; width: fit-content;';
                        typeBadge.innerHTML = '🤖 Language Model';
                    }
                    titleWrapper.appendChild(typeBadge);

                    // Source badge (Ollama / HF)
                    const sourceBadge = document.createElement('span');
                    sourceBadge.style.cssText = item.source === 'ollama'
                        ? 'background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid rgba(16,185,129,0.25); font-size: 0.65rem; padding: 0.15rem 0.4rem; border-radius: 20px; display: inline-flex; align-items: center; gap: 0.25rem; font-weight: 500; white-space: nowrap;'
                        : 'background: rgba(37,99,235,0.15); color: #60a5fa; border: 1px solid rgba(37,99,235,0.25); font-size: 0.65rem; padding: 0.15rem 0.4rem; border-radius: 20px; display: inline-flex; align-items: center; gap: 0.25rem; font-weight: 500; white-space: nowrap;';
                    sourceBadge.textContent = item.source === 'ollama' ? '🦙 Ollama' : '🤗 HF';

                    header.appendChild(titleWrapper);
                    header.appendChild(sourceBadge);

                    // Body: description + stats pills
                    const body = document.createElement('div');
                    body.style.cssText = 'flex: 1; display: flex; flex-direction: column; gap: 0.4rem;';

                    const descDiv = document.createElement('p');
                    descDiv.style.cssText = 'font-size: 0.75rem; color: var(--text-muted); line-height: 1.45; margin: 0; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;';

                    if (item.source === 'huggingface') {
                        // Author line
                        const author = item.author || 'HF Author';
                        descDiv.textContent = item.description.startsWith('[Direct Match]')
                            ? `⭐ Direct match · by ${author}`
                            : `Repository by ${author}`;

                        const statsWrapper = document.createElement('div');
                        statsWrapper.style.cssText = 'display: flex; flex-wrap: wrap; gap: 0.3rem; margin-top: 0.1rem;';

                        const pillStyle = 'background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.06); padding: 0.1rem 0.3rem; border-radius: 4px; font-size: 0.65rem; color: #94a3b8; display: inline-flex; align-items: center; gap: 0.2rem;';

                        if (item.downloads != null) {
                            const dlPill = document.createElement('span');
                            dlPill.style.cssText = pillStyle;
                            dlPill.innerHTML = `📥 <span style="color:#cbd5e1;font-weight:500;">${Number(item.downloads).toLocaleString()}</span>`;
                            statsWrapper.appendChild(dlPill);
                        }
                        if (item.likes != null) {
                            const likesPill = document.createElement('span');
                            likesPill.style.cssText = pillStyle;
                            likesPill.innerHTML = `❤️ <span style="color:#cbd5e1;font-weight:500;">${Number(item.likes).toLocaleString()}</span>`;
                            statsWrapper.appendChild(likesPill);
                        }
                        if (item.tags && item.tags.length > 0) {
                            item.tags.slice(0, 3).forEach(tag => {
                                const tagPill = document.createElement('span');
                                tagPill.style.cssText = pillStyle + ' max-width:110px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;';
                                tagPill.textContent = `🏷️ ${tag}`;
                                statsWrapper.appendChild(tagPill);
                            });
                        }

                        body.appendChild(descDiv);
                        body.appendChild(statsWrapper);
                    } else {
                        descDiv.textContent = item.description || 'No description provided.';
                        body.appendChild(descDiv);
                    }

                    // Footer: action button
                    const footer = document.createElement('div');
                    footer.style.cssText = 'display: flex; justify-content: flex-end; align-items: center; margin-top: auto; padding-top: 0.5rem; border-top: 1px solid rgba(255,255,255,0.05);';

                    const actionBtn = document.createElement('button');
                    actionBtn.className = 'btn';

                    const sdBtnStyle = 'font-size:0.75rem; padding:0.35rem 0.75rem; background:#c2410c; border-color:#c2410c; color:white; border-radius:6px; font-weight:500; width:100%; text-align:center; display:flex; align-items:center; justify-content:center; gap:0.25rem; cursor:pointer; transition: background 0.2s, transform 0.1s;';
                    const llmOllamaBtnStyle = 'font-size:0.75rem; padding:0.35rem 0.75rem; background:#059669; border-color:#059669; color:white; border-radius:6px; font-weight:500; width:100%; text-align:center; display:flex; align-items:center; justify-content:center; gap:0.25rem; cursor:pointer; transition: background 0.2s, transform 0.1s;';
                    const llmHfBtnStyle = 'font-size:0.75rem; padding:0.35rem 0.75rem; background:#2563eb; border-color:#2563eb; color:white; border-radius:6px; font-weight:500; width:100%; text-align:center; display:flex; align-items:center; justify-content:center; gap:0.25rem; cursor:pointer; transition: background 0.2s, transform 0.1s;';

                    if (item.source === 'ollama') {
                        actionBtn.style.cssText = llmOllamaBtnStyle;
                        actionBtn.innerHTML = '📂 View Available Tags';
                        actionBtn.addEventListener('click', () => showOllamaModelTags(item.name));
                        actionBtn.addEventListener('mouseenter', () => { actionBtn.style.background = '#047857'; actionBtn.style.transform = 'scale(1.01)'; });
                        actionBtn.addEventListener('mouseleave', () => { actionBtn.style.background = '#059669'; actionBtn.style.transform = 'none'; });
                    } else if (isSd) {
                        actionBtn.style.cssText = sdBtnStyle;
                        actionBtn.innerHTML = '🎨 Browse Model Files';
                        actionBtn.addEventListener('click', () => showHfRepoFiles(item.name, 'stable-diffusion'));
                        actionBtn.addEventListener('mouseenter', () => { actionBtn.style.background = '#9a3412'; actionBtn.style.transform = 'scale(1.01)'; });
                        actionBtn.addEventListener('mouseleave', () => { actionBtn.style.background = '#c2410c'; actionBtn.style.transform = 'none'; });
                    } else {
                        actionBtn.style.cssText = llmHfBtnStyle;
                        actionBtn.innerHTML = '📂 View GGUF Files';
                        actionBtn.addEventListener('click', () => showHfRepoFiles(item.name, 'llm'));
                        actionBtn.addEventListener('mouseenter', () => { actionBtn.style.background = '#1d4ed8'; actionBtn.style.transform = 'scale(1.01)'; });
                        actionBtn.addEventListener('mouseleave', () => { actionBtn.style.background = '#2563eb'; actionBtn.style.transform = 'none'; });
                    }

                    footer.appendChild(actionBtn);
                    card.appendChild(header);
                    card.appendChild(body);
                    card.appendChild(footer);
                    searchResultsContainer.appendChild(card);
                });
            }

        } catch (err) {
            if (searchLoading) searchLoading.classList.add('d-none');
            if (searchResultsContainer) {
                searchResultsContainer.innerHTML = `<div style="text-align:center; color:var(--color-danger); padding:1rem;">Search error: ${err.message}</div>`;
            }
        }
    }

    if (btnRunModelSearch) {
        btnRunModelSearch.addEventListener('click', executeModelSearch);
    }
    if (modelSearchQuery) {
        modelSearchQuery.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') executeModelSearch();
        });
    }

    async function showOllamaModelTags(modelName) {
        if (searchResultsContainer) searchResultsContainer.classList.add('d-none');
        if (hfFilesContainer) {
            hfFilesContainer.classList.remove('d-none');
        }
        if (hfFilesTitle) {
            hfFilesTitle.textContent = `Model Tags: ${modelName}`;
        }
        if (hfFilesList) {
            hfFilesList.innerHTML = `<div style="text-align:center; padding:1.5rem; color:var(--text-muted);"><div class="loader" style="width:20px; height:20px; border-width:2px; display:inline-block;"></div><br>Fetching tags from Ollama Registry...</div>`;
        }

        try {
            const res = await fetch(`/api/models/ollama/tags?model=${encodeURIComponent(modelName)}`);
            const data = await res.json();

            if (!res.ok) {
                if (hfFilesList) {
                    hfFilesList.innerHTML = `<div style="text-align:center; color:var(--color-danger); padding:1rem;">${data.error || 'Failed to list tags'}</div>`;
                }
                return;
            }

            const tags = data.tags || [];
            if (tags.length === 0) {
                if (hfFilesList) {
                    hfFilesList.innerHTML = `<div style="text-align:center; color:var(--text-muted); padding:1rem;">No tags found for this model.</div>`;
                }
                return;
            }

            if (hfFilesList) {
                hfFilesList.style.cssText = 'display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 280px), 1fr)); gap: 0.75rem; padding: 0.25rem; max-height: 250px; overflow-y: auto;';
                hfFilesList.innerHTML = '';
                tags.forEach(entry => {
                    // Backend returns enriched objects {tag, size, size_bytes};
                    // tolerate plain strings from older responses/caches.
                    const tagName = typeof entry === 'string' ? entry : (entry.tag || '');
                    const sizeLabel = typeof entry === 'object' && entry ? entry.size : null;

                    const card = document.createElement('div');
                    card.style.cssText = 'background: rgba(30, 41, 59, 0.45); border: 1px solid rgba(255, 255, 255, 0.07); border-radius: 8px; padding: 0.75rem; display: flex; flex-direction: column; gap: 0.5rem; transition: border-color 0.2s, transform 0.2s;';
                    
                    const top = document.createElement('div');
                    top.style.cssText = 'display:flex; justify-content:space-between; align-items:center; gap:0.5rem;';
                    
                    const nameSpan = document.createElement('span');
                    nameSpan.style.cssText = 'color: white; font-size: 0.75rem; font-family: monospace; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex: 1;';
                    nameSpan.textContent = `${modelName}:${tagName}`;
                    nameSpan.title = `${modelName}:${tagName}`;
                    
                    const badgesDiv = document.createElement('div');
                    badgesDiv.style.cssText = 'display:flex; gap:0.25rem; align-items:center; flex-shrink:0;';
                    
                    const tagSpan = document.createElement('span');
                    tagSpan.style.cssText = 'font-size: 0.65rem; color: #10b981; background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.2); padding: 0.1rem 0.35rem; border-radius: 4px; font-weight: 500;';
                    tagSpan.textContent = tagName;
                    badgesDiv.appendChild(tagSpan);
                    
                    // Download size badge (from registry manifest blob sum)
                    if (sizeLabel) {
                        const sizeSpan = document.createElement('span');
                        sizeSpan.style.cssText = 'font-size: 0.65rem; color: #94a3b8; background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.06); padding: 0.1rem 0.35rem; border-radius: 4px; font-weight: 500;';
                        sizeSpan.textContent = sizeLabel;
                        sizeSpan.title = 'Download size (all layer blobs)';
                        badgesDiv.appendChild(sizeSpan);
                    }
                    
                    top.appendChild(nameSpan);
                    top.appendChild(badgesDiv);
                    
                    const footer = document.createElement('div');
                    footer.style.cssText = 'display:flex; justify-content:flex-end; border-top: 1px solid rgba(255, 255, 255, 0.04); padding-top: 0.4rem; margin-top: auto;';
                    
                    const pullBtn = document.createElement('button');
                    pullBtn.className = 'btn btn-primary';
                    pullBtn.style.cssText = 'font-size: 0.7rem; padding: 0.3rem 0.65rem; background: #059669; border-color: #059669; color: white; border-radius: 4px; display: inline-flex; align-items: center; gap: 0.25rem; font-weight: 500; cursor: pointer; transition: background 0.2s, transform 0.1s; width: 100%; justify-content: center;';
                    pullBtn.innerHTML = sizeLabel ? `📥 Pull Model (${sizeLabel})` : '📥 Pull Model Variant';
                    
                    pullBtn.addEventListener('mouseenter', () => {
                        pullBtn.style.transform = 'scale(1.01)';
                        pullBtn.style.background = '#047857';
                    });
                    pullBtn.addEventListener('mouseleave', () => {
                        pullBtn.style.transform = 'none';
                        pullBtn.style.background = '#059669';
                    });
                    
                    pullBtn.addEventListener('click', () => {
                        pullModel(`${modelName}:${tagName}`, 'ollama');
                    });
                    
                    footer.appendChild(pullBtn);
                    card.appendChild(top);
                    card.appendChild(footer);
                    hfFilesList.appendChild(card);
                });
            }

        } catch (err) {
            if (hfFilesList) {
                hfFilesList.innerHTML = `<div style="text-align:center; color:var(--color-danger); padding:1rem;">Error listing tags: ${err.message}</div>`;
            }
        }
    }

    async function showHfRepoFiles(repoName, hintType = 'llm') {
        currentHfRepo = repoName;
        if (searchResultsContainer) searchResultsContainer.classList.add('d-none');
        if (hfFilesContainer) hfFilesContainer.classList.remove('d-none');
        if (hfFilesTitle) {
            const typeLabel = hintType === 'stable-diffusion' ? '🎨 Stable Diffusion' : '🤖 GGUF';
            hfFilesTitle.textContent = `Repository: ${repoName}`;
            hfFilesTitle.title = `Type: ${typeLabel}`;
        }
        if (hfFilesList) {
            hfFilesList.innerHTML = `<div style="text-align:center; padding:1.5rem; color:var(--text-muted);"><div class="loader" style="width:20px; height:20px; border-width:2px; display:inline-block;"></div><br>Fetching files from Hugging Face...</div>`;
        }

        try {
            const res = await fetch(`/api/models/huggingface/files?repo=${encodeURIComponent(repoName)}`);
            const data = await res.json();

            if (!res.ok) {
                if (hfFilesList) {
                    hfFilesList.innerHTML = `<div style="text-align:center; color:var(--color-danger); padding:1rem;">${data.error || 'Failed to list files'}</div>`;
                }
                return;
            }

            const files = data.files || [];
            const repoType = data.repo_type || hintType;  // authoritative type from backend
            const isSDRepo = repoType === 'stable-diffusion';

            // Update title with confirmed type
            if (hfFilesTitle) {
                const typeBadgeHtml = isSDRepo
                    ? '<span style="font-size:0.65rem; background:rgba(234,88,12,0.15); color:#fb923c; border:1px solid rgba(234,88,12,0.3); padding:0.1rem 0.35rem; border-radius:20px; font-weight:600; margin-left:0.5rem;">🎨 Stable Diffusion</span>'
                    : '<span style="font-size:0.65rem; background:rgba(99,102,241,0.12); color:#a5b4fc; border:1px solid rgba(99,102,241,0.25); padding:0.1rem 0.35rem; border-radius:20px; font-weight:600; margin-left:0.5rem;">🤖 Language Model</span>';
                hfFilesTitle.innerHTML = `Repository: <span style="color:white;">${escapeHtml(repoName)}</span>${typeBadgeHtml}`;
            }

            if (files.length === 0) {
                if (hfFilesList) {
                    hfFilesList.innerHTML = `<div style="text-align:center; color:var(--text-muted); padding:1rem;">No compatible model files found in this repository.</div>`;
                }
                return;
            }

            if (hfFilesList) {
                hfFilesList.style.cssText = 'display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 280px), 1fr)); gap: 0.75rem; padding: 0.25rem; max-height: 250px; overflow-y: auto;';
                hfFilesList.innerHTML = '';

                files.forEach(file => {
                    const isFileSd = file.type === 'stable-diffusion';
                    const isSafetensors = file.format === 'safetensors';

                    const card = document.createElement('div');
                    card.style.cssText = isFileSd
                        ? 'background: rgba(234,88,12,0.06); border: 1px solid rgba(234,88,12,0.18); border-radius: 8px; padding: 0.75rem; display: flex; flex-direction: column; gap: 0.5rem; transition: border-color 0.2s, transform 0.2s;'
                        : 'background: rgba(30,41,59,0.45); border: 1px solid rgba(255,255,255,0.07); border-radius: 8px; padding: 0.75rem; display: flex; flex-direction: column; gap: 0.5rem; transition: border-color 0.2s, transform 0.2s;';

                    const top = document.createElement('div');
                    top.style.cssText = 'display:flex; justify-content:space-between; align-items:center; gap:0.5rem;';

                    const nameSpan = document.createElement('span');
                    nameSpan.style.cssText = 'color: white; font-size: 0.75rem; font-family: monospace; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex: 1;';
                    nameSpan.textContent = file.filename;
                    nameSpan.title = file.filename;

                    const badgesDiv = document.createElement('div');
                    badgesDiv.style.cssText = 'display:flex; gap:0.25rem; align-items:center; flex-shrink:0;';

                    // Format badge (.gguf vs .safetensors)
                    const fmtBadge = document.createElement('span');
                    if (isSafetensors) {
                        fmtBadge.style.cssText = 'font-size:0.6rem; color:#fb923c; background:rgba(234,88,12,0.15); border:1px solid rgba(234,88,12,0.3); padding:0.1rem 0.3rem; border-radius:4px; font-weight:600;';
                        fmtBadge.textContent = '.safetensors';
                    } else {
                        fmtBadge.style.cssText = 'font-size:0.6rem; color:#a5b4fc; background:rgba(99,102,241,0.12); border:1px solid rgba(99,102,241,0.25); padding:0.1rem 0.3rem; border-radius:4px; font-weight:600;';
                        fmtBadge.textContent = '.gguf';
                    }
                    badgesDiv.appendChild(fmtBadge);

                    // Size badge
                    if (file.size) {
                        const sizeSpan = document.createElement('span');
                        sizeSpan.style.cssText = 'font-size:0.65rem; color:#94a3b8; background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.06); padding:0.1rem 0.35rem; border-radius:4px; font-weight:500;';
                        sizeSpan.textContent = file.size;
                        badgesDiv.appendChild(sizeSpan);
                    }

                    top.appendChild(nameSpan);
                    top.appendChild(badgesDiv);

                    const footer = document.createElement('div');
                    footer.style.cssText = 'display:flex; justify-content:flex-end; border-top:1px solid rgba(255,255,255,0.04); padding-top:0.4rem; margin-top:auto;';

                    const pullBtn = document.createElement('button');
                    pullBtn.className = 'btn btn-primary';

                    if (isFileSd) {
                        pullBtn.style.cssText = 'font-size:0.7rem; padding:0.3rem 0.65rem; background:#c2410c; border-color:#c2410c; color:white; border-radius:4px; display:inline-flex; align-items:center; gap:0.25rem; font-weight:500; cursor:pointer; width:100%; justify-content:center;';
                        pullBtn.innerHTML = '🎨 Download for Diffusion';
                        pullBtn.addEventListener('mouseenter', () => { pullBtn.style.background = '#9a3412'; });
                        pullBtn.addEventListener('mouseleave', () => { pullBtn.style.background = '#c2410c'; });
                    } else {
                        pullBtn.style.cssText = 'font-size:0.7rem; padding:0.3rem 0.65rem; background:#059669; border-color:#059669; color:white; border-radius:4px; display:inline-flex; align-items:center; gap:0.25rem; font-weight:500; cursor:pointer; width:100%; justify-content:center;';
                        pullBtn.innerHTML = '📥 Download for LLM';
                        pullBtn.addEventListener('mouseenter', () => { pullBtn.style.background = '#047857'; });
                        pullBtn.addEventListener('mouseleave', () => { pullBtn.style.background = '#059669'; });
                    }

                    pullBtn.addEventListener('click', () => {
                        const baseName = file.filename.replace(/\.(gguf|safetensors)$/i, '').toLowerCase().replace(/[^a-z0-9\-]/g, '-');
                        let alias;
                        if (isFileSd) {
                            alias = prompt(`Enter a local name for this Stable Diffusion model:\n(Leave empty to use: "${baseName}")`);
                        } else {
                            alias = prompt(`Enter a friendly local name/alias for this model:\n(Leave empty to use: "${baseName}")`);
                        }
                        if (alias === null) return;  // user pressed Cancel

                        const ref = `hf://${repoName}/${file.filename}`;
                        // Always use 'huggingface' as source - puller auto-detects SD vs LLM from the file
                        pullModel(ref, 'huggingface', alias || baseName);
                    });

                    footer.appendChild(pullBtn);
                    card.appendChild(top);
                    card.appendChild(footer);
                    hfFilesList.appendChild(card);
                });
            }

        } catch (err) {
            if (hfFilesList) {
                hfFilesList.innerHTML = `<div style="text-align:center; color:var(--color-danger); padding:1rem;">Error listing files: ${err.message}</div>`;
            }
        }
    }

    async function pullModel(modelName, source, localName = "") {
        if (pullProgressContainer) pullProgressContainer.classList.remove('d-none');
        if (pullModelName) pullModelName.textContent = `Pulling: ${modelName}`;
        if (pullStatusBadge) {
            pullStatusBadge.className = 'badge badge-warning';
            pullStatusBadge.textContent = 'Running';
        }
        if (pullConsoleLog) {
            pullConsoleLog.textContent = `[System] Spawning download process for ${modelName}...\n`;
        }

        try {
            const res = await fetch('/api/models/pull', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model: modelName,
                    source: source,
                    local_name: localName
                })
            });

            const data = await res.json();
            if (!res.ok) {
                if (pullStatusBadge) {
                    pullStatusBadge.className = 'badge badge-danger';
                    pullStatusBadge.textContent = 'Error';
                }
                if (pullConsoleLog) {
                    pullConsoleLog.textContent += `[Error] ${data.error || 'Failed to start download.'}\n`;
                }
            } else {
                if (pullConsoleLog) {
                    pullConsoleLog.textContent += `[System] ${data.message}\n`;
                }
            }
        } catch (err) {
            if (pullStatusBadge) {
                pullStatusBadge.className = 'badge badge-danger';
                pullStatusBadge.textContent = 'Error';
            }
            if (pullConsoleLog) {
                pullConsoleLog.textContent += `[Error] Connection error: ${err.message}\n`;
            }
        }
    }

    socket.on('pull_log', (data) => {
        if (pullConsoleLog) {
            pullConsoleLog.textContent += data.line + '\n';
            pullConsoleLog.scrollTop = pullConsoleLog.scrollHeight;
        }
    });

    socket.on('pull_status', (data) => {
        if (pullStatusBadge) {
            if (data.status === 'success') {
                pullStatusBadge.className = 'badge badge-success';
                pullStatusBadge.textContent = 'Success';
                showToast(`Model pull successful!`, 'success');
                loadModels();
            } else if (data.status === 'stopping') {
                pullStatusBadge.className = 'badge badge-warning';
                pullStatusBadge.textContent = 'Stopping...';
            } else if (data.status === 'stopped') {
                pullStatusBadge.className = 'badge badge-secondary';
                pullStatusBadge.textContent = 'Stopped';
                showToast('Download stopped', 'warning');
            } else if (data.status === 'cancelled') {
                pullStatusBadge.className = 'badge badge-danger';
                pullStatusBadge.textContent = 'Cancelled';
            } else {
                pullStatusBadge.className = 'badge badge-danger';
                pullStatusBadge.textContent = 'Failed';
                showToast(`Model pull failed: ${data.error || 'Unknown error'}`, 'error');
            }
        }
        if (pullConsoleLog) {
            pullConsoleLog.textContent += `\n[System] Pull process completed with status: ${data.status.toUpperCase()} ${data.error ? '(' + data.error + ')' : ''}\n`;
            pullConsoleLog.scrollTop = pullConsoleLog.scrollHeight;
        }
    });

    async function loadActivePulls() {
        try {
            const res = await fetch('/api/models/pulls/active');
            if (!res.ok) return;
            const data = await res.json();
            const pulls = data.active_pulls || {};
            
            const activeModels = Object.keys(pulls);
            if (activeModels.length > 0) {
                const activeModel = activeModels[0];
                const pullInfo = pulls[activeModel];
                
                if (pullProgressContainer) pullProgressContainer.classList.remove('d-none');
                if (pullModelName) pullModelName.textContent = `Pulling: ${pullInfo.model}`;
                
                let showButtons = false;
                if (pullStatusBadge) {
                    if (pullInfo.status === 'running') {
                        pullStatusBadge.className = 'badge badge-warning';
                        pullStatusBadge.textContent = 'Running';
                        showButtons = true;
                    } else if (pullInfo.status === 'stopping') {
                        pullStatusBadge.className = 'badge badge-warning';
                        pullStatusBadge.textContent = 'Stopping...';
                        showButtons = false;
                    } else if (pullInfo.status === 'cancelled') {
                        pullStatusBadge.className = 'badge badge-danger';
                        pullStatusBadge.textContent = 'Cancelled';
                        showButtons = false;
                    } else if (pullInfo.status === 'stopped') {
                        pullStatusBadge.className = 'badge badge-secondary';
                        pullStatusBadge.textContent = 'Stopped';
                        showButtons = false;
                    } else if (pullInfo.status === 'failed') {
                        pullStatusBadge.className = 'badge badge-danger';
                        pullStatusBadge.textContent = 'Failed';
                        showButtons = false;
                    } else {
                        pullStatusBadge.className = 'badge badge-secondary';
                        pullStatusBadge.textContent = pullInfo.status || 'Unknown';
                        showButtons = false;
                    }
                }
                if (btnPullStop) btnPullStop.style.display = showButtons ? 'inline-block' : 'none';
                if (btnPullCancel) btnPullCancel.style.display = showButtons ? 'inline-block' : 'none';
                if (pullConsoleLog) {
                    pullConsoleLog.textContent = pullInfo.logs.join('\n') + '\n';
                    pullConsoleLog.scrollTop = pullConsoleLog.scrollHeight;
                }
            } else {
                if (btnPullStop) btnPullStop.style.display = 'none';
                if (btnPullCancel) btnPullCancel.style.display = 'none';
                if (pullProgressContainer) pullProgressContainer.classList.add('d-none');
            }
        } catch (err) {
            console.error("Error loading active pulls:", err);
        }
    }

    // Stop/Cancel button handlers
    if (btnPullStop) {
        btnPullStop.addEventListener('click', async () => {
            try {
                const res = await fetch('/api/models/pulls/active', { method: 'GET' });
                if (!res.ok) return;
                const data = await res.json();
                const pulls = data.active_pulls || {};
                const activeModel = Object.keys(pulls)[0];
                if (!activeModel) return;
                
                const stopRes = await fetch(`/api/models/pulls/${encodeURIComponent(activeModel)}/stop`, {
                    method: 'POST'
                });
                if (stopRes.ok) {
                    if (pullStatusBadge) {
                        pullStatusBadge.className = 'badge badge-warning';
                        pullStatusBadge.textContent = 'Stopping...';
                    }
                    showToast('Stopping download...', 'warning');
                }
            } catch (err) {
                console.error("Failed to stop pull:", err);
                showToast('Failed to stop download', 'error');
            }
        });
    }

    if (btnPullCancel) {
        btnPullCancel.addEventListener('click', async () => {
            if (!confirm('Cancel this download and remove partial files?')) return;
            try {
                const res = await fetch('/api/models/pulls/active', { method: 'GET' });
                if (!res.ok) return;
                const data = await res.json();
                const pulls = data.active_pulls || {};
                const activeModel = Object.keys(pulls)[0];
                if (!activeModel) return;
                
                const cancelRes = await fetch(`/api/models/pulls/${encodeURIComponent(activeModel)}/cancel`, {
                    method: 'POST'
                });
                if (cancelRes.ok) {
                    if (pullStatusBadge) {
                        pullStatusBadge.className = 'badge badge-danger';
                        pullStatusBadge.textContent = 'Cancelled';
                    }
                    showToast('Download cancelled', 'warning');
                    setTimeout(loadActivePulls, 2000);
                }
            } catch (err) {
                console.error("Failed to cancel pull:", err);
                showToast('Failed to cancel download', 'error');
            }
        });
    }

    // Startup Tasks
    initCharts();

    // Model filter group toggle buttons (All / Local / Online)
    document.querySelectorAll('.model-filter-group').forEach(btn => {
        btn.addEventListener('click', () => {
            const type = btn.dataset.filterType;
            const group = btn.dataset.group;
            const all = filterAllModels[type] || [];
            const sel = filterSelection[type] || new Set();
            if (all.length === 0) return;

            if (group === 'all') {
                all.forEach(m => sel.add(m));
            } else {
                const groupModels = all.filter(m => (group === 'online') === isOnlineModelName(m));
                if (groupModels.length === 0) return;
                const allSelected = groupModels.every(m => sel.has(m));
                groupModels.forEach(m => { if (allSelected) sel.delete(m); else sel.add(m); });
            }
            syncFilterCheckboxUI(type);
            updateFilterGroupState(type);
            onModelFilterChange(type);
        });
    });

    loadModels();
    loadTests();
    loadBenchmarkGroups();
    wireResumeDeselect();
    loadSharedTests();
    loadMultistepWorkflows();
    loadModelProfiles();
    // Every saved benchmark is one request. A browser runs six at a time, so on a
    // page opened for Curator its few requests waited 16 seconds behind them.
    if (window.location.hash.startsWith('#curator') || window.location.pathname === '/curator') {
        const later = (event) => {
            if (event.detail === 'curator') return;
            document.removeEventListener('tabChanged', later);
            loadHistory();
        };
        document.addEventListener('tabChanged', later);
    } else {
        loadHistory();
    }
    loadActivePulls();
    pollRunStatus();

    // SharedLLM test select-all / none
    const btnSelectAllSharedTests = document.getElementById('btn-select-all-shared-tests');
    const btnDeselectAllSharedTests = document.getElementById('btn-deselect-all-shared-tests');
    if (btnSelectAllSharedTests) {
        btnSelectAllSharedTests.addEventListener('click', () => {
            document.getElementById('shared-test-checkboxes')
                ?.querySelectorAll('input[type="checkbox"]')
                .forEach(cb => { cb.checked = true; });
        });
    }
    if (btnDeselectAllSharedTests) {
        btnDeselectAllSharedTests.addEventListener('click', () => {
            document.getElementById('shared-test-checkboxes')
                ?.querySelectorAll('input[type="checkbox"]')
                .forEach(cb => { cb.checked = false; });
        });
    }

    // MultiStep workflow select-all / none
    const btnSelectAllMultistep = document.getElementById('btn-select-all-multistep-workflows');
    const btnDeselectAllMultistep = document.getElementById('btn-deselect-all-multistep-workflows');
    if (btnSelectAllMultistep) {
        btnSelectAllMultistep.addEventListener('click', () => {
            document.getElementById('multistep-workflow-checkboxes')
                ?.querySelectorAll('input[type="checkbox"]')
                .forEach(cb => { cb.checked = true; });
        });
    }
    if (btnDeselectAllMultistep) {
        btnDeselectAllMultistep.addEventListener('click', () => {
            document.getElementById('multistep-workflow-checkboxes')
                ?.querySelectorAll('input[type="checkbox"]')
                .forEach(cb => { cb.checked = false; });
        });
    }

    // Benchmark group select-all / none
    const btnSelectAllGroups = document.getElementById('btn-select-all-groups');
    const btnDeselectAllGroups = document.getElementById('btn-deselect-all-groups');
    if (btnSelectAllGroups) {
        btnSelectAllGroups.addEventListener('click', () => {
            groupCheckboxes?.querySelectorAll('input[type="checkbox"]')
                .forEach(cb => { cb.checked = true; });
        });
    }
    if (btnDeselectAllGroups) {
        btnDeselectAllGroups.addEventListener('click', () => {
            groupCheckboxes?.querySelectorAll('input[type="checkbox"]')
                .forEach(cb => { cb.checked = false; });
        });
    }

    // Screenshot lightbox wiring
    const screenshotLightbox = document.getElementById('screenshot-lightbox');
    const screenshotLightboxImg = document.getElementById('screenshot-lightbox-img');
    const screenshotLightboxClose = document.getElementById('screenshot-lightbox-close');
    function openScreenshotLightbox(dataUrl) {
        if (!screenshotLightbox || !screenshotLightboxImg) return;
        screenshotLightboxImg.src = dataUrl;
        screenshotLightbox.classList.add('open');
    }
    function closeScreenshotLightbox() {
        if (!screenshotLightbox) return;
        screenshotLightbox.classList.remove('open');
        if (screenshotLightboxImg) screenshotLightboxImg.src = '';
    }
    if (screenshotLightboxClose) screenshotLightboxClose.addEventListener('click', closeScreenshotLightbox);
    if (screenshotLightbox) {
        screenshotLightbox.addEventListener('click', (e) => {
            if (e.target === screenshotLightbox) closeScreenshotLightbox();
        });
    }

    // Poll pull status periodically to keep UI in sync (skips while tab hidden)
    setInterval(() => {
        if (document.hidden) return;
        try {
            fetch('/api/models/pulls/active').then(res => res.ok ? res.json().then(data => {
                if (data.active_pulls && Object.keys(data.active_pulls).length > 0) {
                    loadActivePulls();
                }
            }) : null).catch(() => {});
        } catch(e) {}
    }, 3000);

    // Initial tab routing based on URL hash
    const initialHash = tabOfHash();
    const validTabs = Array.from(document.querySelectorAll('.main-tabs .nav-tab')).map(b => b.dataset.tab);
    if (window.alpacaNav && typeof window.alpacaNav.initialTab === 'function') {
        switchTab(window.alpacaNav.initialTab(initialHash, validTabs, window.alpacaNav.store));
    } else if (validTabs.includes(initialHash)) {
        switchTab(initialHash);
    } else {
        switchTab('monitor'); // Start on System Monitor
    }

    function downloadFile(content, filename, contentType) {
        const blob = new Blob([content], { type: contentType });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = filename;
        a.click();
        URL.revokeObjectURL(a.href);
    }

    function extractCodeFromResponse(response) {
        if (!response) return '';
        const fence = response.match(/```(?:python|py)?\s*([\s\S]*?)```/i);
        if (fence && fence[1]) return fence[1].trim();
        return response.trim();
    }

    function sanitizeArtifactName(name) {
        return (name || 'model').replace(/[/:.]/g, '_');
    }

    async function saveArtifact(model, testId, content, type) {
        try {
            const resp = await fetch('/api/artifacts', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model, test_id: testId, content, type })
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.error || 'Failed to save artifact');
            return data;
        } catch (err) {
            showToast(`Failed to save artifact: ${err.message}`, 'error');
            return null;
        }
    }

    // Shared arcade-publish call used by result rows and the test-browser
    // winning-result block. meta may carry benchmark_score/max_score/prompt/run_date.
    async function publishGameToArcade(model, testId, meta) {
        const m = meta || {};
        const body = { model, test_id: testId };
        if (m.score !== undefined && m.score !== null) body.benchmark_score = m.score;
        if (m.max_score !== undefined) body.max_score = m.max_score;
        if (m.prompt) body.prompt = m.prompt;
        if (m.run_date) body.run_date = m.run_date;
        try {
            const resp = await fetch('/api/arcade/publish', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body),
            });
            const data = await resp.json();
            if (data.success) {
                showToast(`Published to arcade: ${data.slug}`, 'success');
                window.open(`http://${window.location.hostname}:5001${data.url}`, '_blank');
            } else {
                showToast(`Publish failed: ${data.error || 'unknown error'}`, 'error');
            }
        } catch (err) {
            showToast(`Publish failed: ${err.message}`, 'error');
        }
    }

    function addArtifactButtons(container, model, testId, response, info) {
        const code = extractCodeFromResponse(response);
        if (!code) return;
        const btnRow = document.createElement('div');
        btnRow.style.cssText = 'display:flex; gap:0.5rem; margin-top:0.5rem; flex-wrap:wrap;';

        const dlBtn = document.createElement('button');
        dlBtn.textContent = '⬇ Download .py';
        dlBtn.className = 'btn btn-secondary btn-sm';
        dlBtn.style.cssText = 'padding: 4px 12px; font-size: 0.75rem; cursor:pointer;';
        dlBtn.addEventListener('click', async (e) => {
            e.stopPropagation();
            const filename = `${sanitizeArtifactName(model)}__${testId}.py`;
            downloadFile(code, filename, 'text/x-python');
            showToast(`Downloading ${filename}`, 'success');
        });
        btnRow.appendChild(dlBtn);

        const hostBtn = document.createElement('button');
        hostBtn.textContent = '🖥 Host in Browser';
        hostBtn.className = 'btn btn-secondary btn-sm';
        hostBtn.style.cssText = 'padding: 4px 12px; font-size: 0.75rem; cursor:pointer;';
        hostBtn.addEventListener('click', async (e) => {
            e.stopPropagation();
            const result = await saveArtifact(model, testId, code, 'python');
            if (result && result.host_url) {
                showToast(`Artifact saved - opening hosted view`, 'success');
                window.open(result.host_url, '_blank');
            }
        });
        btnRow.appendChild(hostBtn);

        const pubBtn = document.createElement('button');
        pubBtn.textContent = '🕹 Publish to Arcade';
        pubBtn.className = 'btn btn-secondary btn-sm';
        pubBtn.style.cssText = 'padding: 4px 12px; font-size: 0.75rem; cursor:pointer;';
        pubBtn.title = 'Freeze this game to the public arcade (own copy survives benchmark/model deletion)';
        pubBtn.addEventListener('click', async (e) => {
            e.stopPropagation();
            await publishGameToArcade(model, testId, info);
        });
        btnRow.appendChild(pubBtn);

        container.appendChild(btnRow);
    }

    function exportGeneralResults() {
        if (!currentResults || currentResults.length === 0) {
            showToast("No general benchmark results loaded to export", "error");
            return;
        }
        
        let md = `# General Benchmark Results Report\n\n`;
        md += `* **Generated At:** ${new Date().toLocaleString()}\n`;
        md += `* **Models Tested:** ${currentResults.length}\n\n`;
        
        currentResults.forEach(modelData => {
            const row = (typeof computeGeneralRow === 'function') ? computeGeneralRow(modelData) : null;
            md += `## Model: ${modelData.model}\n\n`;
            md += `* **Timestamp:** ${modelData.timestamp || 'N/A'}\n`;
            if (row) {
                md += `* **Overall Score:** ${row.score} / 100  (success ${row.success.toFixed(1)}%, ${row.tests} tests)\n`;
                md += `* **Avg Speed:** ${row.tps.toFixed(1)} TPS  |  **Avg TTFT:** ${row.ttft.toFixed(0)} ms  |  **Avg Tokens:** ${row.tokens.toFixed(0)}\n`;
            }
            if (modelData.performance_metrics) {
                const perf = modelData.performance_metrics;
                md += `* **Average Speed:** ${perf.avg_tps || 0} TPS\n`;
                md += `* **Average TTFT:** ${perf.avg_ttft_ms || 0} ms\n`;
                md += `* **Peak RAM:** ${perf.peak_ram_pct || 0}%\n`;
                md += `* **Peak VRAM:** ${perf.peak_vram_mb || 0} MB\n`;
            }
            md += `\n`;
            
            const categories = ['coding', 'reasoning', 'instruction', 'creative', 'home_automation', 'gamedev', 'appdev', 'linux_admin', 'webdev', 'database', 'cpp', 'java', 'debugging', 'logic', 'retrogames', 'mobilegames', 'threedprint', 'languages', 'tvdev', 'uiux', 'office', 'life', 'biblical', 'metacog'];
            categories.forEach(catKey => {
                const catStats = modelData[`category_${catKey}`];
                if (!catStats || !catStats.tests) return;
                
                md += `### Category: ${catKey.replace('_', ' ').toUpperCase()}\n\n`;
                md += `| Test Scenario | Status | Code Quality | Watermark | Latency | Speed |\n`;
                md += `| --- | --- | --- | --- | --- | --- |\n`;
                
                catStats.tests.forEach(test => {
                    const latVal = test.eval_duration && test.prompt_eval_duration ? (test.eval_duration + test.prompt_eval_duration) / 1e9 : test.latency;
                    const duration = latVal || 0;
                    const tps = (test.success && test.tokens_generated > 0 && duration > 0) ? (test.tokens_generated / duration) : 0;
                    const cq = test.code_quality ? test.code_quality.score : '-';
                    const wm = test.watermark ? test.watermark.score : '-';
                    
                    md += `| ${test.test_label} | ${test.success ? '✅ Success' : '❌ Fail'} | ${cq} | ${wm} | ${duration.toFixed(2)}s | ${tps > 0 ? tps.toFixed(1) + ' TPS' : '-'} |\n`;
                });
                md += `\n`;
                
                catStats.tests.forEach(test => {
                    md += `#### ${test.test_label} Detailed Log\n\n`;
                    md += `**Prompt (Question):**\n\`\`\`\n${test.prompt || '(none)'}\n\`\`\`\n\n`;
                    
                    let thinking = test.thinking || '';
                    let response = test.response || '';
                    if (!thinking && response) {
                        const match = response.match(/<(think|thinking)>([\s\S]*?)<\/\1>/i);
                        if (match) {
                            thinking = match[2].trim();
                        }
                    }
                    
                    if (thinking) {
                        md += `**Thinking Process:**\n\`\`\`\n${thinking}\n\`\`\`\n\n`;
                    }
                    
                    md += `**Response:**\n\`\`\`\n${response || test.error || '(no response)'}\n\`\`\`\n\n`;
                    md += `* * * * *\n\n`;
                });
            });
        });
        
        downloadFile(md, `general_benchmark_report_${new Date().toISOString().slice(0,10)}.md`, 'text/markdown');
    }

    function exportSharedResults() {
        if (!currentSharedResults || currentSharedResults.length === 0) {
            showToast("No SharedLLM benchmark results loaded to export", "error");
            return;
        }
        
        let md = `# SharedLLM Benchmark Results Report\n\n`;
        md += `* **Generated At:** ${new Date().toLocaleString()}\n`;
        md += `* **Models Tested:** ${currentSharedResults.length}\n\n`;
        
        currentSharedResults.forEach(modelData => {
            md += `## Model: ${modelData.model}\n\n`;
            md += `* **Timestamp:** ${modelData.timestamp || 'N/A'}\n`;
            if (modelData.performance_metrics) {
                const perf = modelData.performance_metrics;
                md += `* **Average Speed:** ${perf.avg_tps || 0} TPS\n`;
                md += `* **Average TTFT:** ${perf.avg_ttft_ms || 0} ms\n`;
            }
            md += `\n`;
            
            if (modelData.tasks) {
                md += `### Verification Audits\n\n`;
                md += `| Test Scope | Status | Latency | Payload Details |\n`;
                md += `| --- | --- | --- | --- |\n`;
                
                modelData.tasks.forEach(task => {
                    const latency = typeof task.latency === 'number' ? task.latency : 0;
                    const val = task.validation || {};
                    let details = '';
                    if (task.test_id === 'fast_path') {
                        details = `Intent: "${val.actual || ''}" (${val.correct_intent ? 'Correct' : 'Incorrect'})`;
                    } else if (task.test_id === 'tool_use') {
                        details = `Valid JSON: ${val.valid_json ? 'Yes' : 'No'} | Tool: "${(val.parsed && val.parsed.tool) || ''}"`;
                    } else if (task.test_id === 'code_gen') {
                        details = `Class: ${val.has_class ? 'Yes' : 'No'} | acquire: ${val.has_acquire ? 'Yes' : 'No'} | release: ${val.has_release ? 'Yes' : 'No'}`;
                    }
                    
                    md += `| ${task.test_label} | ${task.success ? '✅ Pass' : '❌ Fail'} | ${latency.toFixed(2)}s | ${details} |\n`;
                });
                md += `\n`;
                
                modelData.tasks.forEach(task => {
                    md += `#### ${task.test_label} Detailed Log\n\n`;
                    md += `**Prompt (Question):**\n\`\`\`\n${task.prompt || '(none)'}\n\`\`\`\n\n`;
                    
                    let thinking = task.thinking || '';
                    let response = task.response || '';
                    if (!thinking && response) {
                        const match = response.match(/<(think|thinking)>([\s\S]*?)<\/\1>/i);
                        if (match) {
                            thinking = match[2].trim();
                        }
                    }
                    
                    if (thinking) {
                        md += `**Thinking Process:**\n\`\`\`\n${thinking}\n\`\`\`\n\n`;
                    }
                    
                    md += `**Response / Generated Code:**\n\`\`\`python\n${response || task.error || '(no response)'}\n\`\`\`\n\n`;
                    md += `* * * * *\n\n`;
                });
            }
        });
        
        downloadFile(md, `shared_llm_benchmark_report_${new Date().toISOString().slice(0,10)}.md`, 'text/markdown');
    }

    const btnExportGeneral = document.getElementById('btn-export-general');
    if (btnExportGeneral) {
        btnExportGeneral.addEventListener('click', exportGeneralResults);
    }
    const btnExportCsv = document.getElementById('btn-export-csv');
    if (btnExportCsv) {
        btnExportCsv.addEventListener('click', () => {
            const url = '/api/benchmarks/export?format=csv';
            const a = document.createElement('a');
            a.href = url;
            a.download = `benchmarks_export_${new Date().toISOString().slice(0,10)}.csv`;
            document.body.appendChild(a);
            a.click();
            a.remove();
        });
    }
    const btnExportShared = document.getElementById('btn-export-shared');
    if (btnExportShared) {
        btnExportShared.addEventListener('click', exportSharedResults);
    }

    // API KEYS & PROVIDER SETTINGS CONTROLLER
    const btnOpenApiKeys = document.getElementById('btn-open-api-keys');
    const apiKeysModal = document.getElementById('api-keys-modal');
    const apiKeysClose = document.getElementById('api-keys-close');
    const btnCancelApiKeys = document.getElementById('btn-cancel-api-keys');
    const btnSaveApiKeys = document.getElementById('btn-save-api-keys');

    const inputAlpacaKey = document.getElementById('input-alpaca-key');
    const btnGenerateAlpacaToken = document.getElementById('btn-generate-alpaca-token');
    const btnCopyAlpacaToken = document.getElementById('btn-copy-alpaca-token');
    const btnClearAlpacaToken = document.getElementById('btn-clear-alpaca-token');
    const badgeStatusAlpaca = document.getElementById('badge-status-alpaca');
    const snippetApiKeyVal = document.getElementById('snippet-api-key-val');

    const inputOpenrouterKey = document.getElementById('input-openrouter-key');
    const btnTestOpenrouter = document.getElementById('btn-test-openrouter');
    const testResultOpenrouter = document.getElementById('test-result-openrouter');
    const badgeStatusOpenrouter = document.getElementById('badge-status-openrouter');

    const inputHuggingfaceToken = document.getElementById('input-huggingface-token');
    const btnTestHuggingface = document.getElementById('btn-test-huggingface');
    const testResultHuggingface = document.getElementById('test-result-huggingface');
    const badgeStatusHuggingface = document.getElementById('badge-status-huggingface');

    const inputCloudflareToken = document.getElementById('input-cloudflare-token');
    const inputCloudflareAccount = document.getElementById('input-cloudflare-account');
    const btnTestCloudflare = document.getElementById('btn-test-cloudflare');
    const testResultCloudflare = document.getElementById('test-result-cloudflare');
    const badgeStatusCloudflare = document.getElementById('badge-status-cloudflare');

    const inputOpencodeBaseUrl = document.getElementById('input-opencode-base-url');
    const inputOpencodeKey = document.getElementById('input-opencode-key');
    const btnTestOpencode = document.getElementById('btn-test-opencode');
    const testResultOpencode = document.getElementById('test-result-opencode');
    const badgeStatusOpencode = document.getElementById('badge-status-opencode');

    const inputGroqKey = document.getElementById('input-groq-key');
    const btnTestGroq = document.getElementById('btn-test-groq');
    const testResultGroq = document.getElementById('test-result-groq');
    const badgeStatusGroq = document.getElementById('badge-status-groq');

    const inputOrcarouterKey = document.getElementById('input-orcarouter-key');
    const btnTestOrcarouter = document.getElementById('btn-test-orcarouter');
    const testResultOrcarouter = document.getElementById('test-result-orcarouter');
    const badgeStatusOrcarouter = document.getElementById('badge-status-orcarouter');

    const inputGeminiKey = document.getElementById('input-gemini-key');
    const btnTestGemini = document.getElementById('btn-test-gemini');
    const testResultGemini = document.getElementById('test-result-gemini');
    const badgeStatusGemini = document.getElementById('badge-status-gemini');

    // Agent harness badges: fetch from API and render
    const harnessBadgesContainer = document.getElementById('harness-badges');

    // Friendly labels keyed by harness id. The registry's display_name is the
    // primary source; this map is the fallback so a harness the registry does
    // not report yet still gets a readable name instead of a raw id.
    const HARNESS_LABELS = {
        opencode: 'OpenCode',
        pi: 'Pi',
        claude_code: 'Claude Code',
        codex: 'Codex',
        antigravity: 'Antigravity',
    };

    async function renderHarnessBadges() {
        if (!harnessBadgesContainer) return;
        harnessBadgesContainer.innerHTML = '';
        let registry = {};
        try {
            // The dashboard relays Curator reads through /api/curator/<sub>.
            const res = await fetch('/api/curator/harnesses');
            if (res.ok) registry = await res.json();
        } catch (err) {
            console.error('Failed to fetch the harness registry:', err);
        }
        const rendered = new Set();
        for (const [name, info] of Object.entries(registry || {})) {
            const label = (info && info.display_name) || HARNESS_LABELS[name] || name;
            const installed = Boolean(info && info.installed);
            const signedIn = info && info.signed_in;
            const version = (info && info.version) || 'unknown';
            const pricing = (info && info.pricing) || 'free';
            const badge = document.createElement('span');
            badge.className = installed ? 'badge badge-success' : 'badge badge-secondary';
            badge.style.fontSize = '0.68rem';
            if (!installed) {
                badge.textContent = `${label}: not installed`;
            } else {
                let text = `${label}: v${version}`;
                if (signedIn === 'yes') text += ' - signed in';
                if (pricing && pricing !== 'free') text += ` - ${pricing}`;
                badge.textContent = text;
            }
            harnessBadgesContainer.appendChild(badge);
            rendered.add(name);
        }
        // Any harness the registry did not report still gets a quiet badge.
        for (const [name, label] of Object.entries(HARNESS_LABELS)) {
            if (rendered.has(name)) continue;
            const badge = document.createElement('span');
            badge.className = 'badge badge-secondary';
            badge.style.fontSize = '0.68rem';
            badge.textContent = `${label}: not installed`;
            harnessBadgesContainer.appendChild(badge);
        }
    }

    // Initial render on load
    renderHarnessBadges().catch(console.error);

    const inputLlmBudget = document.getElementById('input-llm-budget');
    const inputLlmFormat = document.getElementById('input-llm-format');
    const btnSaveLlmServer = document.getElementById('btn-save-llm-server');
    const badgeStatusLlmServer = document.getElementById('badge-status-llm-server');
    const llmServerCurrent = document.getElementById('llm-server-current');
    const testResultLlmServer = document.getElementById('test-result-llm-server');

    const btnRefreshArcade = document.getElementById('btn-refresh-arcade');
    const badgeStatusArcade = document.getElementById('badge-status-arcade');
    const arcadeCurrent = document.getElementById('arcade-current');
    const arcadeGamesList = document.getElementById('arcade-games-list');
    const btnOodaArcade = document.getElementById('btn-ooda-arcade');
    const arcadeOodaStatus = document.getElementById('arcade-ooda-status');
    const arcadeCandidateSearch = document.getElementById('arcade-candidate-search');
    const arcadeCandidatesList = document.getElementById('arcade-candidates-list');
    const linkOpenArcade = document.getElementById('link-open-arcade');

    function updateAlpacaSnippet(token) {
        if (snippetApiKeyVal) {
            snippetApiKeyVal.textContent = token ? `"${token}"` : '"YOUR_TOKEN_HERE"';
        }
    }

    async function loadApiKeysStatus() {
        try {
            const res = await fetch('/api/online/providers');
            if (!res.ok) return;
            const data = await res.json();
            const providers = data.providers || {};

            if (providers.alpaca) {
                if (inputAlpacaKey && providers.alpaca.masked_key) {
                    inputAlpacaKey.placeholder = providers.alpaca.masked_key;
                }
                if (badgeStatusAlpaca) {
                    badgeStatusAlpaca.className = providers.alpaca.configured ? 'badge badge-success' : 'badge badge-secondary';
                    badgeStatusAlpaca.textContent = providers.alpaca.configured ? 'Protected (Token Required)' : 'Public / No Auth';
                }
                updateAlpacaSnippet(providers.alpaca.masked_key || '');
            }

            if (providers.openrouter) {
                if (inputOpenrouterKey && providers.openrouter.masked_key) {
                    inputOpenrouterKey.placeholder = providers.openrouter.masked_key;
                }
                if (badgeStatusOpenrouter) {
                    badgeStatusOpenrouter.className = providers.openrouter.configured ? 'badge badge-success' : 'badge badge-secondary';
                    badgeStatusOpenrouter.textContent = providers.openrouter.configured ? 'Configured' : 'Not Configured';
                }
            }

            if (providers.huggingface) {
                if (inputHuggingfaceToken && providers.huggingface.masked_key) {
                    inputHuggingfaceToken.placeholder = providers.huggingface.masked_key;
                }
                if (badgeStatusHuggingface) {
                    badgeStatusHuggingface.className = providers.huggingface.configured ? 'badge badge-success' : 'badge badge-secondary';
                    badgeStatusHuggingface.textContent = providers.huggingface.configured ? 'Configured' : 'Not Configured';
                }
            }

            if (providers.cloudflare) {
                if (inputCloudflareToken && providers.cloudflare.masked_token) {
                    inputCloudflareToken.placeholder = providers.cloudflare.masked_token;
                }
                if (inputCloudflareAccount && providers.cloudflare.account_id) {
                    inputCloudflareAccount.value = providers.cloudflare.account_id;
                }
                if (badgeStatusCloudflare) {
                    badgeStatusCloudflare.className = providers.cloudflare.configured ? 'badge badge-success' : 'badge badge-secondary';
                    badgeStatusCloudflare.textContent = providers.cloudflare.configured ? 'Configured' : 'Not Configured';
                }
            }

            if (providers.opencode_zen) {
                if (inputOpencodeBaseUrl && providers.opencode_zen.base_url) {
                    inputOpencodeBaseUrl.value = providers.opencode_zen.base_url;
                }
                if (inputOpencodeKey && providers.opencode_zen.masked_key) {
                    inputOpencodeKey.placeholder = providers.opencode_zen.masked_key;
                }
                if (badgeStatusOpencode) {
                    badgeStatusOpencode.className = 'badge badge-success';
                    badgeStatusOpencode.textContent = 'Ready';
                }
            }

            if (providers.groq) {
                if (inputGroqKey && providers.groq.masked_key) {
                    inputGroqKey.placeholder = providers.groq.masked_key;
                }
                if (badgeStatusGroq) {
                    badgeStatusGroq.className = providers.groq.configured ? 'badge badge-success' : 'badge badge-secondary';
                    badgeStatusGroq.textContent = providers.groq.configured ? 'Configured' : 'Not Configured';
                }
            }

            if (providers.orcarouter) {
                if (inputOrcarouterKey && providers.orcarouter.masked_key) {
                    inputOrcarouterKey.placeholder = providers.orcarouter.masked_key;
                }
                if (badgeStatusOrcarouter) {
                    badgeStatusOrcarouter.className = providers.orcarouter.configured ? 'badge badge-success' : 'badge badge-secondary';
                    badgeStatusOrcarouter.textContent = providers.orcarouter.configured ? 'Configured' : 'Not Configured';
                }
            }

            if (providers.gemini) {
                if (inputGeminiKey && providers.gemini.masked_key) {
                    inputGeminiKey.placeholder = providers.gemini.masked_key;
                }
                if (badgeStatusGemini) {
                    badgeStatusGemini.className = providers.gemini.configured ? 'badge badge-success' : 'badge badge-secondary';
                    badgeStatusGemini.textContent = providers.gemini.configured ? 'Configured' : 'Not Configured';
                }
            }

            // DeepSeek is a benchmark CLI provider, not a Curator registry
            // harness, so its badge is not one of the registry-rendered ones.
            if (providers.deepseek) {
                const badgeStatusDeepseekHarness = document.getElementById('badge-status-deepseek');
                if (badgeStatusDeepseekHarness) {
                    const deepseekReady = Boolean(providers.deepseek.configured);
                    badgeStatusDeepseekHarness.className = deepseekReady ? 'badge badge-success' : 'badge badge-secondary';
                    badgeStatusDeepseekHarness.textContent = `DeepSeek: ${deepseekReady ? 'Ready' : 'Not installed'}`;
                }
            }

        } catch (err) {
            console.error('Error loading provider credentials:', err);
        }
        await loadLlmServerSettings();
        await loadArcadeSettings();
        await loadArcadeGames();
        await loadArcadeCandidates();
        await loadArcadeOodaStatus();
    }

    function arcadeBaseUrl() {
        return `http://${window.location.hostname}:5001`;
    }

    async function loadArcadeSettings() {
        try {
            if (linkOpenArcade) linkOpenArcade.href = arcadeBaseUrl();
            const res = await fetch('/api/arcade/settings');
            if (!res.ok) return;
            if (arcadeCurrent) {
                arcadeCurrent.textContent = 'Publishing is manual only. Benchmark scores never add or update Arcade games.';
            }
            if (badgeStatusArcade) {
                badgeStatusArcade.className = 'badge badge-secondary';
                badgeStatusArcade.textContent = 'Manual only';
            }
        } catch (err) {
            console.error('Error loading arcade settings:', err);
        }
    }

    async function loadArcadeGames() {
        if (!arcadeGamesList) return;
        arcadeGamesList.innerHTML = '<div style="font-size:0.75rem; color:var(--text-muted);">Loading…</div>';
        try {
            const res = await fetch('/api/arcade/published');
            const data = await res.json();
            const games = data.games || [];
            if (!games.length) {
                arcadeGamesList.innerHTML = '<div style="font-size:0.75rem; color:var(--text-muted);">No games published yet.</div>';
                return;
            }
            arcadeGamesList.innerHTML = '';
            games.forEach(g => {
                const row = document.createElement('div');
                row.style.cssText = 'display:flex; align-items:center; gap:0.6rem; background:#0f172a; border:1px solid var(--border-color); border-radius:6px; padding:0.45rem 0.6rem; font-size:0.78rem;';
                const info = document.createElement('div');
                info.style.cssText = 'flex:1; min-width:0;';
                const scoreTxt = (g.benchmark_score !== undefined && g.benchmark_score !== null) ? ` · ★ ${g.benchmark_score}` : '';
                const dateTxt = g.run_date ? ` · 📅 ${String(g.run_date).slice(0, 10)}` : '';
                info.innerHTML = `<strong style="color:white;">${escapeHtml(g.title || g.slug)}</strong>` +
                    `<div style="color:var(--text-muted); font-size:0.7rem;">${escapeHtml(g.model || '')}${scoreTxt}${dateTxt} · ▶ ${g.plays || 0} plays${g.auto_published ? ' · auto' : ''}</div>`;
                row.appendChild(info);
                const playBtn = document.createElement('button');
                playBtn.textContent = '▶ Play';
                playBtn.className = 'btn btn-secondary btn-sm btn-slate';
                playBtn.addEventListener('click', () => window.open(`${arcadeBaseUrl()}/play/${g.slug}`, '_blank'));
                row.appendChild(playBtn);
                const hideBtn = document.createElement('button');
                hideBtn.textContent = 'Hide';
                hideBtn.className = 'btn btn-secondary btn-sm';
                hideBtn.title = 'Remove this game from the public shelf but keep its player scores';
                hideBtn.addEventListener('click', async () => {
                    try {
                        const r = await fetch('/api/arcade/curate', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ slug: g.slug, curated: false })
                        });
                        const d = await r.json();
                        if (d.success) {
                            showToast(`Hid ${g.slug} (scores kept)`, 'success');
                            await loadArcadeGames();
                        } else {
                            showToast(`Hide failed: ${d.error || 'unknown'}`, 'error');
                        }
                    } catch (err) {
                        showToast(`Hide failed: ${err.message}`, 'error');
                    }
                });
                row.appendChild(hideBtn);
                const unpubBtn = document.createElement('button');
                unpubBtn.textContent = '🗑 Unpublish';
                unpubBtn.className = 'btn btn-secondary btn-sm';
                unpubBtn.style.color = '#f87171';
                unpubBtn.title = 'Remove this game (and its player scores) from the arcade';
                unpubBtn.addEventListener('click', async () => {
                    if (!confirm(`Unpublish "${g.title || g.slug}"? Player scores go with it. This cannot be undone.`)) return;
                    try {
                        const r = await fetch('/api/arcade/unpublish', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ slug: g.slug })
                        });
                        const d = await r.json();
                        if (d.success) {
                            showToast(`Unpublished ${g.slug}`, 'success');
                            await loadArcadeGames();
                        } else {
                            showToast(`Unpublish failed: ${d.error || 'unknown'}`, 'error');
                        }
                    } catch (err) {
                        showToast(`Unpublish failed: ${err.message}`, 'error');
                    }
                });
                row.appendChild(unpubBtn);
                arcadeGamesList.appendChild(row);
            });
        } catch (err) {
            arcadeGamesList.innerHTML = '<div style="font-size:0.75rem; color:#f87171;">Failed to load published games.</div>';
        }
    }

    let arcadeCandidateCache = [];

    async function loadArcadeOodaStatus() {
        if (!arcadeOodaStatus) return;
        try {
            const res = await fetch('/api/arcade/ooda/status');
            const data = await res.json();
            if (!data.success) return;
            const added = (data.added || []).length;
            arcadeOodaStatus.textContent = data.at
                ? `OODA: ${data.scanned || 0} scanned · ${data.existing || 0} on shelf · ${added} added · ${String(data.at).replace('T', ' ')}`
                : 'OODA: not run yet';
        } catch (err) {
            arcadeOodaStatus.textContent = 'OODA: unavailable';
        }
    }

    async function loadArcadeCandidates() {
        if (!arcadeCandidatesList) return;
        arcadeCandidatesList.innerHTML = '<div style="font-size:0.72rem; color:var(--text-muted);">Scanning benchmark results…</div>';
        try {
            const res = await fetch('/api/arcade/candidates');
            const data = await res.json();
            if (!data.success) throw new Error(data.error || 'failed');
            arcadeCandidateCache = data.candidates || [];
            renderArcadeCandidates();
        } catch (err) {
            arcadeCandidatesList.innerHTML = `<div style="font-size:0.72rem; color:#f87171;">Could not load benchmark games: ${escapeHtml(err.message)}</div>`;
        }
    }

    function renderArcadeCandidates() {
        if (!arcadeCandidatesList) return;
        const q = (arcadeCandidateSearch?.value || '').trim().toLowerCase();
        const rows = arcadeCandidateCache
            .filter(c => !q || `${c.title} ${c.model} ${c.test_id}`.toLowerCase().includes(q))
            .slice(0, 80);
        if (!rows.length) {
            arcadeCandidatesList.innerHTML = '<div style="font-size:0.72rem; color:var(--text-muted);">No matching benchmark games.</div>';
            return;
        }
        arcadeCandidatesList.innerHTML = '';
        rows.forEach(c => {
            const row = document.createElement('div');
            row.style.cssText = 'display:flex; align-items:center; gap:0.5rem; background:#0f172a; border:1px solid var(--border-color); border-radius:6px; padding:0.4rem 0.55rem; font-size:0.74rem;';
            const info = document.createElement('div');
            info.style.cssText = 'flex:1; min-width:0;';
            const score = c.benchmark_score == null ? '-' : Number(c.benchmark_score).toFixed(1);
            const mobile = c.mobile_ready ? `📱 ${c.mobile_score}` : '🖥 desktop';
            info.innerHTML = `<strong style="color:white;">${escapeHtml(c.title || c.slug)}</strong>` +
                `<div style="color:var(--text-muted); font-size:0.68rem;">${escapeHtml(c.model || '')} · ★ ${score} · ${mobile}${c.curated ? ' · on shelf' : c.published ? ' · hidden' : ''}</div>`;
            row.appendChild(info);
            if (!c.published) {
                const add = document.createElement('button');
                add.textContent = 'Add';
                add.className = 'btn btn-secondary btn-sm';
                add.addEventListener('click', async () => {
                    add.disabled = true;
                    add.textContent = 'Adding…';
                    try {
                        const r = await fetch('/api/arcade/publish', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify(c)
                        });
                        const d = await r.json();
                        if (!d.success) throw new Error(d.error || 'publish failed');
                        showToast(`Added ${c.title || c.slug}`, 'success');
                        await loadArcadeGames();
                        await loadArcadeCandidates();
                        await loadArcadeOodaStatus();
                    } catch (err) {
                        add.disabled = false;
                        add.textContent = 'Add';
                        showToast(`Add failed: ${err.message}`, 'error');
                    }
                });
                row.appendChild(add);
            } else if (!c.curated) {
                const show = document.createElement('button');
                show.textContent = 'Show';
                show.className = 'btn btn-secondary btn-sm';
                show.title = 'Put this game back on the family shelf without touching its scores';
                show.addEventListener('click', async () => {
                    show.disabled = true;
                    try {
                        const r = await fetch('/api/arcade/curate', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ slug: c.slug, curated: true })
                        });
                        const d = await r.json();
                        if (!d.success) throw new Error(d.error || 'show failed');
                        showToast(`Added ${c.title || c.slug} back to the arcade`, 'success');
                        await loadArcadeGames();
                        await loadArcadeCandidates();
                        await loadArcadeOodaStatus();
                    } catch (err) {
                        show.disabled = false;
                        showToast(`Show failed: ${err.message}`, 'error');
                    }
                });
                row.appendChild(show);
            } else {
                const badge = document.createElement('span');
                badge.textContent = 'On shelf';
                badge.style.cssText = 'font-size:0.68rem; color:var(--text-muted);';
                row.appendChild(badge);
            }
            arcadeCandidatesList.appendChild(row);
        });
    }

    if (arcadeCandidateSearch) {
        arcadeCandidateSearch.addEventListener('input', renderArcadeCandidates);
    }

    if (btnOodaArcade) {
        btnOodaArcade.addEventListener('click', async () => {
            btnOodaArcade.disabled = true;
            btnOodaArcade.textContent = '◎ Observing…';
            try {
                const r = await fetch('/api/arcade/ooda/refresh', { method: 'POST' });
                const d = await r.json();
                if (!d.success) throw new Error(d.error || 'OODA refresh failed');
                showToast(`OODA added ${(d.added || []).length} game(s)`, 'success');
                await loadArcadeGames();
                await loadArcadeCandidates();
                await loadArcadeOodaStatus();
            } catch (err) {
                showToast(`OODA failed: ${err.message}`, 'error');
            } finally {
                btnOodaArcade.disabled = false;
                btnOodaArcade.textContent = '◎ OODA refresh';
            }
        });
    }

    if (btnRefreshArcade) {
        btnRefreshArcade.addEventListener('click', async () => {
            await loadArcadeGames();
            await loadArcadeCandidates();
            await loadArcadeOodaStatus();
        });
    }

    async function loadLlmServerSettings() {
        try {
            const res = await fetch('/api/settings/llm-server');
            if (!res.ok) return;
            const data = await res.json();
            if (inputLlmBudget && data.budget != null) inputLlmBudget.value = data.budget;
            if (inputLlmFormat && data.format) inputLlmFormat.value = data.format;
            if (llmServerCurrent) {
                llmServerCurrent.textContent =
                    `Saved: budget=${data.budget ?? '(unset)'} format=${data.format ?? '(unset)'} | ` +
                    `Running server: budget=${data.live_budget ?? '(unknown)'} format=${data.live_format ?? '(unknown)'}` +
                    (data.needs_apply ? ' - ⚠ differs, press Save & Apply.' : ' - in sync.');
            }
            if (badgeStatusLlmServer) {
                if (data.budget == null || data.format == null) {
                    badgeStatusLlmServer.className = 'badge badge-warning';
                    badgeStatusLlmServer.textContent = 'Unset';
                } else if (data.needs_apply) {
                    badgeStatusLlmServer.className = 'badge badge-warning';
                    badgeStatusLlmServer.textContent = 'Needs Apply';
                } else {
                    badgeStatusLlmServer.className = 'badge badge-success';
                    badgeStatusLlmServer.textContent = 'Applied';
                }
            }
        } catch (err) {
            console.error('Error loading llm-server settings:', err);
        }
    }

    if (btnSaveLlmServer) {
        btnSaveLlmServer.addEventListener('click', async () => {
            const show = (msg, ok) => {
                if (testResultLlmServer) {
                    testResultLlmServer.style.display = 'block';
                    testResultLlmServer.style.color = ok ? '#4ade80' : '#f87171';
                    testResultLlmServer.textContent = msg;
                }
            };
            const budget = parseInt(inputLlmBudget?.value, 10);
            const format = inputLlmFormat?.value;
            if (!Number.isInteger(budget) || budget < 0) {
                show('Enter a budget in tokens (whole number, 0 or more).', false);
                return;
            }
            try {
                btnSaveLlmServer.disabled = true;
                btnSaveLlmServer.textContent = 'Applying (recreates server)...';
                const res = await fetch('/api/settings/llm-server', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ budget, format })
                });
                const data = await res.json();
                if (data.success) {
                    show(`Saved budget=${data.budget} format=${data.format}; server recreated and applying.`, true);
                    showToast('LLM server reasoning settings applied.', 'success');
                } else {
                    show(data.error || 'Save failed.', false);
                }
            } catch (err) {
                show(`Error saving: ${err.message}`, false);
            } finally {
                btnSaveLlmServer.disabled = false;
                btnSaveLlmServer.textContent = '💾 Save & Apply';
                await loadLlmServerSettings();
            }
        });
    }

    if (btnGenerateAlpacaToken) {
        btnGenerateAlpacaToken.addEventListener('click', async () => {
            try {
                const res = await fetch('/api/online/providers/alpaca/generate', { method: 'POST' });
                const data = await res.json();
                if (data.token && inputAlpacaKey) {
                    inputAlpacaKey.value = data.token;
                    updateAlpacaSnippet(data.token);
                    if (badgeStatusAlpaca) {
                        badgeStatusAlpaca.className = 'badge badge-warning';
                        badgeStatusAlpaca.textContent = 'Unsaved Token';
                    }
                    showToast('Generated new Alpaca Proxy token! Click Save to apply.', 'info');
                }
            } catch (err) {
                showToast(`Failed to generate token: ${err.message}`, 'error');
            }
        });
    }

    if (btnCopyAlpacaToken) {
        btnCopyAlpacaToken.addEventListener('click', async () => {
            const token = inputAlpacaKey?.value.trim();
            if (token) {
                const ok = await copyTextToClipboard(token);
                showToast(
                    ok ? 'Alpaca API token copied to clipboard!' : 'Failed to copy token to clipboard',
                    ok ? 'success' : 'error'
                );
            } else {
                showToast('No token set to copy', 'warning');
            }
        });
    }

    if (btnClearAlpacaToken) {
        btnClearAlpacaToken.addEventListener('click', () => {
            if (inputAlpacaKey) {
                inputAlpacaKey.value = '';
                updateAlpacaSnippet('');
                if (badgeStatusAlpaca) {
                    badgeStatusAlpaca.className = 'badge badge-secondary';
                    badgeStatusAlpaca.textContent = 'Public / No Auth';
                }
                showToast('Alpaca token cleared. Click Save to set proxy to public access.', 'info');
            }
        });
    }

    if (inputAlpacaKey) {
        inputAlpacaKey.addEventListener('input', () => {
            updateAlpacaSnippet(inputAlpacaKey.value.trim());
        });
    }

    // ---------- Thermal Watchdog settings ----------
    async function loadThermalWatchdog() {
        const enabled = document.getElementById('thermal-watchdog-enabled');
        if (!enabled) return;
        try {
            const res = await fetch('/api/thermal/watchdog', { signal: AbortSignal.timeout(8000) });
            const data = await res.json();
            if (data.error) return;
            const cfg = data.config || {};
            enabled.checked = !!cfg.enabled;
            document.getElementById('thermal-watchdog-abort').value = cfg.abort_c ?? 93;
            document.getElementById('thermal-watchdog-throttle').value = cfg.throttle_c ?? 85;
            document.getElementById('thermal-watchdog-resume').value = cfg.resume_c ?? 78;
            document.getElementById('thermal-watchdog-poll').value = cfg.poll_s ?? 5;
            const live = document.getElementById('thermal-watchdog-live');
            const t = data.temps || {};
            const fmt = (v) => (v === undefined || v === null ? '?' : `${Math.round(v)}°C`);
            live.textContent = `Live: CPU ${fmt(t.cpu)} / GPU ${fmt(t.gpu)}`;
        } catch (e) { /* card stays with defaults when the endpoint is unreachable */ }
    }

    const btnSaveThermal = document.getElementById('btn-save-thermal');
    if (btnSaveThermal) {
        btnSaveThermal.addEventListener('click', async () => {
            const payload = {
                enabled: document.getElementById('thermal-watchdog-enabled').checked,
                abort_c: parseFloat(document.getElementById('thermal-watchdog-abort').value),
                throttle_c: parseFloat(document.getElementById('thermal-watchdog-throttle').value),
                resume_c: parseFloat(document.getElementById('thermal-watchdog-resume').value),
                poll_s: parseFloat(document.getElementById('thermal-watchdog-poll').value),
            };
            try {
                const res = await fetch('/api/thermal/watchdog', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                });
                const data = await res.json();
                if (data.error) {
                    showToast('Failed to save watchdog settings: ' + data.error, 'error');
                } else {
                    showToast(
                        data.config.enabled
                            ? `Watchdog ON: abort ${data.config.abort_c}°C, throttle ${data.config.throttle_c}°C, resume ${data.config.resume_c}°C`
                            : 'Watchdog OFF - benchmark runs are NOT thermally protected!',
                        data.config.enabled ? 'success' : 'error'
                    );
                }
            } catch (e) {
                showToast('Failed to save watchdog settings', 'error');
            }
        });
        loadThermalWatchdog();
    }

    if (btnOpenApiKeys) {
        btnOpenApiKeys.addEventListener('click', () => {
            if (apiKeysModal) apiKeysModal.classList.add('open');
            loadApiKeysStatus();
        });
    }

    function closeApiKeysModal() {
        if (apiKeysModal) apiKeysModal.classList.remove('open');
    }

    if (apiKeysClose) apiKeysClose.addEventListener('click', closeApiKeysModal);
    if (btnCancelApiKeys) btnCancelApiKeys.addEventListener('click', closeApiKeysModal);
    if (apiKeysModal) {
        apiKeysModal.addEventListener('click', (e) => {
            if (e.target === apiKeysModal) closeApiKeysModal();
        });
    }

    // Helper to run connection tests with visual feedback
    async function runProviderTest(provider, customKeys, resultElem, badgeElem) {
        if (!resultElem) return;
        resultElem.style.display = 'block';
        resultElem.style.color = '#93c5fd';
        resultElem.innerHTML = '⏳ Testing connection...';

        try {
            const res = await fetch('/api/online/providers/test', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ provider: provider, keys: customKeys })
            });
            const data = await res.json();

            if (data.success) {
                resultElem.style.color = '#4ade80';
                resultElem.innerHTML = `<span>✅ ${escapeHtml(data.message || 'Connection successful!')}</span>`;
                if (provider && provider !== 'alpaca') {
                    const browseBtn = document.createElement('button');
                    browseBtn.type = 'button';
                    browseBtn.className = 'btn btn-primary btn-xs';
                    browseBtn.style.marginLeft = '0.5rem';
                    browseBtn.style.marginTop = '0.35rem';
                    browseBtn.textContent = '🌐 Browse & Select Models →';
                    browseBtn.addEventListener('click', () => openOnlineModelsForProvider(provider));
                    resultElem.appendChild(browseBtn);
                }
                if (badgeElem) {
                    badgeElem.className = 'badge badge-success';
                    badgeElem.textContent = 'Active';
                }
            } else {
                resultElem.style.color = '#f87171';
                resultElem.innerHTML = `❌ ${data.error || 'Connection failed'}`;
                if (badgeElem) {
                    badgeElem.className = 'badge badge-danger';
                    badgeElem.textContent = 'Failed';
                }
            }
        } catch (err) {
            resultElem.style.color = '#f87171';
            resultElem.innerHTML = `❌ Network error: ${err.message}`;
        }
    }

    if (btnTestOpenrouter) {
        btnTestOpenrouter.addEventListener('click', () => {
            const key = inputOpenrouterKey?.value.trim();
            runProviderTest('openrouter', key ? { openrouter_api_key: key } : {}, testResultOpenrouter, badgeStatusOpenrouter);
        });
    }

    if (btnTestHuggingface) {
        btnTestHuggingface.addEventListener('click', () => {
            const key = inputHuggingfaceToken?.value.trim();
            runProviderTest('huggingface', key ? { huggingface_token: key } : {}, testResultHuggingface, badgeStatusHuggingface);
        });
    }

    if (btnTestCloudflare) {
        btnTestCloudflare.addEventListener('click', () => {
            const token = inputCloudflareToken?.value.trim();
            const account = inputCloudflareAccount?.value.trim();
            const keys = {};
            if (token) keys.cloudflare_api_token = token;
            if (account) keys.cloudflare_account_id = account;
            runProviderTest('cloudflare', keys, testResultCloudflare, badgeStatusCloudflare);
        });
    }

    if (btnTestOpencode) {
        btnTestOpencode.addEventListener('click', () => {
            const url = inputOpencodeBaseUrl?.value.trim();
            const key = inputOpencodeKey?.value.trim();
            const keys = {};
            if (url) keys.opencode_zen_base_url = url;
            if (key) keys.opencode_zen_api_key = key;
            runProviderTest('opencode_zen', keys, testResultOpencode, badgeStatusOpencode);
        });
    }

    if (btnTestGroq) {
        btnTestGroq.addEventListener('click', () => {
            const key = inputGroqKey?.value.trim();
            runProviderTest('groq', key ? { groq_api_key: key } : {}, testResultGroq, badgeStatusGroq);
        });
    }

    if (btnTestOrcarouter) {
        btnTestOrcarouter.addEventListener('click', () => {
            const key = inputOrcarouterKey?.value.trim();
            runProviderTest('orcarouter', key ? { orcarouter_api_key: key } : {}, testResultOrcarouter, badgeStatusOrcarouter);
        });
    }

    if (btnTestGemini) {
        btnTestGemini.addEventListener('click', () => {
            const key = inputGeminiKey?.value.trim();
            runProviderTest('gemini', key ? { gemini_api_key: key } : {}, testResultGemini, badgeStatusGemini);
        });
    }

    if (btnSaveApiKeys) {
        btnSaveApiKeys.addEventListener('click', async () => {
            const payload = {};
            if (inputAlpacaKey) payload.alpaca_api_key = inputAlpacaKey.value.trim();
            if (inputOpenrouterKey?.value.trim()) payload.openrouter_api_key = inputOpenrouterKey.value.trim();
            if (inputHuggingfaceToken?.value.trim()) payload.huggingface_token = inputHuggingfaceToken.value.trim();
            if (inputCloudflareToken?.value.trim()) payload.cloudflare_api_token = inputCloudflareToken.value.trim();
            if (inputCloudflareAccount?.value.trim()) payload.cloudflare_account_id = inputCloudflareAccount.value.trim();
            if (inputOpencodeBaseUrl?.value.trim()) payload.opencode_zen_base_url = inputOpencodeBaseUrl.value.trim();
            if (inputOpencodeKey?.value.trim()) payload.opencode_zen_api_key = inputOpencodeKey.value.trim();
            if (inputGroqKey?.value.trim()) payload.groq_api_key = inputGroqKey.value.trim();
            if (inputOrcarouterKey?.value.trim()) payload.orcarouter_api_key = inputOrcarouterKey.value.trim();
            if (inputGeminiKey?.value.trim()) payload.gemini_api_key = inputGeminiKey.value.trim();

            try {
                btnSaveApiKeys.disabled = true;
                btnSaveApiKeys.textContent = 'Saving...';
                const res = await fetch('/api/online/providers/save', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();
                if (data.success) {
                    showToast('Credentials and security settings saved successfully!', 'success');
                    closeApiKeysModal();
                    await loadModels();
                } else {
                    showToast(`Failed to save credentials: ${data.error}`, 'error');
                }
            } catch (err) {
                showToast(`Error saving credentials: ${err.message}`, 'error');
            } finally {
                btnSaveApiKeys.disabled = false;
                btnSaveApiKeys.textContent = '💾 Save Credentials';
            }
        });
    }

    // LIVE ONLINE MODELS EXPLORER CONTROLLER
    const btnOpenOnlineModels = document.getElementById('btn-open-online-models');
    const onlineModelsModal = document.getElementById('online-models-modal');
    const onlineModelsClose = document.getElementById('online-models-close');
    const btnCancelOnlineModels = document.getElementById('btn-cancel-online-models');
    const btnSaveOnlineSelection = document.getElementById('btn-save-online-selection');
    const btnFetchLiveModels = document.getElementById('btn-fetch-live-models');
    const onlineProviderFilter = document.getElementById('online-provider-filter');
    const onlineModelsSearchInput = document.getElementById('online-models-search-input');
    const onlineFreeOnlyToggle = document.getElementById('online-free-only-toggle');
    const onlineModelsResultsContainer = document.getElementById('online-models-results-container');
    const onlineResultsCount = document.getElementById('online-results-count');
    const onlineSelectedCount = document.getElementById('online-selected-count');
    const btnSelectAllOnline = document.getElementById('btn-select-all-online');
    const btnClearOnlineSelection = document.getElementById('btn-clear-online-selection');

    let currentOnlineCatalog = [];
    let selectedOnlineModelMap = new Map(); // id -> model object

    async function loadSelectedOnlineModels() {
        try {
            const res = await fetch('/api/online/models/selected');
            if (res.ok) {
                const data = await res.json();
                selectedOnlineModelMap.clear();
                (data.models || []).forEach(m => {
                    if (m.id) selectedOnlineModelMap.set(m.id, m);
                });
                updateOnlineSelectionCounter();
            }
        } catch (err) {
            console.error('Error loading selected online models:', err);
        }
    }

    function updateOnlineSelectionCounter() {
        if (onlineSelectedCount) {
            onlineSelectedCount.textContent = selectedOnlineModelMap.size;
        }
    }

    async function fetchLiveOnlineModels() {
        if (!onlineModelsResultsContainer) return;
        onlineModelsResultsContainer.innerHTML = `
            <div style="text-align:center; color:var(--text-muted); font-size:0.85rem; padding:2.5rem;">
                <div class="loader" style="width:28px; height:28px; border-width:3px; display:inline-block; margin-bottom:0.5rem;"></div>
                <div>Fetching live models from remote providers...</div>
            </div>`;

        const provider = onlineProviderFilter?.value || 'all';
        const query = onlineModelsSearchInput?.value.trim() || '';
        const freeOnly = onlineFreeOnlyToggle?.checked || false;

        try {
            const url = `/api/online/models/search?provider=${encodeURIComponent(provider)}&query=${encodeURIComponent(query)}&free_only=${freeOnly}`;
            const res = await fetch(url);
            const data = await res.json();
            currentOnlineCatalog = data.models || [];

            if (onlineResultsCount) onlineResultsCount.textContent = currentOnlineCatalog.length;
            renderOnlineModelResults(currentOnlineCatalog);
        } catch (err) {
            onlineModelsResultsContainer.innerHTML = `
                <div style="text-align:center; color:#f87171; padding:2rem;">
                    Failed to discover online models: ${err.message}
                </div>`;
        }
    }

    function renderOnlineModelResults(models) {
        if (!onlineModelsResultsContainer) return;
        onlineModelsResultsContainer.innerHTML = '';

        if (!models || models.length === 0) {
            onlineModelsResultsContainer.innerHTML = `
                <div style="text-align:center; color:var(--text-muted); font-size:0.85rem; padding:2.5rem;">
                    No models matched the current filter. Try adjusting your search query or provider.
                </div>`;
            return;
        }

        models.forEach(m => {
            const isChecked = selectedOnlineModelMap.has(m.id);
            const card = document.createElement('div');
            card.style.cssText = `
                display: flex;
                align-items: flex-start;
                gap: 0.75rem;
                background: #090d16;
                border: 1px solid ${isChecked ? 'var(--color-primary)' : 'var(--border-color)'};
                border-radius: 8px;
                padding: 0.65rem 0.85rem;
                transition: all 0.15s ease;
                cursor: pointer;
            `;

            const chk = document.createElement('input');
            chk.type = 'checkbox';
            chk.checked = isChecked;
            chk.style.width = '18px';
            chk.style.height = '18px';
            chk.style.flexShrink = '0';
            chk.style.marginTop = '0.15rem';
            chk.style.accentColor = 'var(--color-primary)';
            chk.style.cursor = 'pointer';

            const info = document.createElement('div');
            info.style.flex = '1';
            info.style.minWidth = '0';
            info.style.display = 'flex';
            info.style.flexDirection = 'column';
            info.style.gap = '0.25rem';

            const headerRow = document.createElement('div');
            headerRow.style.display = 'flex';
            headerRow.style.alignItems = 'center';
            headerRow.style.gap = '0.5rem';
            headerRow.style.flexWrap = 'wrap';

            const title = document.createElement('strong');
            title.style.color = 'white';
            title.style.fontSize = '0.84rem';
            title.style.overflowWrap = 'anywhere';
            title.textContent = m.label || m.name;

            const provBadge = document.createElement('span');
            provBadge.style.fontSize = '0.65rem';
            provBadge.style.padding = '1px 6px';
            provBadge.style.borderRadius = '4px';
            provBadge.style.fontWeight = '600';
            if (m.provider === 'openrouter') {
                provBadge.style.background = 'rgba(99, 102, 241, 0.2)';
                provBadge.style.color = '#818cf8';
                provBadge.textContent = 'OpenRouter';
            } else if (m.provider === 'huggingface') {
                provBadge.style.background = 'rgba(234, 179, 8, 0.2)';
                provBadge.style.color = '#fde047';
                provBadge.textContent = 'Hugging Face';
            } else if (m.provider === 'cloudflare') {
                provBadge.style.background = 'rgba(249, 115, 22, 0.2)';
                provBadge.style.color = '#fb923c';
                provBadge.textContent = 'Cloudflare';
            } else if (m.provider === 'groq') {
                provBadge.style.background = 'rgba(255, 87, 34, 0.2)';
                provBadge.style.color = '#ffab91';
                provBadge.textContent = 'Groq';
            } else if (m.provider === 'orcarouter') {
                provBadge.style.background = 'rgba(45, 212, 191, 0.2)';
                provBadge.style.color = '#5eead4';
                provBadge.textContent = 'OrcaRouter';
            } else if (m.provider === 'gemini') {
                provBadge.style.background = 'rgba(56, 189, 248, 0.2)';
                provBadge.style.color = '#7dd3fc';
                provBadge.textContent = 'Gemini';
            } else if (m.provider === 'opencode') {
                provBadge.style.background = 'rgba(163, 230, 53, 0.2)';
                provBadge.style.color = '#bef264';
                provBadge.textContent = 'OpenCode CLI';
            } else if (m.provider === 'opencode_zen') {
                provBadge.style.background = 'rgba(168, 85, 247, 0.2)';
                provBadge.style.color = '#c084fc';
                provBadge.textContent = 'OpenCode Zen';
            } else {
                provBadge.style.background = 'rgba(148, 163, 184, 0.2)';
                provBadge.style.color = '#cbd5e1';
                provBadge.textContent = m.provider || 'Online';
            }

            const freeBadge = document.createElement('span');
            freeBadge.style.fontSize = '0.65rem';
            freeBadge.style.padding = '1px 6px';
            freeBadge.style.borderRadius = '4px';
            freeBadge.style.fontWeight = '700';
            const tierText = m.free_tier || (m.free ? 'FREE' : (m.pricing_label || 'Paid Tier'));
            if (m.free) {
                freeBadge.style.background = 'rgba(34, 197, 94, 0.2)';
                freeBadge.style.color = '#4ade80';
                freeBadge.textContent = tierText;
            } else {
                freeBadge.style.background = 'rgba(56, 189, 248, 0.2)';
                freeBadge.style.color = '#38bdf8';
                freeBadge.textContent = tierText;
            }

            const ctxBadge = document.createElement('span');
            ctxBadge.style.fontSize = '0.65rem';
            ctxBadge.style.color = 'var(--text-muted)';
            if (m.context_length) {
                const kCtx = Math.round(m.context_length / 1024);
                ctxBadge.textContent = `${kCtx > 0 ? kCtx + 'k' : m.context_length} ctx`;
            }

            headerRow.appendChild(title);
            headerRow.appendChild(provBadge);
            headerRow.appendChild(freeBadge);
            if (ctxBadge.textContent) headerRow.appendChild(ctxBadge);

            const modelIdText = document.createElement('div');
            modelIdText.style.fontFamily = 'monospace';
            modelIdText.style.fontSize = '0.72rem';
            modelIdText.style.color = '#94a3b8';
            modelIdText.style.overflowWrap = 'anywhere';
            modelIdText.style.wordBreak = 'break-word';
            modelIdText.textContent = m.id;

            const desc = document.createElement('div');
            desc.style.fontSize = '0.74rem';
            desc.style.color = 'var(--text-muted)';
            desc.style.lineHeight = '1.35';
            desc.textContent = m.description || '';

            info.appendChild(headerRow);
            info.appendChild(modelIdText);
            if (m.description) info.appendChild(desc);

            card.appendChild(chk);
            card.appendChild(info);

            function toggleSelection() {
                if (selectedOnlineModelMap.has(m.id)) {
                    selectedOnlineModelMap.delete(m.id);
                    chk.checked = false;
                    card.style.borderColor = 'var(--border-color)';
                } else {
                    selectedOnlineModelMap.set(m.id, m);
                    chk.checked = true;
                    card.style.borderColor = 'var(--color-primary)';
                }
                updateOnlineSelectionCounter();
            }

            // Prevent checkbox click from bubbling to card.click and double-toggling back off
            chk.addEventListener('click', (e) => {
                e.stopPropagation();
            });
            chk.addEventListener('change', (e) => {
                e.stopPropagation();
                if (chk.checked) {
                    selectedOnlineModelMap.set(m.id, m);
                    card.style.borderColor = 'var(--color-primary)';
                } else {
                    selectedOnlineModelMap.delete(m.id);
                    card.style.borderColor = 'var(--border-color)';
                }
                updateOnlineSelectionCounter();
            });

            card.addEventListener('click', toggleSelection);
            onlineModelsResultsContainer.appendChild(card);
        });
    }

    async function openOnlineModelsForProvider(providerName = 'all') {
        closeApiKeysModal();
        if (onlineProviderFilter && providerName) {
            const hasOption = Array.from(onlineProviderFilter.options || []).some(o => o.value === providerName);
            onlineProviderFilter.value = hasOption ? providerName : 'all';
        }
        if (onlineModelsModal) onlineModelsModal.classList.add('open');
        await loadSelectedOnlineModels();
        await fetchLiveOnlineModels();
    }

    if (btnOpenOnlineModels) {
        btnOpenOnlineModels.addEventListener('click', () => openOnlineModelsForProvider(onlineProviderFilter?.value || 'all'));
    }

    function closeOnlineModelsModal() {
        if (onlineModelsModal) onlineModelsModal.classList.remove('open');
    }

    if (onlineModelsClose) onlineModelsClose.addEventListener('click', closeOnlineModelsModal);
    if (btnCancelOnlineModels) btnCancelOnlineModels.addEventListener('click', closeOnlineModelsModal);
    if (onlineModelsModal) {
        onlineModelsModal.addEventListener('click', (e) => {
            if (e.target === onlineModelsModal) closeOnlineModelsModal();
        });
    }

    if (btnFetchLiveModels) btnFetchLiveModels.addEventListener('click', fetchLiveOnlineModels);
    if (onlineProviderFilter) onlineProviderFilter.addEventListener('change', fetchLiveOnlineModels);
    if (onlineFreeOnlyToggle) onlineFreeOnlyToggle.addEventListener('change', fetchLiveOnlineModels);

    let onlineSearchDebounce = null;
    if (onlineModelsSearchInput) {
        onlineModelsSearchInput.addEventListener('input', () => {
            clearTimeout(onlineSearchDebounce);
            onlineSearchDebounce = setTimeout(fetchLiveOnlineModels, 300);
        });
        onlineModelsSearchInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                clearTimeout(onlineSearchDebounce);
                fetchLiveOnlineModels();
            }
        });
    }

    if (btnSelectAllOnline) {
        btnSelectAllOnline.addEventListener('click', () => {
            currentOnlineCatalog.forEach(m => {
                if (m.id) selectedOnlineModelMap.set(m.id, m);
            });
            renderOnlineModelResults(currentOnlineCatalog);
            updateOnlineSelectionCounter();
        });
    }

    if (btnClearOnlineSelection) {
        btnClearOnlineSelection.addEventListener('click', () => {
            selectedOnlineModelMap.clear();
            renderOnlineModelResults(currentOnlineCatalog);
            updateOnlineSelectionCounter();
        });
    }

    if (btnSaveOnlineSelection) {
        btnSaveOnlineSelection.addEventListener('click', async () => {
            const modelsToSave = Array.from(selectedOnlineModelMap.values());
            try {
                btnSaveOnlineSelection.disabled = true;
                btnSaveOnlineSelection.textContent = 'Saving...';
                const res = await fetch('/api/online/models/selected', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ models: modelsToSave })
                });
                const data = await res.json();
                if (data.success) {
                    showToast(`Updated benchmark models (${modelsToSave.length} online models selected)`, 'success');
                    closeOnlineModelsModal();
                    await loadModels();
                } else {
                    showToast(`Failed to save model selection: ${data.error}`, 'error');
                }
            } catch (err) {
                showToast(`Error saving model selection: ${err.message}`, 'error');
            } finally {
                btnSaveOnlineSelection.disabled = false;
                btnSaveOnlineSelection.textContent = '✅ Save Benchmark Selection';
            }
        });
    }

    // Listen for hashchange event to handle back/forward navigation
    window.addEventListener('hashchange', () => {
        const hash = tabOfHash();
        if (validTabs.includes(hash)) {
            switchTab(hash);
        }
    });

    // Leaderboard row selection shows the corresponding detailed results tab
    document.addEventListener('leaderboard:select', (e) => {
        const { model, isGeneral } = e.detail || {};
        if (!model) return;
        try {
            if (isGeneral) {
                renderDetailsSection(currentResults, model);
                const sel = document.getElementById('model-tabs');
                if (sel) {
                    sel.value = [...sel.options].find(o => o.value === model || o.value.includes(model))?.value || '';
                    sel.dispatchEvent(new Event('change'));
                }
            } else {
                renderSharedDetailsSection(currentSharedResults, model);
                const sel = document.getElementById('shared-model-tabs');
                if (sel) {
                    sel.value = [...sel.options].find(o => o.value === model || o.value.includes(model))?.value || '';
                    sel.dispatchEvent(new Event('change'));
                }
            }
        } catch (_) { /* ignore */ }
    });

    // Leaderboard view mode toggle: Top 10 (default) vs Show All
    document.querySelectorAll('.lb-show-top, .lb-show-all').forEach(btn => {
        btn.addEventListener('click', () => {
            const isGeneral = btn.dataset.lb === 'general';
            const mode = btn.dataset.mode;
            if (isGeneral) LB_MODE.general = mode; else LB_MODE.shared = mode;
            const group = btn.parentElement;
            group.querySelectorAll('.lb-show-top, .lb-show-all').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            if (isGeneral) {
                renderGeneralLeaderboard(currentResults);
            } else {
                renderSharedLeaderboard(currentSharedResults);
            }
        });
    });

    // Compare bar controls
    [['general', true], ['shared', false]].forEach(([key, isGeneral]) => {
        const clearBtn = document.getElementById(`${key}-lb-compare-clear`);
        if (clearBtn) clearBtn.addEventListener('click', () => {
            LB_SELECTION[key].clear();
            updateLbCompareBar(isGeneral);
            renderLeaderboardComparePanel(isGeneral);
            if (isGeneral) renderGeneralLeaderboard(currentResults);
            else renderSharedLeaderboard(currentSharedResults);
        });
        const goBtn = document.getElementById(`${key}-lb-compare-go`);
        if (goBtn) goBtn.addEventListener('click', () => {
            const panel = document.getElementById(`${key}-lb-compare-panel`);
            if (panel) panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        });
    });
});

// ═══════════════════════════ SHARED TAB STATE ══════════════════════════════
// Which dashboard tab is showing. This has to live at module scope, not inside
// the DOMContentLoaded closure above: the Audio Studio's status poller is
// defined below the closure and reads activeTab to stop itself when the user
// navigates away. While activeTab was a closure-local `let`, that read threw
// `ReferenceError: activeTab is not defined` on every 15s tick - the interval
// is set up outside the callback, so the throw neither stopped the timer nor
// surfaced anywhere except the console, and the Audio Studio status silently
// stopped refreshing. Same class of bug as the `applyAnalysisRec` inline-onclick
// defect: a name used across the closure boundary.
let activeTab = 'monitor'; // 'monitor', 'general', 'shared', 'tests', 'audio', 'podcast', ...

// ═══════════════════════ RESOURCE ANALYSIS ═══════════════════════
// Module scope, not inside the DOMContentLoaded closure: the Resource Analysis
// card's "Apply to Profile" button has to reach it, and an inline `onclick`
// cannot see closure variables.
async function applyAnalysisRec(modelAlias, recommendations) {
    try {
        const res = await fetch('/api/telemetry/recommendations/apply', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model: modelAlias, recommendations })
        });
        const data = await res.json();
        if (data.status === 'success') {
            showToast(`✅ Applied settings for ${modelAlias}. Reload model to activate.`, 'success');
        } else {
            showToast(`❌ Failed to apply: ${data.error || 'Unknown error'}`, 'error');
        }
    } catch (err) {
        showToast(`❌ Apply failed: ${err.message}`, 'error');
    }
}

// ═══════════════════════════ AUDIO STUDIO ═══════════════════════════
// Speech and music, each with a lifelike engine and a fast fallback: Breeze
// TTS 2 (through the proxy) or Kokoro-82M for speech, ACE-Step 1.5 (through
// the proxy) or MusicGen-small for music. Models load on demand server-side
// and unload when idle, so VRAM stays available for llama-server.

let _audioStatusTimer = null;
let _audioStatus = null;   // the last /api/audio/status body, for the engine pickers
let _lastSongB64 = '';     // base64 of the song in the player, for stem extraction

function initAudioStudio() {
    if (!document.getElementById('btn-tts-run').dataset.wired) {
        wireAudioStudio();
    }
    refreshAudioStatus();
    if (_audioStatusTimer) clearInterval(_audioStatusTimer);
    _audioStatusTimer = setInterval(() => {
        if (document.hidden) return;
        if (!activeTab || activeTab !== 'audio') {
            clearInterval(_audioStatusTimer);
            _audioStatusTimer = null;
            return;
        }
        refreshAudioStatus();
    }, 15000);
}

let songEngine = false;

// A short piece is answered directly. A longer one is a job: asked for once, then looked at until it is done.
async function makeMusic(body) {
    const ask = async (path, options) => {
        const resp = await fetch(path, options);
        const data = await resp.json();
        if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
        return data;
    };
    const post = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
    if (body.duration_s <= 30) return ask('/api/audio/music', post);
    let job = await ask('/api/audio/music/jobs', post);
    while (job.status === 'queued' || job.status === 'running') {
        await new Promise(done => setTimeout(done, 2000));
        job = await ask(`/api/audio/music/jobs/${encodeURIComponent(job.id)}`);
    }
    if (job.status !== 'done') throw new Error('The song was cancelled.');
    return job;
}

// The engine pickers offer both voices at all times; the lifelike one is
// disabled (and the fast fallback becomes the default) when the stack cannot
// serve it, so the panel never presents an engine that would fail on click.
// This mirrors fillPodcastEngineSelect() in the Podcast Studio below.
function fillEngineSelect(sel, options, prefer) {
    if (!sel) return;
    const previous = sel.value;
    sel.innerHTML = '';
    for (const opt of options) {
        const el = document.createElement('option');
        el.value = opt.value;
        el.textContent = opt.label;
        el.disabled = opt.disabled;
        sel.appendChild(el);
    }
    if (previous && options.some(o => o.value === previous && !o.disabled)) sel.value = previous;
    else sel.value = prefer;
}

function fillTtsEngineSelect() {
    const breezeOnline = !!(_audioStatus && _audioStatus.breeze && _audioStatus.breeze.online);
    fillEngineSelect(document.getElementById('tts-engine'), [
        { value: 'breeze', label: breezeOnline ? 'Breeze TTS 2 (lifelike)' : 'Breeze TTS 2 (unavailable)', disabled: !breezeOnline },
        { value: 'kokoro', label: 'Kokoro (fast fallback)', disabled: false },
    ], breezeOnline ? 'breeze' : 'kokoro');
    applyTtsEngine();
}

function ttsEngine() {
    const sel = document.getElementById('tts-engine');
    return sel && sel.value === 'breeze' ? 'breeze' : 'kokoro';
}

function applyTtsEngine() {
    const engine = ttsEngine();
    const breeze = document.getElementById('tts-breeze-controls');
    const kokoro = document.getElementById('tts-kokoro-controls');
    const note = document.getElementById('tts-engine-note');
    if (breeze) breeze.hidden = engine !== 'breeze';
    if (kokoro) kokoro.hidden = engine !== 'kokoro';
    if (note) note.textContent = engine === 'breeze' ? 'Breeze TTS 2 · lifelike' : 'Kokoro-82M · 24 kHz';
}

function fillMusicEngineSelect() {
    fillEngineSelect(document.getElementById('music-engine-select'), [
        { value: 'ace-step', label: songEngine ? 'ACE-Step 1.5 (full song)' : 'ACE-Step 1.5 (unavailable)', disabled: !songEngine },
        { value: 'musicgen', label: 'MusicGen (quick clip)', disabled: false },
    ], songEngine ? 'ace-step' : 'musicgen');
    applyMusicEngine();
}

function musicEngine() {
    const sel = document.getElementById('music-engine-select');
    return sel && sel.value === 'ace-step' ? 'ace-step' : 'musicgen';
}

function applyMusicEngine() {
    const ace = musicEngine() === 'ace-step';
    const aceControls = document.getElementById('music-acestep-controls');
    const voice = document.getElementById('music-voice');
    const duration = document.getElementById('music-duration');
    if (aceControls) aceControls.hidden = !ace;
    // Singing is an ACE-Step feature; MusicGen cannot sing.
    if (voice) {
        voice.disabled = !ace;
        voice.title = ace ? '' : 'Singing needs the song engine, which is not set up here.';
    }
    // MusicGen is a 30-second-window model: cap the duration options.
    if (duration) {
        for (const opt of duration.options) opt.disabled = !ace && parseInt(opt.value, 10) > 30;
        if (!ace && parseInt(duration.value, 10) > 30) duration.value = '30';
    }
    applyStemVisibility();
}

// The stem row lives with the player, so it only shows once there is a song;
// separation is engine-agnostic (demucs), so it is offered for any song.
function applyStemVisibility() {
    const row = document.getElementById('music-stem-row');
    if (row) row.hidden = !_lastSongB64;
}

function wireAudioStudio() {
    const ttsBtn = document.getElementById('btn-tts-run');
    const musicBtn = document.getElementById('btn-music-run');
    const unloadBtn = document.getElementById('btn-audio-unload');
    const speed = document.getElementById('tts-speed');
    const speedVal = document.getElementById('tts-speed-val');
    if (!ttsBtn) return;
    ttsBtn.dataset.wired = '1';

    speed.addEventListener('input', () => { speedVal.textContent = parseFloat(speed.value).toFixed(2).replace(/0$/, '') + '×'; });

    ttsBtn.addEventListener('click', async () => {
        const text = document.getElementById('tts-text').value.trim();
        const meta = document.getElementById('tts-meta');
        if (!text) { meta.textContent = 'Enter some text first.'; return; }
        const refId = document.getElementById('tts-ref').value;
        const how = document.getElementById('tts-how').value.trim();
        if (ttsEngine() === 'breeze' && !refId && !how) {
            meta.textContent = 'Describe the voice, or pick a saved voice, first.';
            return;
        }
        ttsBtn.disabled = true; ttsBtn.textContent = '⏳ Synthesizing…';
        meta.textContent = '';
        try {
            let data;
            if (ttsEngine() === 'breeze') {
                // Breeze TTS 2 goes through the proxy, which clears both GPU
                // cards first. A saved voice reference wins over the description.
                const body = { text };
                if (refId) body.profile_id = refId;
                else body.how = how;
                const resp = await fetch('/api/audio/talk', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(body),
                });
                data = await resp.json();
                if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
                showAudio(data.audio_b64, 'alpaca-tts-breeze.wav');
                const took = data.meta && data.meta.took_s != null ? ` · ${data.meta.took_s}s to speak` : '';
                meta.textContent = `✅ Breeze TTS 2 · ${(data.meta && data.meta.speaker) || 'Narrator'}${took}`;
            } else {
                const resp = await fetch('/api/audio/tts', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text, voice: document.getElementById('tts-voice').value, speed: parseFloat(speed.value), clone: document.getElementById('tts-clone').value || undefined }),
                });
                data = await resp.json();
                if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
                showAudio(data.audio_b64, `alpaca-tts-${data.meta.voice}.wav`);
                meta.textContent = `✅ ${data.meta.duration_s}s · RTF ${data.meta.rtf} · ${data.meta.chunks} chunk(s) · ${data.meta.elapsed_s}s elapsed${data.meta.clone ? ' · voice: ' + data.meta.clone.name : ''}`;
            }
            refreshAudioStatus();
        } catch (err) {
            meta.textContent = '❌ ' + err.message;
        } finally {
            ttsBtn.disabled = false; ttsBtn.textContent = '🔊 Generate Speech';
        }
    });

    musicBtn.addEventListener('click', async () => {
        const prompt = document.getElementById('music-prompt').value.trim();
        const meta = document.getElementById('music-meta');
        if (!prompt) { meta.textContent = 'Describe the music you want first.'; return; }
        const seedRaw = document.getElementById('music-seed').value;
        const voice = document.getElementById('music-voice').value;
        const ownWords = document.getElementById('music-lyrics').value.trim();
        if (voice === 'own' && !ownWords) { meta.textContent = 'Write the words to sing first.'; return; }
        const durationS = parseInt(document.getElementById('music-duration').value, 10);
        const words = document.getElementById('music-words');
        words.hidden = true;
        musicBtn.disabled = true; musicBtn.textContent = '⏳ Composing…';
        meta.textContent = '';
        const started = Date.now();
        const clock = setInterval(() => { meta.textContent = `Making your music: ${Math.round((Date.now() - started) / 1000)} s`; }, 1000);
        try {
            let data;
            if (musicEngine() === 'ace-step') {
                // ACE-Step writes a whole song in one synchronous answer through
                // the proxy, which clears both GPU cards first.
                const body = { prompt, duration_s: durationS };
                if (voice) body.lyrics = voice === 'own' ? ownWords : 'auto';
                const bpmRaw = document.getElementById('music-bpm').value;
                if (bpmRaw) body.bpm = parseInt(bpmRaw, 10);
                const keyRaw = document.getElementById('music-key').value.trim();
                if (keyRaw) body.key = keyRaw;
                if (seedRaw) body.seed = parseInt(seedRaw, 10);
                const resp = await fetch('/api/audio/song', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(body),
                });
                data = await resp.json();
                if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
                _lastSongB64 = data.audio_b64;
                showAudio(data.audio_b64, 'alpaca-song.wav');
                applyStemVisibility();
                const about = [`✅ ${Math.round((data.meta && data.meta.duration) || durationS)} s song`];
                if (data.meta && data.meta.bpm) about.push(`${Math.round(data.meta.bpm)} BPM`);
                if (data.meta && data.meta.keyscale) about.push(data.meta.keyscale);
                if (data.meta && data.meta.seed != null) about.push(`seed ${data.meta.seed}`);
                meta.textContent = about.join(' · ');
                if (voice && data.meta && data.meta.lyrics) {
                    words.querySelector('pre').textContent = data.meta.lyrics;
                    words.hidden = false;
                }
            } else {
                const body = { prompt, duration_s: durationS };
                if (seedRaw) body.seed = parseInt(seedRaw, 10);
                if (voice) body.lyrics = voice === 'own' ? ownWords : 'auto';
                data = await makeMusic(body);
                _lastSongB64 = data.audio_b64;
                showAudio(data.audio_b64, 'alpaca-music.wav');
                applyStemVisibility();
                const about = [`✅ ${Math.round(data.meta.duration_s)} s of music`, `made in ${Math.round(data.meta.elapsed_s)} s`];
                if (data.meta.bpm) about.push(`${Math.round(data.meta.bpm)} BPM`);
                if (data.meta.key) about.push(data.meta.key);
                if (data.meta.engine === 'musicgen' && songEngine) about.push('made with the simple engine, the song engine was not there');
                meta.textContent = about.join(' · ');
                if (voice && data.meta.lyrics) {
                    words.querySelector('pre').textContent = data.meta.lyrics;
                    words.hidden = false;
                }
            }
            refreshAudioStatus();
        } catch (err) {
            clearInterval(clock);
            meta.textContent = '❌ ' + err.message;
        } finally {
            clearInterval(clock);
            musicBtn.disabled = false; musicBtn.textContent = '🎶 Generate Music';
        }
    });

    // Stem extraction: take one part out of the song now in the player. The
    // separation runs on the audio-server through the proxy, like a song.
    const stemBtn = document.getElementById('btn-stem-run');
    if (stemBtn) {
        stemBtn.addEventListener('click', async () => {
            const meta = document.getElementById('music-stem-meta');
            const track = document.getElementById('music-stem-track').value;
            if (!_lastSongB64) { meta.textContent = 'Generate a song first, then take a stem out of it.'; return; }
            stemBtn.disabled = true; stemBtn.textContent = '⏳ Taking it apart…';
            meta.textContent = '';
            try {
                const resp = await fetch('/api/audio/song', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ task_type: 'separate', source_b64: _lastSongB64, track }),
                });
                const data = await resp.json();
                if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
                showAudio(data.audio_b64, `alpaca-stem-${track}.wav`);
                meta.textContent = `✅ The ${track === 'instruments' ? 'instruments' : track} of the song, on its own.`;
            } catch (err) {
                meta.textContent = '❌ ' + err.message;
            } finally {
                stemBtn.disabled = false; stemBtn.textContent = '✂️ Extract stem';
            }
        });
    }

    unloadBtn.addEventListener('click', async () => {
        unloadBtn.disabled = true;
        try {
            await fetch('/api/audio/unload', { method: 'POST' });
            refreshAudioStatus();
        } finally {
            unloadBtn.disabled = false;
        }
    });

    document.getElementById('music-voice').addEventListener('change', (event) => {
        document.getElementById('music-lyrics').hidden = event.target.value !== 'own';
    });

    const ttsEngineSel = document.getElementById('tts-engine');
    if (ttsEngineSel) ttsEngineSel.addEventListener('change', applyTtsEngine);
    const musicEngineSel = document.getElementById('music-engine-select');
    if (musicEngineSel) musicEngineSel.addEventListener('change', applyMusicEngine);

    // Preset chips for music prompts, and the first read of which engines the
    // stack can serve right now.
    fetch('/api/audio/status').then(r => r.json()).then(st => {
        _audioStatus = st;
        songEngine = !!(st.music && st.music.sings);
        document.getElementById('music-engine').textContent = songEngine ? 'ACE-Step 1.5 · 48 kHz stereo' : 'MusicGen · 32 kHz';
        fillMusicEngineSelect();
        fillTtsEngineSelect();
        const presets = (st.music && st.music.presets) || [];
        const box = document.getElementById('music-presets');
        box.innerHTML = '';
        presets.forEach(p => {
            const chip = document.createElement('button');
            chip.type = 'button';
            chip.className = 'music-preset-chip';
            chip.textContent = p.split(',')[0];
            chip.title = p;
            chip.style.cssText = 'font-size:0.68rem;padding:0.25rem 0.55rem;border-radius:999px;border:1px solid rgba(255,255,255,0.14);background:#090d16;color:#94a3b8;cursor:pointer;';
            chip.addEventListener('mouseenter', () => chip.style.color = '#f59e0b');
            chip.addEventListener('mouseleave', () => chip.style.color = '#94a3b8');
            chip.addEventListener('click', () => {
                document.getElementById('music-prompt').value = p;
            });
            box.appendChild(chip);
        });
    }).catch(() => {});
    wireVoiceClone();
}

async function refreshAudioStatus() {
    const chip = document.getElementById('audio-status-chip');
    const voiceSel = document.getElementById('tts-voice');
    try {
        const st = await (await fetch('/api/audio/status')).json();
        if (st.status === 'offline') {
            _audioStatus = null;
            chip.innerHTML = '<span style="color:#ef4444;">● audio-server offline</span>';
            return;
        }
        _audioStatus = st;
        songEngine = !!(st.music && st.music.sings);
        const free = st.vram_free_mb != null ? `${(st.vram_free_mb / 1024).toFixed(1)} GB free` : 'VRAM n/a';
        const breezeOn = !!(st.breeze && st.breeze.online);
        // The two lifelike engines report availability (they load on demand and
        // leave the cards again); the two fast ones report what is loaded now.
        const parts = [
            `<span style="color:${breezeOn ? '#34d399' : '#64748b'};" title="Breeze TTS 2 lifelike speech">${breezeOn ? '●' : '○'} Breeze</span>`,
            `<span style="color:${st.tts.loaded ? '#34d399' : '#64748b'};" title="Kokoro-82M fast narration">${st.tts.loaded ? '●' : '○'} Kokoro</span>`,
            `<span style="color:${songEngine ? '#34d399' : '#64748b'};" title="ACE-Step 1.5 full songs">${songEngine ? '●' : '○'} ACE-Step</span>`,
            `<span style="color:${st.music.loaded ? '#34d399' : '#64748b'};" title="MusicGen quick clips">${st.music.loaded ? '●' : '○'} MusicGen</span>`,
            `<span style="color:#64748b;">${free}</span>`,
        ];
        chip.innerHTML = parts.join(' &nbsp; ');
        if (voiceSel.options.length === 0 && Array.isArray(st.tts.voices)) {
            st.tts.voices.forEach(v => {
                const opt = document.createElement('option');
                opt.value = v; opt.textContent = v;
                voiceSel.appendChild(opt);
            });
        }
        fillTtsEngineSelect();
        fillMusicEngineSelect();
    } catch (err) {
        chip.innerHTML = '<span style="color:#ef4444;">● audio-server unreachable</span>';
    }
}

function showAudio(b64, filename) {
    document.getElementById('audio-output-empty').style.display = 'none';
    const box = document.getElementById('audio-player-box');
    const player = document.getElementById('audio-player');
    const dl = document.getElementById('audio-download');
    player.src = `data:audio/wav;base64,${b64}`;
    dl.href = player.src;
    dl.setAttribute('download', filename);
    box.style.display = 'block';
}

// ---------------------------------------------------------------------------
// Custom voices: record the read-aloud prompts, build an OpenVoice V2 profile,
// then pick it in the TTS pane. Recording needs a secure context (HTTPS or
// localhost); uploading a recording made elsewhere always works.
// ---------------------------------------------------------------------------

// dashboard.js's escapeHtml helpers are function-local, so keep our own.
const vcEsc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const _vc = { prompts: [], takes: {}, recorder: null, stream: null, meterRaf: null, timer: null };

function vcSecureUrl() {
    return `https://${location.hostname}:5443${location.pathname}${location.hash || ''}`;
}

async function wireVoiceClone() {
    const card = document.getElementById('voice-clone-card');
    if (!card || card.dataset.wired) return;
    card.dataset.wired = '1';

    const canRecord = window.isSecureContext && navigator.mediaDevices && window.MediaRecorder;
    if (!canRecord) {
        const warn = document.getElementById('vc-secure-warning');
        warn.style.display = 'block';
        warn.innerHTML = `🔒 Browsers only allow the microphone on secure pages. Open <a href="${vcSecureUrl()}" style="color:#fde68a;">${vcEsc(vcSecureUrl())}</a> to record here (accept the one-time certificate prompt), or use <strong>Upload</strong> for recordings made on your phone.`;
    }

    ['input', 'change'].forEach(ev => ['vc-name', 'vc-consent'].forEach(id => document.getElementById(id).addEventListener(ev, vcUpdateBuildButton)));
    document.getElementById('btn-vc-build').addEventListener('click', vcBuild);

    try {
        const data = await (await fetch('/api/audio/voices/prompts')).json();
        _vc.prompts = data.prompts || [];
    } catch (err) {
        document.getElementById('vc-prompts').innerHTML = '<div style="color:#ef4444; font-size:0.78rem;">Could not load the recording script (audio-server unreachable).</div>';
    }
    const box = document.getElementById('vc-prompts');
    box.innerHTML = '';
    _vc.prompts.forEach(p => box.appendChild(vcPromptRow(p, canRecord)));
    vcUpdateBuildButton();
    vcRefreshList();
}

function vcPromptRow(p, canRecord) {
    const row = document.createElement('div');
    row.style.cssText = 'background:#090d16; border:1px solid rgba(255,255,255,0.08); border-radius:10px; padding:0.65rem 0.75rem;';
    row.innerHTML = `
        <div style="display:flex; justify-content:space-between; gap:0.5rem; flex-wrap:wrap; align-items:baseline;">
            <strong style="color:#e2e8f0; font-size:0.82rem;">${vcEsc(p.title)}</strong>
            <span style="font-size:0.7rem; color:#64748b;">${vcEsc(p.why)}</span>
        </div>
        <p style="font-size:0.92rem; line-height:1.55; color:#f1f5f9; margin:0.45rem 0; font-family:Georgia, serif;">${vcEsc(p.text)}</p>
        <div style="font-size:0.7rem; color:#94a3b8; margin-bottom:0.45rem;">💡 ${vcEsc(p.tip)}</div>
        <div style="display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap;">
            <button type="button" class="btn btn-secondary btn-sm vc-rec" ${canRecord ? '' : 'disabled title="Open the HTTPS address to record"'}>● Record</button>
            <label class="btn btn-secondary btn-sm" style="cursor:pointer;">⬆ Upload<input type="file" accept="audio/*" class="vc-file" style="display:none;"></label>
            <div class="vc-meter" style="display:none; width:120px; height:8px; background:#1e293b; border-radius:4px; overflow:hidden;"><div style="height:100%; width:0%; background:#34d399; transition:width 60ms;"></div></div>
            <span class="vc-status" style="font-size:0.74rem; color:#64748b;">Not recorded yet</span>
            <audio class="vc-play" controls style="display:none; height:32px; max-width:260px;"></audio>
        </div>`;
    row.querySelector('.vc-rec').addEventListener('click', () => vcToggleRecord(p, row));
    row.querySelector('.vc-file').addEventListener('change', e => {
        const f = e.target.files && e.target.files[0];
        if (f) vcSetTake(p, row, f, null);
    });
    return row;
}

async function vcToggleRecord(p, row) {
    const btn = row.querySelector('.vc-rec');
    if (_vc.recorder && _vc.recorder.state === 'recording') {
        _vc.recorder.stop();
        return;
    }
    if (_vc.recorder) return; // another prompt is recording
    let stream;
    try {
        // Disable browser voice processing: noise suppression and AGC reshape
        // timbre, which is exactly what the embedding is trying to capture.
        stream = await navigator.mediaDevices.getUserMedia({
            audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
        });
    } catch (err) {
        row.querySelector('.vc-status').textContent = '❌ Microphone blocked: ' + err.message;
        return;
    }
    const mime = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4'].find(m => MediaRecorder.isTypeSupported(m)) || '';
    const rec = new MediaRecorder(stream, mime ? { mimeType: mime, audioBitsPerSecond: 128000 } : undefined);
    const chunks = [];
    const started = Date.now();
    _vc.recorder = rec;
    rec.ondataavailable = e => { if (e.data && e.data.size) chunks.push(e.data); };
    rec.onstop = () => {
        stream.getTracks().forEach(t => t.stop());
        cancelAnimationFrame(_vc.meterRaf); clearInterval(_vc.timer);
        row.querySelector('.vc-meter').style.display = 'none';
        btn.textContent = '● Re-record'; btn.classList.remove('btn-danger');
        document.querySelectorAll('.vc-rec').forEach(b => { if (b !== btn && window.isSecureContext) b.disabled = false; });
        _vc.recorder = null;
        vcSetTake(p, row, new Blob(chunks, { type: rec.mimeType || 'audio/webm' }), (Date.now() - started) / 1000);
    };

    // Live level meter so the reader can see they're in a good range.
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    ctx.createMediaStreamSource(stream).connect(analyser);
    const buf = new Float32Array(analyser.fftSize);
    const bar = row.querySelector('.vc-meter > div');
    row.querySelector('.vc-meter').style.display = 'block';
    const tick = () => {
        analyser.getFloatTimeDomainData(buf);
        let peak = 0; for (const v of buf) peak = Math.max(peak, Math.abs(v));
        bar.style.width = `${Math.min(100, peak * 110)}%`;
        bar.style.background = peak > 0.95 ? '#ef4444' : peak < 0.08 ? '#f59e0b' : '#34d399';
        if (rec.state === 'recording') _vc.meterRaf = requestAnimationFrame(tick); else ctx.close();
    };
    rec.start(250);
    tick();
    btn.textContent = '■ Stop'; btn.classList.add('btn-danger');
    document.querySelectorAll('.vc-rec').forEach(b => { if (b !== btn) b.disabled = true; });
    const status = row.querySelector('.vc-status');
    _vc.timer = setInterval(() => { status.textContent = `🔴 Recording… ${Math.round((Date.now() - started) / 1000)}s`; }, 250);
}

function vcSetTake(p, row, blob, seconds) {
    const status = row.querySelector('.vc-status');
    const player = row.querySelector('.vc-play');
    const reader = new FileReader();
    reader.onload = () => {
        _vc.takes[p.id] = String(reader.result).split(',')[1];
        player.src = URL.createObjectURL(blob);
        player.style.display = 'inline-block';
        const tooShort = seconds != null && seconds < p.min_s;
        status.style.color = tooShort ? '#fbbf24' : '#34d399';
        status.textContent = seconds == null
            ? `✔ Uploaded (${(blob.size / 1024).toFixed(0)} KB)`
            : tooShort ? `⚠ ${seconds.toFixed(0)}s. Please read the whole passage (about ${p.min_s}s or more).`
                       : `✔ ${seconds.toFixed(0)}s recorded`;
        vcUpdateBuildButton();
    };
    reader.readAsDataURL(blob);
}

// What still blocks a build, in the order the user fills the form.
function vcMissing() {
    const missing = _vc.prompts.filter(p => !_vc.takes[p.id]).map(p => `recording "${p.title.replace(/^\d+\s*·\s*/, '')}"`);
    if (!document.getElementById('vc-name').value.trim()) missing.push('a voice name');
    if (!document.getElementById('vc-consent').checked) missing.push('the permission checkbox');
    return missing;
}

// The button stays clickable so a click can explain what's missing; it only
// dims until everything is in place. `keepMessage` preserves an error.
function vcUpdateBuildButton(keepMessage) {
    const btn = document.getElementById('btn-vc-build');
    const meta = document.getElementById('vc-build-meta');
    const missing = vcMissing();
    btn.disabled = false;
    btn.style.opacity = missing.length ? '0.6' : '1';
    if (keepMessage === true) return;
    meta.style.color = '#94a3b8';
    meta.textContent = missing.length ? `Still needed: ${missing.join(', ')}.` : 'Ready. Building takes about 10-30 seconds.';
}

async function vcBuild() {
    const btn = document.getElementById('btn-vc-build');
    const meta = document.getElementById('vc-build-meta');
    const report = document.getElementById('vc-report');
    const missing = vcMissing();
    if (missing.length) {
        meta.style.color = '#fbbf24';
        meta.textContent = `Before building, add: ${missing.join(', ')}.`;
        if (!document.getElementById('vc-name').value.trim()) document.getElementById('vc-name').focus();
        return;
    }
    btn.disabled = true; btn.textContent = '⏳ Building…';
    meta.textContent = 'Analyzing recordings and extracting your voice…';
    report.style.display = 'none';
    try {
        const resp = await fetch('/api/audio/voices', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                name: document.getElementById('vc-name').value.trim(),
                consent: document.getElementById('vc-consent').checked,
                recordings: _vc.prompts.map(p => ({ prompt_id: p.id, audio_b64: _vc.takes[p.id] })),
            }),
        });
        const data = await resp.json();
        if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
        const v = data.voice;
        const rows = v.recordings.map((r, i) => `<li>Take ${i + 1}: ${r.speech_s}s of speech · SNR ${r.snr_db} dB${r.warnings.length ? ' · <span style="color:#fbbf24;">' + r.warnings.map(vcEsc).join('; ') + '</span>' : ''}</li>`).join('');
        report.innerHTML = `<div style="background:rgba(52,211,153,0.08); border:1px solid rgba(52,211,153,0.3); border-radius:8px; padding:0.55rem 0.7rem; color:#cbd5e1;">
            ✅ <strong>${vcEsc(v.name)}</strong> is ready (${v.speech_s}s of speech). It is selected in the Text-to-Speech pane above.
            <ul style="margin:0.35rem 0 0 1rem; padding:0;">${rows}</ul>
            ${v.warnings.length ? '<div style="margin-top:0.35rem; color:#fbbf24;">Re-recording in a quieter spot or at a better distance will improve the match.</div>' : ''}</div>`;
        report.style.display = 'block';
        meta.textContent = '';
        await vcRefreshList(v.id);
        btn.textContent = '✨ Build My Voice';
        vcUpdateBuildButton(true);
    } catch (err) {
        meta.style.color = '#fca5a5';
        meta.textContent = '❌ ' + err.message;
        btn.textContent = '✨ Build My Voice';
        vcUpdateBuildButton(true);
    }
}

async function vcRefreshList(selectId) {
    const list = document.getElementById('vc-list');
    const sel = document.getElementById('tts-clone');
    let voices = [];
    try {
        voices = (await (await fetch('/api/audio/voices')).json()).voices || [];
    } catch (err) {
        list.textContent = 'Could not load saved voices.';
        return;
    }
    const current = selectId || sel.value;
    sel.innerHTML = '<option value="">None (Kokoro only)</option>' +
        voices.map(v => `<option value="${vcEsc(v.id)}">${vcEsc(v.name)}</option>`).join('');
    if (voices.some(v => v.id === current)) sel.value = current;
    // The Breeze TTS 2 reference picker: only a saved voice that carries
    // reference audio can be imitated, so the others are not offered.
    const refSel = document.getElementById('tts-ref');
    if (refSel) {
        const refCurrent = refSel.value;
        const withRef = voices.filter(v => v.ref_b64 || v.ref);
        refSel.innerHTML = '<option value="">Describe the voice above</option>' +
            withRef.map(v => `<option value="${vcEsc(v.id)}">${vcEsc(v.name)}</option>`).join('');
        if (withRef.some(v => v.id === refCurrent)) refSel.value = refCurrent;
    }
    if (!voices.length) { list.textContent = 'No custom voices yet.'; return; }
    list.innerHTML = '';
    voices.forEach(v => {
        const item = document.createElement('div');
        item.style.cssText = 'display:flex; justify-content:space-between; align-items:center; gap:0.5rem; background:#090d16; border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:0.45rem 0.65rem;';
        const when = new Date(v.created * 1000).toLocaleDateString();
        item.innerHTML = `<span><strong style="color:#e2e8f0;">${vcEsc(v.name)}</strong> · ${v.speech_s}s of speech · ${when}${v.warnings && v.warnings.length ? ' · <span style="color:#fbbf24;" title="' + vcEsc(v.warnings.join('; ')) + '">⚠ quality notes</span>' : ''}</span>
            <span style="display:flex; gap:0.4rem;"><button type="button" class="btn btn-secondary btn-sm vc-use">Use</button><button type="button" class="btn btn-secondary btn-sm vc-ren">Rename</button><button type="button" class="btn btn-danger btn-sm vc-del">Delete</button></span>`;
        item.querySelector('.vc-ren').addEventListener('click', () => vcStartRename(item, v));
        item.querySelector('.vc-use').addEventListener('click', () => {
            sel.value = v.id;
            document.getElementById('tts-text').focus();
        });
        item.querySelector('.vc-del').addEventListener('click', async () => {
            if (!confirm(`Delete the custom voice "${v.name}" and its recordings?`)) return;
            await fetch(`/api/audio/voices/${encodeURIComponent(v.id)}`, { method: 'DELETE' });
            vcRefreshList();
        });
        list.appendChild(item);
    });
}

function vcStartRename(item, v) {
    const label = item.firstElementChild;
    const form = document.createElement('span');
    form.style.cssText = 'display:flex; gap:0.4rem; align-items:center; flex:1; flex-wrap:wrap;';
    form.innerHTML = `<input type="text" maxlength="60" style="flex:1; min-width:160px; background:#0f172a; border:1px solid rgba(255,255,255,0.18); border-radius:6px; color:#e2e8f0; padding:0.3rem 0.45rem;">
        <button type="button" class="btn btn-green btn-sm">Save</button><button type="button" class="btn btn-secondary btn-sm">Cancel</button>
        <span class="vc-ren-err" style="color:#fca5a5; font-size:0.72rem; flex-basis:100%;"></span>`;
    const input = form.querySelector('input');
    const [save, cancel] = form.querySelectorAll('button');
    input.value = v.name;
    label.replaceWith(form);
    input.focus(); input.select();
    const done = () => vcRefreshList();
    const submit = async () => {
        const name = input.value.trim();
        if (!name || name === v.name) return done();
        save.disabled = true;
        try {
            const resp = await fetch(`/api/audio/voices/${encodeURIComponent(v.id)}`, {
                method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }),
            });
            const data = await resp.json();
            if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
            done();
        } catch (err) {
            form.querySelector('.vc-ren-err').textContent = err.message;
            save.disabled = false;
        }
    };
    save.addEventListener('click', submit);
    cancel.addEventListener('click', done);
    input.addEventListener('keydown', e => { if (e.key === 'Enter') submit(); else if (e.key === 'Escape') done(); });
}

// ═══════════════════════════ PODCAST STUDIO ═══════════════════════════
// Two curated voices take alternating tagged turns; a synthesized bed is
// looped to length, ducked under the speech and faded at both ends.
// Each host speaks with the selected engine: Breeze TTS 2 (a natural-language
// description per host, or a saved voice reference) by default, Kokoro plus
// an optional OpenVoice clone as the fast fallback.
//
// Module-global (like the Audio Studio block above) because switchTab() lives
// inside the DOMContentLoaded closure and cannot see closure-scoped names.

let _podcastStatus = null;
let _podcastVoices = null;
let _podcastTimer = null;
let _podcastWired = false;

function podcastEl(id) { return document.getElementById(id); }

function setPodcastChip(text, tone) {
    const chip = podcastEl('podcast-status-chip');
    if (!chip) return;
    chip.textContent = text;
    const colors = {
        ok:   ['#34d399', 'rgba(52,211,153,0.3)'],
        warn: ['#fbbf24', 'rgba(251,191,36,0.3)'],
        bad:  ['#f87171', 'rgba(248,113,113,0.3)'],
    };
    const [fg, border] = colors[tone] || ['#94a3b8', 'rgba(255,255,255,0.08)'];
    chip.style.color = fg;
    chip.style.borderColor = border;
}

// Kokoro names carry their gender in the prefix; that is how the panel can
// refuse a cross-gender clone before the user waits several minutes for it.
function podcastVoiceGender(voice) {
    const prefix = String(voice || '').split('_')[0];
    return { af: 'f', am: 'm', bf: 'f', bm: 'm' }[prefix] || '';
}

async function loadPodcastStatus() {
    if (!_podcastWired) wirePodcastStudio();
    await refreshPodcastStatus();
    if (_podcastTimer) clearInterval(_podcastTimer);
    _podcastTimer = setInterval(() => {
        if (document.hidden) return;
        const view = podcastEl('view-podcast');
        if (!view || view.classList.contains('d-none')) {
            clearInterval(_podcastTimer);
            _podcastTimer = null;
            return;
        }
        refreshPodcastStatus();
    }, 20000);
}

async function refreshPodcastStatus() {
    let status;
    try {
        const res = await fetch('/api/podcast/status');
        status = await res.json();
    } catch {
        setPodcastChip('podcast service unreachable', 'bad');
        return;
    }
    _podcastStatus = status;

    fillPodcastSelect('podcast-pair', (status.host_pairs || []).map(p => ({ value: p.id, label: p.label })));
    fillPodcastSelect('podcast-bed', (status.bed_presets || []).map(b => ({ value: b.id, label: b.label })));
    fillPodcastEngineSelect();

    // The roster (which slot, which curated voice, which gender) lives on
    // /api/podcast/voices, not on /status.
    try {
        const vres = await fetch('/api/podcast/voices');
        if (vres.ok) _podcastVoices = await vres.json();
    } catch { /* the panel still works with the curated defaults */ }
    renderPodcastHosts();

    const audioOk = !!(status.audio && status.audio.online);
    const proxyOk = !!(status.proxy && status.proxy.online);
    const breezeOk = !!(status.breeze && status.breeze.online);
    const duck = Number(podcastEl('podcast-duck').value);
    // Which model will write the script. The backend refuses a draft when
    // nothing is loaded rather than quietly picking one, so say it here first:
    // a 409 on click is correct behaviour, but it should not be a surprise.
    const draftModel = status.draft_model || null;
    const draftBtn = podcastEl('btn-podcast-draft');
    if (draftBtn) {
        draftBtn.disabled = !draftModel;
        draftBtn.title = draftModel
            ? `Write the script with ${draftModel}`
            : 'No model is loaded. Load one from the sidebar first.';
    }
    const engineNote = breezeOk ? 'Breeze TTS 2 ✓' : 'Kokoro fast mode';
    if (audioOk && proxyOk && draftModel) {
        setPodcastChip(`audio ✓ · proxy ✓ · ${engineNote} · drafts with ${draftModel} · ${status.target_sample_rate} Hz · bed ducked ${duck} dB`, 'ok');
    } else if (audioOk && proxyOk) {
        setPodcastChip('no model loaded - load one from the sidebar to draft a script', 'warn');
    } else if (audioOk) {
        setPodcastChip('audio ✓ · no proxy - write the script yourself', 'warn');
    } else {
        setPodcastChip('audio-server offline', 'bad');
    }

    const meta = podcastEl('podcast-hosts-meta');
    if (meta) {
        meta.textContent = audioOk
            ? `The bed is synthesized at ${status.target_sample_rate} Hz to match the voices, so the mix never resamples.`
              + (breezeOk
                  ? ' Breeze TTS 2 is available for lifelike voices; Kokoro stays one click away as the fast path.'
                  : ' Breeze TTS 2 is not available right now, so narration uses Kokoro.')
              + (status.max_tts_chars ? ` TTS cap ${status.max_tts_chars} chars per call, so long turns are split.` : '')
            : 'The audio-server is not reachable, so neither narration nor the bed can be rendered.';
    }
    const render = podcastEl('btn-podcast-render');
    if (render) render.disabled = !audioOk;
}

function fillPodcastSelect(id, options) {
    const sel = podcastEl(id);
    if (!sel) return;
    const previous = sel.value;
    sel.innerHTML = '';
    for (const opt of options) {
        const el = document.createElement('option');
        el.value = opt.value;
        el.textContent = opt.label;
        sel.appendChild(el);
    }
    if (previous && options.some(o => o.value === previous)) sel.value = previous;
}

// The engine picker offers both voices at all times; Breeze is simply disabled
// (and Kokoro becomes the default) when the stack cannot serve it, so the
// panel never presents an engine that would fail on click.
function fillPodcastEngineSelect() {
    const sel = podcastEl('podcast-engine');
    if (!sel) return;
    const breezeOnline = !!(_podcastStatus && _podcastStatus.breeze && _podcastStatus.breeze.online);
    const previous = sel.value;
    sel.innerHTML = '';
    const options = [
        { value: 'breeze', label: breezeOnline ? 'Breeze TTS 2 (lifelike)' : 'Breeze TTS 2 (unavailable)', disabled: !breezeOnline },
        { value: 'kokoro', label: 'Kokoro (fast fallback)', disabled: false },
    ];
    for (const opt of options) {
        const el = document.createElement('option');
        el.value = opt.value;
        el.textContent = opt.label;
        el.disabled = opt.disabled;
        sel.appendChild(el);
    }
    if (previous && options.some(o => o.value === previous && !o.disabled)) sel.value = previous;
    else sel.value = breezeOnline ? 'breeze' : 'kokoro';
}

// The engine actually in force: the picker's value, falling back to Kokoro
// when the picker is absent or empty (an older cached panel, or a test DOM).
function podcastEngine() {
    const sel = podcastEl('podcast-engine');
    const value = sel ? String(sel.value || '') : '';
    return value === 'breeze' ? 'breeze' : 'kokoro';
}

function podcastRosterFor(pairId) {
    return ((_podcastVoices && _podcastVoices.roster) || []).filter(r => r.pair_id === pairId);
}

function renderPodcastHosts() {
    const box = podcastEl('podcast-hosts');
    if (!box) return;
    const pairId = podcastEl('podcast-pair').value;
    const roster = podcastRosterFor(pairId);
    const kokoro = ((_podcastStatus && _podcastStatus.audio && _podcastStatus.audio.voices) || []);
    const saved = ((_podcastVoices && _podcastVoices.saved_profiles) || []);
    const engine = podcastEngine();
    box.innerHTML = '';
    podcastEl('podcast-duck-val').textContent = `${Number(podcastEl('podcast-duck').value)} dB`;

    if (!roster.length) {
        const empty = document.createElement('div');
        empty.style.cssText = 'font-size:0.78rem; color:#64748b;';
        empty.textContent = _podcastVoices
            ? 'No roster for this host pair.'
            : 'Saved voices could not be loaded; the curated voices will be used.';
        box.appendChild(empty);
    }

    for (const host of roster) {
        const row = document.createElement('div');
        row.style.cssText = 'display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap; background:#090d16;'
            + ' border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:0.5rem;';

        const label = document.createElement('div');
        label.className = 'podcast-host-label';
        label.style.cssText = 'font-size:0.78rem; color:#e2e8f0; min-width:84px;';
        label.textContent = `${host.name} (${host.role})`;

        if (engine === 'breeze') {
            // Breeze TTS 2: an editable voice description, and an optional
            // saved voice reference the engine imitates instead.
            const how = document.createElement('textarea');
            how.className = 'js-podcast-how';
            how.rows = 2;
            how.placeholder = 'Describe this voice...';
            how.style.cssText = 'background:#0f172a; border:1px solid rgba(255,255,255,0.12); border-radius:6px;'
                + ' color:#e2e8f0; padding:0.3rem; font-size:0.78rem; flex:2; min-width:160px; resize:vertical;';
            how.dataset.slot = host.slot;
            how.value = host.how || '';

            const ref = document.createElement('select');
            ref.className = 'js-podcast-ref';
            ref.style.cssText = 'background:#0f172a; border:1px solid rgba(255,255,255,0.12); border-radius:6px;'
                + ' color:#e2e8f0; padding:0.3rem; font-size:0.78rem; flex:1; min-width:130px;';
            ref.dataset.slot = host.slot;
            const none = document.createElement('option');
            none.value = ''; none.textContent = 'No reference (use description)';
            ref.appendChild(none);
            for (const profile of saved) {
                // Only a saved voice that carries Breeze reference audio can
                // be imitated; a profile without one would be silently
                // dropped by the backend, so do not offer it.
                if (!profile || !(profile.ref_b64 || profile.ref)) continue;
                const o = document.createElement('option');
                o.value = profile.id;
                o.textContent = `Reference: ${profile.name}`;
                ref.appendChild(o);
            }

            row.append(label, how, ref);
        } else {
            // Kokoro fast mode: a Kokoro voice and an optional OpenVoice clone.
            const voice = document.createElement('select');
            voice.className = 'js-podcast-voice';
            voice.style.cssText = 'background:#0f172a; border:1px solid rgba(255,255,255,0.12); border-radius:6px;'
                + ' color:#e2e8f0; padding:0.3rem; font-size:0.78rem; flex:1; min-width:110px;';
            voice.dataset.slot = host.slot;
            const choices = [...new Set([host.voice, ...kokoro])].filter(Boolean);
            for (const v of choices) {
                const o = document.createElement('option');
                o.value = v; o.textContent = v;
                voice.appendChild(o);
            }
            voice.value = choices.includes(host.voice) ? host.voice : choices[0];

            const clone = document.createElement('select');
            clone.className = 'js-podcast-clone';
            clone.style.cssText = 'background:#0f172a; border:1px solid rgba(255,255,255,0.12); border-radius:6px;'
                + ' color:#e2e8f0; padding:0.3rem; font-size:0.78rem; flex:1; min-width:130px;';
            clone.dataset.slot = host.slot;
            const none = document.createElement('option');
            none.value = ''; none.textContent = 'No clone (Kokoro)';
            clone.appendChild(none);
            for (const profile of saved) {
                const o = document.createElement('option');
                o.value = profile.id;
                const src = podcastVoiceGender(host.voice);
                const sameGender = !src || !profile.gender || profile.gender === src;
                o.textContent = sameGender
                    ? profile.name
                    : `${profile.name} - cross-gender clone, timbre may be poor`;
                o.dataset.warning = sameGender ? '' : '1';
                clone.appendChild(o);
            }

            row.append(label, voice, clone);
        }
        box.appendChild(row);
    }
}

function collectPodcastRequest() {
    const pairId = podcastEl('podcast-pair').value;
    const engine = podcastEngine();
    const voiceProfiles = {};
    const voiceOverrides = {};
    const voiceHows = {};
    const voiceRefs = {};
    for (const sel of document.querySelectorAll('#podcast-hosts select.js-podcast-clone')) {
        if (sel.value) voiceProfiles[`host_clone_${pairId}_${sel.dataset.slot}`] = sel.value;
    }
    // The Kokoro voice each host was set to. Sent even when empty so the
    // backend always sees the panel's explicit choice rather than guessing.
    for (const sel of document.querySelectorAll('#podcast-hosts select.js-podcast-voice')) {
        if (sel.value) voiceOverrides[`host_voice_${pairId}_${sel.dataset.slot}`] = sel.value;
    }
    for (const ta of document.querySelectorAll('#podcast-hosts textarea.js-podcast-how')) {
        const v = String(ta.value || '').trim();
        if (v) voiceHows[`host_how_${pairId}_${ta.dataset.slot}`] = v;
    }
    for (const sel of document.querySelectorAll('#podcast-hosts select.js-podcast-ref')) {
        if (sel.value) voiceRefs[`host_ref_${pairId}_${sel.dataset.slot}`] = { profile_id: sel.value };
    }
    const sting = podcastEl('podcast-sting').value.trim();
    const body = {
        script: podcastEl('podcast-script').value,
        pair_id: pairId,
        tts_engine: engine,
        bed_preset: podcastEl('podcast-bed').value,
        duck_db: Number(podcastEl('podcast-duck').value),
        voice_profiles: voiceProfiles,
        voice_overrides: voiceOverrides,
        return_data_uri: true,
    };
    if (engine === 'breeze') {
        body.voice_hows = voiceHows;
        body.voice_refs = voiceRefs;
    }
    if (sting) body.sting_prompt = sting;
    return body;
}

async function draftPodcast() {
    const topic = podcastEl('podcast-topic').value.trim();
    if (!topic) { setPodcastChip('a topic is needed before drafting', 'warn'); return; }
    const btn = podcastEl('btn-podcast-draft');
    btn.disabled = true;
    btn.textContent = 'drafting…';
    try {
        const res = await fetch('/api/podcast/draft', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ topic, target_words: Number(podcastEl('podcast-words').value) || 600 }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'drafting failed');
        podcastEl('podcast-script').value = data.script || '';
        const bits = [`${data.turns || 0} turns`];
        if (data.word_count) bits.push(`${data.word_count} words`);
        if (data.unattributed) bits.push(`${data.unattributed} untagged line(s) continued under the previous host`);
        podcastEl('podcast-script-meta').textContent = bits.join(' · ');
        setPodcastChip('draft ready - review it, then render', 'ok');
    } catch (e) {
        setPodcastChip(String(e.message || e), 'bad');
    } finally {
        btn.disabled = false;
        btn.textContent = '✨ Draft with the model';
    }
}

async function renderPodcast() {
    const script = podcastEl('podcast-script').value.trim();
    if (!script) { setPodcastChip('the script is empty - draft or paste one first', 'warn'); return; }
    const btn = podcastEl('btn-podcast-render');
    btn.disabled = true;
    btn.textContent = podcastEngine() === 'breeze'
        ? 'rendering… (Breeze TTS 2, one order)'
        : 'rendering… (one TTS call per turn)';
    setPodcastChip('rendering narration…', 'warn');
    try {
        const res = await fetch('/api/podcast/render', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(collectPodcastRequest()),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'render failed');
        const src = data.data_uri || `data:audio/wav;base64,${data.wav_b64}`;
        podcastEl('podcast-player').src = src;
        podcastEl('podcast-download').href = src;
        podcastEl('podcast-output-empty').style.display = 'none';
        podcastEl('podcast-player-box').style.display = '';
        podcastEl('podcast-render-meta').textContent =
            `${data.duration_s || '?'}s total · ${data.speech_duration_s || '?'}s speech · ${data.turn_count || '?'} turns`
            + ` · bed ${data.bed_preset || '?'} at −${data.bed_duck_db || '?'} dB`;
        podcastEl('podcast-warnings').textContent = (data.warnings || []).join(' · ');
        setPodcastChip('episode ready', 'ok');
    } catch (e) {
        setPodcastChip(String(e.message || e), 'bad');
    } finally {
        btn.disabled = false;
        btn.textContent = '🎙️ Render episode';
    }
}

function wirePodcastStudio() {
    _podcastWired = true;
    podcastEl('podcast-pair').addEventListener('change', renderPodcastHosts);
    podcastEl('podcast-duck').addEventListener('input', renderPodcastHosts);
    // Switching the engine swaps the per-host controls (Kokoro voice + clone
    // vs. Breeze description + reference), so re-render the host rows.
    const engineSel = podcastEl('podcast-engine');
    if (engineSel) engineSel.addEventListener('change', renderPodcastHosts);
    podcastEl('btn-podcast-draft').addEventListener('click', draftPodcast);
    podcastEl('btn-podcast-render').addEventListener('click', renderPodcast);
}

// ═══════════════════════════ ANIMATE IMAGE ═════════════════════════════════
// Programmatic motion from AI stills. The thesis is in the panel: seeding a
// still model twice gives two unrelated pictures, not two frames, so the motion
// here is done by moving a real camera over the image the model produced. One
// generation, and the result is reproducible from the settings.
//
// Module-global for the same reason the Audio and Podcast blocks are: the Image
// Studio tab calls initAnimateStudio() from inside the DOMContentLoaded closure,
// and a closure cannot reach a name that only exists inside itself.
const _anim = {
    wired: false,
    statusLoaded: false,
    sources: [],          // { label, kind: 'b64'|'artifact', data?, name? }
    limits: null,
    defaults: null,
    busy: false,
};

function animEl(id) { return document.getElementById(id); }

function initAnimateStudio() {
    const btn = animEl('sd-anim-render-btn');
    if (!btn) return;
    if (!_anim.wired) {
        _anim.wired = true;
        btn.dataset.wired = '1';

        animEl('sd-anim-upload-trigger-btn')?.addEventListener('click', () => animEl('sd-anim-file')?.click());
        animEl('sd-anim-file')?.addEventListener('change', (ev) => {
            animAddFiles(ev.target.files);
            ev.target.value = '';           // let the same file be picked again
        });
        animEl('sd-anim-use-artifact-btn')?.addEventListener('click', () => animToggleArtifactPicker());
        animEl('sd-anim-artifact-select')?.addEventListener('change', (ev) => {
            if (ev.target.value) animAddArtifact(ev.target.value);
        });
        animEl('sd-anim-clear-sources-btn')?.addEventListener('click', () => animReset());
        animEl('sd-anim-kind')?.addEventListener('change', () => { animApplyKindVisibility(); animSyncLabels(); });
        animEl('sd-anim-reuse-btn')?.addEventListener('click', () => {
            animSetMeta('These are the settings that produced the animation above. Edit a field, then re-render.');
        });

        ['sd-anim-zoom', 'sd-anim-zoom-to', 'sd-anim-pan-x', 'sd-anim-pan-y',
         'sd-anim-cols', 'sd-anim-rows', 'sd-anim-duration', 'sd-anim-frames']
            .forEach(id => animEl(id)?.addEventListener('input', animSyncLabels));

        btn.addEventListener('click', () => animRender());
    }
    if (!_anim.statusLoaded) animLoadStatus();
}

// ── status / capability contract ───────────────────────────────────────────
// The server is the source of truth for which motion types exist, how many
// source images each needs, and the ceilings. Asking it means adding a kind
// server-side cannot leave this panel offering something that will be refused.
async function animLoadStatus() {
    try {
        const res = await fetch('/api/image/animate');
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

        _anim.statusLoaded = true;
        _anim.limits = data.limits || null;
        _anim.defaults = data.defaults || null;

        const sel = animEl('sd-anim-kind');
        if (sel) {
            sel.innerHTML = '';
            (data.kinds || []).forEach(k => {
                const opt = document.createElement('option');
                opt.value = k.id;
                opt.textContent = k.label;
                opt.dataset.needs = String(k.needs_images);
                opt.dataset.note = k.note || '';
                sel.appendChild(opt);
            });
            const dflt = data.default_format;
            if (dflt) { const f = animEl('sd-anim-format'); if (f) f.value = dflt; }
        }
        animApplyKindVisibility();
        animSyncLabels();
    } catch (err) {
        animSetMeta(`Could not load animation options: ${err.message}`, true);
    }
}

function animCurrentKind() {
    return Array.from(animEl('sd-anim-kind')?.options || [])
        .find(o => o.selected) || null;
}

// Only show the controls a motion type actually reads. Showing a zoom slider
// for a crossfade suggests it does something, and it does not.
function animApplyKindVisibility() {
    const kind = animCurrentKind();
    const id = kind?.value || '';
    const isSprite = id === 'sprite';
    animEl('sd-anim-zoom-group')?.classList.toggle('d-none', id === 'crossfade');
    animEl('sd-anim-pan-group')?.classList.toggle('d-none', id === 'crossfade');
    animEl('sd-anim-sprite-group')?.classList.toggle('d-none', !isSprite);
    const note = animEl('sd-anim-kind-note');
    if (note) {
        const needs = Number(kind?.dataset.needs || 1);
        note.textContent = (kind?.dataset.note || '') +
            (needs > 1 ? `  Needs ${needs} images.` : '');
    }
    const label = animEl('sd-anim-source-label');
    if (label) {
        const needs = Number(kind?.dataset.needs || 1);
        label.textContent = needs > 1
            ? `Source images - ${needs} required for this motion type`
            : 'Source image - generate one above first, or pick a file';
    }
    animValidateReadiness();
}

function animSyncLabels() {
    const num = (id, digits = 2) => {
        const el = animEl(id);
        return el ? Number(el.value).toFixed(digits).replace(/0+$/, '').replace(/\.$/, '') : '0';
    };
    const set = (id, text) => { const el = animEl(id); if (el) el.textContent = text; };
    set('sd-anim-zoom-val', num('sd-anim-zoom'));
    set('sd-anim-zoom-to-val', num('sd-anim-zoom-to'));
    set('sd-anim-pan-val', num('sd-anim-pan-x', 3));
    set('sd-anim-pan-y-val', num('sd-anim-pan-y', 3));
    set('sd-anim-dur-val', animEl('sd-anim-duration')?.value ?? '');
    set('sd-anim-frames-val', animEl('sd-anim-frames')?.value ?? '');
    set('sd-anim-cols-val', animEl('sd-anim-cols')?.value ?? '');
    set('sd-anim-rows-val', animEl('sd-anim-rows')?.value ?? '');
    animValidateReadiness();
}

// Refuse before the request rather than letting the server answer 400: the
// button greying out is the honest signal, and it names what is missing.
function animValidateReadiness() {
    const btn = animEl('sd-anim-render-btn');
    if (!btn) return true;
    const kind = animCurrentKind();
    const need = Number(kind?.dataset.needs || 1);
    const have = _anim.sources.length;
    let ok = have >= need;
    btn.disabled = !ok || _anim.busy;
    btn.style.opacity = ok ? '' : '0.5';
    if (!ok) {
        animSetMeta(`Add ${need} image${need > 1 ? 's' : ''} to render this motion type (${have} selected).`, true);
    }
    return ok;
}

function animAddFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    let pending = files.length;
    files.forEach(file => {
        const reader = new FileReader();
        reader.onload = () => {
            const b64 = String(reader.result).split(',')[1] || '';
            _anim.sources.push({ label: file.name, kind: 'b64', data: b64 });
            if (--pending === 0) { animRenderSources(); animValidateReadiness(); }
        };
        reader.onerror = () => {
            animSetMeta(`Could not read ${file.name}.`, true);
            if (--pending === 0) { animRenderSources(); animValidateReadiness(); }
        };
        reader.readAsDataURL(file);
    });
}

function animAddArtifact(name) {
    if (!_anim.sources.some(s => s.name === name)) {
        _anim.sources.push({ label: name, kind: 'artifact', name });
    }
    animRenderSources();
    animValidateReadiness();
}

// Hand an image straight from an Image Studio result card to this panel, the
// same way the Photo Editor and Canvas buttons do.
function sendB64ToAnimate(b64) {
    if (!b64) { animSetMeta('That image has no data to animate.', true); return; }
    _anim.sources.push({ label: 'From Image Studio', kind: 'b64', data: b64 });
    animRenderSources();
    animValidateReadiness();
    // switchSDMode is closure-local; sdModeSwitch is the module-scope handle on it.
    sdModeSwitch?.('animate');
    animEl('sd-panel-animate')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    initAnimateStudio();
    animSetMeta('Image loaded. Pick a motion type and render.');
}

function animRenderSources() {
    const box = animEl('sd-anim-sources');
    if (!box) return;
    box.innerHTML = '';
    if (!_anim.sources.length) {
        box.innerHTML = `<div id="sd-anim-empty-hint" style="color:#64748b; font-size:0.78rem; line-height:1.5;">
            No source images yet.<br>
            <span style="font-size:0.72rem;">Generate an image in Text-to-Image and click "🎞️ Animate" on its card, or load files below.</span>
        </div>`;
        return;
    }
    _anim.sources.forEach((src, idx) => {
        const thumb = document.createElement('div');
        thumb.style.cssText = 'position:relative;width:74px;height:74px;border-radius:6px;overflow:hidden;border:1px solid rgba(255,255,255,0.12);';
        if (src.kind === 'b64' && src.data) {
            const img = document.createElement('img');
            img.src = `data:image/png;base64,${src.data}`;
            img.style.cssText = 'width:100%;height:100%;object-fit:cover;';
            thumb.appendChild(img);
        } else {
            thumb.style.cssText += 'display:flex;align-items:center;justify-content:center;background:#0b1220;color:#64748b;font-size:1.1rem;';
            thumb.textContent = '📄';
        }
        const n = document.createElement('span');
        n.textContent = String(idx + 1);
        n.style.cssText = 'position:absolute;left:2px;top:2px;background:rgba(0,0,0,0.7);color:#fff;font-size:0.62rem;padding:0 4px;border-radius:3px;';
        thumb.appendChild(n);
        const x = document.createElement('button');
        x.type = 'button';
        x.textContent = '✕';
        x.title = `Remove ${src.label}`;
        x.style.cssText = 'position:absolute;right:2px;top:2px;background:rgba(220,38,38,0.85);color:#fff;border:0;border-radius:3px;font-size:0.62rem;cursor:pointer;padding:0 4px;';
        x.addEventListener('click', () => {
            _anim.sources.splice(idx, 1);
            animRenderSources();
            animValidateReadiness();
        });
        thumb.appendChild(x);
        box.appendChild(thumb);
    });
}

async function animToggleArtifactPicker() {
    const picker = animEl('sd-anim-artifact-picker');
    const select = animEl('sd-anim-artifact-select');
    if (!picker || !select) return;
    if (!picker.classList.contains('d-none')) {
        picker.classList.add('d-none');
        return;
    }
    if (!select.options.length) {
        try {
            const res = await fetch('/api/artifacts');
            const data = await res.json();
            const names = (data.artifacts || []).filter(n => /\.(png|jpg|jpeg|webp|gif|bmp)$/i.test(n));
            names.sort((a, b) => a.localeCompare(b));
            names.reverse();                       // newest first
            names.forEach(n => {
                const o = document.createElement('option');
                o.value = n; o.textContent = n;
                select.appendChild(o);
            });
            if (!names.length) select.innerHTML = '<option value="">No saved images yet</option>';
        } catch (err) {
            animSetMeta(`Could not list saved images: ${err.message}`, true);
            return;
        }
    }
    picker.classList.remove('d-none');
}

function animSetMeta(text, isWarn = false) {
    const el = animEl('sd-anim-meta');
    if (!el) return;
    el.textContent = text;
    el.style.color = isWarn ? '#fbbf24' : '#64748b';
}

function animReset() {
    _anim.sources = [];
    animRenderSources();
    animValidateReadiness();
    animEl('sd-anim-artifact-picker')?.classList.add('d-none');
    animEl('sd-anim-result-img')?.classList.add('d-none');
    animEl('sd-anim-result-empty')?.classList.remove('d-none');
    animEl('sd-anim-actions')?.classList.add('d-none');
    animSetMeta('');
}

function animCollect() {
    const fd = new FormData();
    const kind = animCurrentKind();
    fd.append('kind', kind?.value || 'ken_burns');
    fd.append('size', animEl('sd-anim-size')?.value || 'auto');
    fd.append('format', animEl('sd-anim-format')?.value || 'webp');
    fd.append('duration_ms', animEl('sd-anim-duration')?.value || '40');
    fd.append('frames', animEl('sd-anim-frames')?.value || '96');
    fd.append('zoom_from', animEl('sd-anim-zoom')?.value || '1.0');
    fd.append('zoom_to', animEl('sd-anim-zoom-to')?.value || '1.18');
    fd.append('pan_x', animEl('sd-anim-pan-x')?.value || '0');
    fd.append('pan_y', animEl('sd-anim-pan-y')?.value || '0');
    fd.append('sprite_cols', animEl('sd-anim-cols')?.value || '1');
    fd.append('sprite_rows', animEl('sd-anim-rows')?.value || '1');

    // One source becomes `image`, several become repeated `images` parts, and a
    // saved artifact goes by name so the bytes never cross the wire twice.
    // Filtering first and indexing the filtered list into the unfiltered one is
    // how you label an artifact's name onto an uploaded image's bytes.
    const b64Sources = _anim.sources.filter(s => s.kind === 'b64');
    b64Sources.forEach((src, i) => {
        fd.append(b64Sources.length === 1 ? 'image' : 'images', b64ToBlob(src.data, src.label || `frame${i}.png`));
    });
    _anim.sources.filter(s => s.kind === 'artifact').forEach(s => fd.append('artifacts', s.name));
    return fd;
}

// A bare base64 string in a FormData part is not a file; Werkzeug only builds a
// file part from a real File/Blob, so the bytes have to be wrapped before they
// are sent or the route sees a form string and rejects it.
function b64ToBlob(b64, name) {
    if (typeof Blob === 'undefined') return b64;
    try {
        const bin = atob(b64);
        const buf = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
        return new File([buf], name, { type: 'image/png' });
    } catch (err) {
        return b64;
    }
}

async function animRender() {
    if (_anim.busy || !animValidateReadiness()) return;
    const btn = animEl('sd-anim-render-btn');
    const label = btn?.textContent;
    _anim.busy = true;
    if (btn) { btn.disabled = true; btn.textContent = '⏳ Rendering…'; }
    animSetMeta('Rendering frames…');
    animEl('sd-anim-warnings').textContent = '';
    try {
        const res = await fetch('/api/image/animate', { method: 'POST', body: animCollect() });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

        const img = animEl('sd-anim-result-img');
        if (img) {
            img.src = data.data_uri || data.download_url;
            img.classList.remove('d-none');
        }
        animEl('sd-anim-result-empty')?.classList.add('d-none');

        const dl = animEl('sd-anim-download');
        if (dl) {
            dl.href = data.download_url || data.data_uri || '#';
            dl.setAttribute('download', data.filename || 'animation.webp');
        }
        animEl('sd-anim-actions')?.classList.remove('d-none');

        const secs = Number(data.seconds || 0).toFixed(1);
        animSetMeta(`${data.frames} frames · ${(data.duration_ms || 0)}ms each · ${secs}s total · ${data.size} · ${Math.round((data.bytes || 0) / 1024)} KB · rendered in ${Number(data.seconds || 0).toFixed(1)}s`, false);
        const warn = animEl('sd-anim-warnings');
        if (warn) warn.textContent = (data.warnings || []).join(' · ');
    } catch (err) {
        animSetMeta(`Render failed: ${err.message}`, true);
        animEl('sd-anim-warnings').textContent = '';
    } finally {
        _anim.busy = false;
        if (btn) { btn.textContent = label || '🎞️ Render Animation'; }
        animValidateReadiness();
    }
}

// --- VIDEO STUDIO ---
// Reference images animate a subject; ordered keyframes stitch consecutive
// motion clips into one continuous video. Everything goes through
// /api/video/* on the web bridge, which forwards to the proxy's
// /v1/videos/* routes. One init guard, one generate handler: opening the tab
// twice must never double-wire the buttons.

// Module-scope handle on the closure-scoped toast, the same pattern as
// sdModeSwitch above: the helpers below are top-level and cannot see
// showToast inside the DOMContentLoaded closure, so the closure hands it over
// here and they call videoToast?.(...). An unassigned handle toasts nothing
// instead of throwing a ReferenceError mid-handler.
let videoToast = null;

function initVideoStudio() {
    const btn = document.getElementById('video-generate-btn');
    if (!btn) return;
    if (btn.dataset.wired) {
        refreshVideoStatus();
        void loadVideoWorkflows();
        void loadVideoLoras();
        void loadVideoModels();
        return;
    }
    btn.dataset.wired = '1';
    wireVideoStudio();
    refreshVideoStatus();
    void loadVideoWorkflows();
    void loadVideoLoras();
    void loadVideoModels();
}

function videoEl(id) { return document.getElementById(id); }

function videoSetStatus(text, tone) {
    const chip = videoEl('video-status-chip');
    if (!chip) return;
    chip.textContent = text;
    if (tone === 'ok') { chip.style.color = '#4ade80'; chip.style.borderColor = 'rgba(74,222,128,0.3)'; }
    else if (tone === 'bad') { chip.style.color = '#f87171'; chip.style.borderColor = 'rgba(248,113,113,0.3)'; }
    else { chip.style.color = '#94a3b8'; chip.style.borderColor = 'rgba(255,255,255,0.08)'; }
}

async function refreshVideoStatus() {
    try {
        const resp = await fetch('/api/video/capabilities');
        const data = await resp.json();
        if (data && data.native) {
            const formats = Array.isArray(data.output_formats) ? data.output_formats.join(', ') : 'video';
            videoSetStatus(`Video engine ready - outputs: ${formats}`, 'ok');
        } else {
            videoSetStatus('Video engine offline - start sd-server with a video model', 'bad');
        }
    } catch (err) {
        videoSetStatus('Video services unreachable', 'bad');
    }
}

// One ordered list per pane; entries are data URLs so reordering is a splice.
const videoState = { refs: [], keyframes: [], audio: null, busy: false, selectedRef: -1, selectedKeyframe: -1, workflows: [], workflow: '', loras: [], selectedLoras: {}, models: [], model: '' };

function videoFileToDataURL(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(reader.error || new Error('Could not read the file'));
        reader.readAsDataURL(file);
    });
}

function videoRenderThumbs(pane, list, onRemove, selectedIdx, onSelect) {
    const box = videoEl(pane);
    if (!box) return;
    box.innerHTML = '';
    list.forEach((entry, idx) => {
        const wrap = document.createElement('div');
        wrap.style.cssText = 'position:relative; width:72px; flex:0 0 auto;';
        const img = document.createElement('img');
        img.src = entry;
        img.alt = `${pane === 'video-ref-thumbnails' ? 'Reference' : 'Keyframe'} ${idx + 1}`;
        const selected = idx === selectedIdx;
        img.style.cssText = `width:72px; height:72px; object-fit:cover; border-radius:8px; border:2px solid ${selected ? '#60a5fa' : 'rgba(255,255,255,0.15)'}; display:block; cursor:pointer;`;
        img.addEventListener('click', () => { if (onSelect) onSelect(idx); });
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.textContent = '\u00d7';
        rm.setAttribute('aria-label', `Remove ${idx + 1}`);
        rm.style.cssText = 'position:absolute; top:-6px; right:-6px; width:24px; height:24px; border-radius:50%; border:none; background:#1e293b; color:#e2e8f0; font-size:0.9rem; cursor:pointer; line-height:1;';
        rm.addEventListener('click', (e) => { e.stopPropagation(); onRemove(idx); });
        wrap.appendChild(img);
        wrap.appendChild(rm);
        box.appendChild(wrap);
    });
}

function videoRerenderAll() {
    if (videoState.selectedRef >= videoState.refs.length) videoState.selectedRef = videoState.refs.length - 1;
    if (videoState.selectedKeyframe >= videoState.keyframes.length) videoState.selectedKeyframe = videoState.keyframes.length - 1;
    const removeRef = idx => {
        videoState.refs.splice(idx, 1);
        if (videoState.selectedRef === idx) videoState.selectedRef = Math.min(idx, videoState.refs.length - 1);
        else if (videoState.selectedRef > idx) videoState.selectedRef -= 1;
        videoRerenderAll();
    };
    const removeKey = idx => {
        videoState.keyframes.splice(idx, 1);
        if (videoState.selectedKeyframe === idx) videoState.selectedKeyframe = Math.min(idx, videoState.keyframes.length - 1);
        else if (videoState.selectedKeyframe > idx) videoState.selectedKeyframe -= 1;
        videoRerenderAll();
    };
    const selectRef = idx => { videoState.selectedRef = idx; videoRerenderAll(); };
    const selectKey = idx => { videoState.selectedKeyframe = idx; videoRerenderAll(); };
    videoRenderThumbs('video-ref-thumbnails', videoState.refs, removeRef, videoState.selectedRef, selectRef);
    videoRenderThumbs('video-keyframe-thumbnails', videoState.keyframes, removeKey, videoState.selectedKeyframe, selectKey);
}

function videoApplyMode() {
    const stitch = !!videoEl('video-mode-stitch')?.checked;
    const refPane = videoEl('video-ref-pane');
    const keyPane = videoEl('video-keyframe-pane');
    if (refPane) refPane.style.display = stitch ? 'none' : '';
    if (keyPane) keyPane.style.display = stitch ? '' : 'none';
}

function videoGetLastImageStudioResult() {
    const candidates = ['sd-anim-result-img', 'sd-photo-preview-img'];
    for (const id of candidates) {
        const el = document.getElementById(id);
        if (!el || !el.src) continue;
        const src = el.src;
        if (!src.startsWith('data:image') && !src.startsWith('blob:') && !src.startsWith('http')) continue;
        if (el.classList && el.classList.contains('d-none')) continue;
        return src;
    }
    const view = document.getElementById('view-image-studio');
    if (view) {
        const imgs = Array.from(view.querySelectorAll('img[src]'));
        for (let i = imgs.length - 1; i >= 0; i--) {
            const src = imgs[i].src || '';
            if ((src.startsWith('data:image') || src.startsWith('blob:')) && imgs[i].offsetParent !== null) return src;
        }
    }
    return null;
}

async function videoLoadClips() {
    const box = videoEl('video-clips-list');
    if (!box) return;
    try {
        const resp = await fetch('/api/video/clips');
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.error || 'Could not load clips');
        videoRenderClips(Array.isArray(data.clips) ? data.clips : []);
    } catch (err) {
        box.innerHTML = '';
        const msg = document.createElement('div');
        msg.style.cssText = 'font-size:0.75rem; color:#f87171;';
        msg.textContent = err.message || 'Could not load saved clips.';
        box.appendChild(msg);
    }
}

function videoRenderClips(clips) {
    const box = videoEl('video-clips-list');
    if (!box) return;
    box.innerHTML = '';
    if (!clips.length) {
        const empty = document.createElement('div');
        empty.style.cssText = 'font-size:0.75rem; color:#6b7280;';
        empty.textContent = 'No saved clips yet.';
        box.appendChild(empty);
        return;
    }
    clips.forEach((clip) => {
        const card = document.createElement('div');
        card.style.cssText = 'width:180px; background:#111827; border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:0.5rem;';
        const name = clip.filename || 'clip';
        const isGif = /\.gif$/i.test(name) || (clip.mime || '') === 'image/gif';
        const media = document.createElement(isGif ? 'img' : 'video');
        media.src = clip.url || '';
        if (!isGif) { media.controls = true; media.muted = true; }
        media.style.cssText = 'width:100%; height:100px; object-fit:cover; border-radius:6px; background:#000; display:block;';
        const label = document.createElement('div');
        label.style.cssText = 'font-size:0.68rem; color:#94a3b8; margin-top:0.35rem; word-break:break-word;';
        label.textContent = name;
        const row = document.createElement('div');
        row.style.cssText = 'display:flex; gap:0.4rem; margin-top:0.35rem;';
        const del = document.createElement('button');
        del.type = 'button';
        del.className = 'btn btn-link text-sm';
        del.style.cssText = 'font-size:0.7rem; color:#f87171; padding:0;';
        del.textContent = 'Delete';
        del.addEventListener('click', () => { void videoDeleteClip(name); });
        row.appendChild(del);
        card.appendChild(media);
        card.appendChild(label);
        card.appendChild(row);
        box.appendChild(card);
    });
}

async function videoDeleteClip(filename) {
    try {
        const resp = await fetch(`/api/video/clips/${encodeURIComponent(filename)}`, { method: 'DELETE' });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.error || 'Could not delete clip');
        await videoLoadClips();
    } catch (err) {
        videoToast?.(err.message || 'Could not delete clip', 'error');
    }
}

async function videoClearAllClips() {
    try {
        const resp = await fetch('/api/video/clips');
        const data = await resp.json().catch(() => ({}));
        const clips = Array.isArray(data.clips) ? data.clips : [];
        for (const clip of clips) {
            if (clip.filename) {
                await fetch(`/api/video/clips/${encodeURIComponent(clip.filename)}`, { method: 'DELETE' });
            }
        }
        await videoLoadClips();
    } catch (err) {
        videoToast?.(err.message || 'Could not clear clips', 'error');
    }
}

function wireVideoStudio() {
    const refZone = videoEl('video-ref-dropzone');
    const refInput = videoEl('video-ref-files');
    const keyZone = videoEl('video-keyframe-dropzone');
    const keyInput = videoEl('video-keyframe-files');
    const audioZone = videoEl('video-audio-dropzone');
    const audioInput = videoEl('video-audio-files');
    const audioToggle = videoEl('video-audio-toggle');
    const audioPane = videoEl('video-audio-pane');

    if (refZone && refInput) {
        refZone.addEventListener('click', (e) => { if (e.target.closest('button')) return; refInput.click(); });
        refInput.addEventListener('change', async () => {
            const room = 4 - videoState.refs.length;
            for (const file of Array.from(refInput.files || []).slice(0, room)) {
                try { videoState.refs.push(await videoFileToDataURL(file)); } catch (err) { videoToast?.(`Could not read ${file.name}`, 'error'); }
            }
            if (videoState.refs.length > 4) videoState.refs.length = 4;
            if (videoState.refs.length > 0 && videoState.selectedRef < 0) videoState.selectedRef = videoState.refs.length - 1;
            refInput.value = '';
            videoRerenderAll();
        });
        refZone.addEventListener('dragover', e => { e.preventDefault(); refZone.style.borderColor = '#fb923c'; });
        refZone.addEventListener('dragleave', () => { refZone.style.borderColor = 'rgba(255,255,255,0.2)'; });
        refZone.addEventListener('drop', async e => {
            e.preventDefault();
            refZone.style.borderColor = 'rgba(255,255,255,0.2)';
            const room = 4 - videoState.refs.length;
            for (const file of Array.from(e.dataTransfer.files || []).slice(0, room)) {
                if (!file.type.startsWith('image/')) continue;
                try { videoState.refs.push(await videoFileToDataURL(file)); } catch (err) { videoToast?.(`Could not read ${file.name}`, 'error'); }
            }
            if (videoState.refs.length > 4) videoState.refs.length = 4;
            if (videoState.refs.length > 0 && videoState.selectedRef < 0) videoState.selectedRef = videoState.refs.length - 1;
            videoRerenderAll();
        });
    }

    if (keyZone && keyInput) {
        keyZone.addEventListener('click', (e) => { if (e.target.closest('button')) return; keyInput.click(); });
        keyInput.addEventListener('change', async () => {
            const room = 8 - videoState.keyframes.length;
            for (const file of Array.from(keyInput.files || []).slice(0, room)) {
                try { videoState.keyframes.push(await videoFileToDataURL(file)); } catch (err) { videoToast?.(`Could not read ${file.name}`, 'error'); }
            }
            if (videoState.keyframes.length > 8) videoState.keyframes.length = 8;
            if (videoState.keyframes.length > 0 && videoState.selectedKeyframe < 0) videoState.selectedKeyframe = videoState.keyframes.length - 1;
            keyInput.value = '';
            videoRerenderAll();
        });
        keyZone.addEventListener('dragover', e => { e.preventDefault(); keyZone.style.borderColor = '#a855f7'; });
        keyZone.addEventListener('dragleave', () => { keyZone.style.borderColor = 'rgba(255,255,255,0.2)'; });
        keyZone.addEventListener('drop', async e => {
            e.preventDefault();
            keyZone.style.borderColor = 'rgba(255,255,255,0.2)';
            const room = 8 - videoState.keyframes.length;
            for (const file of Array.from(e.dataTransfer.files || []).slice(0, room)) {
                if (!file.type.startsWith('image/')) continue;
                try { videoState.keyframes.push(await videoFileToDataURL(file)); } catch (err) { videoToast?.(`Could not read ${file.name}`, 'error'); }
            }
            if (videoState.keyframes.length > 8) videoState.keyframes.length = 8;
            if (videoState.keyframes.length > 0 && videoState.selectedKeyframe < 0) videoState.selectedKeyframe = videoState.keyframes.length - 1;
            videoRerenderAll();
        });
    }

    videoEl('video-clear-ref')?.addEventListener('click', () => { videoState.refs = []; videoState.selectedRef = -1; videoRerenderAll(); });
    videoEl('video-clear-keyframes')?.addEventListener('click', () => { videoState.keyframes = []; videoState.selectedKeyframe = -1; videoRerenderAll(); });

    const modeRadios = [videoEl('video-mode-ai'), videoEl('video-mode-stitch')].filter(Boolean);
    modeRadios.forEach(r => r.addEventListener('change', videoApplyMode));
    videoApplyMode();

    function videoMoveSelected(listName, dir) {
        const isRef = listName === 'refs';
        const list = isRef ? videoState.refs : videoState.keyframes;
        const selKey = isRef ? 'selectedRef' : 'selectedKeyframe';
        const idx = videoState[selKey];
        if (idx < 0 || idx >= list.length) return;
        const next = idx + dir;
        if (next < 0 || next >= list.length) return;
        const [item] = list.splice(idx, 1);
        list.splice(next, 0, item);
        videoState[selKey] = next;
        videoRerenderAll();
    }
    videoEl('video-ref-reorder-up')?.addEventListener('click', () => videoMoveSelected('refs', -1));
    videoEl('video-ref-reorder-down')?.addEventListener('click', () => videoMoveSelected('refs', 1));
    videoEl('video-keyframe-reorder-up')?.addEventListener('click', () => videoMoveSelected('keyframes', -1));
    videoEl('video-keyframe-reorder-down')?.addEventListener('click', () => videoMoveSelected('keyframes', 1));

    function videoReuseFromImageStudio(target) {
        const src = videoGetLastImageStudioResult();
        if (!src) { videoToast?.('No Image Studio result to reuse yet. Generate an image first.', 'info'); return; }
        if (target === 'ref') {
            if (videoState.refs.length >= 4) { videoToast?.('Reference image limit reached (4).', 'info'); return; }
            videoState.refs.push(src);
            videoState.selectedRef = videoState.refs.length - 1;
        } else {
            if (videoState.keyframes.length >= 8) { videoToast?.('Keyframe limit reached (8).', 'info'); return; }
            videoState.keyframes.push(src);
            videoState.selectedKeyframe = videoState.keyframes.length - 1;
        }
        videoRerenderAll();
        videoToast?.('Image added from Image Studio.', 'success');
    }
    videoEl('video-reuse-image-studio')?.addEventListener('click', (e) => { e.stopPropagation(); videoReuseFromImageStudio('ref'); });
    videoEl('video-keyframe-reuse-image-studio')?.addEventListener('click', (e) => { e.stopPropagation(); videoReuseFromImageStudio('keyframe'); });

    videoEl('video-refresh-clips')?.addEventListener('click', () => { void videoLoadClips(); });
    videoEl('video-clear-all-clips')?.addEventListener('click', () => { void videoClearAllClips(); });

    if (audioToggle && audioPane) {
        audioToggle.addEventListener('click', () => {
            const shown = audioPane.style.display !== 'none';
            audioPane.style.display = shown ? 'none' : '';
            audioToggle.textContent = shown ? 'Add reference audio' : 'Remove reference audio';
        });
    }
    if (audioZone && audioInput) {
        audioZone.addEventListener('click', (e) => { if (e.target.closest('button')) return; audioInput.click(); });
        audioInput.addEventListener('change', async () => {
            const file = (audioInput.files || [])[0];
            if (!file) return;
            try { videoState.audio = await videoFileToDataURL(file); } catch (err) { videoToast?.('Could not read the audio file', 'error'); }
            audioInput.value = '';
        });
    }

    videoEl('video-workflow')?.addEventListener('change', (event) => {
        videoApplyWorkflow(event.target?.value || '');
    });
    videoEl('video-model')?.addEventListener('change', (event) => { videoState.model = event.target?.value || ''; });
    videoEl('video-generate-btn')?.addEventListener('click', generateVideo);
    videoEl('video-download-btn')?.addEventListener('click', downloadVideoResult);
    void videoLoadClips();
}

async function loadVideoWorkflows() {
    const select = videoEl('video-workflow');
    if (!select) return;
    try {
        const resp = await fetch('/api/video/workflows');
        if (!resp.ok) return;
        const data = await resp.json();
        videoState.workflows = Array.isArray(data.workflows) ? data.workflows : [];
        const previous = videoState.workflow;
        select.innerHTML = '';
        const placeholder = document.createElement('option');
        placeholder.value = '';
        placeholder.textContent = 'Custom / no workflow';
        select.appendChild(placeholder);
        for (const workflow of videoState.workflows) {
            const option = document.createElement('option');
            option.value = workflow.id;
            option.textContent = workflow.name || workflow.id;
            select.appendChild(option);
        }
        const chosen = (videoState.workflows || []).some((workflow) => workflow.id === previous)
            ? previous
            : (data.default || (videoState.workflows[0] && videoState.workflows[0].id) || '');
        select.value = chosen;
        videoApplyWorkflow(chosen);
    } catch (err) {
        // Manual controls still work if the workflow list cannot be loaded.
    }
}

function videoApplyWorkflow(workflowId) {
    const workflow = (videoState.workflows || []).find((item) => item.id === workflowId) || null;
    videoState.workflow = workflow ? workflow.id : '';
    const hint = videoEl('video-workflow-hint');
    if (hint) hint.textContent = workflow ? (workflow.description || '') : 'Choose a workflow or set every option yourself.';
    if (!workflow) return;
    const modeInput = videoEl(workflow.mode === 'stitch' ? 'video-mode-stitch' : 'video-mode-ai');
    if (modeInput) {
        modeInput.checked = true;
        if (typeof videoApplyMode === 'function') videoApplyMode();
    }
    const frames = videoEl('video-frames');
    if (frames && workflow.frames) frames.value = workflow.frames;
    const fps = videoEl('video-fps');
    if (fps && workflow.fps) fps.value = workflow.fps;
    const outputVideo = videoEl('video-output-video');
    const outputGif = videoEl('video-output-gif');
    if (workflow.output_format === 'gif' && outputGif) outputGif.checked = true;
    else if (outputVideo) outputVideo.checked = true;
}

function videoLoraSelection() {
    const selected = videoState.selectedLoras || {};
    return Object.keys(selected)
        .filter((name) => selected[name] && selected[name].on)
        .map((name) => ({ name, strength: selected[name].strength }));
}

function videoRenderLoras() {
    const list = videoEl('video-lora-list');
    if (!list) return;
    list.innerHTML = '';
    const loras = Array.isArray(videoState.loras) ? videoState.loras : [];
    if (!loras.length) {
        const empty = document.createElement('div');
        empty.style.cssText = 'font-size:0.72rem; color:#94a3b8;';
        empty.textContent = 'No compatible LTX-2.5 LoRAs found.';
        list.appendChild(empty);
        return;
    }
    for (const lora of loras) {
        const row = document.createElement('div');
        row.style.cssText = 'display:flex; align-items:center; gap:0.5rem; margin-top:0.35rem;';
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.id = `video-lora-${lora.name}`;
        const current = (videoState.selectedLoras || {})[lora.name];
        checkbox.checked = !!(current && current.on);
        const label = document.createElement('label');
        label.htmlFor = checkbox.id;
        label.textContent = lora.label || lora.name;
        label.title = lora.about || '';
        label.style.cssText = 'flex:1; font-size:0.76rem; color:#e2e8f0;';
        const range = document.createElement('input');
        range.type = 'range';
        range.min = '0.05';
        range.max = '1.5';
        range.step = '0.05';
        range.value = String((current && current.strength) || lora.strength || 0.8);
        range.style.width = '78px';
        range.setAttribute('aria-label', `Strength for ${lora.label || lora.name}`);
        if (!videoState.selectedLoras) videoState.selectedLoras = {};
        const store = () => {
            videoState.selectedLoras[lora.name] = { on: checkbox.checked, strength: parseFloat(range.value) || 0.8 };
        };
        checkbox.addEventListener('change', () => {
            if (checkbox.checked) {
                const active = Object.values(videoState.selectedLoras).filter((entry) => entry && entry.on).length;
                if (active >= 4) {
                    checkbox.checked = false;
                    videoToast?.('Up to 4 LoRAs at once.', 'info');
                    return;
                }
            }
            store();
        });
        range.addEventListener('input', store);
        row.append(checkbox, label, range);
        list.appendChild(row);
    }
}

async function loadVideoModels() {
    const select = videoEl('video-model');
    if (!select) return;
    try {
        const resp = await fetch('/api/sd/models');
        const data = await resp.json();
        const entries = Array.isArray(data?.data) ? data.data : [];
        const models = entries
            .map((entry) => (entry && typeof entry.id === 'string' ? entry.id : ''))
            .filter((id) => id.includes('ltx-2.5'));
        videoState.models = models;
        select.innerHTML = '';
        const fallback = document.createElement('option');
        fallback.value = '';
        fallback.textContent = 'Default LTX-2.5';
        select.appendChild(fallback);
        for (const id of models) {
            const option = document.createElement('option');
            option.value = id;
            option.textContent = id;
            select.appendChild(option);
        }
        if (videoState.model && models.includes(videoState.model)) {
            select.value = videoState.model;
        } else {
            select.value = '';
            videoState.model = '';
        }
    } catch (err) {
        // keep the default model option when the list is unavailable
    }
}

async function loadVideoLoras() {
    if (!videoEl('video-lora-list')) return;
    if (!Array.isArray(videoState.loras)) videoState.loras = [];
    if (!videoState.selectedLoras) videoState.selectedLoras = {};
    try {
        const resp = await fetch('/api/sd/loras?model=ltx-2.5');
        if (!resp.ok) return;
        const data = await resp.json().catch(() => ({}));
        const loras = Array.isArray(data.loras) ? data.loras : [];
        videoState.loras = loras.filter((lora) => lora && lora.video && lora.fits !== false);
        videoRenderLoras();
    } catch (err) {
        // Leave the add-ons list empty when the LoRA catalog is unavailable.
    }
}

function videoSetProgress(pct) {
    const bar = videoEl('video-progress');
    if (!bar) return;
    bar.style.display = pct === null ? 'none' : '';
    const fill = bar.firstElementChild;
    if (fill) fill.style.width = `${pct}%`;
}

async function generateVideo() {
    if (videoState.busy) return;
    const prompt = (videoEl('video-prompt')?.value || '').trim();
    const outputFormat = videoEl('video-output-gif')?.checked ? 'gif' : 'video';
    const stitchMode = !!videoEl('video-mode-stitch')?.checked;
    if (stitchMode) {
        if (videoState.keyframes.length < 2) {
            videoToast?.('AI motion stitching needs at least 2 keyframes.', 'info');
            return;
        }
    } else {
        if (!prompt && videoState.refs.length === 0) {
            videoToast?.('Describe the motion or add reference images first.', 'info');
            return;
        }
        if (videoState.keyframes.length === 1) {
            videoToast?.('AI motion stitching needs at least 2 keyframes. Add one more or use Reference Images instead.', 'info');
            return;
        }
    }

    const activeWorkflow = (videoState.workflows || []).find((item) => item.id === videoState.workflow);
    if (activeWorkflow && activeWorkflow.requires_references && !stitchMode && videoState.refs.length < activeWorkflow.requires_references) {
        videoToast?.(`This workflow needs at least ${activeWorkflow.requires_references} reference image.`, 'info');
        return;
    }

    const body = {
        prompt,
        output_format: outputFormat,
        frames: parseInt(videoEl('video-frames')?.value, 10) || 30,
        fps: parseInt(videoEl('video-fps')?.value, 10) || 8,
        size: (videoEl('video-resolution')?.value || '').trim(),
        seed: (videoEl('video-seed')?.value || '').trim(),
        temporal_tiling: parseInt(videoEl('video-temporal-tiling')?.value, 10) || 0,
        ref_images: stitchMode ? [] : videoState.refs,
        keyframes: stitchMode ? videoState.keyframes : [],
    };
    if (videoState.model) body.model = videoState.model;
    if (videoState.workflow) body.workflow = videoState.workflow;
    const selectedLoras = videoState.selectedLoras || {};
    const chosenLoras = Object.keys(selectedLoras)
        .filter((name) => selectedLoras[name] && selectedLoras[name].on)
        .map((name) => ({ name, strength: selectedLoras[name].strength }));
    if (chosenLoras.length) body.lora = chosenLoras;
    if (videoState.audio) body.ref_audios = [videoState.audio];

    const btn = videoEl('video-generate-btn');
    videoState.busy = true;
    if (btn) { btn.disabled = true; btn.textContent = 'Generating...'; }
    videoSetStatus('Generating - this can take a few minutes', '');
    // Indeterminate shimmer while the server works: no fake percentages.
    videoSetProgress(100);
    const fill = videoEl('video-progress')?.firstElementChild;
    if (fill) { fill.style.transition = 'none'; fill.style.opacity = '0.4'; }

    const preview = videoEl('video-preview');
    const result = videoEl('video-result');
    try {
        const resp = await fetch('/api/video/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok || data.error) throw new Error(data.error || `Video generation failed (HTTP ${resp.status})`);

        const item = (data.data || [])[0] || {};
        let src = item.url || '';
        let mime = item.mime;
        if (!src && item.b64_json) {
            if (!mime) throw new Error('The server returned no MIME type for the video.');
            src = `data:${mime};base64,${item.b64_json}`;
        }
        if (!src) throw new Error('The server returned no video data.');

        if (preview) {
            preview.style.display = '';
            preview.innerHTML = '';
            if (mime === 'image/gif') {
                const img = document.createElement('img');
                img.src = src;
                img.alt = 'Generated GIF preview';
                img.style.cssText = 'max-width:100%; border-radius:8px; display:block;';
                preview.appendChild(img);
            } else {
                const vid = document.createElement('video');
                vid.src = src;
                vid.controls = true;
                vid.style.cssText = 'width:100%; border-radius:8px; display:block;';
                preview.appendChild(vid);
            }
        }
        videoState.lastResult = { src, mime, outputFormat, filename: item.filename || '' };
        if (result) result.style.display = '';
        videoSetStatus('Done - preview below', 'ok');
        void videoLoadClips();
    } catch (err) {
        videoSetStatus(err.message || 'Video generation failed', 'bad');
        if (preview) {
            preview.style.display = '';
            preview.innerHTML = '';
            const msg = document.createElement('div');
            msg.style.cssText = 'font-size:0.8rem; color:#f87171; padding:1rem;';
            msg.textContent = err.message || 'Video generation failed. Check that a video-capable model is loaded and try again.';
            preview.appendChild(msg);
        }
    } finally {
        videoState.busy = false;
        if (btn) { btn.disabled = false; btn.textContent = 'Generate Video/GIF'; }
        videoSetProgress(null);
        if (fill) { fill.style.transition = ''; fill.style.opacity = '1'; }
    }
}

function downloadVideoResult() {
    const last = videoState.lastResult;
    if (!last || !last.src) return;
    const a = document.createElement('a');
    a.href = last.src;
    if (last.filename) {
        a.download = last.filename;
    } else {
        let ext = 'bin';
        if (last.mime) {
            ext = last.mime === 'image/gif' ? 'gif' : last.mime === 'video/webm' ? 'webm' : 'mp4';
        } else {
            const urlExt = last.src.split('.').pop().toLowerCase();
            if (urlExt === 'gif' || urlExt === 'mp4' || urlExt === 'webm') ext = urlExt;
        }
        a.download = `alpaca-video.${ext}`;
    }
    document.body.appendChild(a);
    a.click();
    a.remove();
}
