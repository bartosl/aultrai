/* aultrai web client — plain JS, no build step. */
(() => {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const LS_CHATS = 'aultrai_web_chats_v1';
  const LS_SET = 'aultrai_web_settings_v1';

  const DEFAULTS = {
    api: (location.protocol === 'http:' || location.protocol === 'https:')
      ? location.origin
      : 'http://127.0.0.1:8080',
    temp: 0.7, topk: 40, topp: 0.9,
    presence: 0, frequency: 0, repetition: 1.0, reasonBudget: 0,
    maxtok: 50000, ctx: 65536,
    weightsRam: 100,
    mtp: true, mtpN: 1,
    nothink: false, samplingAuto: true, raw: false, lang: 'en', anim: true, theme: 'auto',
    modelsDir: '',
    searchEngine: 'ddg', searxngUrl: '', searchCustomUrl: '', screenshot: false,
    tools: { fetch: true, search: true, time: true, files: true, on: true }
  };

  const I18N = {
    en: {
      new: 'New conversation', ph: 'Type a message…   Enter = send, Shift+Enter = new line',
      send: 'Send', stop: 'Stop', attach: 'Attach', thinking: 'Reasoning', you: 'You',
      samplingAuto: 'Use model sampling defaults',
      presencePenalty: 'presence penalty', frequencyPenalty: 'frequency penalty',
      repetitionPenalty: 'repeat penalty', reasonBudget: 'thinking budget (0 = auto)',
      penaltyNote: 'Presence, frequency and repeat penalties apply when model sampling defaults are off; thinking budget 0 = automatic.',
      emptyTitle: 'How can I help?', emptySub: 'The local model runs on this machine.<br>Type a task or attach an image.',
      settings: 'Settings', settingsNote: 'Everything is stored locally in this browser.',
      api: 'API server', model: 'model', load: 'Load model', reset: 'Reset defaults', save: 'Save',
      attachNote: 'Text files are sent as text (up to 128 KB each, 256 KB total). Images are sent only with a vision model; otherwise they are not sent. Other files: name and size only.', noReq: 'no requests yet', generating: 'generating…',
      newTitle: 'New conversation', serverDown: 'waiting for server', loadError: 'Could not load the model:', anim: 'Animated background', dark: 'Dark theme',
      themeLight: 'Light theme', themeDark: 'Dark theme', themeAuto: 'Standard (system theme)',
      search: 'Search conversations…', pin: 'Pin to top', unpin: 'Unpin', del: 'Delete conversation',
      delConfirm: 'Click again to delete', noResults: 'No matching conversations',
      modelsShort: 'Models', modelsTitle: 'Models',
      quantCreators: 'Recommended quantization creators: ISTA-DASLab, mradermacher, unsloth',
      specialPaths: 'Special file paths',
      drafterPath: 'Drafter / DSpark draft', mmprojPath: 'Vision projector (mmproj)', plePath: 'N-gram / PLE shard',
      specialHint: 'Empty = the files next to the model are used.',
      workspace: 'Workspace', mcp: 'MCP',
      modelsNote: 'Pick a GGUF file on this machine and load it into the engine.',
      modelsDir: 'Models folder', scan: 'Scan', refresh: 'Refresh',
      modelPath: 'Absolute path (fallback)', loadPath: 'Load',
      plePath: 'N-gram/PLE shard (optional, --ple)', openPleFile: 'Open',
      pleHint: 'For split Qwen4 GGUFs, also pick the n-gram shard. Without it the model will not load.',
      openModelFile: 'Open model file…', advanced: 'Advanced: scan a folder',
      addFile: 'Add file', addFilePath: 'Model file path', browse: 'Browse',
      browseUp: 'Up', browseClose: 'Close', browseEmpty: 'No subfolders or .gguf files here.',
      browseError: 'Browse failed:',
      draftPath: 'Draft model (optional)',
      draftHint: 'DSpark draft GGUF for speculative decoding.',
      draftAttached: 'attached; used by speculative decoding when enabled',
      pickFailed: 'Could not open the file dialog:',
      needServedUi: 'Open the engine-served UI (http://127.0.0.1:8080/), not file://',
      pathRequired: 'Enter an absolute model path first.',
      firstRunNote: 'All files for one model must be in a separate folder - the model, its n-gram shard and draft are found automatically.',
      qwenNote: 'Architecture qwen4exp is supported. The ISTA-DASLab repo ships split GGUFs (IQ2_S ~12.5 GB, IQ3_XXS ~14.5 GB); pick the model file and pass the n-gram/PLE shard (--ple). No auto-download; MTP speculative decoding is on by default and context is limited by memory - run --info first.',
      openLink: 'Open',
      amdOnly: 'Vulkan compute runs on AMD (RADV).',
      manageModels: 'Manage models',
      toolTempNote: 'Tool calls use temperature up to 0.3 for reliability; chat answers keep your setting.',
      tools: 'Tools', toolsNote: 'The model can call them while answering.',
      rawOpt: 'raw (no chat template)', toolFetchNote: '– fetches a URL (server)', toolTimeNote: '– current time',
      toolsToggleTip: 'Send tool definitions with the request (off = shorter prompt, faster on big models)',
      maxtokGtCtx: 'Requested max tokens exceeds the server context — the server clamps it to the available room.',
      ctxNearLimit: 'Context is approaching the limit - what next?', ctxGrow: 'Increase context', ctxCompact: 'Compact context',
      searchEngine: 'Search engine', searxngUrl: 'SearXNG base URL', searchCustomUrl: 'Custom search URL template ({query})',
      screenshot: 'screenshot', screenshotNote: 'Captures your screen. The model receives only the file path, not the image.',
      loadingModel: 'Loading model', modelReady: 'Model loaded', loadFailed: 'Load failed:',
      modelBusy: 'Model is loading — chat unlocks when it is ready.',
      retry: 'Retry', emptyResponse: 'The model returned an empty answer. Please retry.',
      noModels: 'No .gguf files found in this folder. Point the folder above at your models.',
      active: 'active', unsupported: 'unsupported',
      connectTitle: 'Use it from your editor',
      connectNote: 'OpenAI-compatible API. No API key required. From another device use this PC LAN IP instead of 127.0.0.1.',
      baseUrl: 'Base URL', modelId: 'Model', apiKey: 'API key', context: 'Context',
      ctxNote: 'Move the slider, then Apply to reload with the new KV cache.',
      apply: 'Apply',
      loadBtn: 'Load',
      modelHistory: 'Previously opened models', historyNone: 'None',
      skipIntro: 'Skip intro',
      historyEmpty: 'No models opened yet', addProfile: 'Add model profile',
      historyRemove: 'Remove from list',
      weightsRam: 'Weights in RAM',
      weightsRamNote: 'Rest is streamed from disk. Apply reloads the model.',
      copy: 'Copy', copied: 'Copied',
      apiChipTitle: 'OpenAI-compatible base URL – click to copy',
      snippetContinue: 'Continue (VS Code / JetBrains)',
      snippetCline: 'Cline / Roo Code / OpenAI-compatible',
      snippetCurl: 'cURL / OpenAI SDK',
      phaseRead: 'Reading the GGUF header...', phaseWeights: 'Repacking weights to GPU layouts...',
      phaseGraphs: 'Building Vulkan graphs...', phaseWarm: 'Warming up...', phaseAlmost: 'Almost there...',
      seconds: 's',
      loadingBanner: 'Loading'
    },
    sk: {
      samplingAuto: 'Pouzit predvolene vzorkovanie modelu',
      new: 'Nová konverzácia', ph: 'Napíš správu…   Enter = odoslať, Shift+Enter = nový riadok',
      send: 'Poslať', stop: 'Stop', attach: 'Príloha', thinking: 'Rozmýšľanie', you: 'Ty',
      emptyTitle: 'Ako ti môžem pomôcť?', emptySub: 'Lokálny model beží priamo na tomto stroji.<br>Napíš zadanie alebo prilož obrázok.',
      settings: 'Nastavenia', settingsNote: 'Všetko sa ukladá lokálne v tomto prehliadači.',
      samplingAuto: 'Použiť predvolené vzorkovanie modelu',
      presencePenalty: 'penalizácia prítomnosti', frequencyPenalty: 'penalizácia frekvencie',
      repetitionPenalty: 'penalizácia opakovania', reasonBudget: 'rozpočet myslenia (0 = automaticky)',
      penaltyNote: 'Penalizácie sa použijú, keď sú vypnuté predvolené vzorkovanie modelu; rozpočet myslenia 0 = automaticky.',
      api: 'API server', model: 'model', load: 'Načítať model', reset: 'Obnoviť predvolené', save: 'Uložiť',
      attachNote: 'Textové súbory sa odosielajú ako text (max 128 KB na súbor, 256 KB spolu). Obrázky sa odosielajú len s vision modelom; inak sa neodošlú. Iné súbory: len názov a veľkosť.', noReq: 'zatiaľ 0 požiadaviek', generating: 'generuje sa…',
      newTitle: 'Nová konverzácia', serverDown: 'čakám na server', loadError: 'Model sa nepodarilo načítať:', anim: 'Animované pozadie', dark: 'Tmavá téma',
      themeLight: 'Svetlá téma', themeDark: 'Tmavá téma', themeAuto: 'Štandard (podľa systému)',
      search: 'Hľadať v konverzáciách…', pin: 'Pripnúť na vrch', unpin: 'Odopnúť', del: 'Zmazať konverzáciu',
      delConfirm: 'Klikni znova pre zmazanie', noResults: 'Žiadne zodpovedajúce konverzácie',
      modelsShort: 'Modely', modelsTitle: 'Modely',
      quantCreators: 'Odporúčaní tvorcovia kvantizácií: ISTA-DASLab, mradermacher, unsloth',
      specialPaths: 'Cesty k špeciálnym súborom',
      drafterPath: 'Drafter / DSpark draft', mmprojPath: 'Vision projektor (mmproj)', plePath: 'N-gram / PLE shard',
      specialHint: 'Prázdne = použijú sa súbory nájdené vedľa modelu.',
      workspace: 'Pracovný priestor', mcp: 'MCP',
      modelsNote: 'Vyber GGUF súbor na tomto počítači a načítaj ho do enginu.',
      modelsDir: 'Priečinok s modelmi', scan: 'Skenovať', refresh: 'Obnoviť',
      modelPath: 'Absolútna cesta (záložná možnosť)', loadPath: 'Načítať',
      plePath: 'N-gram/PLE shard (voliteľné, --ple)', openPleFile: 'Otvoriť',
      pleHint: 'Pri delených Qwen4 GGUF súboroch vyber aj n-gram shard. Bez neho sa model nenačíta.',
      openModelFile: 'Otvoriť model…', advanced: 'Pokročilé: skenovať priečinok',
      addFile: 'Pridať súbor', addFilePath: 'Cesta k modelu', browse: 'Prehliadať',
      browseUp: 'Vyššie', browseClose: 'Zavrieť', browseEmpty: 'Žiadne podpriečinky ani .gguf súbory.',
      browseError: 'Prehliadanie zlyhalo:',
      draftPath: 'Draft model (voliteľné)',
      draftHint: 'DSpark draft GGUF pre špekulatívne dekódovanie.',
      draftAttached: 'priložený; použije sa pri špekulatívnom dekódovaní, keď je zapnuté',
      pickFailed: 'Nepodarilo sa otvoriť dialóg súboru:',
      needServedUi: 'Otvor UI z enginu (http://127.0.0.1:8080/), nie file://',
      pathRequired: 'Najprv zadaj absolútnu cestu k modelu.',
      firstRunNote: 'Všetky súbory k jednému modelu musia byť v samostatnom priečinku - model, n-gram shard aj draft sa nájdu automaticky.',
      qwenNote: 'Architektúra qwen4exp je podporovaná. Repo ISTA-DASLab ponúka delené GGUF súbory (IQ2_S ~12,5 GB, IQ3_XXS ~14,5 GB); vyber model a k nemu n-gram/PLE shard (--ple). Bez automatického sťahovania; MTP špekulatívne dekódovanie je pri tomto modeli predvolene zapnuté a kontext je limitovaný pamäťou — najprv spusti --info.',
      openLink: 'Otvoriť',
      amdOnly: 'Vulkan compute beží na AMD (RADV).',
      manageModels: 'Spravovať modely',
      tools: 'Nástroje', toolsNote: 'Model ich môže volať počas odpovede.',
      rawOpt: 'raw (bez chat šablóny)', toolFetchNote: '– načíta URL (server)', toolTimeNote: '– aktuálny čas',
      toolsToggleTip: 'Posielať modelu definície nástrojov (vypnuté = kratší prompt, rýchlejšie na veľkých modeloch)',
      toolTempNote: 'Volania nástrojov používajú teplotu najviac 0,3 kvôli spoľahlivosti; odpovede v chate si zachovajú tvoje nastavenie.',
      maxtokGtCtx: 'Požadované max tokeny presahujú kontext servera — server ich obmedzí na dostupné miesto.',
      ctxNearLimit: 'Kontext sa blíži k limitu — čo ďalej?', ctxGrow: 'Zvýšiť kontext', ctxCompact: 'Kompaktovať kontext',
      searchEngine: 'Vyhľadávač', searxngUrl: 'Základná URL SearXNG', searchCustomUrl: 'Vlastná šablóna URL vyhľadávania ({query})',
      screenshot: 'snímka obrazovky', screenshotNote: 'Zachytí vašu obrazovku. Model dostane iba cestu k súboru, nie obrázok.',
      loadingModel: 'Načítavam model', modelReady: 'Model načítaný', loadFailed: 'Načítanie zlyhalo:',
      modelBusy: 'Model sa načítava — chat sa odomkne, keď bude pripravený.',
      retry: 'Skúsiť znova', emptyResponse: 'Model vrátil prázdnu odpoveď. Skús to znova.',
      noModels: 'V tomto priečinku nie sú žiadne .gguf súbory. Nastav priečinok s modelmi vyššie.',
      active: 'aktívny', unsupported: 'nepodporovaný',
      connectTitle: 'Použitie z editora',
      connectNote: 'OpenAI-kompatibilné API. API kľúč nie je potrebný. Z iného zariadenia použi LAN IP tohto PC namiesto 127.0.0.1.',
      baseUrl: 'Základná URL', modelId: 'Model', apiKey: 'API kľúč', context: 'Kontext',
      ctxNote: 'Posuň slider a potom Použiť na reload s novou KV cache.',
      apply: 'Použiť',
      loadBtn: 'Načítať',
      modelHistory: 'Predtým otvorené modely', historyNone: 'Žiadny',
      skipIntro: 'Preskočiť intro',
      historyEmpty: 'Zatiaľ žiadne otvorené modely', addProfile: 'Pridať profil modelu',
      historyRemove: 'Odstrániť zo zoznamu',
      weightsRam: 'Váhy v RAM',
      weightsRamNote: 'Zvyšok sa streamuje z disku. Použiť znovu načíta model.',
      copy: 'Kopírovať', copied: 'Skopírované',
      apiChipTitle: 'OpenAI-kompatibilná základná URL – kliknutím skopíruješ',
      snippetContinue: 'Continue (VS Code / JetBrains)',
      snippetCline: 'Cline / Roo Code / OpenAI-kompatibilné',
      snippetCurl: 'cURL / OpenAI SDK',
      phaseRead: 'Čítam GGUF hlavičku...', phaseWeights: 'Prepackávam váhy do GPU layoutu...',
      phaseGraphs: 'Staviam Vulkan grafy...', phaseWarm: 'Zahrievam...', phaseAlmost: 'Už to bude...',
      seconds: 's',
      loadingBanner: 'Načítavam'
    }
  };
  const L = () => I18N[settings.lang] || I18N.en;

  function applyI18n() {
    const t = L();
    $('#newchat').innerHTML = '<span class="plus">+</span> ' + t.new;
    $('#input').placeholder = t.ph;
    $('#send').innerHTML = t.send + ' <span class="arrow">↗</span>';
    $('#stop').textContent = t.stop;
    $('#attach').textContent = '📎 ' + t.attach;
    document.querySelectorAll('#lang [data-lang]').forEach(b => {
      const on = b.dataset.lang === settings.lang;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    {
      const activeLang = document.querySelector('#lang [data-lang].active');
      const code = $('#langCode');
      if (activeLang && code) code.textContent = String(activeLang.dataset.lang || '').toUpperCase();
    }
    const search = $('#chatSearch');
    if (search) {
      search.placeholder = t.search;
      search.setAttribute('aria-label', t.search);
    }
    const note = document.querySelector('.attach-preview .meta span');
    if (note) note.textContent = t.attachNote;
    document.querySelectorAll('[data-i18n]').forEach(el => {
      const k = el.dataset.i18n;
      if (t[k]) el.textContent = t[k];
    });
    document.querySelectorAll('[data-i18n-title]').forEach(el => {
      const k = el.dataset.i18nTitle;
      if (t[k]) el.title = t[k];
    });
    document.querySelectorAll('[data-i18n-aria]').forEach(el => {
      const k = el.dataset.i18nAria;
      if (t[k]) el.setAttribute('aria-label', t[k]);
    });
    const dn = $('#draftNote');
    if (dn) {
      const dp = $('#draftPath');
      dn.textContent = (dp && dp.value.trim()) ? t.draftAttached : t.draftHint;
    }
    renderApiChip();
    updateModelsApply(); // keeps the Load/Apply label in the current language
    // Panels built after boot (workspace pane, tools dialog) re-label live.
    try { window.dispatchEvent(new CustomEvent('aultrai:lang-changed')); } catch {}
  }

  // Settings migration: v6 gives the thinking model a 5k-token default output
  // budget (512 cut long answers mid-sentence; 8k wasted KV on typical chats).
  // v7 defaulted to direct answers; v12 turns reasoning back ON by default
  // (vendor recommendation) and adds "use model sampling defaults". Per-model
  // reasoning choices are stored separately and override this default.
  // v8: 16k default context; v9: weights-in-RAM slider; v14: weights in RAM
  // defaults to 100% again; v15: the ambient background is drawn above the
  // frosted panels now, so re-enable it once for existing installs.
  const SET_VER = 15;
  let storedSet = safeParse(localStorage.getItem(LS_SET), {});
  const prevVer = storedSet.ver || 0;
  if (prevVer < 13)
    storedSet = { ...storedSet, nothink: false, samplingAuto: true, maxtok: 50000, ctx: 65536, weightsRam: 100, theme: 'auto', anim: true };
  if (prevVer < 14) storedSet = { ...storedSet, weightsRam: 100 };
  if (prevVer < 15) storedSet = { ...storedSet, anim: true };
  storedSet.ver = SET_VER;
  let settings = { ...DEFAULTS, ...storedSet, ver: SET_VER };
  // Older settings have no tools.files flag: the workspace file tools default
  // ON (new in 2.0-alpha) while an explicit stored `false` still wins.
  settings.tools = { ...DEFAULTS.tools, ...(settings.tools || {}) };

  // URL overrides for quick starts and screenshots:
  //   /?api=http://127.0.0.1:8080&lang=sk
  const qs = new URLSearchParams(location.search);
  if (qs.get('api')) settings.api = String(qs.get('api')).replace(/\/+$/, '');
  if (qs.get('lang') === 'sk' || qs.get('lang') === 'en') settings.lang = qs.get('lang');
  let chats = safeParse(localStorage.getItem(LS_CHATS), []);
  // The old embedded UI (served at "/") used aultrai_chats_v2. Import it once
  // so switching to this UI does not lose the conversation list.
  if (!Array.isArray(chats) || !chats.length) {
    const legacy = safeParse(localStorage.getItem('aultrai_chats_v2'), []);
    if (Array.isArray(legacy) && legacy.length) {
      const ok = legacy.filter(c => c && c.id && Array.isArray(c.msgs));
      if (ok.length) {
        chats = ok;
        localStorage.setItem(LS_CHATS, JSON.stringify(chats));
      }
    }
  }
  if (!Array.isArray(chats)) chats = [];
  let active = chats[0] ? chats[0].id : null;
  let attached = [], busy = false, ctrl = null;
  let visionKnown = null; // null = unknown yet; resolved from /v1/models capabilities.vision
  let ctxLimit = 0, modelId = '', modelPath = ''; // 0 = let the server auto-size ctx
  let lastCtxUsed = 0;
  let weightsRamLimit = 0; // 0 = unknown; fall back to settings.weightsRam
  let models = [], modelsDir = '', selectedPath = '';
  let pendingDirty = false;
  let pickedPath = '';
  let companions = { path: '', ple: '', draft: '' };
  // Explicit overrides from the gear panel: win over the auto-discovered files.
  let specialPaths = { draft: '', mmproj: '', ple: '' };
  let loadInfo = null, loading = false;
  let firstRunChecked = false;
  let lastLoadPath = '';
  // Last paths are persisted for convenience only; nothing is auto-loaded.
  const LS_PATHS = 'aultrai_web_paths_v1';
  const storedPaths = safeParse(localStorage.getItem(LS_PATHS), {});
  let lastModelPath = typeof storedPaths.model === 'string' ? storedPaths.model : '';
  let lastDraftPath = typeof storedPaths.draft === 'string' ? storedPaths.draft : '';
  // Previously opened models, newest first, offered in the picked-model
  // dropdown. Purely local convenience; nothing is auto-loaded from it.
  const LS_HISTORY = 'aultrai_model_history_v1';
  const HISTORY_MAX = 15;
  let modelHistory = safeParse(localStorage.getItem(LS_HISTORY), []);
  if (!Array.isArray(modelHistory)) modelHistory = [];
  modelHistory = modelHistory.filter(p => typeof p === 'string' && p).slice(0, HISTORY_MAX);
  // Per-profile settings (context, weights in RAM and custom special paths).
  // Keyed by the exact model path so selecting a history entry restores the
  // last values used with that model.
  const LS_PROFILES = 'aultrai_model_profiles_v1';
  let modelProfiles = safeParse(localStorage.getItem(LS_PROFILES), {});
  if (!modelProfiles || typeof modelProfiles !== 'object' || Array.isArray(modelProfiles))
    modelProfiles = {};
  function saveModelProfiles() {
    try { localStorage.setItem(LS_PROFILES, JSON.stringify(modelProfiles)); } catch {}
  }
  function getModelProfile(p) {
    const r = p && modelProfiles[p];
    if (!r || typeof r !== 'object') return null;
    const sp = (r.special && typeof r.special === 'object') ? r.special : {};
    const ctx = Number(r.ctx), weightsRam = Number(r.weightsRam);
    return {
      ctx: Number.isFinite(ctx) && ctx > 0 ? ctx : 0,
      weightsRam: Number.isFinite(weightsRam) && weightsRam >= 10 ? weightsRam : 0,
      special: {
        draft: typeof sp.draft === 'string' ? sp.draft : '',
        mmproj: typeof sp.mmproj === 'string' ? sp.mmproj : '',
        ple: typeof sp.ple === 'string' ? sp.ple : ''
      }
    };
  }
  function saveModelProfile(p, data) {
    if (!p) return;
    const src = (data && typeof data === 'object') ? data : {};
    const sp = src.special || specialPaths;
    const ctx = src.ctx != null ? Number(src.ctx)
      : (ctxSlider ? +ctxSlider.value : (ctxLimit || settings.ctx));
    const weightsRam = src.weightsRam != null ? Number(src.weightsRam)
      : (weightsSlider ? +weightsSlider.value : settings.weightsRam);
    const prev = getModelProfile(p);
    modelProfiles[p] = {
      ctx: Number.isFinite(ctx) && ctx > 0 ? ctx : (prev ? prev.ctx : 0),
      weightsRam: Number.isFinite(weightsRam) && weightsRam >= 10
        ? weightsRam : (prev ? prev.weightsRam : 0),
      special: {
        draft: sp && typeof sp.draft === 'string' ? sp.draft : '',
        mmproj: sp && typeof sp.mmproj === 'string' ? sp.mmproj : '',
        ple: sp && typeof sp.ple === 'string' ? sp.ple : ''
      },
      updated: Date.now()
    };
    saveModelProfiles();
  }
  function deleteModelProfile(p) {
    if (!p || !Object.prototype.hasOwnProperty.call(modelProfiles, p)) return;
    delete modelProfiles[p];
    saveModelProfiles();
  }

  function safeParse(s, d) { try { return JSON.parse(s) || d; } catch { return d; } }
  function pad2(n) { return (n < 10 ? '0' : '') + n; }
  // Conversation folders on disk are named after their creation date-time:
  //   <exe_dir>/chats/<YYYY-MM-DD_HH-MM-SS>/chat.json
  //   <exe_dir>/chats/<YYYY-MM-DD_HH-MM-SS>/workspace/...
  function stampId(ms, taken) {
    const d = new Date(Number(ms) || Date.now());
    const base = d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()) +
      '_' + pad2(d.getHours()) + '-' + pad2(d.getMinutes()) + '-' + pad2(d.getSeconds());
    let id = base, n = 2;
    while (taken && taken.has(id)) id = base + '-' + (n++);
    return id;
  }
  function uid() { return stampId(Date.now(), new Set(chats.map(c => c.id))); }
  const CHAT_ID_RE = /^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:-\d+)?$/;
  function normalizeChats() {
    const taken = new Set();
    for (const c of chats) {
      if (!c || typeof c !== 'object') continue;
      if (!c.createdAt) c.createdAt = c.updated || Date.now();
      if (!c.id || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(c.id) || !CHAT_ID_RE.test(c.id)) {
        const old = c.id;
        c.id = stampId(c.createdAt, taken);
        if (old && old !== c.id) {
          // carry the workspace pane state over to the date-time id
          try {
            const all = JSON.parse(localStorage.getItem('aultrai_ws_ui_v1') || '{}');
            if (all && all[old] && !all[c.id]) {
              all[c.id] = all[old];
              delete all[old];
              localStorage.setItem('aultrai_ws_ui_v1', JSON.stringify(all));
            }
          } catch {}
        }
      }
      taken.add(c.id);
    }
    try { localStorage.setItem(LS_CHATS, JSON.stringify(chats)); } catch {}
  }
  normalizeChats();
  if (!chats.some(c => c.id === active)) active = chats[0] ? chats[0].id : null;
  const syncedChats = new Map();
  let chatSyncTimer = 0;
  function canSyncChats() { return location.protocol === 'http:' || location.protocol === 'https:'; }
  // localStorage stays the instant cache; every change is also written to the
  // engine's chats/<id>/chat.json so conversations survive a cleared browser.
  function saveChats() {
    localStorage.setItem(LS_CHATS, JSON.stringify(chats));
    scheduleChatSync();
  }
  function scheduleChatSync() {
    if (!canSyncChats()) return;
    clearTimeout(chatSyncTimer);
    chatSyncTimer = setTimeout(syncChatsToServer, 150);
  }
  async function syncChatsToServer() {
    chatSyncTimer = 0;
    if (!canSyncChats()) return;
    for (const c of chats) {
      if (!c || !c.id) continue;
      const body = JSON.stringify(c);
      if (syncedChats.get(c.id) === body) continue;
      try {
        const r = await fetch(settings.api + '/api/chats/' + encodeURIComponent(c.id), {
          method: 'PUT', headers: { 'Content-Type': 'application/json' }, body
        });
        if (r.ok) syncedChats.set(c.id, body);
      } catch {}
    }
  }
  function deleteChatOnServer(id) {
    syncedChats.delete(id);
    clearTimeout(chatSyncTimer); chatSyncTimer = 0;
    if (!canSyncChats()) return;
    fetch(settings.api + '/api/chats/' + encodeURIComponent(id), { method: 'DELETE' }).catch(() => {});
  }
  async function mergeServerChats() {
    if (!canSyncChats()) return;
    try {
      const r = await fetch(settings.api + '/api/chats', { cache: 'no-store' });
      if (!r.ok) return;
      const j = await r.json();
      const list = Array.isArray(j && j.chats)
        ? j.chats.filter(c => c && typeof c === 'object' && typeof c.id === 'string') : [];
      if (list.length) {
        const merged = [];
        for (const sc of list) {
          const lc = chats.find(c => c.id === sc.id);
          merged.push(lc && (lc.updated || 0) >= (sc.updated || 0) ? lc : sc);
        }
        for (const lc of chats) if (!list.some(sc => sc.id === lc.id)) merged.push(lc);
        merged.sort((a, b) => (b.updated || 0) - (a.updated || 0));
        chats = merged;
        normalizeChats();
        if (!chats.some(c => c.id === active)) active = chats[0] ? chats[0].id : null;
        localStorage.setItem(LS_CHATS, JSON.stringify(chats));
        renderList(); renderChat();
      }
      scheduleChatSync(); // upload local-only conversations / edits
    } catch {}
  }
  function saveSettings() { localStorage.setItem(LS_SET, JSON.stringify(settings)); }
  // Theme: light / dark / auto (standard = follow the OS preference). The
  // switcher lives in the top bar and applies immediately on click.
  const themeMq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
  function resolvedTheme() {
    const t = settings.theme || 'light';
    if (t === 'auto') return (themeMq && themeMq.matches) ? 'dark' : 'light';
    return t === 'dark' ? 'dark' : 'light';
  }
  function applyTheme() {
    document.body.classList.toggle('dark', resolvedTheme() === 'dark');
    const cur = settings.theme || 'light';
    document.querySelectorAll('#theme [data-theme]').forEach(b => {
      const on = b.dataset.theme === cur;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }
  document.querySelectorAll('#theme [data-theme]').forEach(b => {
    b.onclick = () => {
      settings.theme = b.dataset.theme;
      saveSettings();
      applyTheme();
    };
  });
  if (themeMq) {
    const onThemeMq = () => { if (settings.theme === 'auto') applyTheme(); };
    if (themeMq.addEventListener) themeMq.addEventListener('change', onThemeMq);
    else if (themeMq.addListener) themeMq.addListener(onThemeMq);
  }
  // The Tools dialog (ext.js) owns the "Files (workspace)" toggle. It writes
  // the same settings key and fires this event; keep the live copy in sync
  // without clobbering other settings the user has not saved yet.
  window.addEventListener('aultrai:settings-changed', () => {
    const s = safeParse(localStorage.getItem(LS_SET), null);
    if (s && s.tools) settings.tools = { ...settings.tools, files: s.tools.files !== false };
  });

  // Per-model reasoning preference (true = thinking on). The wire field stays
  // `nothink`; this map only remembers what the user chose for each model.
  const LS_REASON = 'aultrai_reason_v1';
  let reasonPrefs = safeParse(localStorage.getItem(LS_REASON), {});
  let currentArch = '';
  const THINKING_ARCHS = ['minicpm5_moe', 'qwen4exp', 'qwen3next', 'qwen3', 'qwen3moe',
                          'qwen35', 'lfm2moe', 'inkling2_loop'];
  function thinkingSupported(arch) { return THINKING_ARCHS.includes(arch); }
  function applyReasoningForModel() {
    const key = modelPath || modelId;
    if (!key) return;
    let arch = currentArch;
    if (!arch) {
      const m = models.find(x => x.path === modelPath) || models.find(x => x.name === modelId);
      arch = (m && m.arch) || '';
    }
    if (Object.prototype.hasOwnProperty.call(reasonPrefs, key))
      settings.nothink = !reasonPrefs[key];
    else
      settings.nothink = !thinkingSupported(arch);
    saveSettings();
  }
  function syncSamplingInputs() {
    const auto = $('#samplingAuto').checked;
    for (const id of ['temp', 'topk', 'topp', 'presence', 'frequency', 'repetition']) {
      const el = $('#' + id);
      if (el) el.disabled = auto;
    }
  }
  function addSamplingOverrides(body) {
    if (settings.samplingAuto === false) {
      body.presence_penalty = settings.presence;
      body.frequency_penalty = settings.frequency;
      body.repetition_penalty = settings.repetition;
    }
    if (settings.reasonBudget > 0) body.thinking_budget = settings.reasonBudget;
  }
  function readNum(id, fallback, min, max) {
    const el = $('#' + id);
    const v = el ? Number(el.value) : fallback;
    if (!Number.isFinite(v)) return fallback;
    return Math.min(max, Math.max(min, v));
  }
  function savePaths() {
    try {
      localStorage.setItem(LS_PATHS, JSON.stringify({
        model: pickedPath || lastModelPath || '',
        draft: companions.draft || lastDraftPath || ''
      }));
    } catch {}
  }
  function current() { return chats.find(c => c.id === active) || null; }
  // The workspace pane (ws_panel.js) needs the active conversation id without
  // reaching into this closure.
  window.AultraiConv = { id: () => active || '' };

  /* ---------------------------------------------------------------- markdown */
  // web/highlight.js owns escaping, fenced-code rendering, syntax highlighting
  // and the Copy/Download buttons. It is loaded before this file.
  function esc(s) { return AulRender.esc(s); }
  function md(text) { return AulRender.md(text); }

  /* ---------------------------------------------------------------- chats */
  let chatQuery = '';
  let convNotified = null;

  function titleOf(c) {
    const u = c.msgs.find(m => m.role === 'user');
    const t = u ? u.content.replace(/\s+/g, ' ').trim() : '';
    return t.slice(0, 42) || L().newTitle;
  }
  function chatLabel(c) {
    return c.msgs.some(m => m.role === 'user') ? (titleOf(c) || c.title || '') : L().newTitle;
  }
  function newChat() {
    const now = Date.now();
    const c = { id: uid(), createdAt: now, msgs: [], updated: now, title: '' };
    chats.unshift(c);
    active = c.id;
    chatQuery = '';
    const search = $('#chatSearch');
    if (search) search.value = '';
    saveChats(); renderList(); renderChat(); $('#input').focus();
  }
  function deleteChat(c) {
    const gone = c && c.id;
    chats = chats.filter(k => k.id !== gone);
    if (active === gone) active = chats[0] ? chats[0].id : null;
    if (gone) deleteChatOnServer(gone);
    saveChats();
    if (!active) newChat(); else { renderList(); renderChat(); }
  }
  function renderList() {
    const box = $('#chats');
    box.innerHTML = '';
    const q = chatQuery.trim().toLowerCase();
    const sorted = [...chats].sort((a, b) => {
      const pa = a.pinned ? 1 : 0, pb = b.pinned ? 1 : 0;
      if (pa !== pb) return pb - pa;          // pinned always on top
      return (b.updated || 0) - (a.updated || 0);
    });
    const shown = q ? sorted.filter(c => chatLabel(c).toLowerCase().includes(q)) : sorted;

    if (!shown.length) {
      if (q) {
        const empty = document.createElement('div');
        empty.className = 'list-empty';
        empty.textContent = L().noResults;
        box.appendChild(empty);
      }
      return;
    }

    for (const c of shown) {
      const row = document.createElement('div');
      row.className = 'item' + (c.id === active ? ' active' : '') + (c.pinned ? ' pinned' : '');

      // Pin on the LEFT (deliberately away from the delete button).
      const pin = document.createElement('button');
      pin.type = 'button';
      pin.className = 'pin' + (c.pinned ? ' on' : '');
      pin.title = c.pinned ? L().unpin : L().pin;
      pin.setAttribute('aria-label', pin.title);
      pin.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3h6l-1 6 3.5 3.5V15H6.5v-2.5L10 9 9 3z"/><path d="M12 15v6"/></svg>';
      pin.onclick = (e) => {
        e.stopPropagation();
        c.pinned = !c.pinned;
        saveChats();
        renderList();
      };

      const t = document.createElement('span');
      t.className = 't';
      t.textContent = chatLabel(c);
      let ctxBadge = null;
      if (c.savedCtx && c.savedCtx.tokens > 0) {
        ctxBadge = document.createElement('span');
        ctxBadge.className = 'ctx-badge';
        ctxBadge.textContent = 'ctx ' + compactCtx(c.savedCtx.tokens);
        ctxBadge.title = 'Saved context: ' + c.savedCtx.tokens + ' tokens' +
          (c.savedCtx.bytes ? ' (' + toolBytes(c.savedCtx.bytes) + ')' : '');
      }

      // Delete on the RIGHT: two clicks, so one stray click cannot wipe a chat.
      const x = document.createElement('button');
      x.type = 'button';
      x.className = 'del';
      x.textContent = '×';
      x.title = L().del;
      x.setAttribute('aria-label', L().del);
      x.onclick = (e) => {
        e.stopPropagation();
        if (x.dataset.armed === '1') { deleteChat(c); return; }
        x.dataset.armed = '1';
        x.classList.add('armed');
        x.title = L().delConfirm;
        setTimeout(() => {
          if (!x.isConnected) return;
          x.dataset.armed = '';
          x.classList.remove('armed');
          x.title = L().del;
        }, 2500);
      };

      row.append(pin, t);
      if (ctxBadge) row.append(ctxBadge);
      row.append(x);
      row.onclick = () => { active = c.id; renderList(); renderChat(); };
      box.appendChild(row);
    }
  }

  function traceHtml(list, running) {
    if (!list || !list.length) return '';
    const done = (t) => t.result !== null && t.result !== undefined;
    const active = [...list].reverse().find(t => !done(t)) || list[list.length - 1];
    const pending = !done(active);
    const count = list.length + ' tool call' + (list.length > 1 ? 's' : '');
    const spin = (pending || running)
      ? '<span class="trace-spin" aria-hidden="true"></span>'
      : '<span class="trace-ok" aria-hidden="true">✓</span>';
    const summary = spin +
      '<code>' + esc(active.name || 'tool') + '</code>' +
      ' <span class="trace-args">' + esc(String(active.args || '').replace(/\s+/g, ' ')) + '</span>' +
      '<span class="trace-count">' + count + '</span>';
    const rows = list.map(t => {
      const ok = done(t);
      const err = ok && /^tool error:/i.test(String(t.result));
      return '<div class="t-row' + (ok ? (err ? ' error' : ' done') : ' pending') + '">' +
        '<div class="t-head"><code>' + esc(t.name) + '</code> <span class="args">' + esc(t.args || '') + '</span>' +
        (ok ? '' : ' <span class="trace-spin" aria-hidden="true"></span>') + '</div>' +
        (ok ? '<pre>' + esc(String(t.result).slice(0, 1500)) + '</pre>' : '<pre class="pending-text">running…</pre>') +
        '</div>';
    }).join('');
    return '<details class="trace"><summary>' + summary + '</summary>' + rows + '</details>';
  }

  function turnEl(msg) {
    const turn = document.createElement('div');
    turn.className = 'turn ' + msg.role;
    turn.innerHTML = '<div class="avatar"></div><div class="bubble"><div class="gen-progress" hidden></div><div class="think" style="display:none"><details><summary>' + L().thinking + '</summary><div class="think-body"></div></details><div class="think-resize"></div></div><div class="trace"></div><div class="body"></div><div class="ws-note" hidden></div><div class="typing" hidden><i></i><i></i><i></i></div><div class="chat-error" hidden></div><div class="meta-line"></div></div>';
    turn.querySelector('.avatar').textContent = msg.role === 'user' ? L().you : 'AULTRAI';
    if (msg.attach && msg.attach.length) {
      const wrap = document.createElement('div');
      wrap.className = 'msg-attach';
      wrap.innerHTML = msg.attach.map(a => {
        const st = attachStatusText(a.status);
        const label = '<span class="file">' + esc(a.name) + (st ? ' — ' + esc(st) : '') + '</span>';
        return a.thumb
          ? '<img src="' + a.thumb + '" alt="" title="' + esc(a.name) + '">' + (st ? label : '')
          : label;
      }).join('');
      const bub = turn.querySelector('.bubble');
      bub.insertBefore(wrap, turn.querySelector('.body'));
    }
    updateTurn(turn, msg);
    return turn;
  }
  // Streaming auto-follow: the view only follows while the reader is already
  // at the bottom, and it eases toward the bottom instead of jumping per token.
  // Scrolling up releases the lock; scrolling back down re-arms it.
  let chatStick = true;
  let chatTween = 0;
  const chatNearBottom = (p) => (p.scrollHeight - p.scrollTop - p.clientHeight) < 80;
  function chatFollow(force) {
    const pane = $('#chat');
    if (!pane) return;
    if (force) chatStick = true;
    if (!chatStick || chatTween) return;
    const step = () => {
      const p = $('#chat');
      if (!p || !chatStick) { chatTween = 0; return; }
      const target = p.scrollHeight - p.clientHeight;
      const dist = target - p.scrollTop;
      if (dist <= 1) { p.scrollTop = target; chatTween = 0; return; }
      p.scrollTop += Math.max(1, dist * 0.2); // gentle ease-out
      chatTween = requestAnimationFrame(step);
    };
    chatTween = requestAnimationFrame(step);
  }
  {
    const pane = $('#chat');
    if (pane) {
      pane.addEventListener('wheel', (e) => {
        chatStick = e.deltaY > 0 ? (chatNearBottom(pane) || chatStick) : false;
      }, { passive: true });
      pane.addEventListener('touchmove', () => {
        if (!chatTween) chatStick = chatNearBottom(pane);
      }, { passive: true });
      pane.addEventListener('keydown', (e) => {
        if (['PageUp', 'ArrowUp', 'Home'].includes(e.key)) chatStick = false;
        else if (['PageDown', 'ArrowDown', 'End'].includes(e.key)) chatStick = chatNearBottom(pane);
      });
      pane.addEventListener('scroll', () => {
        if (chatTween) return; // our own animation, not the reader
        chatStick = chatNearBottom(pane);
      }, { passive: true });
      // The thinking box is capped at 1/2.5 of the chat viewport height and
      // scrolls internally. Recompute on resize so it tracks the real pane.
      const syncThinkMaxHeight = () => {
        const h = Math.floor(pane.clientHeight / 2.5);
        if (h > 0) pane.style.setProperty('--think-max-h', h + 'px');
      };
      syncThinkMaxHeight();
      if (window.ResizeObserver) new ResizeObserver(syncThinkMaxHeight).observe(pane);
      else window.addEventListener('resize', syncThinkMaxHeight);
    }
  }
  function renderChat() {
    const c = current();
    if (convNotified !== active) {
      convNotified = active;
      try { window.dispatchEvent(new CustomEvent('aultrai:conv-changed', { detail: { id: active || '' } })); } catch {}
    }
    const pane = $('#chat');
    pane.innerHTML = '';
    if (!c || !c.msgs.length) {
      pane.innerHTML = '<div class="empty"><div><div class="logo-lg"><img src="imgs/logo-lockup.webp" alt="AULTRAI - Hardware Native Language"></div><div class="big">' + L().emptyTitle + '</div><div class="sub">' + L().emptySub + '</div></div></div>';
      return;
    }
    for (const m of c.msgs) pane.appendChild(turnEl(m));
    chatFollow(true); // a fresh conversation view starts pinned to the bottom
  }

  function updateTurn(el, msg) {
    if (!el) return;
    const body = el.querySelector('.body');
    if (body) {
      let text = msg.display !== undefined ? msg.display : (msg.content || '');
      if (!text.includes('```') && /<tool_call>|<function\s*=/i.test(text)) {
        text = '\u26a0\ufe0f The model tried to call a tool, but no tool was executed. Turn off Tools for code tasks and retry.';
      }
      // Streamed deltas are appended as plain text (textContent never parses
      // HTML). The finished turn is re-rendered with the safe markdown renderer.
      if (el.classList.contains('streaming') && msg.role === 'assistant') {
        body.textContent = text;
        body.classList.add('stream-text');
      } else {
        body.innerHTML = md(text);
        body.classList.remove('stream-text');
      }
    }
    const wrap = el.querySelector('.think');
    if (wrap) {
      if (msg.reasoning) {
        wrap.style.display = '';
        // Render the reasoning channel as markdown: code the model wrote while
        // thinking then gets the normal code block (Copy/Download/Preview), so it
        // is no longer trapped in an unselectable <pre>.
        const tb = wrap.querySelector('.think-body');
        if (tb) {
          const prevTop = tb.scrollTop;
          const follow = (tb.scrollHeight - prevTop - tb.clientHeight) < 32;
          tb.innerHTML = md(msg.reasoning);
          tb.scrollTop = follow ? tb.scrollHeight : prevTop;
        }
        const det = wrap.querySelector('details');
        if (det && !wrap.dataset.opened) {
          det.open = true; // open once while thinking; the user can collapse it
          wrap.dataset.opened = '1';
        }
        // Resize handle for think panel (drag to adjust width up to 50vw)
        const resize = wrap.querySelector('.think-resize');
        if (resize && !resize.dataset.bound) {
          resize.dataset.bound = '1';
          let startX = 0, startW = 0;
          const onMove = (e) => {
            const dx = (e.touches ? e.touches[0].clientX : e.clientX) - startX;
            const newW = Math.min(50 * window.innerWidth / 100, Math.max(60, startW + dx));
            wrap.style.maxWidth = newW + 'px';
          };
          const onUp = () => { window.removeEventListener('mousemove', onMove); window.removeEventListener('mouseup', onUp); window.removeEventListener('touchmove', onMove); window.removeEventListener('touchend', onUp); };
          resize.addEventListener('mousedown', (e) => { startX = e.clientX; startW = wrap.offsetWidth; window.addEventListener('mousemove', onMove); window.addEventListener('mouseup', onUp); e.preventDefault(); });
          resize.addEventListener('touchstart', (e) => { startX = e.touches[0].clientX; startW = wrap.offsetWidth; window.addEventListener('touchmove', onMove, {passive:false}); window.addEventListener('touchend', onUp); }, {passive:false});
        }
      } else {
        wrap.style.display = 'none';
      }
    }
    const streaming = el.classList.contains('streaming');
    const gp = el.querySelector('.gen-progress');
    if (gp) gp.hidden = !streaming;
    const tr = el.querySelector('.trace');
    if (tr) {
      const prevDet = tr.querySelector('details.trace');
      const keepOpen = prevDet ? prevDet.open : false;
      const html = traceHtml(msg.toolTrace, streaming);
      if (tr.dataset.html !== html) {
        tr.innerHTML = html;
        tr.dataset.html = html;
        const det = tr.querySelector('details.trace');
        if (det) det.open = keepOpen;
      }
    }
    const wn = el.querySelector('.ws-note');
    if (wn) { wn.hidden = !msg.wsNote; wn.textContent = msg.wsNote || ''; }
    const typing = el.querySelector('.typing');
    if (typing)
      typing.hidden = !(msg.role === 'assistant' && !msg.error && !msg.content && !msg.reasoning);
    const errBox = el.querySelector('.chat-error');
    if (errBox) {
      if (msg.error) {
        errBox.hidden = false;
        errBox.innerHTML = '<span>' + esc(msg.error) + '</span><button class="retry">' +
                           esc(L().retry) + '</button>';
        const b = errBox.querySelector('.retry');
        if (b) b.onclick = () => retryAssistant(el);
      } else {
        errBox.hidden = true;
        errBox.innerHTML = '';
      }
    }
    const ml = el.querySelector('.meta-line');
    if (ml && msg.metrics) ml.textContent = metricsLine(msg.metrics);
    chatFollow(false); // no jump when the reader scrolled up
  }

  async function detectStaticServer() {
    if (location.protocol !== 'file:') return;
    // A file:// UI cannot know the engine port. Probe the local range instead
    // of silently pointing at the wrong one (served UI uses location.origin).
    for (let p = 8080; p <= 8100; p++) {
      try {
        const opts = { cache: 'no-store' };
        if (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) opts.signal = AbortSignal.timeout(400);
        const r = await fetch('http://127.0.0.1:' + p + '/api/info', opts);
        if (!r.ok) continue;
        const j = await r.json();
        if (j && typeof j.root_url === 'string') {
          settings.api = 'http://127.0.0.1:' + p;
          saveSettings();
          return;
        }
      } catch {}
    }
  }

  /* ---------------------------------------------------------------- models */
  const sleep = (ms) => new Promise(r => setTimeout(r, ms));

  function toast(msg, bad) {
    const el = $('#toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle('bad', !!bad);
    el.classList.add('show');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove('show'), 2800);
  }

  async function getInfo() {
    const r = await fetch(settings.api + '/api/info', { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return await r.json();
  }

  function applyInfo(j) {
    if (!j) return;
    modelId = j.model || modelId;
    modelPath = j.model_path || modelPath;
    currentArch = j.arch || currentArch;
    if (j.ctx) ctxLimit = j.ctx;
    if (typeof j.weights_ram === 'number') weightsRamLimit = j.weights_ram;
    // Do not clobber a profile selection / slider edit while the Models dialog
    // is open and has pending changes (loadModels polls /api/info every 5 s).
    if (!$('#modelsModal').classList.contains('open') || !pendingDirty) {
      syncCtxSlider(j.ctx || settings.ctx);
      syncWeightsSlider(settings.weightsRam);
    }
    updateMaxtokHint();
    {
      const ld = j.load;
      const note = $('#mtpNote');
      if (ld && typeof ld.mtp_active === 'boolean' && note) {
        note.textContent = ld.mtp_active
          ? 'MTP is active for this model (draft depth ' + (ld.mtp_n || 1) + ').'
          : (ld.mtp ? 'This file has no nextn/MTP block - running without speculation.'
                    : 'MTP is off for this load.');
      }
    }
    if (j.models_dir) modelsDir = j.models_dir;
    {
      const dn = $('#draftNote');
      if (dn) {
        const d = j.load && j.load.draft;
        dn.textContent = d ? (d.split(/[\\/]/).pop() + ' – ' + L().draftAttached) : L().draftHint;
      }
    }
    $('#modelName').textContent = j.model || 'no model';
    setCtxChip(lastCtxUsed);
    $('#sideModel').textContent = j.model || 'no model';
    $('#dot').classList.remove('bad');
    const rd = $('#railDot'); if (rd) rd.classList.remove('bad');
    const bs = $('#buildStamp');
    if (bs) {
      const no = j.build_no ? j.build_no : 'dev';
      bs.textContent = 'build ' + no + (j.build_stamp && j.build_stamp !== 'dev' ? ' · ' + j.build_stamp : '');
    }
    updateLoadBanner(j.load);
    renderApiChip();
    if (!$('#modal').classList.contains('open')) applyReasoningForModel();
    if ($('#modelsModal').classList.contains('open')) syncConn(j);
    try { window.dispatchEvent(new CustomEvent('aultrai:server-state', { detail: { online: true } })); } catch {}
  }

  async function loadModels() {
    try {
      const info = await getInfo();
      applyInfo(info);
      refreshVision().then(() => renderAttach());
      if (!firstRunChecked) {
        firstRunChecked = true;
        const idle = !info.load || info.load.state === 'idle' || info.load.state === 'error';
        // First screen when the deferred server has no model: the chooser.
        if (!info.model && idle && qs.get('models') !== '1' && qs.get('models') !== '0')
          setTimeout(openModels, 250);
      }
    } catch (e) {
      $('#dot').classList.add('bad');
      const rd = $('#railDot'); if (rd) rd.classList.add('bad');
      $('#sideModel').textContent = L().serverDown;
      $('#modelName').textContent = '-';
      try { window.dispatchEvent(new CustomEvent('aultrai:server-state', { detail: { online: false } })); } catch {}
    }
  }

  function applyChatGate(on) {
    const inp = $('#input'), btn = $('#send');
    const was = document.body.classList.contains('model-loading');
    if (inp) {
      inp.disabled = !!on;
      inp.placeholder = on ? L().modelBusy : L().ph;
    }
    if (btn) btn.disabled = !!on || busy;
    document.body.classList.toggle('model-loading', !!on);
    if (!on && was && inp && !busy) setTimeout(() => inp.focus(), 0);
  }

  // Files the last load request handed to the engine (model + companions),
  // stacked one per line in the loading strip.
  let loadFiles = [];
  function updateLoadStrip(st) {
    const el = $('#loadStrip');
    if (!el) return;
    const spin = el.querySelector('.ls-spinner');
    const text = $('#loadStripText');
    const sub = $('#loadStripSub');
    const retry = $('#loadStripRetry');
    if (st && st.state === 'loading') {
      el.hidden = false;
      if (spin) spin.hidden = false;
      if (retry) retry.hidden = true;
      const name = st.target || '';
      if (text) text.textContent = L().loadingModel + (name ? ' ' + name : '…');
      const secs = Math.max(0, Math.round((st.elapsed_ms || 0) / 1000));
      let extra = secs + ' s';
      if (typeof st.percent === 'number') extra += ' · ' + st.percent.toFixed(0) + '%';
      if (typeof st.eta_s === 'number') extra += ' · ETA ' + Math.max(0, Math.round(st.eta_s)) + ' s';
      const lines = loadFiles.slice(1);
      lines.push(extra);
      if (sub) sub.textContent = lines.join('\n');
    } else if (st && st.state === 'error') {
      el.hidden = false;
      if (spin) spin.hidden = true;
      if (retry) retry.hidden = false;
      if (text) text.textContent = L().loadFailed + ' ' + (st.error || '');
      if (sub) sub.textContent = st.target || '';
    } else {
      el.hidden = true;
    }
  }

  $('#loadStripRetry').onclick = () => {
    const p = lastLoadPath || (loadInfo && loadInfo.target) || '';
    if (p && !loading) startLoad(p, ctxLimit);
  };

  function setLoading(on, target) {
    loading = !!on;
    const banner = $('#loadBanner'), loader = $('#loader');
    if (banner) banner.hidden = !on;
    if (loader) loader.hidden = !on;
    if ($('#loadModel')) $('#loadModel').disabled = on || !selectedPath;
    if ($('#scanModels')) $('#scanModels').disabled = on;
    if ($('#loadPathModel')) $('#loadPathModel').disabled = on;
    if ($('#pickModel')) $('#pickModel').disabled = on;
    applyChatGate(on);
    if (on) {
      updateLoadStrip({ state: 'loading', target: target || modelId || '', elapsed_ms: 0 });
    } else if (!loadInfo || loadInfo.state !== 'error') {
      updateLoadStrip(null);
    }
    if (on) {
      const t = L();
      const label = target || modelId || '';
      if ($('#loadBannerText')) $('#loadBannerText').textContent = t.loadingModel + ' ' + label;
      if ($('#loaderTitle')) $('#loaderTitle').textContent = t.loadingModel + ' ' + label;
      if ($('#loaderTime')) $('#loaderTime').textContent = '';
      if ($('#loaderPhase')) $('#loaderPhase').textContent = t.phaseRead;
      if ($('#sideModel')) $('#sideModel').textContent = t.loadingModel + ' ' + label;
    }
    updateModelsApply();
  }

  function phaseFor(ms) {
    const t = L(), s = (ms || 0) / 1000;
    if (s < 5) return t.phaseRead;
    if (s < 18) return t.phaseWeights;
    if (s < 32) return t.phaseGraphs;
    if (s < 60) return t.phaseWarm;
    return t.phaseAlmost;
  }

  function updateLoadBanner(st) {
    if (!st) return;
    loadInfo = st;
    if (typeof st.weights_ram === 'number') weightsRamLimit = st.weights_ram;
    if (st.state === 'error') {
      loading = false;
      if ($('#loadBanner')) $('#loadBanner').hidden = true;
      if ($('#loader')) $('#loader').hidden = true;
      applyChatGate(false);
      updateLoadStrip(st);
      return;
    }
    const on = st.state === 'loading';
    if (!on) {
      if (loading) setLoading(false);
      else {
        if ($('#loadBanner')) $('#loadBanner').hidden = true;
        if ($('#loader')) $('#loader').hidden = true;
        applyChatGate(false);
      }
      updateLoadStrip(null);
      return;
    }
    loading = true;
    applyChatGate(true);
    const t = L();
    const secs = Math.max(0, Math.round((st.elapsed_ms || 0) / 1000));
    const label = st.target || '';
    if ($('#loadBanner')) $('#loadBanner').hidden = false;
    if ($('#loader')) $('#loader').hidden = false;
    if ($('#loadBannerText')) $('#loadBannerText').textContent = t.loadingModel + ' ' + label + ' · ' + secs + ' ' + t.seconds;
    if ($('#loaderTitle')) $('#loaderTitle').textContent = t.loadingModel + ' ' + label;
    if ($('#loaderTime')) $('#loaderTime').textContent = secs + ' ' + t.seconds;
    if ($('#loaderPhase')) $('#loaderPhase').textContent = phaseFor(st.elapsed_ms || 0);
    $('#modelName').textContent = t.loadingModel + '…';
    $('#sideModel').textContent = t.loadingModel + ' ' + label;
    if ($('#loadModel')) $('#loadModel').disabled = true;
    if ($('#scanModels')) $('#scanModels').disabled = true;
    if ($('#loadPathModel')) $('#loadPathModel').disabled = true;
    if ($('#pickModel')) $('#pickModel').disabled = true;
    updateLoadStrip(st);
  }

  async function startLoad(path, wantCtx, wantWeightsRam) {
    if (!path || loading) return false;
    const comp = companions.path === path ? companions : { ple: '', draft: '' };
    // The gear overrides belong to the picked model only.
    const useSpecial = pickedPath === path;
    const eff = {
      ple: (useSpecial && specialPaths.ple) || comp.ple,
      draft: (useSpecial && specialPaths.draft) || comp.draft,
      mmproj: useSpecial ? specialPaths.mmproj : ''
    };
    loadFiles = [pickedName(path)];
    if (eff.ple) loadFiles.push('ngram: ' + pickedName(eff.ple));
    if (eff.draft) loadFiles.push('draft: ' + pickedName(eff.draft));
    if (eff.mmproj) loadFiles.push('mmproj: ' + pickedName(eff.mmproj));
    lastLoadPath = path;
    lastModelPath = path;
    lastDraftPath = comp.draft;
    savePaths();
    saveModelProfile(path, {
      ctx: wantCtx || settings.ctx || 65536,
      weightsRam: wantWeightsRam ?? settings.weightsRam ?? 100,
      special: path === pickedPath ? specialPaths : { draft: '', mmproj: '', ple: '' }
    });
    setLoading(true, path.split(/[\\/]/).pop());
    try {
      const r = await fetch(settings.api + '/api/load', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: path,
          ctx: wantCtx || settings.ctx || 65536,
          weights_ram: wantWeightsRam ?? settings.weightsRam ?? 100,
          mtp: settings.mtp !== false,
          mtp_n: Math.min(2, Math.max(1, settings.mtpN || 1)),
          ple: eff.ple || undefined,
          draft: eff.draft || undefined,
          mmproj: eff.mmproj || undefined
        })
      });
      const j = await r.json().catch(() => ({}));
      if (typeof j.weights_ram === 'number') weightsRamLimit = j.weights_ram;
      if (!r.ok || !j.ok) {
        setLoading(false);
        toast(L().loadFailed + ' ' + (j.error || ('HTTP ' + r.status)), true);
        await loadModels();
        return false;
      }
      for (;;) {
        await sleep(700);
        let info;
        try { info = await getInfo(); } catch { continue; }
        applyInfo(info);
        if (!info.load || info.load.state !== 'loading') {
          setLoading(false);
          const failed = !!(info.load && info.load.state === 'error');
          if (failed) {
            toast(L().loadFailed + ' ' + (info.load.error || ''), true);
          } else {
            toast(L().modelReady);
            pushHistory(path);
            $('#modelsModal').classList.remove('open'); // first-run chooser closes
          }
          await loadModels();
          if ($('#modelsModal').classList.contains('open')) await fetchModels(modelsDir);
          return !failed;
        }
      }
    } catch (e) {
      setLoading(false);
      toast(L().loadFailed + ' ' + e.message, true);
      await loadModels();
      return false;
    }
  }

  async function fetchModels(dir) {
    try {
      const q = dir ? '?dir=' + encodeURIComponent(dir) : '';
      const r = await fetch(settings.api + '/api/models' + q, { cache: 'no-store' });
      const j = await r.json();
      models = j.models || [];
      modelsDir = j.dir || dir || modelsDir;
      if (j.current) modelId = j.current;
      if (j.current_path) modelPath = j.current_path;
      if (j.ctx) ctxLimit = j.ctx;
      if (typeof j.weights_ram === 'number') weightsRamLimit = j.weights_ram;
      const cur = models.find(m => m.name === modelId);
      if (!selectedPath || !models.some(m => m.path === selectedPath))
        selectedPath = (cur && cur.path) || (models[0] && models[0].path) || '';
      renderModels();
      syncConn();
      return j;
    } catch (e) {
      models = [];
      renderModels(true);
      return null;
    }
  }

  function renderModels(err) {
    const box = $('#modelList');
    if (!box) return;
    const t = L();
    if (err) { box.innerHTML = '<div class="muted-note">' + esc(t.serverDown) + '</div>'; return; }
    if (!models.length) { box.innerHTML = '<div class="muted-note">' + esc(t.noModels) + '</div>'; return; }
    const sorted = models.slice().sort((a, b) =>
      (Number(b.loaded) - Number(a.loaded)) ||
      (Number(b.supported) - Number(a.supported)) ||
      String(a.name).localeCompare(String(b.name)));
    box.innerHTML = sorted.map(m => {
      const sel = m.path === selectedPath ? ' selected' : '';
      const badges = [];
      if (m.loaded) badges.push('<span class="badge active">' + esc(t.active) + '</span>');
      if (!m.supported) badges.push('<span class="badge bad">' + esc(t.unsupported) + '</span>');
      const meta = [m.arch, m.quant, (m.gb || 0).toFixed(2) + ' GB'].filter(Boolean).join(' · ');
      return '<button class="model-card' + sel + '" data-path="' + esc(m.path || '') + '">' +
        '<div class="mc-main"><div class="mc-name">' + esc(m.name) + '</div>' +
        '<div class="mc-meta">' + esc(meta) + (m.mixed && m.mix ? ' · ' + esc(m.mix) : '') + '</div>' +
        (m.reason ? '<div class="mc-reason">' + esc(m.reason) + '</div>' : '') +
        '</div><div class="mc-badges">' + badges.join(' ') + '</div></button>';
    }).join('');
    const hint = $('#modelHint');
    if (hint) hint.textContent = '';
    box.querySelectorAll('.model-card').forEach(el => {
      el.onclick = () => {
        selectedPath = el.dataset.path || '';
        box.querySelectorAll('.model-card').forEach(x => x.classList.toggle('selected', x === el));
        const m = models.find(x => x.path === selectedPath);
        if (hint) hint.textContent = m && !m.supported ? (m.reason || '') : '';
        selectModel(selectedPath);
      };
    });
  }

  function apiBase() {
    const raw = (settings.api || location.origin || '').replace(/\/+$/, '');
    const root = raw.replace(/\/v1$/, '');
    return root ? root + '/v1' : '';
  }

  function renderApiChip() {
    const el = $('#apiChip');
    if (!el) return;
    const url = apiBase();
    const span = el.querySelector('.api-url');
    if (span) span.textContent = url || '—';
    el.dataset.url = url;
    el.title = L().apiChipTitle || 'OpenAI-compatible base URL';
  }

  function syncConn(info) {
    const j = info || {};
    const root = (settings.api || j.root_url || '').replace(/\/+$/, '').replace(/\/v1$/, '');
    const base = root ? root + '/v1' : (j.base_url || '');
    let model = j.model || modelId || '';
    if (/[\\/]/.test(model)) model = model.split(/[\\/]/).pop();
    const ctx = j.ctx || ctxLimit || 0;
    if ($('#connBase')) $('#connBase').textContent = base;
    if ($('#connModel')) $('#connModel').textContent = model || '-';
    if ($('#connCtx')) $('#connCtx').textContent = ctx ? String(ctx) : '-';
    if ($('#snipContinue')) $('#snipContinue').textContent =
      'name: Aultrai local\nversion: 1.0.0\nschema: v1\nmodels:\n' +
      '  - name: ' + model + '\n    provider: openai\n    model: ' + model + '\n' +
      '    apiBase: ' + base + '\n    apiKey: not-needed\n' +
      '    roles: [chat, edit, apply]\n    defaultCompletionOptions:\n      contextLength: ' + (ctx || 32768);
    if ($('#snipCline')) $('#snipCline').textContent =
      'Provider: OpenAI Compatible\nBase URL: ' + base + '\nAPI Key: not-needed\nModel ID: ' + model;
    if ($('#snipCurl')) $('#snipCurl').textContent =
      'curl ' + base + '/chat/completions \\\n  -H "Content-Type: application/json" \\\n' +
      '  -d \'{"model":"' + model + '","messages":[{"role":"user","content":"Hello"}]}\'';
  }

  function openModels() {
    const inp = $('#modelsDir');
    if (inp) inp.value = settings.modelsDir || modelsDir || '';
    $('#modal').classList.remove('open');
    $('#modelsModal').classList.add('open');
    const hint = $('#pickHint');
    if (hint) hint.textContent = location.protocol === 'file:' ? L().needServedUi : '';
    fetchModels(inp ? inp.value : '');
    updateLoadBanner(loadInfo);
    if (pickedPath) applyModelProfile(pickedPath);
    else {
      syncCtxSlider(ctxLimit || settings.ctx);
      syncWeightsSlider(settings.weightsRam);
      renderPickedModel();
    }
    if (pickedPath && companions.path !== pickedPath) discoverCompanions(pickedPath);
  }


  async function pollMetrics() {
    try {
      const j = await (await fetch(settings.api + '/metrics')).json();
      if (ctxLimit > 0 && typeof j.kv_pos === 'number') updateCtx({ context_tokens: j.kv_pos });
      const last = j.last, tot = j.total;
      const tr = I18N[settings.lang] || I18N.en;
      if (!tot || !tot.requests) {
        // The server counts a request only when it finishes, so during the
        // first-ever generation the header must not claim "no requests yet".
        $('#metrics').textContent = busy ? (tr.generating || tr.noReq) : tr.noReq;
        return;
      }
      const pt = last.prompt_tokens || 0;
      const prefill = pt >= 128 ? ` · prefill ${last.prefill_tps.toFixed(0)} t/s` : '';
      $('#metrics').textContent = `ttft ${last.ttft_ms.toFixed(0)} ms${prefill} · decode ${last.decode_tps.toFixed(1)} t/s  ·  ${tot.requests} req / ${tot.tokens_out} tok`;
    } catch { $('#metrics').textContent = '—'; }
  }

  /* ---------------------------------------------------------------- attachment */
  // Files come from three places: the attach button, drag & drop anywhere in the
  // window, and Ctrl+V from the clipboard. Attach is never disabled. Text files
  // are read in-browser and actually sent (fenced, capped); images are sent only
  // when the model advertises vision; other files go as name+size only.
  // ATTACH-BEGIN (pure helpers; tests/web/attach_test.mjs extracts this block)
  const ATTACH_MAX_FILE = 128 * 1024;
  const ATTACH_MAX_TOTAL = 256 * 1024;
  const ATTACH_TEXT_EXTS = new Set(['txt', 'md', 'markdown', 'json', 'jsonc', 'yaml', 'yml',
    'xml', 'csv', 'tsv', 'log', 'ini', 'cfg', 'conf', 'toml', 'js', 'mjs', 'cjs', 'ts', 'tsx',
    'jsx', 'vue', 'css', 'scss', 'sass', 'less', 'html', 'htm', 'c', 'cc', 'cpp', 'cxx', 'h',
    'hpp', 'cs', 'java', 'py', 'rb', 'go', 'rs', 'php', 'sh', 'bash', 'ps1', 'bat', 'cmd',
    'lua', 'sql', 'r', 'jl', 'swift', 'kt', 'kts', 'scala', 'pl', 'pm', 'tex', 'text']);
  const ATTACH_IMAGE_EXTS = new Set(['png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'svg', 'ico', 'avif']);
  function attachExt(name) {
    const m = String(name || '').match(/\.([A-Za-z0-9]+)$/);
    return m ? m[1].toLowerCase() : '';
  }
  function classifyAttach(name, type) {
    const t = String(type || '').toLowerCase();
    const ext = attachExt(name);
    const base = String(name || '').toLowerCase().split(/[\\/]/).pop();
    if (t.startsWith('image/') || ATTACH_IMAGE_EXTS.has(ext)) return 'image';
    if (['dockerfile', 'makefile', 'makefile', 'cmakelists.txt'].includes(base)) return 'text';
    if (t.startsWith('text/') || t === 'application/json' || t === 'application/xml' ||
        t.endsWith('+json') || t.endsWith('+xml') || ATTACH_TEXT_EXTS.has(ext)) return 'text';
    return 'other';
  }
  function attachFmtSize(n) {
    n = Number(n) || 0;
    if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + ' MB';
    if (n >= 1024) return (n / 1024).toFixed(1) + ' KB';
    return n + ' B';
  }
  // items: [{name,type,size,text,dataUrl}] -> {blocks, imageParts, statuses}
  function planAttachments(items, vision) {
    const blocks = [], imageParts = [], statuses = [];
    let remaining = ATTACH_MAX_TOTAL;
    for (const it of items || []) {
      const name = String(it.name || 'file');
      const kind = classifyAttach(name, it.type);
      const size = attachFmtSize(it.size);
      if (kind === 'text' && typeof it.text === 'string') {
        const full = it.text;
        if (remaining <= 0) {
          blocks.push('[attached file: ' + name + ' — truncated: total attach limit (256 KB) reached, content not included]');
          statuses.push('text-truncated');
          continue;
        }
        const cap = Math.min(ATTACH_MAX_FILE, remaining);
        const slice = full.slice(0, cap);
        const truncated = full.length > cap;
        remaining -= slice.length;
        blocks.push('[attached file: ' + name + (truncated
          ? ' — truncated to first ' + slice.length + ' of ' + full.length + ' characters]' : ']') +
          '\n```\n' + slice + '\n```');
        statuses.push(truncated ? 'text-truncated' : 'text');
      } else if (kind === 'image') {
        if (vision && it.dataUrl) {
          imageParts.push({ type: 'image_url', image_url: { url: it.dataUrl } });
          statuses.push('image');
        } else {
          blocks.push('[attached image: ' + name + ' (' + size + ') — not sent - no vision tower (mmproj)]');
          statuses.push('image-not-sent');
        }
      } else {
        blocks.push('[attached file: ' + name + ' (' + size + ') — name and size only; content not sent]');
        statuses.push('other');
      }
    }
    return { blocks, imageParts, statuses };
  }
  // ATTACH-END
  function attachStatusText(status) {
    return ({
      'text': 'text sent',
      'text-truncated': 'text truncated',
      'image': 'image sent',
      'image-not-sent': 'not sent - no vision tower (mmproj)',
      'other': 'name + size only'
    })[status] || '';
  }
  function attachProvisionalStatus(a) {
    if (a.status) return a.status;
    if (a.kind === 'text') return (a.text != null && a.text.length > ATTACH_MAX_FILE) ? 'text-truncated' : 'text';
    if (a.kind === 'image') return visionKnown === false ? 'image-not-sent' : (visionKnown ? 'image' : 'other');
    return 'other';
  }
  async function refreshVision() {
    try {
      const r = await fetch(settings.api + '/v1/models', { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const j = await r.json();
      const list = (j && (j.data || j.models)) || [];
      const cur = list.find(m => m && m.id === 'aultrai') || list.find(m => m && m.id === modelId) || list[0];
      visionKnown = !!(cur && cur.capabilities && cur.capabilities.vision === true);
    } catch { visionKnown = false; }
    return visionKnown;
  }
  function readAttachText(f) {
    return new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res(String(r.result || ''));
      r.onerror = () => rej(r.error || new Error('read failed'));
      r.readAsText(f, 'UTF-8');
    });
  }
  function readAttachDataUrl(f) {
    return new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res(String(r.result || ''));
      r.onerror = () => rej(r.error || new Error('read failed'));
      r.readAsDataURL(f);
    });
  }
  function renderAttach() {
    const p = $('#attachPreview');
    if (!attached.length) { p.style.display = 'none'; p.innerHTML = ''; return; }
    p.style.display = 'flex';
    p.innerHTML = attached.map((a, i) =>
      '<div class="attach-chip">' + (a.url ? '<img src="' + a.url + '" alt="">' : '<span class="doc"></span>') +
      '<span class="nm">' + esc(a.name) + '</span>' +
      '<span class="st">' + esc(attachStatusText(attachProvisionalStatus(a))) + '</span>' +
      '<button class="x" data-i="' + i + '" title="Odobrat">×</button></div>').join('');
    p.querySelectorAll('button.x').forEach(b => {
      b.onclick = () => {
        const i = +b.dataset.i;
        if (attached[i] && attached[i].url) URL.revokeObjectURL(attached[i].url);
        attached.splice(i, 1);
        renderAttach();
      };
    });
  }
  function addFiles(files) {
    for (const f of files) {
      if (!f) continue;
      const name = f.name || ('clipboard-' + new Date().toISOString().replace(/[:.]/g, '-') + '.png');
      const kind = classifyAttach(name, f.type || '');
      const a = {
        name, type: f.type || '', kind, size: f.size || 0,
        url: kind === 'image' ? URL.createObjectURL(f) : null,
        file: f, text: null, _ready: null
      };
      if (kind === 'text' && (f.size || 0) <= 16 * 1024 * 1024) {
        a._ready = readAttachText(f)
          .then(t => { a.text = t; renderAttach(); })
          .catch(() => { a.text = null; renderAttach(); });
      }
      attached.push(a);
    }
    renderAttach();
  }
  $('#attach').onclick = () => $('#file').click();
  function syncToolsToggle() {
    const b = $('#toolsToggle');
    if (!b) return;
    const on = !settings.tools || settings.tools.on !== false;
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
    b.classList.toggle('on', on);
  }
  if ($('#toolsToggle')) {
    $('#toolsToggle').onclick = () => {
      if (!settings.tools) settings.tools = { ...DEFAULTS.tools };
      settings.tools.on = !(settings.tools.on !== false);
      saveSettings();
      syncToolsToggle();
    };
  }
  $('#file').onchange = (e) => { addFiles([...e.target.files]); e.target.value = ''; };
  let dragDepth = 0;
  const dropOv = $('#dropOverlay');
  document.addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; if (dropOv) dropOv.classList.add('on'); });
  document.addEventListener('dragover', (e) => { e.preventDefault(); });
  document.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; if (dropOv) dropOv.classList.remove('on'); } });
  document.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    if (dropOv) dropOv.classList.remove('on');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) addFiles([...e.dataTransfer.files]);
  });
  document.addEventListener('paste', (e) => {
    if (!e.clipboardData) return;
    const files = [...e.clipboardData.items].filter(it => it.kind === 'file')
      .map(it => it.getAsFile()).filter(Boolean);
    if (files.length) { e.preventDefault(); addFiles(files); }
  });

  /* ---------------------------------------------------------------- context */
  function showCtxBar(on) {
    const b = $('#ctxBar');
    if (b) b.style.display = on ? 'flex' : 'none';
  }
  function compactCtx(n) {
    n = Math.max(0, Number(n) || 0);
    if (n >= 1000000) {
      const v = n / 1000000;
      return (Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1).replace(/\.0$/, '')) + 'M';
    }
    if (n >= 1000) return Math.round(n / 1000) + 'k';
    return String(Math.round(n));
  }
  function setCtxChip(used) {
    const chip = $('#ctxChip');
    if (!chip) return;
    const limit = Math.max(0, Number(ctxLimit) || 0);
    const u = Math.max(0, Number(used) || 0);
    const pct = limit > 0 ? Math.max(0, Math.min(1, u / limit)) : 0;
    const label = chip.querySelector('.ctx-chip-label');
    if (label) label.textContent = limit > 0 ? compactCtx(limit) : '-';
    const ring = chip.querySelector('.ctx-ring-fill');
    if (ring) {
      const c = 2 * Math.PI * 6;
      ring.style.strokeDasharray = c.toFixed(2);
      ring.style.strokeDashoffset = (c * (1 - pct)).toFixed(2);
    }
    chip.classList.toggle('warn', limit > 0 && pct >= 0.85 && pct < 0.98);
    chip.classList.toggle('crit', limit > 0 && pct >= 0.98);
    const tip = limit > 0
      ? 'context ' + Math.round(u) + ' / ' + Math.round(limit) + ' (' + Math.round(pct * 100) + ' %)'
      : 'Context usage';
    chip.title = tip;
    chip.dataset.ctxTip = tip;
  }
  function updateCtx(m) {
    if (!m) return;
    const used = (m.context_tokens || m.prompt_tokens || 0) + (m.gen_tokens || 0);
    lastCtxUsed = Math.max(0, Number(used) || 0);
    setCtxChip(lastCtxUsed);
    showCtxBar(ctxLimit > 0 && lastCtxUsed > ctxLimit * 0.85);
  }
  function makeThumb(url) {
    return new Promise((res) => {
      const img = new Image();
      img.onload = () => {
        const max = 220;
        const s = Math.min(1, max / Math.max(img.width, img.height));
        const c = document.createElement('canvas');
        c.width = Math.max(1, Math.round(img.width * s));
        c.height = Math.max(1, Math.round(img.height * s));
        const g = c.getContext('2d');
        g.drawImage(img, 0, 0, c.width, c.height);
        try { res(c.toDataURL('image/jpeg', 0.72)); } catch { res(null); }
      };
      img.onerror = () => res(null);
      img.src = url;
    });
  }

  async function growCtx() {
    if (loading) return;
    const next = Math.min(1048576, Math.max(16384, ctxLimit * 2));
    const btn = $('#ctxGrow');
    const label = btn.textContent;
    btn.disabled = true;
    btn.textContent = L().loadingModel + '…';
    const path = modelPath || ((models.find(m => m.name === modelId) || {}).path || '');
    const ok = await startLoad(path, next);
    btn.disabled = false;
    btn.textContent = label;
    if (ok) {
      settings.ctx = next; saveSettings(); syncCtxSlider(next);
      showCtxBar(false);
      toast(L().modelReady);
    }
  }
  async function compactChat() {
    const c = current();
    if (!c || !c.msgs.length) return;
    const txt = c.msgs.map(m => (m.role === 'user' ? 'Pouzivatel: ' : 'Asistent: ') +
      ((m.content || '') + (m.reasoning ? ' (' + m.reasoning + ')' : ''))).join('\n').slice(-14000);
    const btn = $('#ctxCompact');
    btn.disabled = true;
    btn.textContent = 'zhrnujem…';
    try {
      const res = await fetch(settings.api + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'x', max_tokens: 400, temperature: 0.2, stream: false, no_think: true,
          messages: [
            { role: 'system', content: 'Zhrn obsah rozhovoru v slovencine. Zachovaj fakty, mena, cisla, rozhodnutia a otvorene ulohy. Max 12 odrazok.' },
            { role: 'user', content: txt }
          ]
        })
      });
      const j = await res.json();
      const sum = (j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || '';
      if (sum) {
        c.msgs = [
          { role: 'user', content: '[Zhrnutie predchadzajuceho rozhovoru]\n' + sum },
          { role: 'assistant', content: 'Rozumiem. Pokracujeme so zhrnutim v kontexte.' }
        ];
        saveChats(); renderList(); renderChat();
        setCtxChip(0);
        showCtxBar(false);
      }
    } catch (e) { /* ignore */ }
    btn.disabled = false;
    btn.textContent = 'Kompaktovat kontext';
  }
  $('#ctxGrow').onclick = growCtx;
  $('#ctxCompact').onclick = compactChat;

  // Context slider (Models modal): changing it only marks a pending change;
  // the model reloads with the new KV size when Apply is pressed.
  const ctxSlider = $('#ctxSlider');
  const ctxK = (v) => v >= 1048576 ? '1M' : (v / 1024) + 'k';
  function syncCtxSlider(v) {
    if (!ctxSlider) return;
    if (document.activeElement !== ctxSlider && v) ctxSlider.value = String(v);
    const lab = $('#ctxSliderVal');
    if (lab) lab.textContent = ctxK(+ctxSlider.value);
    updateModelsApply();
  }
  if (ctxSlider) {
    ctxSlider.addEventListener('input', () => {
      const lab = $('#ctxSliderVal');
      if (lab) lab.textContent = ctxK(+ctxSlider.value);
      updateModelsApply();
    });
    ctxSlider.addEventListener('change', () => {
      settings.ctx = +ctxSlider.value;
      saveSettings();
      saveModelProfile(pickedPath);
      markPending();
    });
  }

  // Weights-in-RAM slider (Models modal): how much of the weights stays in RAM;
  // the rest streams from disk. Changing it reloads the model.
  const weightsSlider = $('#weightsSlider');
  function syncWeightsSlider(v) {
    if (!weightsSlider) return;
    const n = Number(v);
    if (document.activeElement !== weightsSlider && Number.isFinite(n) && n >= 10)
      weightsSlider.value = String(n);
    const lab = $('#weightsSliderVal');
    if (lab) lab.textContent = (+weightsSlider.value) + '%';
  }
  if (weightsSlider) {
    weightsSlider.addEventListener('input', () => {
      const lab = $('#weightsSliderVal');
      if (lab) lab.textContent = (+weightsSlider.value) + '%';
    });
    weightsSlider.addEventListener('change', () => {
      settings.weightsRam = +weightsSlider.value;
      saveSettings();
      saveModelProfile(pickedPath);
      markPending();
    });
  }

  /* ---------------------------------------------------------------- send */
  function history(c, skip) {
    const sys = {
      role: 'system',
      content: settings.lang === 'sk'
        ? 'Odpovedaj v slovenčine, ak používateľ píše po slovensky. Buď stručný a konkrétny.'
        : 'Answer in English unless the user writes in another language. Be concise and concrete.'
    };
    const out = settings.raw ? [] : [sys];
    for (const m of c.msgs) {
      if (m === skip) continue;
      if (m.role === 'assistant' && m.reasoning) out.push({ role: 'assistant', content: m.reasoning + '</think>\n\n' + m.content });
      else out.push({ role: m.role, content: m.parts ? m.parts : m.content });
    }
    return out;
  }

  // TOOL-POLICY-BEGIN (pure helpers; tests/web/tool_policy_test.mjs extracts this block)
  // Tool-carrying requests are capped: MiniCPM5 at >=0.5 writes a plan/code into
  // the chat and never calls the tool. The user setting itself is not changed.
  function requestTemperature(userTemp, hasTools) {
    const t = Number(userTemp);
    const base = Number.isFinite(t) ? t : 0.7;
    return hasTools ? Math.min(base, 0.3) : base;
  }
  function answerTemperature(userTemp) { return requestTemperature(userTemp, false); }
  // Per-turn totals accumulate across tool rounds: each round's server metrics
  // (prompt/prefill + gen/decode tokens) are summed, never overwritten.
  function accumulateTurnMetrics(agg, met) {
    const a = agg || { prompt_tokens: 0, gen_tokens: 0, rounds: 0 };
    a.prompt_tokens += Number(met && met.prompt_tokens) || 0;
    a.gen_tokens += Number(met && met.gen_tokens) || 0;
    a.rounds += 1;
    return a;
  }
  function toolMaxTokens(maxtok) {
    const n = Number(maxtok);
    const base = Number.isFinite(n) && n > 0 ? Math.round(n) : 50000;
    return Math.min(100000, Math.max(1, base));
  }
  function wantsWebTools(text) {
    const s = String(text || '').toLowerCase();
    if (/https?:\/\//.test(s) || /\bwww\./.test(s)) return true;
    if (/(^|[^a-z])(search|find|lookup|latest|today|tonight|current|time|date|day|weather|news|price|release)([^a-z]|$)/.test(s)) return true;
    return /(hľadaj|nájdi|vyhľadaj|dnes|teraz|aktuál|čas|dátum|počasie|správy)/.test(s);
  }
  // A file-creation request (creation verb + file/app artifact). Used to
  // retry once when the model answers such a request in prose instead of
  // calling ws_write; plain questions must not trigger the retry. Diacritics
  // are folded first because "\b" is ASCII-only and would miss Slovak endings
  // such as "napíš".
  function asciiFold(s) {
    return String(s == null ? '' : s).toLowerCase()
      .normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  }
  function wantsFiles(text) {
    const s = asciiFold(text);
    const verb = /\b(create|build|make|write|generate|develop|implement|code|sprav(?:i|it|is|te)?|pridaj(?:te)?|pridat|nakoduj(?:te)?|nakodovat|napis(?:i|it|is|te)?|vytvor(?:i|it|is|te)?|urob(?:i|it|is|te)?|postav(?:i|it|is|te)?|vyrob(?:i|it|is|te)?)\b/.test(s);
    if (!verb) return false;
    return /\b(files?|html|games?|apps?|applications?|websites?|webpages?|webstrank\w*|pages?|scripts?|programs?|projects?|subory?|suboroch|subor|stranky?|stranku|aplikacie|aplikaciu|hru|hier|hra|hadik\w*|kalkulack\w*)\b/.test(s)
      || /\b[\w-]+\.(?:html?|css|js|mjs|ts|tsx|jsx|py|json|md|txt|c|cpp|h|hpp|cs|rs|go|sh|bat|ps1|xml|yaml|yml)\b/i.test(s);
  }
  // TOOL-POLICY-END

  // SALVAGE-BEGIN (pure code-fence extraction; tests/web/salvage_test.mjs)
  // When a file request still ends in prose, fenced code blocks are written
  // into the conversation workspace instead of being lost. The helpers are
  // pure so the node tests can exercise every filename hint.
  const FENCE_LANG_DEFAULT = {
    html: 'index.html', htm: 'index.html',
    js: 'game.js', javascript: 'game.js', mjs: 'game.js',
    css: 'style.css'
  };
  function fenceHint(value) {
    return String(value || '').trim().replace(/^["'`]+|["'`]+$/g, '');
  }
  function hintFromInfo(info) {
    const m = String(info || '').match(/(?:^|\s)(?:path|file(?:name)?)\s*[=:]\s*["'`]?([^\s"'`]+)/i);
    return m ? fenceHint(m[1]) : '';
  }
  function hintFromFirstLine(code) {
    const first = String(code || '').replace(/^\uFEFF/, '').split(/\r?\n/)[0] || '';
    let m = first.match(/^(?:\/\/|#|--|;)\s*(?:file(?:name)?|path)\s*[:=]\s*([^\s*]+)/i);
    if (m) return fenceHint(m[1]);
    m = first.match(/^\/\*\s*(?:file(?:name)?|path)\s*[:=]\s*([^\s*]+)/i);
    if (m) return fenceHint(m[1]);
    m = first.match(/^<!--\s*([\w./\\-]+\.[A-Za-z0-9]+)\s*-->/);
    return m ? fenceHint(m[1]) : '';
  }
  function hintNearFence(text, start, end) {
    const src = String(text || '');
    const re = /(?:^|[^A-Za-z])(?:filename|file\s*name|file|path|subor)\s*[:=]\s*["'`]?([\w./\\-]+\.[A-Za-z0-9]+)/gi;
    const before = src.slice(Math.max(0, start - 240), start);
    let last = '', m;
    while ((m = re.exec(before))) last = m[1];
    if (last) return fenceHint(last);
    const after = src.slice(end, Math.min(src.length, end + 120));
    m = after.match(re);
    return m ? fenceHint(m[1]) : '';
  }
  function extractCodeFiles(text) {
    const src = String(text || '');
    const out = [];
    const used = new Set();
    const re = /```([^\n`]*)\r?\n([\s\S]*?)```/g;
    let m;
    while ((m = re.exec(src))) {
      const info = (m[1] || '').trim();
      const code = m[2] || '';
      const lang = ((info.match(/^[A-Za-z0-9_+#.-]+/) || [''])[0] || '').toLowerCase();
      let p = hintFromInfo(info) || hintFromFirstLine(code) ||
              hintNearFence(src, m.index, m.index + m[0].length) ||
              FENCE_LANG_DEFAULT[lang] || '';
      if (!p) continue;
      const key = p.replace(/\\/g, '/').toLowerCase();
      if (used.has(key)) continue;   // two fences without a hint are ambiguous
      used.add(key);
      out.push({ lang: lang, path: p, content: code });
    }
    return out;
  }
  // SALVAGE-END

  const mcpToolServers = new Map();
  async function enabledTools(lastUser) {
    const t = settings.tools || {};
    if (t.on === false) return [];
    // Keep the tool list stable across turns so the system prompt prefix
    // stays identical and server-side prefix reuse hits 100%.
    const web = true;
    const list = [
      web && t.fetch && { type: 'function', function: { name: 'fetch_url', description: 'Fetch a URL from the internet and return its text content.', parameters: { type: 'object', properties: { url: { type: 'string', description: 'Full http(s) URL' } }, required: ['url'] } } },
      web && t.search && { type: 'function', function: { name: 'web_search', description: 'Search the web (' + (({ ddg: 'DuckDuckGo', mojeek: 'Mojeek', searxng: 'SearXNG', custom: 'custom engine' })[settings.searchEngine] || 'DuckDuckGo') + ') and return result snippets as text.', parameters: { type: 'object', properties: { query: { type: 'string' }, engine: { type: 'string', enum: ['ddg', 'mojeek', 'searxng', 'custom'], description: 'Search engine preset; omit to use the Settings choice' } }, required: ['query'] } } },
      web && t.time && { type: 'function', function: { name: 'get_time', description: 'Return the current local date and time.', parameters: { type: 'object', properties: {} } } },
      t.files && { type: 'function', function: { name: 'ws_list', description: 'List a folder in the conversation workspace. All paths are relative to this conversation\'s workspace folder. With no path, list the workspace folder.', parameters: { type: 'object', properties: { path: { type: 'string', description: 'Folder path, relative to the workspace folder' } } } } },
      t.files && { type: 'function', function: { name: 'ws_read', description: 'Read a text file from the conversation workspace. Paths are relative to the workspace folder. Output is truncated after 16 KB.', parameters: { type: 'object', properties: { path: { type: 'string', description: 'File path, relative to the workspace folder' } }, required: ['path'] } } },
      t.files && { type: 'function', function: { name: 'ws_write', description: 'Write a whole text file in the conversation workspace (paths relative to the workspace folder). Creates parent folders. Use this to build multi-file output instead of pasting it into the chat.', parameters: { type: 'object', properties: { path: { type: 'string', description: 'File path, relative to the workspace folder' }, content: { type: 'string', description: 'Full file content' } }, required: ['path', 'content'] } } },
      t.files && { type: 'function', function: { name: 'ws_mkdir', description: 'Create a folder in the conversation workspace (paths relative to the workspace folder).', parameters: { type: 'object', properties: { path: { type: 'string', description: 'Folder path, relative to the workspace folder' } }, required: ['path'] } } },
      settings.screenshot === true && { type: 'function', function: { name: 'screenshot', description: 'Capture a PNG screenshot of the screen or window the user picks and save it into the conversation workspace under shots/ (inside the workspace folder). Returns only the saved file path and size; you cannot see the image.', parameters: { type: 'object', properties: {} } } }
    ].filter(Boolean);
    mcpToolServers.clear();
    try {
      const opts = { cache: 'no-store' };
      if (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) opts.signal = AbortSignal.timeout(30000);
      const r = await fetch(settings.api + '/api/mcp/tools', opts);
      if (r.ok) {
        const j = await r.json();
        const used = new Set(list.map(x => x.function && x.function.name));
        for (const m of (Array.isArray(j.tools) ? j.tools : [])) {
          const name = String((m && m.name) || '');
          const server = String((m && m.server) || '');
          if (!server || !/^[A-Za-z0-9_-]{1,64}$/.test(name) ||
              used.has(name) || mcpToolServers.has(name)) continue;
          const schema = (m.schema && typeof m.schema === 'object' && !Array.isArray(m.schema))
            ? m.schema : { type: 'object', properties: {} };
          const desc = (typeof schema.description === 'string' && schema.description)
            ? schema.description : ('MCP tool from server ' + server);
          list.push({ type: 'function', function: { name, description: desc, parameters: schema } });
          used.add(name);
          mcpToolServers.set(name, server);
        }
      }
    } catch (e) { /* MCP is optional; keep the built-in tools */ }
    return list;
  }

  function stripHtml(s) {
    return String(s)
      .replace(/<script[\s\S]*?<\/script>/gi, ' ')
      .replace(/<style[\s\S]*?<\/style>/gi, ' ')
      .replace(/<[^>]+>/g, ' ')
      .replace(/&nbsp;/gi, ' ')
      .replace(/&amp;/gi, '&')
      .replace(/&lt;/gi, '<')
      .replace(/&gt;/gi, '>')
      .replace(/&#x?[0-9a-f]+;/gi, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function toolBytes(n) {
    n = Number(n) || 0;
    const u = ['B', 'KB', 'MB', 'GB'];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (i ? n.toFixed(1) : Math.round(n)) + ' ' + u[i];
  }

  function convIdOf(c) {
    let ok = false;
    if (c.id) { try { AulWs.convDir(c.id); ok = true; } catch {} }
    if (!ok) {
      if (!c.createdAt) c.createdAt = Date.now();
      c.id = uid(); saveChats(); renderList();
    }
    return c.id;
  }

  function wsResolve(c, p) { return AulWs.resolve(convIdOf(c), p); }

  function notifyWsChanged(full) {
    try { window.dispatchEvent(new CustomEvent('aultrai:ws-changed', { detail: { path: full } })); } catch {}
  }

  // Prose salvage: write fenced code blocks the model pasted into the chat
  // instead of calling ws_write. Used only for file requests and only while
  // no ws_write has succeeded yet. Each file keeps the model's exact content.
  async function salvageFiles(c, assistant) {
    const files = extractCodeFiles(assistant.content || '');
    if (!files.length) return 0;
    const sig = (ctrl && ctrl.signal) ? ctrl.signal : undefined;
    const signal = (typeof AbortSignal !== 'undefined' && AbortSignal.any && typeof AbortSignal.timeout === 'function')
      ? AbortSignal.any(sig ? [sig, AbortSignal.timeout(20000)] : [AbortSignal.timeout(20000)])
      : sig;
    let written = 0, lastErr = '';
    for (const f of files) {
      const full = wsResolve(c, f.path);
      try {
        const r = await fetch(settings.api + '/api/ws/file?path=' + encodeURIComponent(full), {
          method: 'PUT', headers: { 'Content-Type': 'application/json' },
          body: f.content, signal
        });
        if (!r.ok) {
          let msg = 'HTTP ' + r.status;
          try { const j = await r.json(); if (j && j.error) msg = String(j.error); } catch {}
          lastErr = msg;
          continue;
        }
        written++;
        assistant.wsWrites = (assistant.wsWrites || 0) + 1;
        if (!assistant.toolTrace) assistant.toolTrace = [];
        assistant.toolTrace.push({
          name: 'ws_write (salvaged)',
          args: JSON.stringify({ path: f.path }),
          result: 'wrote ' + full + ' (' + f.content.length + ' bytes)'
        });
        notifyWsChanged(full);
      } catch (e) {
        if (e && e.name === 'AbortError') throw e;
        lastErr = (e && e.message) || String(e);
      }
    }
    if (written > 0) {
      assistant.wsNote = written + ' file' + (written > 1 ? 's' : '') +
                         ' salvaged into chats/' + convIdOf(c) + '/workspace/';
      if (lastErr) assistant.wsNote += ' (last error: ' + lastErr + ')';
    } else if (lastErr) {
      assistant.wsSalvageError = lastErr;
    }
    return written;
  }

  async function runTool(tc, c, assistant) {
    const name = tc.function && tc.function.name;
    let args = {};
    try { args = JSON.parse((tc.function && tc.function.arguments) || '{}'); } catch {}
    const sig = (ctrl && ctrl.signal) ? ctrl.signal : undefined;
    const withTimeout = () => (typeof AbortSignal !== 'undefined' && AbortSignal.any && typeof AbortSignal.timeout === 'function')
      ? AbortSignal.any(sig ? [sig, AbortSignal.timeout(20000)] : [AbortSignal.timeout(20000)])
      : sig;
    if (mcpToolServers.has(name)) {
      const server = mcpToolServers.get(name);
      const opts = {
        method: 'POST', cache: 'no-store',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ server, tool: name, arguments: args })
      };
      const timeout = (typeof AbortSignal !== 'undefined' && AbortSignal.any && typeof AbortSignal.timeout === 'function')
        ? AbortSignal.any(sig ? [sig, AbortSignal.timeout(120000)] : [AbortSignal.timeout(120000)])
        : sig;
      if (timeout) opts.signal = timeout;
      const r = await fetch(settings.api + '/api/mcp/call', opts);
      let j = null;
      try { j = await r.json(); } catch (e) {}
      if (!r.ok) throw new Error((j && j.error) ? String(j.error) : ('HTTP ' + r.status));
      if (j && Array.isArray(j.content)) {
        const parts = j.content.map(x => (x && typeof x.text === 'string') ? x.text : JSON.stringify(x));
        return (j.isError ? 'tool error: ' : '') + parts.join('\n');
      }
      return JSON.stringify(j);
    }
    if (name === 'get_time') return new Date().toString();
    if (name === 'fetch_url') {
      const r = await fetch(settings.api + '/api/fetch?url=' + encodeURIComponent(args.url || ''), { signal: withTimeout() });
      return stripHtml(await r.text()).slice(0, 12000);
    }
    if (name === 'web_search') {
      const allowed = ['ddg', 'mojeek', 'searxng', 'custom'];
      const engine = allowed.includes(args.engine) ? args.engine
        : (allowed.includes(settings.searchEngine) ? settings.searchEngine : 'ddg');
      let u = settings.api + '/api/search?q=' + encodeURIComponent(args.query || '') + '&engine=' + encodeURIComponent(engine);
      if (engine === 'searxng') u += '&searxng_url=' + encodeURIComponent(settings.searxngUrl || '');
      if (engine === 'custom') u += '&custom_url=' + encodeURIComponent(settings.searchCustomUrl || '');
      const r = await fetch(u, { signal: withTimeout() });
      const txt = await r.text();
      if (!r.ok) return 'search error (HTTP ' + r.status + '): ' + stripHtml(txt).slice(0, 2000);
      return stripHtml(txt).slice(0, 12000);
    }
    if (name === 'screenshot') {
      // Opt-in only (Settings, default OFF). The PNG goes to the workspace via
      // the same ws upload path; the model receives only path + size as text.
      if (settings.screenshot !== true) return 'screenshot error: screenshot tool is disabled in Settings';
      if (!navigator.mediaDevices || typeof navigator.mediaDevices.getDisplayMedia !== 'function')
        return 'screenshot error: screen capture (getDisplayMedia) is not available in this browser or context';
      let stream = null;
      try {
        try { stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false }); }
        catch (e) { return 'screenshot error: permission denied or capture cancelled (' + ((e && e.name) || 'Error') + ')'; }
        const track = stream.getVideoTracks()[0];
        if (!track) return 'screenshot error: captured stream has no video track';
        const video = document.createElement('video');
        video.srcObject = stream; video.muted = true;
        await new Promise((res, rej) => {
          video.onloadedmetadata = () => res();
          video.onerror = () => rej(new Error('video load failed'));
        });
        try { await video.play(); } catch {}
        await new Promise(r => setTimeout(r, 250));
        let w = video.videoWidth || 0, h = video.videoHeight || 0;
        if (!w || !h) { try { const s = track.getSettings() || {}; w = s.width || 0; h = s.height || 0; } catch {} }
        if (!w || !h) return 'screenshot error: captured stream has no video frame';
        const canvas = document.createElement('canvas');
        canvas.width = w; canvas.height = h;
        canvas.getContext('2d').drawImage(video, 0, 0, w, h);
        const blob = await new Promise(res => canvas.toBlob(res, 'image/png'));
        if (!blob) return 'screenshot error: PNG encoding failed';
        const stamp = new Date().toISOString().replace(/[:.]/g, '-');
        const full = wsResolve(c, 'shots/screenshot-' + stamp + '.png');
        // The /api guard requires a JSON content type on body-bearing writes;
        // the ws route itself stores the raw body bytes.
        const r = await fetch(settings.api + '/api/ws/file?path=' + encodeURIComponent(full), {
          method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: blob, signal: withTimeout()
        });
        if (!r.ok) {
          let msg = 'HTTP ' + r.status;
          try { const j = await r.json(); if (j && j.error) msg = String(j.error); } catch {}
          return 'screenshot error: upload failed (' + msg + ')';
        }
        notifyWsChanged(full);
        return 'screenshot saved to ' + full + ' (' + blob.size + ' bytes). You cannot see the image; only this file path was returned.';
      } catch (e) {
        if (e && e.name === 'AbortError') throw e;
        return 'screenshot error: ' + ((e && e.message) || String(e));
      } finally {
        if (stream) stream.getTracks().forEach(t => { try { t.stop(); } catch {} });
      }
    }
    if (name === 'ws_list' || name === 'ws_read' || name === 'ws_write' || name === 'ws_mkdir') {
      // Server-side ws_abs() validates every path; this maps the call into the
      // conversation sandbox chats/<id>/ and surfaces server errors to the model.
      const call = async (method, url, body) => {
        // The /api guard requires a JSON content type on body-bearing writes;
        // the ws route itself stores the raw body, it does not parse JSON.
        const opts = { method, signal: withTimeout(), cache: 'no-store' };
        if (body !== undefined) { opts.body = body; opts.headers = { 'Content-Type': 'application/json' }; }
        const r = await fetch(settings.api + url, opts);
        if (!r.ok) {
          let msg = 'HTTP ' + r.status;
          try { const j = await r.json(); if (j && j.error) msg = String(j.error); } catch {}
          throw new Error(msg);
        }
        return r;
      };
      if (name === 'ws_list') {
        const full = wsResolve(c, args.path || '');
        const j = await (await call('GET', '/api/ws/list?path=' + encodeURIComponent(full))).json();
        const entries = (j.entries || []).slice().sort((a, b) => (a.dir !== b.dir) ? (a.dir ? -1 : 1) : String(a.path).localeCompare(String(b.path)));
        const head = 'folder ' + full + ' (' + entries.length + ' entries)';
        if (!entries.length) return head + '\n(empty)';
        return head + '\n' + entries.map(e => {
          const rel = String(e.path).startsWith(full + '/') ? e.path.slice(full.length + 1) : e.path;
          return rel + (e.dir ? '/ [dir]' : '  ' + toolBytes(e.size));
        }).join('\n');
      }
      if (name === 'ws_read') {
        const full = wsResolve(c, args.path || '');
        const r = await call('GET', '/api/ws/file?path=' + encodeURIComponent(full));
        const text = await r.text();
        if (r.headers.get('X-Aultrai-Binary') === '1')
          return 'binary file ' + full + ' (' + text.length + ' bytes); not shown as text';
        const MAX = 16 * 1024;
        return text.length > MAX ? text.slice(0, MAX) + '\n\n...truncated (' + MAX + ' of ' + text.length + ' characters)' : text;
      }
      if (name === 'ws_write') {
        if (!args.path) throw new Error('path is required: ws_write needs a relative path (e.g. "index.html") and the full file content');
        const full = wsResolve(c, args.path);
        const content = typeof args.content === 'string' ? args.content : (args.content == null ? '' : String(args.content));
        const j = await (await call('PUT', '/api/ws/file?path=' + encodeURIComponent(full), content)).json().catch(() => ({}));
        const n = (j && typeof j.bytes === 'number') ? j.bytes : content.length;
        if (assistant) {
          assistant.wsWrites = (assistant.wsWrites || 0) + 1;
          assistant.wsNote = assistant.wsWrites + ' file' + (assistant.wsWrites > 1 ? 's' : '') +
                             ' written to chats/' + convIdOf(c) + '/workspace/';
        }
        notifyWsChanged(full);
        return 'wrote ' + full + ' (' + n + ' bytes)';
      }
      const full = wsResolve(c, args.path || '');
      if (!args.path) throw new Error('path is required');
      await call('POST', '/api/ws/mkdir?path=' + encodeURIComponent(full));
      notifyWsChanged(full);
      return 'created folder ' + full;
    }
    return 'unknown tool';
  }

  function metricsLine(m) {
    if (!m) return '';
    const tps = (v) => (typeof v === 'number' ? v.toFixed(v < 10 ? 1 : 0) : '–');
    const sec = (v) => (typeof v === 'number' ? (v / 1000).toFixed(2) : '–');
    return '⚡ ' + tps(m.prefill_tps) + ' t/s prefill · ' + tps(m.decode_tps) + ' t/s decode · ttft ' + sec(m.ttft_ms) +
      ' s · ' + m.prompt_tokens + '+' + m.gen_tokens + ' tok';
  }

  // A tool result (a whole web page) must not be poured into the context: it is
  // shortened deterministically for later trimming. No extra model call here -
  // that would overwrite the server's prefix KV/state between agent rounds.
  // The full text stays in the trace panel.
  function condenseToolResult(name, text) {
    const s = String(text || '');
    if (s.length < 1200) return s;
    const head = s.slice(0, 700);
    const tail = s.slice(-300);
    const omitted = Math.max(0, s.length - head.length - tail.length);
    return head + '\n\n[... ' + omitted + ' characters of ' + name +
      ' output shortened; full output is in the trace panel ...]\n\n' + tail;
  }

  async function toolLoop(c, assistant, el) {
    let lastUser = '';
    for (const m of c.msgs) if (m !== assistant && m.role === 'user') lastUser = m.content || '';
    const tools = await enabledTools(lastUser);
    const sk = settings.lang === 'sk';
    const hasWs = tools.some(t => String(t.function.name).startsWith('ws_'));
    const hasWeb = tools.some(t => t.function.name === 'fetch_url' || t.function.name === 'web_search');
    const baseSys = (sk
      ? 'Si slovensky asistent. Vzdy odpovedaj po slovensky, aj ked je kontext alebo historia v anglictine. ' +
        'Bud strucny a konkretny.'
      : 'Answer in the language of the user\'s last message; if it is Slovak, answer in Slovak. Be concise and concrete.');
    const webRule = sk
      ? ' Ak potrebujes aktualne informacie alebo internet, pouzi nastroje fetch_url a web_search.'
      : ' If you need current information or internet access, call fetch_url / web_search.';
    const wsRule = sk
      ? ' Ked pouzivatel poziada o vytvorenie suborov, hry, aplikacie alebo webstranky, MUSIS kazdy subor vytvorit nastrojom ws_write hned po kratkom uvode. Nevkladaj obsah suborov do chatu, neopisuj ich len slovami a na konci jednym riadkom vymenuj zapisane subory.'
      : ' When the user asks you to create files, a game, an app or a website, you MUST create each file with the ws_write tool right away (after a brief intro). Do not paste file contents into the chat and do not merely describe the files; call ws_write with the path and the full content of every file, then end with a one-line list of the files written.';
    const sysText = baseSys + (hasWeb ? webRule : '') + (hasWs ? wsRule : '') + '\n\n' +
      (sk
        ? 'Priklady:\nOtazka: Je jablko zelenina?\nOdpoved: Nie, jablko je ovocie - vyvija sa z kvetu a obsahuje semienka.\n\n' +
          'Otazka: Ake je hlavne mesto Slovenska?\nOdpoved: Hlavne mesto Slovenska je Bratislava.'
        : 'Examples:\nQ: Je jablko zelenina?\nA: Nie, jablko je ovocie - vyvija sa z kvetu a obsahuje semienka.\n\n' +
          'Q: What is the capital of Slovakia?\nA: Bratislava.');
    const msgs = [{ role: 'system', content: sysText }];
    for (const m of c.msgs) {
      if (m === assistant) continue;
      if (m.role === 'assistant' && m.reasoning) msgs.push({ role: 'assistant', content: m.reasoning + '</think>\n\n' + m.content });
      else msgs.push({ role: m.role, content: m.parts ? m.parts : m.content });
    }
    const t0 = performance.now();
    if (!assistant.metrics) delete assistant.metricsAgg;
    let ntok = 0;
    let label = 'preparing…';
    const timer = setInterval(() => {
      if (!assistant.metrics)
        el.querySelector('.meta-line').textContent = label + ' · ' + ((performance.now() - t0) / 1000).toFixed(0) + ' s';
    }, 500);
    // Agent-loop policy lives in web/agent_loop.js (pure, node-tested).
    const A = (typeof AulAgent !== 'undefined') ? AulAgent : null;
    const BUDGET = A ? A.ROUND_BUDGET : 12;
    const seenTools = new Map();   // callKey -> 'ok' | 'error' (only 'ok' blocks)
    let retried = false;
    let proseRetried = false;
    let usedTool = false;
    let salvageTried = false;
    let writeFailed = false, writeRetried = false, lastWriteError = '';
    let finalAnswerPass = false;
    let lastFp = null, lastStatus = 'ok';      // no-progress guard
    let lastToolError = '';
    let verifyRounds = 0;
    let lengthContinuationSent = false;
    let planText = '', planMsg = null;
    // Scratchpad: chats/<id>/.agent/PLAN.md records the request and one line
    // per round so the agent can recover its own state after condensation.
    const planOn = !!(A && A.PLAN_ENABLED && hasWs && wantsFiles(lastUser));
    async function planPut() {
      const full = wsResolve(c, '.agent/PLAN.md');
      const r = await fetch(settings.api + '/api/ws/file?path=' + encodeURIComponent(full), {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: planText, signal: ctrl ? ctrl.signal : undefined
      });
      if (!r.ok) throw new Error('HTTP ' + r.status);
    }
    async function planStart() {
      const dir = wsResolve(c, '.agent');
      const r = await fetch(settings.api + '/api/ws/mkdir?path=' + encodeURIComponent(dir), {
        method: 'POST', signal: ctrl ? ctrl.signal : undefined
      });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      planText = A.planHeader(lastUser);
      await planPut();
      notifyWsChanged(wsResolve(c, '.agent/PLAN.md'));
    }
    function planSync() {
      if (!planText) return;
      const tail = A.planTail(planText, A.PLAN_TAIL);
      if (!tail) return;
      const content = 'Agent scratchpad (' + wsResolve(c, '.agent/PLAN.md') + ', last lines):\n' + tail;
      if (planMsg && planMsg.content === content) return;
      // Append instead of editing the old scratchpad message in place: the
      // previous request stays an exact prefix for server-side prefix reuse.
      planMsg = { role: 'system', content };
      msgs.push(planMsg);
    }
    async function planRound(round, names, status) {
      if (!planText) return;
      planText += A.planLine(round, names, status) + '\n';
      try { await planPut(); } catch (e) {
        if (e && e.name === 'AbortError') throw e;
        console.warn('agent scratchpad write failed:', e && e.message);
        planText = '';   // stop trying; the loop itself continues
      }
    }
    try {
    if (planOn) {
      try { await planStart(); } catch (e) {
        if (e && e.name === 'AbortError') return;
        console.warn('agent scratchpad disabled:', e && e.message);
        planText = '';
      }
    }
    for (let round = 0; round <= BUDGET; round++) {
      if (!ctrl || ctrl.signal.aborted) return;
      if (round >= BUDGET && !finalAnswerPass) {
        finalAnswerPass = true;
        assistant.content = '';
        assistant.reasoning = '';
        updateTurn(el, assistant);
      }
      label = finalAnswerPass ? 'final answer…' : (round ? 'tool round ' + (round + 1) : 'preparing…');
      $('#hint').textContent = finalAnswerPass ? (sk ? 'zaverecna odpoved…' : 'final answer…')
        : (round ? 'tool round ' + (round + 1) + '…' : '…');
      // With samplingAuto on, omit the sampling fields so the server applies
      // the vendor defaults for the model and thinking mode. Tool-carrying
      // requests always carry the capped temperature; the final answer is a
      // request without tools and keeps the user's setting (the setting itself
      // is never modified).
      const toolRound = tools.length > 0 && !finalAnswerPass;
      if (planOn && planText) planSync();
      const reqBody = {
        model: 'x', messages: msgs, chat_id: convIdOf(c),
        max_tokens: toolRound ? toolMaxTokens(settings.maxtok) : settings.maxtok, stream: true,
        no_think: !!settings.nothink
      };
      if (toolRound) { reqBody.tools = tools; reqBody.tool_choice = 'auto'; }
      if (settings.samplingAuto === false || toolRound || finalAnswerPass)
        reqBody.temperature = requestTemperature(settings.temp, toolRound);
      if (settings.samplingAuto === false) {
        reqBody.top_p = settings.topp;
        reqBody.top_k = settings.topk;
      }
      addSamplingOverrides(reqBody);
      const res = await fetch(settings.api + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(reqBody),
        signal: ctrl ? ctrl.signal : undefined
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const reader = res.body.getReader(), dec = new TextDecoder();
      let buf = '', tcs = [], fin = null;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
          const block = buf.slice(0, i); buf = buf.slice(i + 2);
          let data = '';
          for (const line of block.split('\n')) if (line.startsWith('data:')) data += line.slice(5).trim();
          if (!data || data === '[DONE]') continue;
          let j; try { j = JSON.parse(data); } catch { continue; }
          // server-side stream errors (e.g. context overflow) arrive without
          // choices; surface them instead of silently ending with an empty bubble
          if (j.error) throw new Error(j.error.message || j.error.code || 'stream error');
          const ch = j.choices && j.choices[0];
          const met = j.aultrai || (ch && ch.delta && ch.delta.aultrai);
          if (met) {
            const agg = accumulateTurnMetrics(assistant.metricsAgg, met);
            assistant.metricsAgg = agg;
            assistant.metrics = { ...met, prompt_tokens: agg.prompt_tokens, gen_tokens: agg.gen_tokens };
            ntok = agg.gen_tokens;
            el.querySelector('.meta-line').textContent = metricsLine(assistant.metrics);
            if (typeof met.ctx_saved_tokens === 'number' && met.ctx_saved_tokens > 0 &&
                met.ctx_saved_tokens > ((c.savedCtx && c.savedCtx.tokens) || 0)) {
              c.savedCtx = { tokens: met.ctx_saved_tokens, bytes: met.ctx_saved_bytes || 0 };
              saveChats();
              renderList();
            }
            updateCtx(met);
            pollMetrics(); // refresh the app-bar stats as soon as a round lands
          }
          if (!ch) continue;
          const d = ch.delta || {};
          if (d.reasoning_content) { assistant.reasoning += d.reasoning_content; ntok++; updateTurn(el, assistant); }
          if (d.content) {
            assistant.content += d.content; ntok++;
            const dt = (performance.now() - t0) / 1000;
            $('#hint').textContent = ntok + ' tok · ' + (ntok / dt).toFixed(1) + ' t/s';
            updateTurn(el, assistant);
          }
          if (d.tool_calls) for (const tc of d.tool_calls) {
            ntok++;
            const k = tc.index || 0;
            const cur = tcs[k] || (tcs[k] = { id: '', type: 'function', function: { name: '', arguments: '' } });
            if (tc.id) cur.id = tc.id;
            if (tc.function) {
              if (tc.function.name) cur.function.name = tc.function.name;
              if (tc.function.arguments) cur.function.arguments += tc.function.arguments;
            }
          }
          if (ch.finish_reason) fin = ch.finish_reason;
        }
      }
      tcs = tcs.filter(tc => tc && tc.function && String(tc.function.name || '').trim());
      // finish=length while writing a ws_write: the arguments were cut off.
      // Never execute a truncated write; ask for a complete one instead.
      if (fin === 'length' && toolRound && tcs.length) {
        let truncated = '', kept = [];
        for (const tc of tcs) {
          const fn = (tc.function && tc.function.name) || '';
          if (fn === 'ws_write') {
            let okArgs = true;
            try { JSON.parse((tc.function && tc.function.arguments) || '{}'); } catch { okArgs = false; }
            if (!okArgs) {
              const m = String(tc.function.arguments || '').match(/"path"\s*:\s*"((?:[^"\\]|\\.)*)"/);
              truncated = m ? m[1] : (truncated || 'ws_write');
              continue;
            }
          }
          kept.push(tc);
        }
        tcs = kept;
        if (truncated && !lengthContinuationSent) {
          lengthContinuationSent = true;
          msgs.push({ role: 'user', content: sk
            ? 'Zapis suboru "' + truncated + '" bol preruseny token limitom a nic sa nezapisalo. Posli cely obsah jednym ws_write volanim alebo subor rozdel na viac mensich suborov. Nevkladaj kod do chatu.'
            : 'Your ws_write for "' + truncated + '" was cut off by the token limit; nothing was written. Send the complete file content in one ws_write call, or split the file into several smaller files. Do not paste the code into the chat.' });
          assistant.content = '';
          assistant.reasoning = '';
          updateTurn(el, assistant);
          $('#hint').textContent = sk ? 'dopisujem subor…' : 'continuing the file write…';
          continue;
        }
      }
      if (!tcs.length) {
        const fileReq = hasWs && wantsFiles(lastUser) && !(assistant.wsWrites > 0);
        // A failed ws_write (nothing written) gets exactly one explicit retry
        // with the error spelled out; if that also fails, say so in the chat
        // instead of letting prose pretend a file was written.
        if (!finalAnswerPass && usedTool && hasWs && writeFailed && !(assistant.wsWrites > 0)) {
          if (!writeRetried) {
            writeRetried = true; writeFailed = false;
            msgs.push({ role: 'user', content: sk
              ? 'Volanie ws_write zlyhalo: ' + lastWriteError + '. Nic sa nezapisalo. Zavolaj ws_write znovu s platnou relativnou cestou a uplnym obsahom suboru. Ak uz nemas obsah, odpovedz jednym kratkym riadkom, ze sa nic nezapisalo.'
              : 'The ws_write call failed: ' + lastWriteError + '. Nothing was written. Call ws_write again with a valid relative path and the full file content. If you no longer have the content, answer in one short line that nothing was written.' });
            assistant.content = '';
            assistant.reasoning = '';
            updateTurn(el, assistant);
            $('#hint').textContent = sk ? 'opakujem zapis suboru…' : 'retrying the file write…';
            continue;
          }
          assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + (sk
            ? 'Zapis do pracovneho priestoru zlyhal (' + lastWriteError + ') a nic sa nezapisalo. Zvys max tokens alebo skus znova.'
            : 'The workspace write failed (' + lastWriteError + ') and nothing was written. Raise max tokens or retry.');
          updateTurn(el, assistant);
          return;
        }
        // Workspace verification: a file request is not finished until the
        // conversation workspace holds the output. The agent sees its own
        // workspace state and gets up to VERIFY_ROUNDS corrective rounds.
        if (!finalAnswerPass && toolRound && hasWs && wantsFiles(lastUser)) {
          let v = { ok: true, missing: [] };
          try {
            const r = await fetch(settings.api + '/api/ws/list?path=' + encodeURIComponent(wsResolve(c, '')), {
              signal: ctrl ? ctrl.signal : undefined, cache: 'no-store'
            });
            if (!r.ok) throw new Error('HTTP ' + r.status);
            const j = await r.json();
            if (A) v = A.verifyWorkspace({
              convDir: AulWs.convDir(convIdOf(c)), entries: j.entries || [],
              requested: A.requestedFiles(lastUser), wroteThisTurn: (assistant.wsWrites || 0) > 0
            });
          } catch (e) {
            if (e && e.name === 'AbortError') return;
            console.warn('workspace verification failed:', e && e.message);
          }
          const dec = A ? A.agentNextAction({
            noCall: true, wantsFiles: true, wroteThisTurn: (assistant.wsWrites || 0) > 0,
            workspaceHasFile: v.ok, verifyRounds: verifyRounds, maxVerify: A.VERIFY_ROUNDS
          }) : 'finish';
          if (dec === 'verify') {
            verifyRounds++;
            const missing = (v.missing && v.missing.length) ? v.missing.join(', ') : (sk ? 'ziadny subor' : 'any file');
            msgs.push({ role: 'user', content: sk
              ? 'Kontrola pracovneho priestoru: v chats/' + convIdOf(c) + '/workspace/ zatial nie je pozadovany vystup (' + missing + '). Vytvor chybajuce subory nastrojom ws_write s uplnym obsahom, potom odpovedz.'
              : 'Workspace check: the requested output is not in chats/' + convIdOf(c) + '/workspace/ yet (missing: ' + missing + '). Create the missing files with ws_write and the full content, then answer.' });
            assistant.content = '';
            assistant.reasoning = '';
            updateTurn(el, assistant);
            $('#hint').textContent = sk ? 'kontrolujem pracovny priestor…' : 'checking the workspace…';
            continue;
          }
        }
        // After at least one tool ran, the no-call round is already the final
        // answer: keep it directly instead of triggering an extra tool-less pass
        // that would invalidate the server's prefix cache.
        // finish=length with no valid call: the model wrote prose instead of
        // calling a tool. Retry once with a direct instruction, then tell the
        // user instead of pretending the write happened.
        if (fin === 'length' && toolRound) {
          if (!retried) {
            retried = true;
            if (assistant.content) msgs.push({ role: 'assistant', content: assistant.content.slice(-2000) });
            msgs.push({ role: 'user', content: sk
              ? 'Predchadzajuca odpoved narazila na token limit pred zavolanim nastroja. Nevysvetluj a nevkladaj kod. Zavolaj potrebny nastroj hned s kompletnymi argumentmi. Ak uz mas vysledok, odpovedz jednym kratkym riadkom.'
              : 'Your previous reply hit the token limit before calling a tool. Do not explain or paste code. Call the required tool immediately with complete arguments. If you already have the result, answer in one short line.' });
            assistant.content = '';
            assistant.reasoning = '';
            updateTurn(el, assistant);
            $('#hint').textContent = sk ? 'skusam znovu zavolat nastroj…' : 'retrying the tool call…';
            continue;
          }
          const salvaged = (fileReq && !salvageTried) ? await salvageFiles(c, assistant) : 0;
          if (fileReq && !salvageTried) salvageTried = true;
          const msg = salvaged ? '' : hasWs
            ? (sk ? 'Model odpovedal textom a nic nezapisal: odpoved narazila na token limit bez platneho volania nastroja. Zvys max tokens alebo skus znova.'
                  : 'The model answered in prose instead of calling a tool; nothing was written. The reply hit the token limit before a valid tool call. Raise max tokens or retry.')
            : (sk ? 'Model odpovedal textom: odpoved narazila na token limit bez platneho volania nastroja.'
                  : 'The model hit the token limit without making a valid tool call.');
          if (msg) assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + msg;
          updateTurn(el, assistant);
        }
        // finish=stop with prose for a file-creation request: the model
        // answered in chat instead of calling ws_write. Retry once with a
        // direct instruction, then salvage any fenced code blocks; only when
        // that writes nothing is the honest nothing-was-written note added.
        if (toolRound && hasWs && !usedTool && wantsFiles(lastUser) && !(assistant.wsWrites > 0)) {
          if (!proseRetried && !retried && fin !== 'length') {
            proseRetried = true;
            if (assistant.content) msgs.push({ role: 'assistant', content: assistant.content.slice(-2000) });
            msgs.push({ role: 'user', content: sk
              ? 'Predchadzajuca odpoved len opisala alebo vlozila obsah suborov do chatu a nic nezapisala. Teraz pouzi nastroj ws_write: pre kazdy poziadovany subor zavolaj ws_write s relativnou cestou (napr. "index.html") a uplnym obsahom suboru. Nevkladaj kod do chatu.'
              : 'Your previous reply only described or pasted file contents into the chat and nothing was written. Now use the ws_write tool: for every requested file call ws_write with a relative path (e.g. "index.html") and the full file content. Do not paste code into the chat.' });
            assistant.content = '';
            assistant.reasoning = '';
            updateTurn(el, assistant);
            $('#hint').textContent = sk ? 'skusam zapisat subory nastrojom…' : 'retrying with ws_write…';
            continue;
          }
          if (proseRetried) {
            const salvaged = (fileReq && !salvageTried) ? await salvageFiles(c, assistant) : 0;
            if (fileReq && !salvageTried) salvageTried = true;
            if (!salvaged) assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + (sk
              ? 'Model odpovedal textom namiesto volania ws_write; nic sa nezapisalo. Skus znova alebo napis kratku poziadavku na jeden subor.'
              : 'The model answered in prose instead of calling ws_write; nothing was written. Retry, or ask for a single file in a short message.') +
              (assistant.wsSalvageError ? ' (' + assistant.wsSalvageError + ')' : '');
            updateTurn(el, assistant);
          }
        }
        // No prose retry applies (a tool already ran, or the answer is the
        // final pass): still recover a clearly pasted code dump.
        if (fileReq && !salvageTried) {
          salvageTried = true;
          const salvaged = await salvageFiles(c, assistant);
          if (salvaged) updateTurn(el, assistant);
          else if (assistant.wsSalvageError) {
            assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + (sk
              ? 'Zapis vlozeneho kodu zlyhal (' + assistant.wsSalvageError + ') a nic sa neuložilo.'
              : 'Writing the pasted code failed (' + assistant.wsSalvageError + '); nothing was saved.');
            updateTurn(el, assistant);
          }
        }
        return;
      }
      usedTool = true;
      msgs.push({ role: 'assistant', content: assistant.content || '', tool_calls: tcs });
      const roundNames = [];
      let roundError = false, noProgress = false;
      for (const tc of tcs) {
        const tname = (tc.function && tc.function.name) || 'tool';
        const argsText = (tc.function && tc.function.arguments) || '';
        const callKey = tname + '|' + (A ? A.normArgs(argsText) : argsText);
        roundNames.push(tname);
        // Only a call that already SUCCEEDED is blocked. A call whose previous
        // result was an error may be retried (the model self-corrects).
        if (seenTools.get(callKey) === 'ok') {
          msgs.push({ role: 'tool', tool_call_id: tc.id,
                      content: 'This exact call was already made. Use the previous result and answer the user without tools.' });
          continue;
        }
        label = '🔧 ' + tname + '…';
        $('#hint').textContent = label;
        const entry = { name: tname, args: argsText, result: null };
        if (!assistant.toolTrace) assistant.toolTrace = [];
        assistant.toolTrace.push(entry);
        updateTurn(el, assistant);
        let out, status = 'ok';
        try { out = await runTool(tc, c, assistant); } catch (e) {
          if (e.name === 'AbortError') return;
          status = 'error';
          lastToolError = e.message || String(e);
          out = 'tool error: ' + lastToolError;
          if (tname === 'ws_write') { writeFailed = true; lastWriteError = lastToolError; }
        }
        if (!ctrl || ctrl.signal.aborted) return;
        // No-progress guard: the same call failing the same way twice in a
        // row stops the loop; a success resets the fingerprint.
        const fp = A ? A.fingerprint(tname, argsText, status) : '';
        if (A && A.agentNextAction({
          round: round + 1, budget: BUDGET, fingerprint: fp, lastFingerprint: lastFp,
          status: status, lastStatus: lastStatus
        }) === 'stop-no-progress') noProgress = true;
        if (status === 'error') { lastFp = fp; lastStatus = 'error'; roundError = true; }
        else { lastFp = null; lastStatus = 'ok'; }
        seenTools.set(callKey, status);
        entry.result = out.slice(0, 4000);
        updateTurn(el, assistant);
        const forModel = await condenseToolResult(tname, out);
        if (!ctrl || ctrl.signal.aborted) return;
        const toolMsg = { role: 'tool', tool_call_id: tc.id, content: String(out).slice(0, 16000) };
        try { Object.defineProperty(toolMsg, 'condensed', { value: forModel, enumerable: false }); } catch {}
        msgs.push(toolMsg);
      }
      if (planOn && planText) await planRound(round + 1, roundNames, roundError ? 'error' : 'ok');
      if (noProgress) {
        assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + (sk
          ? 'Ten isty nastroj zlyhal dvakrat po sebe s tou istou chybou (' + lastToolError + '). Zastavujem slucku; nic dalsie sa nezapisalo.'
          : 'The same tool call failed twice in a row with the same error (' + lastToolError + '). Stopping the loop; nothing else was written.');
        updateTurn(el, assistant);
        return;
      }
      // Context assembly: keep the full transcript, condense old tool results
      // once the turn exceeds ~60% of the context budget (stored summaries).
      if (A) A.trimMessages(msgs, { budget: ctxLimit || settings.ctx || 32768, ratio: A.CONTEXT_TRIM_RATIO });
      $('#hint').textContent = 'agent round ' + (round + 1) + ' · ' + roundNames.join(', ') + ' · files written: ' + (assistant.wsWrites || 0);
      // next tool round streams a fresh answer into the same bubble
      assistant.content = '';
      assistant.reasoning = '';
      updateTurn(el, assistant);
    }
    if (!assistant.content.trim() && !assistant.reasoning.trim())
      assistant.error = 'The model kept calling tools without answering. Turn tools off or retry.';
    } finally {
      clearInterval(timer);
      el.querySelector('.meta-line').textContent = metricsLine(assistant.metrics);
    }
  }

  async function streamOnce(c, assistant, el) {
    const t0 = performance.now();
    let ntok = 0;
    const body = {
      messages: history(c, assistant),
      chat_id: convIdOf(c),
      n_predict: settings.maxtok,
      no_think: settings.nothink, raw: settings.raw
    };
    // Auto/vendor sampling: omit the fields so the server uses the model row.
    if (settings.samplingAuto === false) {
      body.temp = settings.temp;
      body.top_k = settings.topk;
      body.top_p = settings.topp;
    }
    addSamplingOverrides(body);
    const res = await fetch(settings.api + '/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: ctrl.signal
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        let ev = 'message', data = '';
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) ev = line.slice(6).trim();
          else if (line.startsWith('data:')) data += line.slice(5).trim();
        }
        if (!data) continue;
        let j; try { j = JSON.parse(data); } catch { continue; }
        if (ev === 'think') { assistant.reasoning += j.t; updateTurn(el, assistant); }
        else if (ev === 'tok') {
          assistant.content += j.t; ntok++; updateTurn(el, assistant);
          const dt = (performance.now() - t0) / 1000;
          $('#hint').textContent = ntok + ' tok · ' + (ntok / dt).toFixed(1) + ' t/s';
        } else if (ev === 'meta') {
          $('#hint').textContent = 'prefill ' + j.prompt_tokens + ' tok…';
        } else if (ev === 'done') {
          el.querySelector('.meta-line').textContent =
            `ttft ${j.ttft_ms.toFixed(0)} ms · prefill ${j.prefill_tps.toFixed(0)} t/s (${j.prompt_tokens} tok) · decode ${j.decode_tps.toFixed(1)} t/s (${j.gen_tokens} tok)`;
          if (typeof j.ctx_saved_tokens === 'number' && j.ctx_saved_tokens > 0 &&
              j.ctx_saved_tokens > ((c.savedCtx && c.savedCtx.tokens) || 0)) {
            c.savedCtx = { tokens: j.ctx_saved_tokens, bytes: j.ctx_saved_bytes || 0 };
            saveChats();
            renderList();
          }
          updateCtx(j);
        } else if (ev === 'error') {
          assistant.error = j.error || 'stream error';
          updateTurn(el, assistant);
        }
      }
    }
  }

  async function resumeStop() {
    // Clear a previous stop-all before a new user message starts generating.
    try { await fetch(settings.api + '/api/resume', { method: 'POST' }); } catch {}
  }

  async function send() {
    const raw = $('#input').value.trim();
    const c = current();
    if (loading) { toast(L().modelBusy, true); return; }
    if ((!raw && !attached.length) || busy || !c) return;

    await Promise.all(attached.map(a => a._ready).filter(Boolean));
    const vision = await refreshVision();
    const items = [];
    for (const a of attached) {
      let dataUrl = null;
      if (a.kind === 'image' && vision && a.file) {
        try { dataUrl = await readAttachDataUrl(a.file); } catch { dataUrl = null; }
      }
      items.push({
        name: a.name, type: a.type || '', size: a.size || 0,
        text: a.kind === 'text' ? a.text : null, dataUrl
      });
    }
    const plan = planAttachments(items, !!vision);
    const suffix = plan.blocks.join('\n\n');
    const text = suffix ? (raw ? raw + '\n\n' : '') + suffix : raw;
    const atts = [];
    for (let i = 0; i < attached.length; i++) {
      const a = attached[i];
      atts.push({ name: a.name, thumb: a.url ? await makeThumb(a.url) : null, status: plan.statuses[i] || '' });
    }
    $('#input').value = '';
    autoGrow();
    for (const a of attached) if (a.url) URL.revokeObjectURL(a.url);
    attached = [];
    renderAttach();

    const user = { role: 'user', content: text, display: raw, attach: atts, reasoning: '' };
    if (plan.imageParts.length) {
      // Non-enumerable: carried to the request builders in this session but
      // never persisted into localStorage (base64 can exceed its quota).
      Object.defineProperty(user, 'parts', {
        value: [{ type: 'text', text }, ...plan.imageParts], enumerable: false
      });
    }
    c.msgs.push(user);
    c.title = titleOf(c);
    c.updated = Date.now();
    const assistant = { role: 'assistant', content: '', reasoning: '', toolTrace: [] };
    c.msgs.push(assistant);
    saveChats(); renderList(); renderChat();

    const el = $('#chat').lastElementChild;
    busy = true; $('#send').disabled = true; $('#stop').disabled = false;
    hwAutoStart();
    await resumeStop();
    ctrl = new AbortController();
    if (el) el.classList.add('streaming');

    try {
      if (settings.raw) await streamOnce(c, assistant, el);
      else await toolLoop(c, assistant, el);
    } catch (e) {
      if (e.name !== 'AbortError') assistant.error = e.message || String(e);
    } finally {
      if (!assistant.error && !assistant.content && !assistant.reasoning)
        assistant.error = L().emptyResponse;
      busy = false; $('#send').disabled = loading; $('#stop').disabled = true; ctrl = null;
      hwAutoEnd();
      if (el) el.classList.remove('streaming');
      updateTurn(el, assistant);
      $('#hint').textContent = '';
      c.updated = Date.now();
      saveChats(); renderList();
    }
  }

  function retryAssistant(el) {
    if (busy || loading) return;
    const c = current();
    if (!c || !c.msgs.length) return;
    const assistant = c.msgs[c.msgs.length - 1];
    if (!assistant || assistant.role !== 'assistant') return;
    assistant.content = '';
    assistant.reasoning = '';
    assistant.error = '';
    delete assistant.metrics;
    delete assistant.metricsAgg;
    updateTurn(el, assistant);
    busy = true; $('#send').disabled = true; $('#stop').disabled = false;
    hwAutoStart();
    if (el) el.classList.add('streaming');
    (async () => {
      await resumeStop();
      ctrl = new AbortController();
      try {
        if (settings.raw) await streamOnce(c, assistant, el);
        else await toolLoop(c, assistant, el);
      } catch (e) {
        if (e.name !== 'AbortError') assistant.error = e.message || String(e);
      } finally {
        if (!assistant.error && !assistant.content && !assistant.reasoning)
          assistant.error = L().emptyResponse;
        busy = false; $('#send').disabled = loading; $('#stop').disabled = true; ctrl = null;
        hwAutoEnd();
        if (el) el.classList.remove('streaming');
        updateTurn(el, assistant);
        c.updated = Date.now();
        saveChats(); renderList();
      }
    })();
  }

  /* ---------------------------------------------------------------- settings */
  function updateMaxtokHint() {
    const h = $('#maxtokHint'), inp = $('#maxtok');
    if (!h || !inp) return;
    const want = Number(inp.value);
    const serverCtx = ctxLimit || settings.ctx || 0;
    const over = Number.isFinite(want) && serverCtx > 0 && want > serverCtx;
    h.hidden = !over;
    if (over) h.textContent = L().maxtokGtCtx + ' (' + want + ' > ' + serverCtx + ')';
  }
  const _maxtokEl = $('#maxtok');
  if (_maxtokEl) _maxtokEl.addEventListener('input', updateMaxtokHint);
  function openSettings() {
    $('#temp').value = settings.temp;
    $('#topk').value = settings.topk;
    $('#topp').value = settings.topp;
    $('#presence').value = settings.presence;
    $('#frequency').value = settings.frequency;
    $('#repetition').value = settings.repetition;
    $('#reasonBudget').value = settings.reasonBudget;
    $('#maxtok').value = settings.maxtok;
    updateMaxtokHint();
    // The switch is labelled "Reasoning": checked = thinking ON.
    $('#nothink').checked = !settings.nothink;
    $('#samplingAuto').checked = settings.samplingAuto !== false;
    syncSamplingInputs();
    $('#raw').checked = !!settings.raw;
    const tl = settings.tools || {};
    $('#toolFetch').checked = !!tl.fetch;
    $('#toolSearch').checked = !!tl.search;
    $('#toolTime').checked = !!tl.time;
    if ($('#searchEngine')) $('#searchEngine').value = ['ddg', 'mojeek', 'searxng', 'custom'].includes(settings.searchEngine) ? settings.searchEngine : 'ddg';
    if ($('#searxngUrl')) $('#searxngUrl').value = settings.searxngUrl || '';
    if ($('#searchCustomUrl')) $('#searchCustomUrl').value = settings.searchCustomUrl || '';
    syncSearchEngineFields();
    if ($('#toolScreenshot')) $('#toolScreenshot').checked = settings.screenshot === true;
    $('#anim').checked = settings.anim !== false;
    document.body.classList.toggle('no-anim', settings.anim === false);
    applyTheme();
    $('#modal').classList.add('open');
  }
  function syncSearchEngineFields() {
    // Each engine's URL field only matters for that engine: show it on demand.
    const v = $('#searchEngine') ? $('#searchEngine').value : 'ddg';
    if ($('#searxngUrlRow')) $('#searxngUrlRow').hidden = v !== 'searxng';
    if ($('#searchCustomUrlRow')) $('#searchCustomUrlRow').hidden = v !== 'custom';
  }
  if ($('#searchEngine')) $('#searchEngine').onchange = syncSearchEngineFields;
  $('#settings').onclick = openSettings;
  $('#closeSettings').onclick = () => $('#modal').classList.remove('open');
  $('#modal').onclick = (e) => { if (e.target.id === 'modal') $('#modal').classList.remove('open'); };
  $('#saveSettings').onclick = () => {
    settings = {
      api: settings.api,
      temp: +$('#temp').value, topk: +$('#topk').value,
      topp: +$('#topp').value, maxtok: Math.min(100000, Math.max(1, +$('#maxtok').value || 50000)),
      presence: readNum('presence', 0, -2, 2),
      frequency: readNum('frequency', 0, -2, 2),
      repetition: readNum('repetition', 1.0, 0.5, 3.0),
      reasonBudget: Math.max(0, Math.min(1000000, Math.round(readNum('reasonBudget', 0, 0, 1000000)))),
      nothink: !$('#nothink').checked, samplingAuto: $('#samplingAuto').checked,
      raw: $('#raw').checked,
      lang: settings.lang,
      anim: $('#anim').checked,
      theme: settings.theme || 'light',
      ctx: settings.ctx,
      weightsRam: settings.weightsRam,
      modelsDir: settings.modelsDir || '',
      searchEngine: ($('#searchEngine') && ['ddg', 'mojeek', 'searxng', 'custom'].includes($('#searchEngine').value)) ? $('#searchEngine').value : 'ddg',
      searxngUrl: $('#searxngUrl') ? $('#searxngUrl').value.trim() : (settings.searxngUrl || ''),
      searchCustomUrl: $('#searchCustomUrl') ? $('#searchCustomUrl').value.trim() : (settings.searchCustomUrl || ''),
      screenshot: $('#toolScreenshot') ? $('#toolScreenshot').checked : settings.screenshot === true,
      tools: { on: settings.tools ? settings.tools.on !== false : true, fetch: $('#toolFetch').checked, search: $('#toolSearch').checked, time: $('#toolTime').checked, files: settings.tools ? settings.tools.files !== false : true }
    };
    document.body.classList.toggle('no-anim', settings.anim === false);
    applyTheme();
    const rkey = modelPath || modelId;
    if (rkey) {
      reasonPrefs[rkey] = !settings.nothink;
      try { localStorage.setItem(LS_REASON, JSON.stringify(reasonPrefs)); } catch {}
    }
    saveSettings();
    $('#modal').classList.remove('open');
    applyI18n(); syncToolsToggle(); loadModels(); pollMetrics();
  };
  $('#samplingAuto').onchange = syncSamplingInputs;
  $('#resetSettings').onclick = () => {
    settings = { ...DEFAULTS, lang: settings.lang }; saveSettings(); applyTheme(); openSettings(); loadModels();
  };
  document.querySelectorAll('#lang [data-lang]').forEach(b => {
    b.onclick = () => {
      const langBox = $('#lang');
      if (langBox) langBox.classList.remove('open');
      const langToggleBtn = $('#langToggle');
      if (langToggleBtn) langToggleBtn.setAttribute('aria-expanded', 'false');
      if (settings.lang === b.dataset.lang) return;
      settings.lang = b.dataset.lang;
      saveSettings(); applyI18n(); renderList(); renderChat();
      if ($('#modelsModal').classList.contains('open')) { renderModels(); syncConn(); }
      updateLoadBanner(loadInfo);
    };
  });
  const langToggle = $('#langToggle');
  if (langToggle) {
    langToggle.onclick = (e) => {
      e.stopPropagation();
      const box = $('#lang');
      if (!box) return;
      const open = box.classList.toggle('open');
      langToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    };
  }
  document.addEventListener('click', (e) => {
    const box = $('#lang');
    if (box && !box.contains(e.target)) {
      box.classList.remove('open');
      const t = $('#langToggle');
      if (t) t.setAttribute('aria-expanded', 'false');
    }
  });

  /* ---------------------------------------------------------------- models UI */
  $('#modelsBtn').onclick = openModels;
  $('#modelName').onclick = openModels;
  $('#sideModel').onclick = openModels;
  async function pickModelFile() {
    if (loading) return;
    const btn = $('#pickedModel');
    if (btn) btn.disabled = true;
    try {
      const r = await fetch(settings.api + '/api/pick-model', { method: 'POST' });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || !j.ok) {
        const msg = j.error || ('HTTP ' + r.status);
        if (!/cancel/i.test(msg)) toast(L().pickFailed + ' ' + msg, true);
        return;
      }
      if (j.path) await selectModel(j.path);
    } catch (e) {
      toast(location.protocol === 'file:' ? L().needServedUi
                                           : L().pickFailed + ' ' + e.message, true);
    } finally {
      if (btn) btn.disabled = false;
    }
  }
  $('#pickedModel').onclick = pickModelFile;
  // The plus next to the chip adds another model profile (same file picker).
  const pmAddBtn = $('#pmAdd');
  if (pmAddBtn) pmAddBtn.onclick = (e) => { e.stopPropagation(); pickModelFile(); };
  // The whole tile opens the picker; the gear (and its panel) must not.
  const pmCard = $('#pickedModel');
  if (pmCard) pmCard.addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target === pmCard) { e.preventDefault(); pmCard.click(); }
  });
  const SPECIAL_INPUT = { draft: 'pmDraft', mmproj: 'pmMmproj', ple: 'pmPle' };
  function setSpecial(kind, val, fromInput) {
    const changed = specialPaths[kind] !== val;
    specialPaths[kind] = val;
    const inp = $('#' + SPECIAL_INPUT[kind]);
    if (inp && !fromInput) inp.value = val;
    renderPickedModel();
    if (changed) {
      saveModelProfile(pickedPath);
      markPending(); // the Apply row must appear for a pending change
    }
  }
  const pmGear = $('#pmGear');
  function setSpecialOpen(open) {
    const panel = $('#pmSpecial');
    if (!panel) return;
    panel.classList.toggle('open', open);
    if (pmGear) pmGear.setAttribute('aria-expanded', open ? 'true' : 'false');
  }
  if (pmGear) pmGear.onclick = (e) => {
    e.stopPropagation();
    const panel = $('#pmSpecial');
    if (!panel) return;
    const open = !panel.classList.contains('open');
    if (open) closeHistory();
    setSpecialOpen(open);
  };
  document.querySelectorAll('#pmSpecial [data-pick]').forEach(btn => {
    btn.onclick = async (e) => {
      e.stopPropagation();
      const kind = btn.dataset.pick;
      const titles = { draft: 'Open DSpark / drafter GGUF', mmproj: 'Open vision projector (mmproj)', ple: 'Open n-gram / PLE shard' };
      try {
        const r = await fetch(settings.api + '/api/pick-model', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title: titles[kind] || 'Open GGUF', filter: '*.gguf' })
        });
        const j = await r.json().catch(() => ({}));
        if (!r.ok || !j.ok) {
          if (!/cancel/i.test(j.error || '')) toast(L().pickFailed + ' ' + (j.error || ('HTTP ' + r.status)), true);
          return;
        }
        setSpecial(kind, j.path || '');
      } catch (err) {
        toast(L().pickFailed + ' ' + err.message, true);
      }
    };
  });
  Object.keys(SPECIAL_INPUT).forEach(kind => {
    const inp = $('#' + SPECIAL_INPUT[kind]);
    if (inp) inp.oninput = () => setSpecial(kind, inp.value.trim(), true);
  });
  $('#toggleAdvanced').onclick = () => {
    const adv = $('#modelsAdvanced');
    adv.hidden = !adv.hidden;
    if (!adv.hidden) fetchModels(($('#modelsDir').value || '').trim());
  };
  $('#closeModels').onclick = () => { $('#modelsModal').classList.remove('open'); closeHistory(); };
  $('#modelsModal').onclick = (e) => { if (e.target.id === 'modelsModal') $('#modelsModal').classList.remove('open'); };
  const openSched = () => { const m = $('#schedModal'); if (m) m.classList.add('open'); };
  if ($('#openSched')) $('#openSched').onclick = openSched;
  if ($('#railSched')) $('#railSched').onclick = openSched;
  if ($('#closeSched')) $('#closeSched').onclick = () => $('#schedModal').classList.remove('open');
  if ($('#schedModal')) $('#schedModal').onclick = (e) => { if (e.target.id === 'schedModal') $('#schedModal').classList.remove('open'); };
  $('#scanModels').onclick = () => {
    const d = ($('#modelsDir').value || '').trim();
    settings.modelsDir = d; saveSettings();
    fetchModels(d);
  };
  $('#modelsDir').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); $('#scanModels').click(); }
  });
  $('#refreshModels').onclick = () => fetchModels(($('#modelsDir').value || '').trim());

  // One Apply for every choice in this dialog: selecting a model, a shard, a
  // draft, context/weights or a folder entry never loads by itself.
  function pendingModelPath() {
    if (pickedPath) return pickedPath;
    if (selectedPath) return selectedPath;
    return modelPath || lastLoadPath || '';
  }
  function updateModelsApply() {
    const row = $('#modelsApplyRow'), btn = $('#modelsApply'), lab = $('#modelsPending');
    if (!row || !btn) return;
    const path = pendingModelPath();
    const show = pendingDirty && !!path;
    row.hidden = !show;
    btn.disabled = loading || !show;
    // A freshly launched app has nothing loaded yet: the same button then
    // reads "Load" instead of "Apply".
    btn.textContent = modelPath ? L().apply : L().loadBtn;
    if (lab) lab.textContent = show ? path.split(/[\\/]/).pop() : '';
  }
  function markPending() { pendingDirty = true; updateModelsApply(); }
  const modelsApply = $('#modelsApply');
  if (modelsApply) {
    modelsApply.onclick = async () => {
      if (loading) return;
      const path = pendingModelPath();
      if (!path) { toast(L().pathRequired, true); return; }
      const wantCtx = ctxSlider ? +ctxSlider.value : (ctxLimit || settings.ctx);
      const wantWeights = weightsSlider ? +weightsSlider.value : settings.weightsRam;
      modelsApply.disabled = true;
      if (companions.path !== path) await discoverCompanions(path);
      const ok = await startLoad(path, wantCtx, wantWeights);
      if (ok) { ctxLimit = wantCtx; pendingDirty = false; }
      updateModelsApply();
    };
  }
  /* ---------------------------------------------------------- model picking */
  function pathDir(p) {
    const s = String(p || '').trim();
    if (!s) return '';
    if (/^[A-Za-z]:[\\/]?$/.test(s)) return s;
    if (/[\\/]$/.test(s)) return s.replace(/[\\/]+$/, '');
    const m = /^(.*)[\\/][^\\/]*$/.exec(s);
    return m ? m[1] : '';
  }
  function pickedName(p) { return String(p || '').split(/[\\/]/).pop(); }
  function renderPickedModel() {
    const card = $('#pickedModel');
    if (!card) return;
    const name = $('#pickedModelName'), meta = $('#pickedModelMeta');
    if (!pickedPath) {
      if (name) name.textContent = L().openModelFile;
      if (meta) meta.textContent = '';
      return;
    }
    if (name) name.textContent = pickedName(pickedPath);
    const parts = [];
    const dir = pathDir(pickedPath);
    if (dir) parts.push(dir);
    if (companions.path === pickedPath) {
      const ple = specialPaths.ple || companions.ple;
      const draft = specialPaths.draft || companions.draft;
      if (ple) parts.push('ngram: ' + pickedName(ple) + (specialPaths.ple ? ' (custom)' : ''));
      if (draft) parts.push('draft: ' + pickedName(draft) + (specialPaths.draft ? ' (custom)' : ''));
    }
    if (specialPaths.mmproj) parts.push('mmproj: ' + pickedName(specialPaths.mmproj));
    // one file per line: the folder, then every companion the loader will use
    if (meta) meta.textContent = parts.join('\n');
  }
  // ---- opened-model history: a dropdown under the picked-model card ----
  function saveHistory() {
    try { localStorage.setItem(LS_HISTORY, JSON.stringify(modelHistory)); } catch {}
  }
  function pushHistory(p) {
    if (!p) return;
    modelHistory = [p].concat(modelHistory.filter(x => x !== p)).slice(0, HISTORY_MAX);
    saveHistory();
    renderHistory();
  }
  function closeHistory() {
    const m = $('#pmHistoryMenu');
    if (m) m.classList.remove('open');
    const b = $('#pmHistory');
    if (b) b.setAttribute('aria-expanded', 'false');
  }
  function clearPicked() {
    pickedPath = '';
    selectedPath = '';
    companions = { path: '', ple: '', draft: '' };
    specialPaths = { draft: '', mmproj: '', ple: '' };
    Object.values(SPECIAL_INPUT).forEach(id => { const el = $('#' + id); if (el) el.value = ''; });
    renderPickedModel();
    closeHistory();
    updateModelsApply();
  }
  const PM_CHIP_SVG = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2.5"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/><path d="M9 2.5V6M15 2.5V6M9 18v3.5M15 18v3.5M2.5 9H6M2.5 15H6M18 9h3.5M18 15h3.5"/></svg>';
  function removeHistory(p) {
    modelHistory = modelHistory.filter(x => x !== p);
    saveHistory();
    deleteModelProfile(p);
    renderHistory();
  }
  function renderHistory() {
    const menu = $('#pmHistoryMenu');
    if (!menu) return;
    menu.innerHTML = '';
    const none = document.createElement('button');
    none.type = 'button';
    none.className = 'pm-hist-item pm-hist-none' + (pickedPath ? '' : ' active');
    none.textContent = L().historyNone;
    none.onclick = (e) => { e.stopPropagation(); clearPicked(); };
    menu.appendChild(none);
    if (!modelHistory.length) {
      const empty = document.createElement('div');
      empty.className = 'pm-hist-empty';
      empty.textContent = L().historyEmpty;
      menu.appendChild(empty);
      return;
    }
    for (const p of modelHistory) {
      const rowEl = document.createElement('div');
      rowEl.className = 'pm-hist-row';
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'pm-hist-item' + (p === pickedPath ? ' active' : '');
      b.title = p;
      b.innerHTML = '<span class="pm-icon" aria-hidden="true">' + PM_CHIP_SVG + '</span>' +
        '<span class="pm-main"><span class="pm-name"></span><span class="pm-meta"></span></span>';
      b.querySelector('.pm-name').textContent = pickedName(p);
      b.querySelector('.pm-meta').textContent = pathDir(p);
      b.onclick = (e) => { e.stopPropagation(); closeHistory(); selectModel(p); };
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'pm-hist-del';
      del.title = L().historyRemove;
      del.setAttribute('aria-label', L().historyRemove);
      del.innerHTML = '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 4.5h11M6 4.5V3h4v1.5M4 4.5l.7 9h6.6l.7-9M6.6 7v4M9.4 7v4"/></svg>';
      del.onclick = (e) => { e.stopPropagation(); removeHistory(p); };
      rowEl.append(b, del);
      menu.appendChild(rowEl);
    }
  }
  const pmHistoryBtn = $('#pmHistory');
  const pmMenu = $('#pmHistoryMenu');
  if (pmMenu) pmMenu.onclick = (e) => e.stopPropagation(); // never open the file picker
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') { closeHistory(); setSpecialOpen(false); } });
  if (pmHistoryBtn) pmHistoryBtn.onclick = (e) => {
    e.stopPropagation();
    const m = $('#pmHistoryMenu');
    if (!m) return;
    const open = !m.classList.contains('open');
    if (open) { setSpecialOpen(false); renderHistory(); }
    m.classList.toggle('open', open);
    pmHistoryBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  };
  document.addEventListener('click', (e) => {
    const m = $('#pmHistoryMenu');
    if (!m || !m.classList.contains('open')) return;
    if (!m.contains(e.target) && !e.target.closest('#pmHistory')) closeHistory();
  });
  // Everything the model needs is expected next to it: scan the folder and
  // take the n-gram/PLE shard and the draft model automatically.
  async function discoverCompanions(p) {
    companions = { path: p, ple: '', draft: '' };
    const dir = pathDir(p);
    if (!dir) { renderPickedModel(); return; }
    try {
      const r = await fetch(settings.api + '/api/browse?path=' + encodeURIComponent(dir), { cache: 'no-store' });
      const j = await r.json().catch(() => ({}));
      const files = (j.files || []).filter(f => f !== p);
      const base = (f) => f.split(/[\\/]/).pop();
      const ple = files.find(f => /\.(gguf|gguf_file)$/i.test(f) &&
        /(engram|ngram|(^|[^a-z])ple([^a-z]|$))/i.test(base(f))) || '';
      const draft = files.find(f => /\.gguf$/i.test(f) && /(draft|dspark)/i.test(base(f))) || '';
      if (pickedPath === p) companions = { path: p, ple, draft };
    } catch {}
    renderPickedModel();
  }
  function applyModelProfile(p) {
    const prof = getModelProfile(p);
    specialPaths = prof ? { ...prof.special } : { draft: '', mmproj: '', ple: '' };
    Object.keys(SPECIAL_INPUT).forEach(kind => {
      const el = $('#' + SPECIAL_INPUT[kind]);
      if (el) el.value = specialPaths[kind] || '';
    });
    const ctx = (prof && prof.ctx) ? prof.ctx : settings.ctx;
    const weightsRam = (prof && prof.weightsRam) ? prof.weightsRam : settings.weightsRam;
    syncCtxSlider(ctx);
    syncWeightsSlider(weightsRam);
    if (prof) {
      if (prof.ctx) settings.ctx = prof.ctx;
      if (prof.weightsRam) settings.weightsRam = prof.weightsRam;
      saveSettings();
    }
    renderPickedModel();
  }
  function selectModel(p) {
    if (!p) return Promise.resolve();
    pickedPath = p;
    selectedPath = p;
    applyModelProfile(p);
    markPending();
    return discoverCompanions(p);
  }
  function restorePaths() {
    // Nothing is preselected at startup: the last used model waits in the
    // history dropdown until the user picks it and presses Load.
    renderPickedModel();
  }

  document.addEventListener('click', async (e) => {
    const b = e.target.closest('.copy');
    if (!b) return;
    const input = document.getElementById(b.dataset.copy || '');
    if (!input) return;
    const text = ('value' in input) ? input.value : input.textContent;
    try { await navigator.clipboard.writeText(text); }
    catch {
      if (input.select) input.select();
      else {
        const range = document.createRange();
        range.selectNodeContents(input);
        const sel = window.getSelection();
        sel.removeAllRanges(); sel.addRange(range);
      }
      try { document.execCommand('copy'); } catch {}
    }
    const old = b.textContent;
    b.textContent = L().copied;
    setTimeout(() => { b.textContent = old; }, 1200);
  });

  const apiChipEl = $('#apiChip');
  if (apiChipEl) apiChipEl.onclick = async () => {
    const url = apiChipEl.dataset.url || '';
    if (!url) return;
    try { await navigator.clipboard.writeText(url); }
    catch {
      const ta = document.createElement('textarea');
      ta.value = url; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); } catch {}
      ta.remove();
    }
    toast(L().copied + ': ' + url);
  };

  /* ---------------------------------------------------------------- misc */
  function autoGrow() {
    const t = $('#input');
    t.style.height = 'auto';
    t.style.height = Math.min(220, t.scrollHeight) + 'px';
  }
  $('#input').addEventListener('input', autoGrow);
  $('#input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
  });
  $('#send').onclick = send;
  $('#newchat').onclick = newChat;
  $('#chatSearch').addEventListener('input', (e) => {
    chatQuery = e.target.value || '';
    renderList();
  });
  $('#chatSearch').addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.target.value = '';
      chatQuery = '';
      renderList();
    }
  });
  $('#stop').onclick = () => {
    fetch(settings.api + '/api/stop', { method: 'POST' }).catch(() => {});
    if (ctrl) ctrl.abort();
  };
  $('#menu').onclick = () => document.querySelector('.side').classList.toggle('open');

  /* sidebar collapse to a slim rail */
  const sideEl = document.querySelector('.side');
  const SIDE_KEY = 'aultrai_side_collapsed_v1';
  function setSideCollapsed(on) {
    sideEl.classList.toggle('collapsed', on);
    const t = $('#sideToggle');
    if (t) {
      t.title = on ? 'Rozbaliť panel' : 'Zbaliť panel';
      t.setAttribute('aria-expanded', on ? 'false' : 'true');
    }
    try { localStorage.setItem(SIDE_KEY, on ? '1' : '0'); } catch {}
  }
  try { if (localStorage.getItem(SIDE_KEY) === '1') sideEl.classList.add('collapsed'); } catch {}
  $('#sideToggle').onclick = () => setSideCollapsed(!sideEl.classList.contains('collapsed'));
  $('#railNew').onclick = () => $('#newchat').click();
  $('#railSearch').onclick = () => {
    setSideCollapsed(false);
    setTimeout(() => $('#chatSearch').focus(), 60);
  };
  $('#railApi').onclick = () => $('#apiChip').click();
  $('#railSettings').onclick = () => $('#settings').click();

  /* ---------------- HW X-Ray pane ---------------- */
  // Hidden in this version: the top-bar button, auto-open on generation and
  // persisted open state are all disabled. Flip HW_ENABLED to restore.
  const HW_ENABLED = false;
  // The inspector is a standalone page served from web/. It runs its demo
  // (simulation) mode by default; its own LIVE button can poll /metrics.
  // Preference: 'auto' (open only while generating) | 'open' | 'closed'.
  const HW_KEY = 'aultrai_hw_pref_v1', HW_H_KEY = 'aultrai_hw_h_v1', HW_DEV_KEY = 'aultrai_hw_device_v1';
  let hwPref = 'auto';
  try { hwPref = localStorage.getItem(HW_KEY) || 'auto'; } catch {}
  if (!['auto', 'open', 'closed'].includes(hwPref)) hwPref = 'auto';
  let hwAutoOpened = false;
  function hwDevice() {
    const el = $('#hwDevice');
    if (el && el.value) return el.value;
    try { return localStorage.getItem(HW_DEV_KEY) || 'um790_pro'; } catch { return 'um790_pro'; }
  }
  function hwInspectorUrl() {
    const base = String(settings.api || location.origin || '').replace(/\/+$/, '');
    return base + '/aultrai_3d_silicon_hardware_x_ray_inspector.html?live=1&hw=' +
      encodeURIComponent(hwDevice()) + '&metrics=' + encodeURIComponent(base + '/metrics');
  }
  function hwEnsureSrc(force) {
    const f = $('#hwFrame');
    if (!f) return;
    if (force || !f.getAttribute('src')) f.src = hwInspectorUrl();
  }
  function hwSetOpen(open, opts) {
    const pane = $('#hwPane'), splitter = $('#hwSplitter'), btn = $('#hwBtn');
    if (!pane) return;
    if (open) {
      hwEnsureSrc();
      pane.hidden = false;
      try { const h = Number(localStorage.getItem(HW_H_KEY) || 0); if (h > 0) pane.style.height = h + 'px'; } catch {}
    } else {
      pane.hidden = true;
    }
    if (splitter) splitter.hidden = !open;
    if (btn) btn.setAttribute('aria-pressed', open ? 'true' : 'false');
    if (opts && opts.persist) {
      hwPref = open ? 'open' : 'closed';
      try { localStorage.setItem(HW_KEY, hwPref); } catch {}
    }
    if (opts && opts.auto) hwAutoOpened = open;
  }
  function hwAutoStart() {
    if (!HW_ENABLED || hwPref !== 'auto') return;
    const pane = $('#hwPane');
    if (pane && pane.hidden) { hwSetOpen(true); hwAutoOpened = true; }
  }
  function hwAutoEnd() {
    if (hwPref === 'auto' && hwAutoOpened) { hwSetOpen(false); hwAutoOpened = false; }
  }
  const hwBtn = $('#hwBtn');
  if (hwBtn) {
    hwBtn.hidden = !HW_ENABLED;
    hwBtn.style.display = HW_ENABLED ? '' : 'none';
    if (HW_ENABLED) hwBtn.onclick = () => {
      const pane = $('#hwPane');
      hwSetOpen(!pane || pane.hidden, { persist: true });
    };
  }
  const hwClose = $('#hwClose');
  if (hwClose) hwClose.onclick = () => hwSetOpen(false, { persist: true });
  const hwReload = $('#hwReload');
  if (hwReload) hwReload.onclick = () => hwEnsureSrc(true);
  const hwDeviceSel = $('#hwDevice');
  if (hwDeviceSel) {
    try { const d = localStorage.getItem(HW_DEV_KEY); if (d) hwDeviceSel.value = d; } catch {}
    hwDeviceSel.onchange = () => {
      try { localStorage.setItem(HW_DEV_KEY, hwDeviceSel.value); } catch {}
      hwEnsureSrc(true); // reload the inspector with the chosen device
    };
  }
  const hwSplitter = $('#hwSplitter');
  if (hwSplitter) {
    let hwDrag = false, hwY = 0, hwH = 0;
    hwSplitter.addEventListener('pointerdown', (e) => {
      const pane = $('#hwPane');
      if (!pane || pane.hidden) return;
      hwDrag = true; hwY = e.clientY; hwH = pane.getBoundingClientRect().height;
      hwSplitter.classList.add('drag'); hwSplitter.setPointerCapture(e.pointerId);
      document.body.classList.add('hw-resizing');
    });
    hwSplitter.addEventListener('pointermove', (e) => {
      if (!hwDrag) return;
      const pane = $('#hwPane');
      const max = Math.max(120, $('#chat') ? $('#chat').getBoundingClientRect().height + hwH - 160 : hwH + 400);
      const h = Math.max(120, Math.min(max, hwH + e.clientY - hwY));
      pane.style.height = h + 'px';
    });
    const hwEnd = () => {
      if (!hwDrag) return;
      hwDrag = false; hwSplitter.classList.remove('drag');
      document.body.classList.remove('hw-resizing');
      const pane = $('#hwPane');
      try { if (pane) localStorage.setItem(HW_H_KEY, String(Math.round(pane.getBoundingClientRect().height))); } catch {}
    };
    hwSplitter.addEventListener('pointerup', hwEnd);
    hwSplitter.addEventListener('pointercancel', hwEnd);
  }
  if (HW_ENABLED && hwPref === 'open') hwSetOpen(true);

  /* boot */
  // Small surface for the optional panels (schedules.js, loaded after this).
  window.AulApp = {
    $: $,
    toast: toast,
    apiRoot: () => (settings.api || '').replace(/\/+$/, ''),
    lang: () => settings.lang
  };
  if (!chats.length) {
    renderList(); renderChat();
    // If the server already has saved conversations, restore them before
    // creating the first empty chat.
    mergeServerChats().then(() => {
      if (!chats.length) newChat();
      else { renderList(); renderChat(); }
    });
  } else {
    renderList(); renderChat();
    mergeServerChats();
  }
  applyI18n();
  restorePaths();
  document.body.classList.toggle('no-anim', settings.anim === false);
  applyTheme();
  if (location.protocol === 'file:') detectStaticServer().then(loadModels);
  else loadModels();
  pollMetrics(); setInterval(pollMetrics, 2500);
  setInterval(loadModels, 5000);
  if (qs.get('models') === '1') setTimeout(openModels, 400);
})();
