    // ---------- Think Toggle Sync ----------
    let thinkingModelName = '';
    let autoThinkOverride = null;
    function currentThinkingMode() {
      if (selectedModel === 'auto') {
        return availableModels.some(m => m.details?.capabilities?.thinking) ? 'switchable' : 'unsupported';
      }
      const model = availableModels.find(m => m.name === selectedModel);
      return model?.details?.thinking_mode
        || (model?.details?.capabilities?.thinking ? 'switchable' : 'unsupported');
    }
    function setThink(val) {
      const mode = currentThinkingMode();
      thinkEnabled = mode === 'always' || (mode === 'switchable' && !!val);
      const apply = (el, active) => {
        if (active) {
          el.classList.add('bg-primary/15', 'border-primary/40', 'text-primary');
          el.classList.remove('bg-surface-container-low/80', 'bg-surface-container-low', 'border-outline-variant/60', 'text-on-surface-variant');
        } else {
          el.classList.remove('bg-primary/15', 'border-primary/40', 'text-primary');
          el.classList.add('bg-surface-container-low', 'border-outline-variant/60', 'text-on-surface-variant');
        }
      };
      apply(composerThinkBtn, thinkEnabled);
      composerThinkBtn.setAttribute('aria-pressed', String(thinkEnabled));
      composerThinkBtn.setAttribute('aria-disabled', String(mode !== 'switchable'));
      composerThinkBtn.title = mode === 'always'
        ? 'Este modelo usa raciocínio por padrão.'
        : mode === 'unsupported'
          ? 'Este modelo não suporta Thinking no TensX.'
          : selectedModel === 'auto' && autoThinkOverride === null
            ? 'Automático escolhe o raciocínio conforme a tarefa.'
            : 'Alternar raciocínio interno';
      composerThinkBtn.classList.toggle('capability-unavailable', mode === 'unsupported');
    }
    composerThinkBtn.addEventListener('click', () => {
      const mode = currentThinkingMode();
      if (mode !== 'switchable') {
        showToast(mode === 'always'
          ? 'Este modelo Reasoning usa raciocínio por padrão.'
          : 'Este modelo não suporta Thinking no TensX. Escolha um modelo com raciocínio.');
        return;
      }
      if (selectedModel === 'auto') autoThinkOverride = !thinkEnabled;
      setThink(!thinkEnabled);
    });

    // ---------- Web Search Toggle Sync ----------
    function setWebSearch(val, notify = false) {
      webSearchEnabled = !!val;
      try { localStorage.setItem(WEB_SEARCH_KEY, webSearchEnabled ? '1' : '0'); } catch {}
      if (!composerWebBtn) return;
      composerWebBtn.setAttribute('aria-pressed', String(webSearchEnabled));
      if (webSearchEnabled) {
        composerWebBtn.classList.add('bg-primary/15', 'border-primary/40', 'text-primary');
        composerWebBtn.classList.remove('bg-surface-container-low/80', 'bg-surface-container-low', 'border-outline-variant/60', 'text-on-surface-variant');
      } else {
        composerWebBtn.classList.remove('bg-primary/15', 'border-primary/40', 'text-primary');
        composerWebBtn.classList.add('bg-surface-container-low', 'border-outline-variant/60', 'text-on-surface-variant');
      }
      if (notify && typeof showToast === 'function') {
        showToast(webSearchEnabled ? 'Acesso à internet ativado no Chat.' : 'Acesso à internet desativado no Chat.');
      }
    }
    if (composerWebBtn) {
      setWebSearch(webSearchEnabled, false);
      composerWebBtn.addEventListener('click', () => setWebSearch(!webSearchEnabled, true));
    }

    // ---------- Sidebar (Desktop Collapse + Mobile Drawer) & Right Drawer ----------
    const mobileMenuBtn = document.getElementById('mobile-menu-btn');
    const mobileSidebarBackdrop = document.getElementById('mobile-sidebar-backdrop');
    const isMobileView = () => window.innerWidth < 768;

    function openMobileSidebar() {
      sidebar.classList.remove('hidden');
      sidebar.classList.add('flex');
      if (mobileSidebarBackdrop) mobileSidebarBackdrop.classList.remove('hidden');
    }
    function closeMobileSidebar() {
      if (!isMobileView()) return;
      sidebar.classList.add('hidden');
      sidebar.classList.remove('flex');
      if (mobileSidebarBackdrop) mobileSidebarBackdrop.classList.add('hidden');
    }

    if (mobileMenuBtn) {
      mobileMenuBtn.addEventListener('click', openMobileSidebar);
    }
    if (mobileSidebarBackdrop) {
      mobileSidebarBackdrop.addEventListener('click', closeMobileSidebar);
    }

    collapseSidebarBtn.addEventListener('click', () => {
      if (isMobileView()) {
        closeMobileSidebar();
      } else {
        sidebar.classList.add('hidden');
        sidebar.classList.remove('md:flex');
        expandSidebarBtn.classList.remove('hidden');
      }
    });
    expandSidebarBtn.addEventListener('click', () => {
      sidebar.classList.remove('hidden');
      sidebar.classList.add('md:flex');
      expandSidebarBtn.classList.add('hidden');
    });

    // Fecha drawer mobile automaticamente ao clicar em qualquer ação da sidebar
    sidebar.addEventListener('click', (e) => {
      if (!isMobileView()) return;
      if (e.target.closest('button') && !e.target.closest('#collapse-sidebar-btn') && !e.target.closest('.del-conv-btn') && !e.target.closest('.pin-conv-btn') && !e.target.closest('.star-conv-btn') && !e.target.closest('.tag-conv-btn') && !e.target.closest('.conv-filter-pill') && !e.target.closest('#btn-notify-toggle')) {
        closeMobileSidebar();
      }
    });

    function setDrawer(open) {
      if (open) {
        rightDrawer.classList.remove('hidden');
        rightDrawer.classList.add('flex');
        toggleDrawerBtn.classList.add('bg-primary/15', 'border-primary/45', 'text-primary');
        toggleDrawerBtn.classList.remove('bg-surface-container', 'border-outline-variant/75', 'text-on-surface-variant');
        pollTelemetry();
      } else {
        rightDrawer.classList.add('hidden');
        rightDrawer.classList.remove('flex');
        toggleDrawerBtn.classList.remove('bg-primary/15', 'border-primary/45', 'text-primary');
        toggleDrawerBtn.classList.add('bg-surface-container', 'border-outline-variant/75', 'text-on-surface-variant');
      }
    }
    toggleDrawerBtn.addEventListener('click', () => setDrawer(rightDrawer.classList.contains('hidden')));
    closeDrawerBtn.addEventListener('click', () => setDrawer(false));

    // Sliders & Stop Sequences
    tempSlider.addEventListener('input', () => { tempVal.textContent = Number(tempSlider.value).toFixed(1); });
    toppSlider.addEventListener('input', () => { toppVal.textContent = Number(toppSlider.value).toFixed(2); });
    tokensSlider.addEventListener('input', () => { tokensVal.textContent = tokensSlider.value; });

    function renderStopChips() {
      stopChipsWrap.querySelectorAll('.stop-chip').forEach(el => el.remove());
      stopSequences.forEach((s, idx) => {
        const chip = document.createElement('span');
        chip.className = 'stop-chip inline-flex items-center gap-1 px-2 py-0.5 rounded bg-surface-container-high border border-outline-variant/60 font-mono text-[11.5px] text-on-surface';
        chip.innerHTML = `${escHtml(s)} <button type="button" class="text-outline hover:text-error">×</button>`;
        chip.querySelector('button').addEventListener('click', () => {
          stopSequences.splice(idx, 1);
          renderStopChips();
        });
        stopChipsWrap.insertBefore(chip, stopInput);
      });
    }
    stopInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        const v = stopInput.value.trim();
        if (v && !stopSequences.includes(v)) {
          stopSequences.push(v);
          renderStopChips();
        }
        stopInput.value = '';
      }
    });

    // ---------- Model Selector ----------
    let modelLoadSeq = 0;
    async function preloadSelectedModel(modelName) {
      if (!modelName || modelName === 'auto') return;
      const seq = ++modelLoadSeq;
      selectedModelTagEl.textContent = 'Carregando...';
      showToast(`Carregando ${modelName} na GPU...`);
      try {
        const res = await fetch('/api/studio/models/load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: modelName }),
        });
        let data = {};
        try { data = await res.json(); } catch {}
        if (seq !== modelLoadSeq) return;
        if (!res.ok) {
          const errMsg = data.error || `HTTP ${res.status}`;
          showToast(`Falha ao carregar ${modelName}: ${errMsg}`, 6000);
          renderModelSelector();
          pollTelemetry();
          return;
        }
        renderModelSelector();
        pollTelemetry();
        showToast(`Modelo carregado: ${modelName}`);
      } catch (e) {
        if (seq !== modelLoadSeq) return;
        showToast(`Falha ao carregar ${modelName}: ${e.message || e}`, 6000);
        renderModelSelector();
        pollTelemetry();
      }
    }

    async function unloadCurrentModel() {
      ++modelLoadSeq;
      const btn = document.getElementById('unload-model-btn');
      if (btn) btn.disabled = true;
      try {
        const res = await fetch('/api/studio/models/unload', { method: 'POST' });
        let data = {};
        try { data = await res.json(); } catch {}
        if (!res.ok) {
          const errMsg = data.error || `HTTP ${res.status}`;
          showToast(`Falha ao descarregar modelo: ${errMsg}`, 6000);
          return;
        }
        window.tensxModelLoaded = false;
        showToast(data.unloaded
          ? `Modelo ${data.previous_model || ''} descarregado da memória.`.trim()
          : 'Nenhum modelo estava carregado na memória.');
      } catch (e) {
        showToast(`Falha ao descarregar modelo: ${e.message || e}`, 6000);
      } finally {
        if (btn) btn.disabled = false;
        pollTelemetry();
        renderModelSelector();
      }
    }

    const unloadModelBtnEl = document.getElementById('unload-model-btn');
    if (unloadModelBtnEl) {
      unloadModelBtnEl.addEventListener('click', () => unloadCurrentModel());
    }

    function renderModelSelector() {
      const automatic = selectedModel === 'auto';
      const cur = automatic ? { name: 'Automático' } : (availableModels.find(m => m.name === selectedModel) || { name: selectedModel });
      const b = automatic ? { tag: 'Seleção por tarefa', color: 'text-secondary', vision: ensureVisionModelIfNeeded() } : modelBadgeFor(cur);
      if (thinkingModelName !== selectedModel) {
        thinkingModelName = selectedModel;
        autoThinkOverride = null;
        setThink(false);
      } else {
        setThink(thinkEnabled);
      }
      selectedModelNameEl.textContent = cur.name;
      selectedModelTagEl.textContent = b.tag;
      welcomeSubtitle.textContent = automatic ? 'Automático · Seleção conforme a tarefa e os modelos instalados'
        : `${cur.name} · ${b.vision ? 'Multimodal Visão + Texto' : 'Somente Texto'}`;

      const visionCard = document.querySelector('.suggestion-card[data-action="image"]');
      if (visionCard) visionCard.classList.toggle('hidden', !b.vision);
      attachBtn.title = b.vision ? 'Anexar imagem (Visão / OCR)' : 'Modelo atual não suporta imagens';
      attachBtn.classList.toggle('capability-unavailable', !b.vision);
      attachBtn.setAttribute('aria-disabled', String(!b.vision));

      modelDropdown.innerHTML = '';
      const autoBtn = document.createElement('button');
      autoBtn.type = 'button';
      autoBtn.className = `flex items-center justify-between gap-2 w-full px-3 py-2 rounded-lg text-left transition-colors ${automatic ? 'bg-primary/14 text-on-surface' : 'text-on-surface-variant hover:bg-surface-container-high'}`;
      autoBtn.innerHTML = '<span class="inline-flex items-center gap-2 text-[12.5px]"><span class="material-symbols-outlined text-[16px]">auto_awesome</span>Automático</span><span class="text-[11px] text-secondary">Por tarefa</span>';
      autoBtn.title = 'Escolhe um modelo instalado conforme a tarefa e os recursos necessários';
      autoBtn.addEventListener('click', () => {
        setSelectedModel('auto', true);
        renderModelSelector();
        modelDropdown.classList.add('hidden');
      });
      modelDropdown.appendChild(autoBtn);
      availableModels.forEach(m => {
        const mb = modelBadgeFor(m);
        const active = m.name === selectedModel;
        const opt = document.createElement('button');
        opt.type = 'button';
        opt.className = `flex items-center justify-between gap-2 w-full px-3 py-2 rounded-lg text-left transition-colors ${
          active ? 'bg-primary/14 text-on-surface' : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
        }`;
        opt.innerHTML = `
          <span class="font-mono text-[12.5px] truncate">${escHtml(m.name)}</span>
          <span class="inline-flex items-center gap-1 text-[11px] font-medium ${mb.color} shrink-0">
            ${mb.vision ? '<span class="material-symbols-outlined text-[13px]">visibility</span>' : ''}
            ${mb.tag}
          </span>
        `;
        opt.addEventListener('click', () => {
          const prevModel = selectedModel;
          setSelectedModel(m.name, true);
          renderModelSelector();
          modelDropdown.classList.add('hidden');
          if (m.name !== prevModel || (document.getElementById('vram-text')?.textContent || '--') === '--') {
            preloadSelectedModel(m.name);
          }
        });
        modelDropdown.appendChild(opt);
      });

      const sep = document.createElement('div');
      sep.className = 'my-1 border-t border-outline-variant/50';
      modelDropdown.appendChild(sep);
      const unloadOpt = document.createElement('button');
      unloadOpt.type = 'button';
      unloadOpt.className = 'flex items-center justify-between gap-2 w-full px-3 py-2 rounded-lg text-left text-on-surface-variant hover:bg-error/12 hover:text-error transition-colors';
      unloadOpt.innerHTML = `
        <span class="flex items-center gap-2 text-[12.5px] font-medium">
          <span class="material-symbols-outlined text-[16px]">eject</span>
          Descarregar modelo da memória
        </span>
      `;
      unloadOpt.addEventListener('click', () => {
        modelDropdown.classList.add('hidden');
        unloadCurrentModel();
      });
      modelDropdown.appendChild(unloadOpt);
      const manageBtn = document.createElement('button');
      manageBtn.type = 'button';
      manageBtn.className = 'flex items-center justify-between gap-2 w-full px-3 py-2 rounded-lg text-left text-secondary hover:bg-secondary/10 transition-colors';
      manageBtn.innerHTML = `
        <span class="flex items-center gap-2 text-[12.5px] font-medium">
          <span class="material-symbols-outlined text-[16px]">cloud_download</span>
          Baixar / Gerenciar Modelos
        </span>
        <span class="material-symbols-outlined text-[15px]">open_in_new</span>
      `;
      manageBtn.addEventListener('click', () => {
        modelDropdown.classList.add('hidden');
        openModelsModal();
      });
      modelDropdown.appendChild(manageBtn);
    }

    // ---------- Models Manager Modal (Hugging Face Download + Safe Delete) ----------
    const openModelsBtn = document.getElementById('open-models-btn');
    const modelsModal = document.getElementById('models-modal');
    const closeModelsModalBtn = document.getElementById('close-models-modal');
    const refreshModelsBtn = document.getElementById('refresh-models-btn');
    const modelsModalList = document.getElementById('models-modal-list');
    const modelsDirLabel = document.getElementById('models-dir-label');
    const modelsCountLabel = document.getElementById('models-count-label');
    const modelsSearch = document.getElementById('models-search');
    const modelsDlBadge = document.getElementById('models-dl-badge');

    const deleteModelModal = document.getElementById('delete-model-modal');
    const deleteModelSummary = document.getElementById('delete-model-summary');
    const deleteModelActiveWarn = document.getElementById('delete-model-active-warn');
    const deleteModelError = document.getElementById('delete-model-error');
    const cancelDeleteModelBtn = document.getElementById('cancel-delete-model');
    const confirmDeleteModelBtn = document.getElementById('confirm-delete-model');

    let catalogCache = [];
    let currentModelFilter = 'all';
    let pendingDeleteModel = null;
    let dlPollTimer = null;
    const localSourceBtn = document.getElementById('models-search-local');
    const hfSourceBtn = document.getElementById('models-search-hf');
    const hfSubmitBtn = document.getElementById('models-hf-submit');
    const localFilters = document.getElementById('models-local-filters');
    let modelSearchSource = 'local';
    let localSearchText = '';
    let hfSearchText = '';
    let hfRequestVersion = 0;
    let hfResults = [];
    let hfInspection = null;
    let hfJobTimer = null;
    const hfJobs = new Map();

    async function hfRequest(url, options) {
      const res = await fetch(url, options);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    }

    function setModelSearchSource(source) {
      if (source === modelSearchSource) return;
      if (modelSearchSource === 'local') localSearchText = modelsSearch.value;
      else hfSearchText = modelsSearch.value;
      modelSearchSource = source;
      hfRequestVersion++;
      modelsSearch.value = source === 'local' ? localSearchText : hfSearchText;
      modelsSearch.placeholder = source === 'local' ? 'Buscar por nome, família ou uso...' : 'Nome ou ID no Hugging Face';
      localSourceBtn.setAttribute('aria-pressed', String(source === 'local'));
      hfSourceBtn.setAttribute('aria-pressed', String(source === 'hf'));
      hfSubmitBtn.classList.toggle('hidden', source !== 'hf');
      localFilters.hidden = source !== 'local';
      modelsModalList.scrollTop = 0;
      if (source === 'local') renderModelsCatalog();
      else renderHfResults();
    }

    function renderHfResults(message = '') {
      if (modelSearchSource !== 'hf') return;
      modelsCountLabel.textContent = hfResults.length ? `${hfResults.length} resultado(s) no Hugging Face` : '';
      modelsModalList.innerHTML = '';
      if (message || !hfResults.length) {
        const info = document.createElement('p');
        info.className = 'text-on-surface-variant text-[13px] py-6 text-center';
        info.textContent = message || 'Pesquise pelo nome ou ID do repositório no Hugging Face.';
        modelsModalList.appendChild(info);
        return;
      }
      for (const item of hfResults) {
        const card = document.createElement('div');
        card.className = 'hf-result';
        card.innerHTML = `<strong class="font-mono">${escHtml(item.repo_id)}</strong>
          <div>${escHtml(item.model_type || 'Arquitetura não identificada')} · ${item.supported ? 'Candidato compatível' : 'Suporte não confirmado'}</div>
          <div>${Number(item.downloads || 0).toLocaleString('pt-BR')} downloads</div>`;
        const inspect = document.createElement('button');
        inspect.type = 'button';
        inspect.className = 'model-search-source';
        inspect.textContent = 'Verificar compatibilidade';
        inspect.addEventListener('click', () => inspectHfModel(item.repo_id));
        card.appendChild(inspect);
        if (hfInspection?.repo_id === item.repo_id) {
          const d = hfInspection;
          const details = document.createElement('div');
          details.className = 'mt-2';
          details.innerHTML = `<div>Revisão · <span class="font-mono">${escHtml(d.revision || 'desconhecida')}</span></div>
            <div>Tamanho dos arquivos · ${escHtml(fmtSizeLong(d.size_bytes))}</div>
            <div>Espaço em disco estimado · ${escHtml(fmtSizeLong(d.estimated_disk_bytes))}</div>
            <div>Pesos em memória, estimativa · ${escHtml(fmtSizeLong(d.estimated_weight_bytes))}</div>
            <div>Tipos de pesos · ${escHtml((d.dtypes || []).join(', ') || 'Não identificados')}</div>
            <div>Tokenizer · ${d.has_tokenizer ? 'Encontrado' : 'Não confirmado'}</div>
            ${d.quantized ? '<div class="hf-warning">O checkpoint original contém pesos quantizados.</div>' : ''}
            ${d.reason ? `<div class="hf-warning">${escHtml(d.reason)}</div>` : ''}`;
          const existingJob = hfJobs.get(item.repo_id);
          if (d.supported && d.revision && (!existingJob || existingJob.failed)) {
            const install = document.createElement('button');
            install.type = 'button';
            install.className = 'model-search-source';
            install.textContent = 'Confirmar download e instalar';
            install.addEventListener('click', () => installHfModel(d, install));
            details.appendChild(install);
          } else if (!d.supported || !d.revision) {
            const unavailable = document.createElement('p');
            unavailable.className = 'hf-warning';
            unavailable.textContent = 'A instalação está indisponível para este checkpoint.';
            details.appendChild(unavailable);
          }
          card.appendChild(details);
        }
        const job = hfJobs.get(item.repo_id);
        if (job) {
          const progress = document.createElement('div');
          progress.className = 'hf-warning';
          progress.textContent = job.message;
          card.appendChild(progress);
          if (!job.finished) {
            const cancel = document.createElement('button');
            cancel.type = 'button';
            cancel.className = 'model-search-source';
            cancel.textContent = 'Cancelar instalação';
            cancel.addEventListener('click', async () => {
              cancel.disabled = true;
              try {
                await hfRequest('/api/studio/models/downloads/' + encodeURIComponent(job.id) + '/cancel', { method: 'POST' });
                job.message = 'Cancelamento solicitado.';
                renderHfResults();
              } catch (e) {
                cancel.disabled = false;
                showToast('Falha ao cancelar: ' + e.message);
              }
            });
            card.appendChild(cancel);
          }
        }
        modelsModalList.appendChild(card);
      }
    }

    async function searchHfModels() {
      const query = modelsSearch.value.trim();
      hfSearchText = query;
      const version = ++hfRequestVersion;
      hfInspection = null;
      hfResults = [];
      if (!query) return renderHfResults('Informe um nome ou ID para pesquisar.');
      renderHfResults('Pesquisando no Hugging Face...');
      try {
        const data = await hfRequest('/api/studio/models/hf/search?q=' + encodeURIComponent(query));
        if (version !== hfRequestVersion || modelSearchSource !== 'hf') return;
        hfResults = Array.isArray(data) ? data : (data.models || data.results || []);
        renderHfResults(hfResults.length ? '' : 'Nenhum modelo encontrado no Hugging Face.');
      } catch (e) {
        if (version === hfRequestVersion) renderHfResults('Falha na pesquisa: ' + e.message);
      }
    }

    async function inspectHfModel(repoId) {
      const version = ++hfRequestVersion;
      hfInspection = null;
      try {
        const data = await hfRequest('/api/studio/models/hf/inspect?repo_id=' + encodeURIComponent(repoId));
        if (version !== hfRequestVersion || modelSearchSource !== 'hf') return;
        hfInspection = data;
        renderHfResults();
      } catch (e) {
        if (version === hfRequestVersion) showToast('Falha na verificação: ' + e.message);
      }
    }

    async function installHfModel(d, button) {
      button.disabled = true;
      try {
        const job = await hfRequest('/api/studio/models/hf/install', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ repo_id: d.repo_id, revision: d.revision })
        });
        hfJobs.set(d.repo_id, { id: job.id, message: 'Instalação iniciada.' });
        showToast('Instalação iniciada: ' + d.repo_id);
        renderHfResults();
        pollHfJobs();
      } catch (e) {
        button.disabled = false;
        showToast('Falha ao instalar: ' + e.message);
      }
    }

    function pollHfJobs() {
      if (hfJobTimer) return;
      hfJobTimer = setInterval(async () => {
        try {
          const data = await hfRequest('/api/studio/models/downloads');
          let active = false;
          for (const [repoId, job] of hfJobs) {
            if (job.finished) continue;
            const status = data.downloads?.[job.id];
            if (!status) { active = true; continue; }
            const percent = status.bytes_total > 0 ? ' · ' + Math.min(99, Math.round(status.bytes_downloaded / status.bytes_total * 100)) + '%' : '';
            job.message = (status.error || status.message || status.status) + percent
              + (status.current_file ? ' · ' + status.current_file : '');
            if (['done', 'error', 'cancelled', 'canceled'].includes(status.status)) {
              job.finished = true;
              job.failed = status.status !== 'done';
              showToast(repoId + ': ' + (job.message || status.status));
              if (status.status === 'done') { await loadModels(); await fetchCatalogAndRender(); }
            } else active = true;
          }
          renderHfResults();
          if (!active) { clearInterval(hfJobTimer); hfJobTimer = null; }
        } catch {}
      }, 1200);
    }

    function modelMatchesSearch(model, query) {
      const normalize = value => String(value || '').normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
      const terms = normalize(query).trim().split(/\s+/).filter(Boolean);
      const haystack = normalize([
        model.id, model.display_name, model.family, model.params, model.repo_id,
        model.description, ...(model.use_cases || [])
      ].join(' '));
      return terms.every(term => haystack.includes(term));
    }

    function fmtSizeLong(bytes) {
      if (!bytes || bytes <= 0) return 'Tamanho sob consulta';
      if (bytes >= 1024 ** 3) return `${(bytes / (1024 ** 3)).toFixed(2)} GiB`;
      if (bytes >= 1024 ** 2) return `${(bytes / (1024 ** 2)).toFixed(1)} MiB`;
      return `${(bytes / 1024).toFixed(1)} KiB`;
    }

    function fmtSpeed(bps) {
      if (!bps || bps <= 0) return '';
      if (bps >= 1024 * 1024) return `${(bps / (1024 * 1024)).toFixed(1)} MB/s`;
      return `${(bps / 1024).toFixed(0)} KB/s`;
    }

    function updateHeaderDownloadBadge(downloadsMap) {
      const activeList = Object.values(downloadsMap || {}).filter(d => d.status === 'starting' || d.status === 'downloading');
      if (activeList.length === 0) {
        modelsDlBadge.classList.add('hidden');
        return false;
      }
      const d = activeList[0];
      const pct = d.bytes_total > 0 ? Math.min(99, Math.round((d.bytes_downloaded / d.bytes_total) * 100)) : 0;
      modelsDlBadge.textContent = d.bytes_total > 0 ? `${pct}%` : 'Baixando...';
      modelsDlBadge.classList.remove('hidden');
      return true;
    }

    async function fetchCatalogAndRender() {
      try {
        const res = await fetch('/api/studio/models/catalog');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        modelsDirLabel.textContent = `Pasta local: ${data.models_dir || ''}`;
        catalogCache = data.models || [];
        const dlMap = {};
        catalogCache.forEach(m => { if (m.download) dlMap[m.id] = m.download; });
        const hasActive = updateHeaderDownloadBadge(dlMap);
        renderModelsCatalog();
        if (hasActive) ensureDownloadPolling();
      } catch (e) {
        modelsModalList.innerHTML = `<div class="py-10 text-center text-error text-[13px]">Falha ao carregar catálogo: ${escHtml(e.message)}</div>`;
      }
    }

    function renderModelsCatalog() {
      if (modelSearchSource !== 'local') return;
      const installedCnt = catalogCache.filter(m => m.installed).length;
      const filtered = catalogCache.filter(m => {
        if (!modelMatchesSearch(m, modelsSearch.value)) return false;
        if (currentModelFilter === 'installed') return m.installed;
        if (currentModelFilter === 'available') return !m.installed;
        return true;
      });
      modelsCountLabel.textContent = `${filtered.length} de ${catalogCache.length} · ${installedCnt} instalado(s)`;

      if (filtered.length === 0) {
        modelsModalList.innerHTML = '<div class="py-10 text-center text-on-surface-variant text-[13px]">Nenhum modelo encontrado. Altere a busca ou o filtro.</div>';
        return;
      }

      modelsModalList.innerHTML = '';
      filtered.forEach(m => {
        const dl = m.download;
        const isDl = dl && (dl.status === 'starting' || dl.status === 'downloading');
        const dlErr = dl && dl.status === 'error' ? dl.error : null;
        const pct = isDl && dl.bytes_total > 0 ? Math.min(100, Math.round((dl.bytes_downloaded / dl.bytes_total) * 100)) : 0;

        const card = document.createElement('div');
        card.className = `shrink-0 p-4 rounded-xl border transition-colors flex flex-col gap-3 ${
          m.active
            ? 'bg-primary/8 border-primary/40'
            : 'bg-surface-container-low/90 border-outline-variant/60 hover:border-outline-variant'
        }`;

        const statusPill = m.active
          ? '<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-tertiary/15 border border-tertiary/40 text-tertiary text-[11px] font-medium"><span class="w-1.5 h-1.5 rounded-full bg-tertiary"></span>Ativo na GPU</span>'
          : (m.installed
            ? '<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-primary/12 border border-primary/30 text-primary text-[11px] font-medium">Instalado</span>'
            : `<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-surface-container-high border border-outline-variant/60 text-on-surface-variant text-[11px]">${m.source_only ? 'Origem oficial' : 'Hugging Face'}</span>`);

        const supportPill = m.supported === false
          ? `<span class="px-2 py-0.5 rounded-lg bg-error/10 text-error text-[11px]">${m.family === 'unknown' ? 'Arquitetura não identificada' : 'Executor indisponível'}</span>`
          : (m.experimental ? '<span title="Executor em validação; resultados podem variar" class="px-2 py-0.5 rounded-lg bg-primary/10 text-primary text-[11px]">Experimental</span>' : '');
        const compilePill = m.source_only && !m.installed && m.supported
          ? '<span class="px-2 py-0.5 rounded-lg bg-surface-container-high text-on-surface-variant text-[11px]">Requer compilação</span>' : '';

        const capPill = m.supported === false ? '' : m.vision
          ? '<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-secondary/12 border border-secondary/30 text-secondary text-[11px] font-medium"><span class="material-symbols-outlined text-[13px]">visibility</span>Visão + Texto</span>'
          : '<span class="inline-flex items-center px-2 py-0.5 rounded-full bg-surface-container-high text-on-surface-variant text-[11px]">Texto</span>';

        const sizeStr = fmtSizeLong(m.installed ? m.installed_size_bytes : m.approx_size_bytes);

        card.innerHTML = `
          <div class="flex flex-wrap items-start justify-between gap-3">
            <div class="flex flex-col gap-1 min-w-0 flex-1">
              <div class="flex flex-wrap items-center gap-2">
                <span class="font-mono text-[14px] font-semibold text-on-surface">${escHtml(m.id)}</span>
                ${statusPill}
                ${supportPill}
                ${compilePill}
                ${capPill}
                <span class="font-mono text-[11.5px] text-outline">${escHtml(sizeStr)}</span>
              </div>
              <p class="text-[12.5px] text-on-surface-variant leading-relaxed">${escHtml(m.description || '')}</p>
              ${m.use_cases?.length ? `<div class="flex flex-wrap items-center gap-1.5 mt-1 text-[11px] text-on-surface-variant"><span>Indicado para</span>${m.use_cases.map(u => `<span class="rounded-full bg-surface-container-high px-2 py-0.5">${escHtml(u)}</span>`).join('')}</div>` : ''}
              ${m.hf_url ? `<a href="${escHtml(m.hf_url)}" target="_blank" rel="noopener" class="inline-flex items-center gap-1 font-mono text-[11px] text-secondary/90 hover:text-secondary hover:underline w-fit mt-0.5">${escHtml(m.source_only ? 'Ver checkpoint original' : (m.repo_id || m.hf_url))}<span class="material-symbols-outlined text-[13px]">open_in_new</span></a>` : ''}
            </div>
            <div class="flex items-center gap-2 shrink-0 card-actions"></div>
          </div>
          ${isDl ? `
            <div class="flex flex-col gap-1.5 pt-1 border-t border-outline-variant/40">
              <div class="flex items-center justify-between text-[11.5px] font-mono">
                <span class="text-secondary truncate max-w-[65%]">${escHtml(dl.current_file || 'Baixando...')} ${dl.files_total > 0 ? `(${dl.files_done}/${dl.files_total})` : ''}</span>
                <span class="text-on-surface-variant shrink-0">${pct}% · ${escHtml(fmtSizeLong(dl.bytes_downloaded))}${dl.bytes_total > 0 ? ' / ' + escHtml(fmtSizeLong(dl.bytes_total)) : ''} ${fmtSpeed(dl.speed_bps) ? '· ' + escHtml(fmtSpeed(dl.speed_bps)) : ''}</span>
              </div>
              <div class="w-full h-2 rounded-full bg-surface-container-lowest overflow-hidden border border-outline-variant/40">
                <div class="h-full bg-gradient-to-r from-primary to-secondary transition-all duration-300" style="width:${Math.max(2, pct)}%"></div>
              </div>
            </div>
          ` : ''}
          ${dlErr ? `<div class="px-3 py-1.5 rounded-lg bg-error/12 border border-error/30 text-[12px] text-error">${escHtml(dlErr)}</div>` : ''}
        `;

        const actions = card.querySelector('.card-actions');
        if (isDl) {
          const cancelBtn = document.createElement('button');
          cancelBtn.type = 'button';
          cancelBtn.className = 'px-3 py-1.5 rounded-lg bg-error/15 hover:bg-error/25 border border-error/40 text-error text-[12px] font-medium transition-colors flex items-center gap-1';
          cancelBtn.innerHTML = '<span class="material-symbols-outlined text-[15px]">stop_circle</span>Cancelar';
          cancelBtn.addEventListener('click', () => cancelModelDownload(m.id));
          actions.appendChild(cancelBtn);
        } else if (m.installed) {
          const useBtn = document.createElement('button');
          useBtn.type = 'button';
          useBtn.className = 'px-3 py-1.5 rounded-lg bg-primary/15 hover:bg-primary/25 border border-primary/40 text-primary text-[12px] font-medium transition-colors flex items-center gap-1';
          useBtn.innerHTML = '<span class="material-symbols-outlined text-[15px]">play_arrow</span>Usar';
          useBtn.addEventListener('click', () => {
            setSelectedModel(m.id, true);
            renderModelSelector();
            closeModelsModal();
            preloadSelectedModel(m.id);
          });
          if (m.supported === false) {
            useBtn.disabled = true;
            useBtn.title = 'Arquitetura sem executor nativo';
            useBtn.classList.add('opacity-50', 'cursor-not-allowed');
          }
          actions.appendChild(useBtn);

          const delBtn = document.createElement('button');
          delBtn.type = 'button';
          delBtn.className = 'px-2.5 py-1.5 rounded-lg bg-surface-container-high hover:bg-error/15 border border-outline-variant/60 hover:border-error/40 text-on-surface-variant hover:text-error text-[12px] font-medium transition-colors flex items-center gap-1';
          delBtn.innerHTML = '<span class="material-symbols-outlined text-[15px]">delete</span>Excluir';
          delBtn.addEventListener('click', () => openDeleteModelModal(m));
          actions.appendChild(delBtn);
        } else if (m.source_only && m.supported && m.hf_url) {
          const compileBtn = document.createElement('button');
          compileBtn.type = 'button';
          compileBtn.className = 'model-search-source';
          compileBtn.textContent = 'Verificar e compilar';
          compileBtn.addEventListener('click', () => {
            const url = new URL(m.hf_url);
            if (url.hostname !== 'huggingface.co') return;
            const repo = url.pathname.replace(/^\/+|\/+$/g, '');
            setModelSearchSource('hf');
            modelsSearch.value = repo;
            hfSearchText = repo;
            inspectHfModel(repo);
          });
          actions.appendChild(compileBtn);
        } else if (m.repo_id) {
          const dlBtn = document.createElement('button');
          dlBtn.type = 'button';
          dlBtn.className = 'px-3.5 py-1.5 rounded-lg bg-secondary/18 hover:bg-secondary/28 border border-secondary/45 text-secondary text-[12.5px] font-semibold transition-colors flex items-center gap-1.5';
          dlBtn.innerHTML = '<span class="material-symbols-outlined text-[16px]">cloud_download</span>Baixar do Hugging Face';
          dlBtn.addEventListener('click', () => startModelDownload(m));
          actions.appendChild(dlBtn);
        }

        modelsModalList.appendChild(card);
      });
    }

    async function startModelDownload(m) {
      try {
        const res = await fetch('/api/studio/models/download', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ repo_id: m.repo_id, local_name: m.id }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        showToast(`Iniciando download de ${m.id} do Hugging Face...`);
        await fetchCatalogAndRender();
        ensureDownloadPolling();
      } catch (e) {
        showToast(`Erro ao iniciar download: ${e.message}`);
      }
    }

    async function cancelModelDownload(id) {
      try {
        await fetch(`/api/studio/models/downloads/${encodeURIComponent(id)}/cancel`, { method: 'POST' });
        showToast(`Cancelando download de ${id}...`);
        setTimeout(fetchCatalogAndRender, 500);
      } catch {}
    }

    function ensureDownloadPolling() {
      if (dlPollTimer) return;
      dlPollTimer = setInterval(async () => {
        try {
          const res = await fetch('/api/studio/models/downloads');
          if (!res.ok) return;
          const data = await res.json();
          const dlMap = data.downloads || {};
          const stillActive = updateHeaderDownloadBadge(dlMap);

          let justFinished = false;
          catalogCache.forEach(m => {
            const prev = m.download?.status;
            const next = dlMap[m.id]?.status;
            if ((prev === 'starting' || prev === 'downloading') && next === 'done') {
              justFinished = true;
              showToast(`Modelo ${m.id} baixado e pronto para uso!`);
            }
            if (dlMap[m.id]) m.download = dlMap[m.id];
          });

          if (justFinished) {
            await loadModels();
            await fetchCatalogAndRender();
          } else if (!modelsModal.classList.contains('hidden')) {
            renderModelsCatalog();
          }

          if (!stillActive) {
            clearInterval(dlPollTimer);
            dlPollTimer = null;
            if (!modelsModal.classList.contains('hidden')) {
              await fetchCatalogAndRender();
            }
          }
        } catch {}
      }, 900);
    }

    function openModelsModal() {
      modelsModal.classList.remove('hidden');
      fetchCatalogAndRender();
    }
    function closeModelsModal() {
      modelsModal.classList.add('hidden');
    }

    function openDeleteModelModal(m) {
      pendingDeleteModel = m;
      const sz = fmtSizeLong(m.installed_size_bytes || m.approx_size_bytes);
      deleteModelSummary.innerHTML = `Tem certeza que deseja excluir <span class="font-mono font-semibold text-on-surface">${escHtml(m.id)}</span> (${escHtml(sz)})? O original dedicado será removido se o TensX confirmar que ele pertence somente a este modelo.`;
      if (m.active) deleteModelActiveWarn.classList.remove('hidden');
      else deleteModelActiveWarn.classList.add('hidden');
      deleteModelError.classList.add('hidden');
      confirmDeleteModelBtn.disabled = false;
      confirmDeleteModelBtn.querySelector('span:last-child').textContent = 'Sim, excluir modelo';
      deleteModelModal.classList.remove('hidden');
    }
    function closeDeleteModelModal() {
      deleteModelModal.classList.add('hidden');
      pendingDeleteModel = null;
    }

    confirmDeleteModelBtn.addEventListener('click', async () => {
      if (!pendingDeleteModel) return;
      const target = pendingDeleteModel;
      confirmDeleteModelBtn.disabled = true;
      confirmDeleteModelBtn.querySelector('span:last-child').textContent = 'Excluindo...';
      deleteModelError.classList.add('hidden');
      try {
        const res = await fetch(`/api/studio/models/${encodeURIComponent(target.id)}`, { method: 'DELETE' });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        closeDeleteModelModal();
        showToast(data.warning || (data.source_deleted
          ? `Modelo ${target.id} e original excluídos do disco.`
          : `Modelo ${target.id} excluído do disco.`));
        await loadModels();
        await fetchCatalogAndRender();
        pollTelemetry();
      } catch (e) {
        deleteModelError.textContent = e.message;
        deleteModelError.classList.remove('hidden');
        confirmDeleteModelBtn.disabled = false;
        confirmDeleteModelBtn.querySelector('span:last-child').textContent = 'Sim, excluir modelo';
      }
    });

    openModelsBtn.addEventListener('click', openModelsModal);
    closeModelsModalBtn.addEventListener('click', closeModelsModal);
    modelsModal.addEventListener('click', closeModelsModal);
    refreshModelsBtn.addEventListener('click', fetchCatalogAndRender);
    localSourceBtn.addEventListener('click', () => setModelSearchSource('local'));
    hfSourceBtn.addEventListener('click', () => setModelSearchSource('hf'));
    hfSubmitBtn.addEventListener('click', searchHfModels);
    modelsSearch.addEventListener('keydown', event => {
      if (event.key === 'Enter' && modelSearchSource === 'hf') {
        event.preventDefault();
        searchHfModels();
      }
    });
    modelsSearch.addEventListener('input', () => {
      modelsModalList.scrollTop = 0;
      if (modelSearchSource === 'local') renderModelsCatalog();
      else {
        hfSearchText = modelsSearch.value;
        hfRequestVersion++;
        hfResults = [];
        hfInspection = null;
        renderHfResults();
      }
    });
    cancelDeleteModelBtn.addEventListener('click', closeDeleteModelModal);
    deleteModelModal.addEventListener('click', closeDeleteModelModal);

    document.querySelectorAll('.mfilter-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        currentModelFilter = btn.dataset.mfilter || 'all';
        modelsModalList.scrollTop = 0;
        document.querySelectorAll('.mfilter-btn').forEach(b => {
          const active = b === btn;
          b.className = active
            ? 'mfilter-btn px-3 py-1 rounded-lg text-[12px] font-medium bg-primary/15 border border-primary/40 text-primary'
            : 'mfilter-btn px-3 py-1 rounded-lg text-[12px] font-medium bg-surface-container-low border border-outline-variant/50 text-on-surface-variant hover:text-on-surface';
        });
        renderModelsCatalog();
      });
    });

    modelBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      modelDropdown.classList.toggle('hidden');
    });
    document.addEventListener('click', () => modelDropdown.classList.add('hidden'));

