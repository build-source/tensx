    // ---------- Think Toggle Sync ----------
    function setThink(val) {
      thinkEnabled = !!val;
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
    }
    composerThinkBtn.addEventListener('click', () => setThink(!thinkEnabled));

    // ---------- Web Search Toggle Sync ----------
    function setWebSearch(val, notify = false) {
      webSearchEnabled = !!val;
      try { localStorage.setItem(WEB_SEARCH_KEY, webSearchEnabled ? '1' : '0'); } catch {}
      if (!composerWebBtn) return;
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
    function renderModelSelector() {
      const cur = availableModels.find(m => m.name === selectedModel) || { name: selectedModel };
      const b = modelBadgeFor(cur);
      selectedModelNameEl.textContent = cur.name;
      selectedModelTagEl.textContent = b.tag;
      welcomeSubtitle.textContent = `${cur.name} · ${b.vision ? 'Multimodal Visão + Texto' : 'Somente Texto'} · 100% BF16 Sem Perdas`;

      const vm = findVisionModel();
      attachBtn.title = b.vision
        ? 'Anexar imagem (Vision / OCR)'
        : (vm ? `Anexar imagem (alterna automaticamente para ${vm.name})` : 'Modelo atual não suporta imagens');

      modelDropdown.innerHTML = '';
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
          setSelectedModel(m.name, true);
          renderModelSelector();
          modelDropdown.classList.add('hidden');
        });
        modelDropdown.appendChild(opt);
      });

      const sep = document.createElement('div');
      sep.className = 'my-1 border-t border-outline-variant/50';
      modelDropdown.appendChild(sep);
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
      const installedCnt = catalogCache.filter(m => m.installed).length;
      modelsCountLabel.textContent = `${installedCnt} instalado(s) · ${catalogCache.length} no catálogo`;

      const filtered = catalogCache.filter(m => {
        if (currentModelFilter === 'installed') return m.installed;
        if (currentModelFilter === 'available') return !m.installed;
        return true;
      });

      if (filtered.length === 0) {
        modelsModalList.innerHTML = '<div class="py-10 text-center text-on-surface-variant text-[13px]">Nenhum modelo nesta categoria.</div>';
        return;
      }

      modelsModalList.innerHTML = '';
      filtered.forEach(m => {
        const dl = m.download;
        const isDl = dl && (dl.status === 'starting' || dl.status === 'downloading');
        const dlErr = dl && dl.status === 'error' ? dl.error : null;
        const pct = isDl && dl.bytes_total > 0 ? Math.min(100, Math.round((dl.bytes_downloaded / dl.bytes_total) * 100)) : 0;

        const card = document.createElement('div');
        card.className = `p-4 rounded-xl border transition-colors flex flex-col gap-3 ${
          m.active
            ? 'bg-primary/8 border-primary/40'
            : 'bg-surface-container-low/90 border-outline-variant/60 hover:border-outline-variant'
        }`;

        const statusPill = m.active
          ? '<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-tertiary/15 border border-tertiary/40 text-tertiary text-[11px] font-medium"><span class="w-1.5 h-1.5 rounded-full bg-tertiary"></span>Ativo na GPU</span>'
          : (m.installed
            ? '<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-primary/12 border border-primary/30 text-primary text-[11px] font-medium">Instalado</span>'
            : '<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-surface-container-high border border-outline-variant/60 text-on-surface-variant text-[11px]">Hugging Face</span>');

        const capPill = m.vision
          ? '<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-secondary/12 border border-secondary/30 text-secondary text-[11px] font-medium"><span class="material-symbols-outlined text-[13px]">visibility</span>Visão + Texto</span>'
          : '<span class="inline-flex items-center px-2 py-0.5 rounded-full bg-surface-container-high text-on-surface-variant text-[11px]">Texto · BF16</span>';

        const sizeStr = fmtSizeLong(m.installed ? m.installed_size_bytes : m.approx_size_bytes);

        card.innerHTML = `
          <div class="flex flex-wrap items-start justify-between gap-3">
            <div class="flex flex-col gap-1 min-w-0 flex-1">
              <div class="flex flex-wrap items-center gap-2">
                <span class="font-mono text-[14px] font-semibold text-on-surface">${escHtml(m.id)}</span>
                ${statusPill}
                ${capPill}
                <span class="font-mono text-[11.5px] text-outline">${escHtml(sizeStr)}</span>
              </div>
              <p class="text-[12.5px] text-on-surface-variant leading-relaxed">${escHtml(m.description || '')}</p>
              ${m.hf_url ? `<a href="${escHtml(m.hf_url)}" target="_blank" rel="noopener" class="inline-flex items-center gap-1 font-mono text-[11px] text-secondary/90 hover:text-secondary hover:underline w-fit mt-0.5">${escHtml(m.repo_id || m.hf_url)}<span class="material-symbols-outlined text-[13px]">open_in_new</span></a>` : ''}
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
            showToast(`Modelo selecionado: ${m.id}`);
          });
          actions.appendChild(useBtn);

          const delBtn = document.createElement('button');
          delBtn.type = 'button';
          delBtn.className = 'px-2.5 py-1.5 rounded-lg bg-surface-container-high hover:bg-error/15 border border-outline-variant/60 hover:border-error/40 text-on-surface-variant hover:text-error text-[12px] font-medium transition-colors flex items-center gap-1';
          delBtn.innerHTML = '<span class="material-symbols-outlined text-[15px]">delete</span>Excluir';
          delBtn.addEventListener('click', () => openDeleteModelModal(m));
          actions.appendChild(delBtn);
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
      deleteModelSummary.innerHTML = `Tem certeza que deseja excluir <span class="font-mono font-semibold text-on-surface">${escHtml(m.id)}</span> (${escHtml(sz)})?`;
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
        showToast(`Modelo ${target.id} excluído do disco.`);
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
    cancelDeleteModelBtn.addEventListener('click', closeDeleteModelModal);
    deleteModelModal.addEventListener('click', closeDeleteModelModal);

    document.querySelectorAll('.mfilter-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        currentModelFilter = btn.dataset.mfilter || 'all';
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

