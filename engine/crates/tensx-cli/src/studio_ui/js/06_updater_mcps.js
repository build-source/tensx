    // ---------- Version & Self-Update Modal (GitHub Releases) ----------
    const studioVersionBtn = document.getElementById('studio-version-btn');
    const studioVersionText = document.getElementById('studio-version-text');
    const studioUpdateDot = document.getElementById('studio-update-dot');
    const headerUpdateBtn = document.getElementById('header-update-btn');
    const headerUpdateLabel = document.getElementById('header-update-label');

    const updateModal = document.getElementById('update-modal');
    const closeUpdateModalBtn = document.getElementById('close-update-modal');
    const recheckUpdateBtn = document.getElementById('recheck-update-btn');
    const applyUpdateBtn = document.getElementById('apply-update-btn');
    const updCurVer = document.getElementById('upd-cur-ver');
    const updLatestVer = document.getElementById('upd-latest-ver');
    const updStatusBanner = document.getElementById('upd-status-banner');
    const updProgressWrap = document.getElementById('upd-progress-wrap');
    const updProgressMsg = document.getElementById('upd-progress-msg');
    const updProgressPct = document.getElementById('upd-progress-pct');
    const updProgressBar = document.getElementById('upd-progress-bar');
    const updDebBox = document.getElementById('upd-deb-box');
    const updExePath = document.getElementById('upd-exe-path');
    const updDebCmd = document.getElementById('upd-deb-cmd');
    const copyDebCmdBtn = document.getElementById('copy-deb-cmd');
    const updReleaseLink = document.getElementById('upd-release-link');

    let latestUpdateInfo = null;
    let updatePollGeneration = 0;

    function renderUpdateState(info) {
      if (!info) return;
      latestUpdateInfo = info;
      studioVersionText.textContent = `v${info.current_version}`;
      updCurVer.textContent = `v${info.current_version}`;
      updLatestVer.textContent = info.check_error ? 'Erro' : `v${info.latest_version}`;
      updReleaseLink.href = info.release_url || 'https://github.com/build-source/tensx/releases';

      if (info.check_error) {
        updStatusBanner.className = 'p-3 rounded-xl bg-error/10 border border-error/35 text-[13px] text-error leading-relaxed';
        updStatusBanner.textContent = `Não foi possível verificar atualizações agora: ${info.check_error}`;
        applyUpdateBtn.classList.add('hidden');
        applyUpdateBtn.classList.remove('flex');
        updDebBox.classList.add('hidden');
        return;
      }

      if (info.update_available) {
        studioUpdateDot.classList.remove('hidden');
        headerUpdateBtn.classList.remove('hidden');
        headerUpdateBtn.classList.add('flex');
        headerUpdateLabel.textContent = `Atualizar v${info.latest_version}`;
        updStatusBanner.className = 'p-3 rounded-xl bg-secondary/10 border border-secondary/40 text-[13px] text-on-surface leading-relaxed';
        updStatusBanner.innerHTML = `Nova versão <span class="font-mono font-semibold text-secondary">v${escHtml(info.latest_version)}</span> disponível nas GitHub Releases (você está na <span class="font-mono">v${escHtml(info.current_version)}</span>).`;

        if (!info.asset_url || !info.sha256_url) {
          applyUpdateBtn.classList.add('hidden');
          applyUpdateBtn.classList.remove('flex');
          updDebBox.classList.add('hidden');
          updStatusBanner.append(document.createTextNode(' O pacote verificado para esta plataforma não está disponível agora. Consulte a release para instalar manualmente.'));
        } else if (info.can_self_update) {
          applyUpdateBtn.classList.remove('hidden');
          applyUpdateBtn.classList.add('flex');
          applyUpdateBtn.disabled = false;
          applyUpdateBtn.querySelector('span:last-child').textContent = `Instalar v${info.latest_version}`;
          updDebBox.classList.add('hidden');
        } else {
          applyUpdateBtn.classList.add('hidden');
          applyUpdateBtn.classList.remove('flex');
          updDebBox.classList.remove('hidden');
          updExePath.textContent = info.exe_path || '/usr/bin/tensx';
          const debUrl = info.deb_url || `https://github.com/build-source/tensx/releases/latest/download/tensx_${info.latest_version}_amd64.deb`;
          const debName = debUrl.split('/').pop();
          updDebCmd.textContent = info.install_kind === 'profile-installer'
            ? 'Atualize com o instalador de perfil TensX. Use --rollback para restaurar a versão anterior.'
            : `curl -fLO ${debUrl}\nsudo apt install ./${debName}`;
        }
      } else {
        studioUpdateDot.classList.add('hidden');
        headerUpdateBtn.classList.add('hidden');
        headerUpdateBtn.classList.remove('flex');
        applyUpdateBtn.classList.add('hidden');
        applyUpdateBtn.classList.remove('flex');
        updDebBox.classList.add('hidden');
        updStatusBanner.className = 'p-3 rounded-xl bg-tertiary/10 border border-tertiary/35 text-[13px] text-tertiary leading-relaxed flex items-center gap-2';
        updStatusBanner.innerHTML = `<span class="material-symbols-outlined text-[18px]">check_circle</span><span>Você já está na versão mais recente do TensX Studio (<span class="font-mono font-semibold">v${escHtml(info.current_version)}</span>).</span>`;
      }
    }

    async function checkForUpdates(force = false, silent = true) {
      if (!silent) {
        updLatestVer.textContent = 'Verificando...';
        updStatusBanner.className = 'p-3 rounded-xl bg-surface-container-lowest/90 border border-outline-variant/55 text-[13px] text-on-surface-variant';
        updStatusBanner.textContent = 'Consultando GitHub Releases...';
      }
      try {
        const res = await fetch(`/api/studio/update/check${force ? '?force=true' : ''}`, { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        renderUpdateState(data.info);
        if (data.job && ['downloading', 'verifying', 'installing', 'restarting'].includes(data.job.state)) {
          startUpdatePolling(data.info?.current_version || '', data.job.target_version || '');
        }
      } catch (e) {
        if (!silent) {
          updStatusBanner.textContent = `Erro ao verificar atualizações: ${e.message}`;
        }
      }
    }

    function startUpdatePolling(oldVersion, targetVersion) {
      const generation = ++updatePollGeneration;
      updProgressWrap.classList.remove('hidden');
      applyUpdateBtn.disabled = true;
      applyUpdateBtn.querySelector('span:last-child').textContent = 'Atualizando...';

      const fetchStatus = async () => {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 10000);
        try {
          const res = await fetch('/api/studio/update/status', {
            cache: 'no-store', signal: controller.signal
          });
          if (!res.ok) {
            const error = new Error(`Falha ao consultar atualização (HTTP ${res.status}).`);
            error.permanent = res.status === 401 || res.status === 403;
            throw error;
          }
          return await res.json();
        } finally {
          clearTimeout(timer);
        }
      };

      void pollStudioUpdate({
        oldVersion, targetVersion, fetchStatus,
        isCurrent: () => generation === updatePollGeneration,
        onProgress: (job) => {
          updProgressMsg.textContent = job.message || job.state || 'Atualizando...';
          let pct = null;
          if (job.state === 'downloading' && job.bytes_total > 0) {
            pct = Math.min(95, Math.round((job.bytes_downloaded / job.bytes_total) * 100));
          } else if (job.state === 'verifying') {
            pct = 96;
          } else if (job.state === 'installing') {
            pct = 98;
          } else if (job.state === 'restarting') {
            pct = 99;
          }
          if (pct !== null) {
            updProgressPct.textContent = `${pct}%`;
            updProgressBar.style.width = `${Math.max(5, pct)}%`;
          } else if (job.state === 'waiting') {
            updProgressPct.textContent = '…';
          }
        },
        onComplete: (version) => {
          updProgressMsg.textContent = `Atualizado para v${version}! Recarregando...`;
          updProgressPct.textContent = '100%';
          updProgressBar.style.width = '100%';
          setTimeout(() => window.location.reload(), 900);
        },
        onError: (message) => {
          updProgressMsg.textContent = message;
          updProgressPct.textContent = 'Erro';
          updStatusBanner.className = 'p-3 rounded-xl bg-error/12 border border-error/40 text-[13px] text-error';
          updStatusBanner.textContent = message;
          applyUpdateBtn.disabled = false;
          applyUpdateBtn.querySelector('span:last-child').textContent = 'Tentar novamente';
        }
      });
    }

    async function applySelfUpdate() {
      const oldVer = latestUpdateInfo?.current_version || '';
      applyUpdateBtn.disabled = true;
      applyUpdateBtn.querySelector('span:last-child').textContent = 'Iniciando...';
      updProgressWrap.classList.remove('hidden');
      updProgressMsg.textContent = 'Iniciando download da atualização...';
      try {
        const res = await fetch('/api/studio/update/apply', { method: 'POST' });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        if (data.started) {
          startUpdatePolling(oldVer, data.target_version || '');
        } else {
          showToast(data.message || 'Nenhuma atualização pendente.');
          updProgressWrap.classList.add('hidden');
          applyUpdateBtn.disabled = false;
        }
      } catch (e) {
        updStatusBanner.className = 'p-3 rounded-xl bg-error/12 border border-error/40 text-[13px] text-error';
        updStatusBanner.textContent = e.message;
        updProgressWrap.classList.add('hidden');
        applyUpdateBtn.disabled = false;
        applyUpdateBtn.querySelector('span:last-child').textContent = 'Instalar atualização';
      }
    }

    function openUpdateModal() {
      updateModal.classList.remove('hidden');
      checkForUpdates(true, false);
    }
    function closeUpdateModal() {
      updateModal.classList.add('hidden');
    }

    studioVersionBtn.addEventListener('click', openUpdateModal);
    headerUpdateBtn.addEventListener('click', openUpdateModal);
    closeUpdateModalBtn.addEventListener('click', closeUpdateModal);
    updateModal.addEventListener('click', closeUpdateModal);
    recheckUpdateBtn.addEventListener('click', () => checkForUpdates(true, false));
    applyUpdateBtn.addEventListener('click', applySelfUpdate);
    copyDebCmdBtn.addEventListener('click', () => {
      navigator.clipboard?.writeText(updDebCmd.textContent || '');
      copyDebCmdBtn.textContent = 'Copiado!';
      setTimeout(() => { copyDebCmdBtn.textContent = 'Copiar'; }, 1500);
    });

    // ---------- Gerenciador Visual de MCPs ----------
    const openMcpsBtn = document.getElementById('open-mcps-btn');
    const mcpsCountBadge = document.getElementById('mcps-count-badge');
    const mcpsModal = document.getElementById('mcps-modal');
    const closeMcpsModalBtn = document.getElementById('close-mcps-modal');
    const optimizeMcpsBtn = document.getElementById('optimize-mcps-btn');
    const mcpPoolBadge = document.getElementById('mcp-pool-badge');
    const refreshMcpsBtn = document.getElementById('refresh-mcps-btn');
    const mcpConfigPathEl = document.getElementById('mcp-config-path');
    const mcpTabCountEl = document.getElementById('mcp-tab-count');
    const mcpActiveSummaryEl = document.getElementById('mcp-active-summary');
    const mcpServersListEl = document.getElementById('mcp-servers-list');
    const mcpTemplatesGridEl = document.getElementById('mcp-templates-grid');
    const mcpTabInstalled = document.getElementById('mcp-tab-installed');
    const mcpTabAdd = document.getElementById('mcp-tab-add');
    const mcpTabImport = document.getElementById('mcp-tab-import');
    const mcpForm = document.getElementById('mcp-form');
    const mcpFormTitle = document.getElementById('mcp-form-title');
    const mcpFormName = document.getElementById('mcp-form-name');
    const mcpFormCmd = document.getElementById('mcp-form-cmd');
    const mcpFormArgs = document.getElementById('mcp-form-args');
    const mcpFormEnv = document.getElementById('mcp-form-env');
    const mcpFormFeedback = document.getElementById('mcp-form-feedback');
    const mcpFormResetBtn = document.getElementById('mcp-form-reset-btn');
    const mcpFormTestBtn = document.getElementById('mcp-form-test-btn');
    const mcpFormSaveBtn = document.getElementById('mcp-form-save-btn');
    const mcpImportJson = document.getElementById('mcp-import-json');
    const mcpImportFeedback = document.getElementById('mcp-import-feedback');
    const mcpImportBtn = document.getElementById('mcp-import-btn');

    let mcpServersCache = [];
    let mcpTemplatesCache = [];
    let mcpTestResults = {}; // name -> { loading, ok, tools_count, tools, latency_ms, error }
    let mcpPendingDeleteName = null;
    let mcpEditingDisabled = false;

    function updateMcpBadges(servers) {
      const list = Array.isArray(servers) ? servers : mcpServersCache;
      const total = list.length;
      const active = list.filter(s => !s.disabled).length;
      if (active > 0) {
        mcpsCountBadge.textContent = String(active);
        mcpsCountBadge.classList.remove('hidden');
      } else {
        mcpsCountBadge.classList.add('hidden');
      }
      if (mcpTabCountEl) mcpTabCountEl.textContent = String(total);
      if (mcpActiveSummaryEl) {
        mcpActiveSummaryEl.textContent = total > 0 ? `${active} ativo(s) · ${total} total` : 'Nenhum servidor configurado';
      }
      const tbCount = document.getElementById('agent-toolbar-mcp-count');
      if (tbCount) {
        tbCount.textContent = active > 0 ? `(${active})` : '';
      }
    }

    function switchMcpTab(tabName) {
      document.querySelectorAll('.mcptab-btn').forEach(btn => {
        const isActive = btn.dataset.mcptab === tabName;
        btn.className = isActive
          ? 'mcptab-btn px-3 py-1 rounded-lg text-[12px] font-medium bg-primary/15 border border-primary/40 text-primary flex items-center gap-1.5'
          : 'mcptab-btn px-3 py-1 rounded-lg text-[12px] font-medium bg-surface-container-low border border-outline-variant/50 text-on-surface-variant hover:text-on-surface flex items-center gap-1.5';
      });
      mcpTabInstalled.classList.toggle('hidden', tabName !== 'installed');
      mcpTabAdd.classList.toggle('hidden', tabName !== 'add');
      mcpTabImport.classList.toggle('hidden', tabName !== 'import');
    }

    function parseMcpArgsInput(raw) {
      const trimmed = (raw || '').trim();
      if (!trimmed) return [];
      const lines = trimmed.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
      if (lines.length === 1 && /\s/.test(lines[0])) {
        const tokens = [];
        const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
        let m;
        while ((m = re.exec(lines[0])) !== null) {
          tokens.push(m[1] ?? m[2] ?? m[3]);
        }
        return tokens;
      }
      return lines;
    }

    function parseMcpEnvInput(raw) {
      const env = {};
      const lines = (raw || '').split(/\r?\n/);
      for (const line of lines) {
        const t = line.trim();
        if (!t || t.startsWith('#')) continue;
        const eq = t.indexOf('=');
        if (eq <= 0) continue;
        const k = t.slice(0, eq).trim();
        const v = t.slice(eq + 1).trim();
        if (k && v) env[k] = v;
      }
      return env;
    }

    function renderMcpTestResultHtml(res) {
      if (!res) return '';
      if (res.loading) {
        return `<div class="mt-2.5 px-3 py-2 rounded-lg bg-surface-container-lowest border border-outline-variant/60 text-[12px] text-secondary flex items-center gap-2"><span class="material-symbols-outlined text-[15px] spin-icon">progress_activity</span><span>Conectando e listando ferramentas MCP...</span></div>`;
      }
      if (res.ok) {
        const tools = Array.isArray(res.tools) ? res.tools : [];
        const toolsHtml = tools.length > 0
          ? `<details class="mt-2"><summary class="cursor-pointer text-[11.5px] text-on-surface-variant hover:text-on-surface select-none">Ver ${tools.length} ferramenta(s) descoberta(s)</summary><div class="mt-1.5 flex flex-col gap-1 max-h-40 overflow-y-auto pr-1">${tools.map(t => `<div class="px-2 py-1 rounded bg-black/25 border border-outline-variant/40 text-[11px]"><span class="font-mono text-secondary">${escHtml(t.name || t.qualified_name || '')}</span>${t.description ? `<span class="text-on-surface-variant"> — ${escHtml(t.description)}</span>` : ''}</div>`).join('')}</div></details>`
          : '';
        return `<div class="mt-2.5 px-3 py-2 rounded-lg bg-tertiary/10 border border-tertiary/35 text-[12px] text-tertiary"><div class="flex items-center gap-1.5 font-medium"><span class="material-symbols-outlined text-[15px]">check_circle</span><span>✓ ${escHtml(res.tools_count ?? tools.length)} ferramenta(s) · ${escHtml(res.latency_ms ?? 0)} ms</span></div>${toolsHtml}</div>`;
      }
      return `<div class="mt-2.5 px-3 py-2 rounded-lg bg-error/12 border border-error/40 text-[12px] text-error flex items-start gap-1.5"><span class="material-symbols-outlined text-[15px] shrink-0 mt-0.5">error</span><span class="break-words">${escHtml(res.error || 'Falha ao conectar no servidor MCP')}</span></div>`;
    }

    function resetMcpForm() {
      mcpFormTitle.textContent = 'Configurar Servidor MCP';
      mcpFormName.value = '';
      mcpFormCmd.value = '';
      mcpFormArgs.value = '';
      mcpFormEnv.value = '';
      mcpEditingDisabled = false;
      mcpFormFeedback.classList.add('hidden');
      mcpFormFeedback.innerHTML = '';
    }

    function populateMcpFormForEdit(srv) {
      mcpFormTitle.textContent = `Editar MCP: ${srv.name}`;
      mcpFormName.value = srv.name || '';
      mcpFormCmd.value = srv.command || '';
      mcpFormArgs.value = Array.isArray(srv.args) ? srv.args.join('\n') : '';
      const envEntries = srv.env && typeof srv.env === 'object' ? Object.entries(srv.env) : [];
      mcpFormEnv.value = envEntries.map(([k, v]) => `${k}=${v}`).join('\n');
      mcpEditingDisabled = !!srv.disabled;
      mcpFormFeedback.classList.add('hidden');
      mcpFormFeedback.innerHTML = '';
      switchMcpTab('add');
      mcpFormName.focus();
    }

    function renderMcpTemplates() {
      if (!mcpTemplatesGridEl) return;
      if (!mcpTemplatesCache.length) {
        mcpTemplatesGridEl.innerHTML = `<div class="col-span-full text-[12px] text-outline py-2">Nenhum template disponível.</div>`;
        return;
      }
      mcpTemplatesGridEl.innerHTML = '';
      mcpTemplatesCache.forEach(tpl => {
        const card = document.createElement('button');
        card.type = 'button';
        card.className = 'text-left p-3 rounded-xl bg-surface-container-low hover:bg-surface-container-high border border-outline-variant/60 hover:border-primary/45 transition-all flex flex-col gap-1';
        const hints = Array.isArray(tpl.env_hints) && tpl.env_hints.length > 0
          ? `<span class="mt-1 font-mono text-[10px] text-amber-300/90 truncate">ENV: ${escHtml(tpl.env_hints.join(', '))}</span>`
          : '';
        card.innerHTML = `
          <div class="flex items-center justify-between gap-1.5">
            <span class="text-[12.5px] font-semibold text-on-surface truncate">${escHtml(tpl.name || tpl.id)}</span>
            <span class="px-1.5 py-0.5 rounded bg-primary/12 border border-primary/25 text-primary text-[10px] font-medium shrink-0">${escHtml(tpl.category || 'MCP')}</span>
          </div>
          <p class="text-[11.5px] text-on-surface-variant line-clamp-2 leading-snug">${escHtml(tpl.description || '')}</p>
          ${hints}
        `;
        card.addEventListener('click', () => {
          mcpFormTitle.textContent = `Template: ${tpl.name || tpl.id}`;
          mcpFormName.value = tpl.id || (tpl.name || '').toLowerCase().replace(/\s+/g, '-');
          mcpFormCmd.value = tpl.command || '';
          mcpFormArgs.value = Array.isArray(tpl.args) ? tpl.args.join('\n') : '';
          mcpFormEnv.value = Array.isArray(tpl.env_hints) && tpl.env_hints.length > 0
            ? tpl.env_hints.map(k => `${k}=`).join('\n')
            : '';
          mcpEditingDisabled = false;
          mcpFormFeedback.classList.add('hidden');
          showToast(`Template "${tpl.name || tpl.id}" preenchido no formulário.`);
          mcpForm.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        });
        mcpTemplatesGridEl.appendChild(card);
      });
    }

    function renderMcpServers() {
      updateMcpBadges(mcpServersCache);
      if (!mcpServersCache.length) {
        mcpServersListEl.innerHTML = `
          <div class="py-10 px-4 rounded-2xl bg-surface-container-low/70 border border-dashed border-outline-variant/70 flex flex-col items-center justify-center text-center gap-3">
            <div class="w-11 h-11 rounded-xl bg-primary/12 border border-primary/30 flex items-center justify-center text-primary">
              <span class="material-symbols-outlined text-[24px]">hub</span>
            </div>
            <div>
              <h3 class="text-[14.5px] font-semibold text-on-surface">Nenhum servidor MCP configurado</h3>
              <p class="text-[12.5px] text-on-surface-variant mt-1 max-w-md">Conecte ferramentas externas (GitHub, Filesystem, Postgres, Fetch, Memory e muito mais) ao Modo Agente Local.</p>
            </div>
            <div class="flex items-center gap-2 pt-1">
              <button type="button" id="mcp-empty-add-btn" class="px-3.5 py-2 rounded-xl bg-primary-container hover:bg-primary text-on-primary-container text-[12.5px] font-semibold transition-colors flex items-center gap-1.5">
                <span class="material-symbols-outlined text-[16px]">add</span>
                <span>Adicionar MCP</span>
              </button>
              <button type="button" id="mcp-empty-tpl-btn" class="px-3.5 py-2 rounded-xl bg-surface-container-high hover:bg-surface-container-highest border border-outline-variant/65 text-on-surface text-[12.5px] font-medium transition-colors flex items-center gap-1.5">
                <span class="material-symbols-outlined text-[16px] text-secondary">auto_awesome</span>
                <span>Usar Template</span>
              </button>
            </div>
          </div>
        `;
        const addBtn = document.getElementById('mcp-empty-add-btn');
        const tplBtn = document.getElementById('mcp-empty-tpl-btn');
        if (addBtn) addBtn.addEventListener('click', () => { resetMcpForm(); switchMcpTab('add'); });
        if (tplBtn) tplBtn.addEventListener('click', () => { resetMcpForm(); switchMcpTab('add'); });
        return;
      }

      mcpServersListEl.innerHTML = '';
      mcpServersCache.forEach(srv => {
        const isDisabled = !!srv.disabled;
        const envCount = srv.env && typeof srv.env === 'object' ? Object.keys(srv.env).length : 0;
        const cmdPreview = [srv.command, ...(Array.isArray(srv.args) ? srv.args : [])].filter(Boolean).join(' ');
        const testRes = mcpTestResults[srv.name];
        const confirmingDel = mcpPendingDeleteName === srv.name;

        const card = document.createElement('div');
        card.className = `p-3.5 rounded-xl bg-surface-container-low border transition-colors ${isDisabled ? 'border-outline-variant/45 opacity-80' : 'border-outline-variant/70'}`;
        card.innerHTML = `
          <div class="flex items-start justify-between gap-3 flex-wrap">
            <div class="min-w-0 flex-1">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="font-mono text-[13.5px] font-semibold text-on-surface">${escHtml(srv.name)}</span>
                <span class="px-2 py-0.5 rounded-full text-[10.5px] font-medium ${isDisabled ? 'bg-surface-container-highest text-outline border border-outline-variant/50' : 'bg-tertiary/15 text-tertiary border border-tertiary/30'}">
                  ${isDisabled ? 'Desativado' : 'Ativo'}
                </span>
                ${envCount > 0 ? `<span class="px-1.5 py-0.5 rounded bg-surface-container-high border border-outline-variant/50 font-mono text-[10.5px] text-on-surface-variant">${envCount} ENV</span>` : ''}
              </div>
              <div class="mt-2 px-2.5 py-1.5 rounded-lg bg-surface-container-lowest border border-outline-variant/50 font-mono text-[11.5px] text-on-surface-variant overflow-x-auto whitespace-nowrap">
                ${escHtml(cmdPreview || '(sem comando)')}
              </div>
            </div>

            <div class="flex items-center gap-1.5 shrink-0 flex-wrap">
              <button type="button" class="mcp-toggle-btn px-2.5 py-1.5 rounded-lg bg-surface-container-high hover:bg-surface-container-highest border border-outline-variant/60 text-[11.5px] font-medium text-on-surface transition-colors">
                ${isDisabled ? 'Ativar' : 'Desativar'}
              </button>
              <button type="button" class="mcp-test-btn px-2.5 py-1.5 rounded-lg bg-secondary/12 hover:bg-secondary/22 border border-secondary/35 text-[11.5px] font-medium text-secondary transition-colors flex items-center gap-1" ${testRes?.loading ? 'disabled' : ''}>
                <span class="material-symbols-outlined text-[14px] ${testRes?.loading ? 'spin-icon' : ''}">${testRes?.loading ? 'progress_activity' : 'science'}</span>
                <span>Testar</span>
              </button>
              <button type="button" class="mcp-edit-btn px-2.5 py-1.5 rounded-lg bg-surface-container-high hover:bg-surface-container-highest border border-outline-variant/60 text-[11.5px] font-medium text-on-surface-variant hover:text-on-surface transition-colors">
                Editar
              </button>
              ${confirmingDel ? `
                <button type="button" class="mcp-del-confirm-btn px-2.5 py-1.5 rounded-lg bg-error hover:bg-error/90 text-surface-container-lowest text-[11.5px] font-semibold transition-colors">Confirmar?</button>
                <button type="button" class="mcp-del-cancel-btn px-2 py-1.5 rounded-lg bg-surface-container-high text-[11.5px] text-on-surface-variant hover:text-on-surface transition-colors">Cancelar</button>
              ` : `
                <button type="button" class="mcp-del-btn p-1.5 rounded-lg text-on-surface-variant hover:bg-error/15 hover:text-error transition-colors" title="Excluir servidor MCP">
                  <span class="material-symbols-outlined text-[16px]">delete</span>
                </button>
              `}
            </div>
          </div>
          ${renderMcpTestResultHtml(testRes)}
        `;

        card.querySelector('.mcp-toggle-btn').addEventListener('click', async () => {
          try {
            const res = await fetch(`/api/studio/mcps/${encodeURIComponent(srv.name)}/toggle`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ disabled: !isDisabled }),
            });
            const data = await res.json();
            if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
            mcpServersCache = data.servers || [];
            renderMcpServers();
            showToast(`MCP "${srv.name}" ${isDisabled ? 'ativado' : 'desativado'}.`);
          } catch (err) {
            showToast(`Erro ao alternar MCP: ${err.message}`);
          }
        });

        card.querySelector('.mcp-test-btn').addEventListener('click', async () => {
          mcpTestResults[srv.name] = { loading: true };
          renderMcpServers();
          try {
            const res = await fetch('/api/studio/mcps/test', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                name: srv.name,
                command: srv.command,
                args: srv.args || [],
                env: srv.env || {},
                disabled: !!srv.disabled,
              }),
            });
            const data = await res.json();
            mcpTestResults[srv.name] = {
              loading: false,
              ok: !!data.ok,
              tools_count: data.tools_count ?? (data.tools ? data.tools.length : 0),
              tools: data.tools || [],
              latency_ms: data.latency_ms ?? 0,
              error: data.error || (res.ok ? null : `HTTP ${res.status}`),
            };
          } catch (err) {
            mcpTestResults[srv.name] = { loading: false, ok: false, error: err.message };
          }
          renderMcpServers();
        });

        card.querySelector('.mcp-edit-btn').addEventListener('click', () => populateMcpFormForEdit(srv));

        const delBtn = card.querySelector('.mcp-del-btn');
        if (delBtn) {
          delBtn.addEventListener('click', () => {
            mcpPendingDeleteName = srv.name;
            renderMcpServers();
          });
        }
        const cancelDel = card.querySelector('.mcp-del-cancel-btn');
        if (cancelDel) {
          cancelDel.addEventListener('click', () => {
            mcpPendingDeleteName = null;
            renderMcpServers();
          });
        }
        const confirmDel = card.querySelector('.mcp-del-confirm-btn');
        if (confirmDel) {
          confirmDel.addEventListener('click', async () => {
            try {
              const res = await fetch(`/api/studio/mcps/${encodeURIComponent(srv.name)}`, { method: 'DELETE' });
              const data = await res.json();
              if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
              delete mcpTestResults[srv.name];
              mcpPendingDeleteName = null;
              mcpServersCache = data.servers || [];
              renderMcpServers();
              showToast(`MCP "${srv.name}" excluído.`);
            } catch (err) {
              showToast(`Erro ao excluir MCP: ${err.message}`);
            }
          });
        }

        mcpServersListEl.appendChild(card);
      });
    }

    async function loadMcps(silent = false) {
      if (!silent) {
        mcpServersListEl.innerHTML = `<div class="py-10 text-center text-on-surface-variant text-[13px]">Carregando servidores MCP...</div>`;
      }
      try {
        const res = await fetch('/api/studio/mcps');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (data.config_path && mcpConfigPathEl) mcpConfigPathEl.textContent = data.config_path;
        mcpServersCache = Array.isArray(data.servers) ? data.servers : [];
        mcpTemplatesCache = Array.isArray(data.templates) ? data.templates : [];
        if (mcpPoolBadge && data.pool) {
          const p = data.pool;
          mcpPoolBadge.textContent = p.warm
            ? `Pool Quente · ${p.tools_count ?? 0} tools · ${p.warm_hits ?? 0} hits`
            : 'Auto-otimizado · Pool sob demanda';
        }
        renderMcpServers();
        renderMcpTemplates();
      } catch (err) {
        if (!silent) {
          mcpServersListEl.innerHTML = `<div class="py-8 text-center text-error text-[13px]">Erro ao carregar MCPs: ${escHtml(err.message)}</div>`;
        }
      }
    }

    function openMcpsModal(initialTab = 'installed') {
      mcpsModal.classList.remove('hidden');
      switchMcpTab(initialTab);
      loadMcps(false);
    }
    function closeMcpsModal() {
      mcpsModal.classList.add('hidden');
      mcpPendingDeleteName = null;
    }

    openMcpsBtn.addEventListener('click', () => openMcpsModal('installed'));
    closeMcpsModalBtn.addEventListener('click', closeMcpsModal);
    mcpsModal.addEventListener('click', closeMcpsModal);
    refreshMcpsBtn.addEventListener('click', () => loadMcps(false));
    if (optimizeMcpsBtn) {
      optimizeMcpsBtn.addEventListener('click', async () => {
        optimizeMcpsBtn.disabled = true;
        const origHtml = optimizeMcpsBtn.innerHTML;
        optimizeMcpsBtn.innerHTML = '<span class="material-symbols-outlined text-[15px] animate-spin">progress_activity</span><span class="hidden sm:inline">Otimizando...</span>';
        showToast('Pré-instalando pacotes MCP localmente e aquecendo o pool...');
        try {
          const res = await fetch('/api/studio/mcps/optimize', { method: 'POST' });
          const data = await res.json();
          if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
          mcpServersCache = Array.isArray(data.servers) ? data.servers : mcpServersCache;
          if (mcpPoolBadge && data.pool) {
            mcpPoolBadge.textContent = `Pool Quente · ${data.pool.tools_count ?? 0} tools · pronto`;
          }
          renderMcpServers();
          const count = Array.isArray(data.report) ? data.report.length : mcpServersCache.length;
          showToast(`${count} servidor(es) MCP otimizado(s) e pool pré-aquecido!`);
        } catch (err) {
          showToast(`Erro ao otimizar MCPs: ${err.message}`);
        } finally {
          optimizeMcpsBtn.disabled = false;
          optimizeMcpsBtn.innerHTML = origHtml;
        }
      });
    }

    document.querySelectorAll('.mcptab-btn').forEach(btn => {
      btn.addEventListener('click', () => switchMcpTab(btn.dataset.mcptab || 'installed'));
    });

    mcpFormResetBtn.addEventListener('click', resetMcpForm);

    mcpFormTestBtn.addEventListener('click', async () => {
      const name = mcpFormName.value.trim() || 'teste';
      const command = mcpFormCmd.value.trim();
      if (!command) {
        mcpFormFeedback.className = 'rounded-xl p-3 text-[12px] bg-error/12 border border-error/40 text-error';
        mcpFormFeedback.textContent = 'Informe o comando executável antes de testar.';
        mcpFormFeedback.classList.remove('hidden');
        return;
      }
      mcpFormTestBtn.disabled = true;
      mcpFormFeedback.className = 'rounded-xl p-0';
      mcpFormFeedback.innerHTML = renderMcpTestResultHtml({ loading: true });
      mcpFormFeedback.classList.remove('hidden');
      try {
        const res = await fetch('/api/studio/mcps/test', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name,
            command,
            args: parseMcpArgsInput(mcpFormArgs.value),
            env: parseMcpEnvInput(mcpFormEnv.value),
            disabled: false,
          }),
        });
        const data = await res.json();
        mcpFormFeedback.innerHTML = renderMcpTestResultHtml({
          loading: false,
          ok: !!data.ok,
          tools_count: data.tools_count ?? (data.tools ? data.tools.length : 0),
          tools: data.tools || [],
          latency_ms: data.latency_ms ?? 0,
          error: data.error || (res.ok ? null : `HTTP ${res.status}`),
        });
      } catch (err) {
        mcpFormFeedback.innerHTML = renderMcpTestResultHtml({ loading: false, ok: false, error: err.message });
      } finally {
        mcpFormTestBtn.disabled = false;
      }
    });

    mcpForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const name = mcpFormName.value.trim();
      const command = mcpFormCmd.value.trim();
      if (!name || !command) return;
      mcpFormSaveBtn.disabled = true;
      mcpFormFeedback.classList.add('hidden');
      try {
        const res = await fetch('/api/studio/mcps', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name,
            command,
            args: parseMcpArgsInput(mcpFormArgs.value),
            env: parseMcpEnvInput(mcpFormEnv.value),
            disabled: mcpEditingDisabled,
          }),
        });
        const data = await res.json();
        if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
        mcpServersCache = data.servers || [];
        delete mcpTestResults[name];
        resetMcpForm();
        renderMcpServers();
        switchMcpTab('installed');
        const opts = Array.isArray(data.optimizations) && data.optimizations.length
          ? ` (${data.optimizations.slice(0, 2).join(' · ')})`
          : '';
        showToast(`MCP "${name}" salvo e otimizado automaticamente!${opts}`);
      } catch (err) {
        mcpFormFeedback.className = 'rounded-xl p-3 text-[12px] bg-error/12 border border-error/40 text-error';
        mcpFormFeedback.textContent = `Erro ao salvar MCP: ${err.message}`;
        mcpFormFeedback.classList.remove('hidden');
      } finally {
        mcpFormSaveBtn.disabled = false;
      }
    });

    mcpImportBtn.addEventListener('click', async () => {
      const rawJson = mcpImportJson.value.trim();
      if (!rawJson) {
        mcpImportFeedback.className = 'rounded-xl p-3 text-[12px] bg-error/12 border border-error/40 text-error';
        mcpImportFeedback.textContent = 'Cole um JSON válido contendo "mcpServers" antes de importar.';
        mcpImportFeedback.classList.remove('hidden');
        return;
      }
      mcpImportBtn.disabled = true;
      mcpImportFeedback.classList.add('hidden');
      try {
        const res = await fetch('/api/studio/mcps/import', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ raw_json: rawJson }),
        });
        const data = await res.json();
        if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
        mcpServersCache = data.servers || [];
        mcpImportJson.value = '';
        renderMcpServers();
        switchMcpTab('installed');
        showToast(`Servidores MCP importados (${mcpServersCache.length} configurado(s))!`);
      } catch (err) {
        mcpImportFeedback.className = 'rounded-xl p-3 text-[12px] bg-error/12 border border-error/40 text-error';
        mcpImportFeedback.textContent = `Erro ao importar JSON: ${err.message}`;
        mcpImportFeedback.classList.remove('hidden');
      } finally {
        mcpImportBtn.disabled = false;
      }
    });

