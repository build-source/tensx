    // ---------- 6. Command Palette Rápida (Ctrl+K / Cmd+K) ----------
    const cmdPaletteModal = document.getElementById('cmd-palette-modal');
    const cmdPaletteInput = document.getElementById('cmd-palette-input');
    const cmdPaletteResults = document.getElementById('cmd-palette-results');
    const cmdPaletteHint = document.getElementById('cmd-palette-hint');
    const openCmdPaletteBtn = document.getElementById('open-cmd-palette-btn');
    const closeCmdPaletteBtn = document.getElementById('close-cmd-palette-btn');

    const CMD_PALETTE_QUICK_ACTIONS = [
      { id: 'cmd_guide', icon: 'menu_book', title: 'Guia do TensX (/guia)', sub: 'Como funciona, recursos, comandos e boas práticas', keywords: 'guia ajuda help manual tutorial como usar', run: () => window.openGuideModal && window.openGuideModal('overview') },
      { id: 'cmd_project', icon: 'folder_special', title: '/project', sub: 'Alternar Projeto / Procurar pasta no PC', keywords: 'projeto project workspace pasta folder', run: () => window.openProjectsModal && window.openProjectsModal() },
      { id: 'cmd_skills', icon: 'auto_fix_high', title: '/skills', sub: 'Gerenciar Skills (Conversa · Projeto · Global)', keywords: 'skills skill.md templates', run: () => window.openSkillsModal && window.openSkillsModal('conversation') },
      { id: 'cmd_new', icon: 'add_comment', title: 'Nova conversa', sub: 'Iniciar conversa limpa', keywords: 'new chat nova conversa criar', run: () => createNewConversation(true) },
      { id: 'cmd_compact', icon: 'compress', title: '/compact', sub: 'Compactar contexto da conversa atual', keywords: 'compact resumir contexto tokens', run: () => tryHandleSlashCommand('/compact') },
      { id: 'cmd_agent', icon: 'smart_toy', title: '/agent', sub: 'Alternar Modo Agente Local', keywords: 'agent agente ferramentas local', run: () => tryHandleSlashCommand('/agent') },
      { id: 'cmd_browser', icon: 'language', title: '/browser', sub: 'Abrir Navegador Interno (Chrome CDP)', keywords: 'browser navegador chrome web', run: () => tryHandleSlashCommand('/browser') },
      { id: 'cmd_terminal', icon: 'terminal', title: '/terminal', sub: 'Abrir Terminal PTY Interativo & Tarefas', keywords: 'terminal pty shell bash comando', run: () => tryHandleSlashCommand('/terminal') },
      { id: 'cmd_files', icon: 'folder_open', title: '/files', sub: 'Abrir Explorador e Editor de Arquivos', keywords: 'files arquivos arvore explorer editor', run: () => tryHandleSlashCommand('/files') },
      { id: 'cmd_grep', icon: 'manage_search', title: 'Buscar no Workspace', sub: 'Pesquisa global no código (Ctrl+Shift+F)', keywords: 'grep buscar workspace search global', run: () => window.openWorkspaceGrep && window.openWorkspaceGrep() },
      { id: 'cmd_artifacts', icon: 'description', title: '/artifacts', sub: 'Abrir Artifacts versionados & Planos', keywords: 'artifacts planos specs diff', run: () => tryHandleSlashCommand('/artifacts') },
      { id: 'cmd_review_ui', icon: 'difference', title: '/review-ui', sub: 'Revisar alterações Git (Hunk a Hunk)', keywords: 'review diff git hunks stage revert', run: () => tryHandleSlashCommand('/review-ui') },
      { id: 'cmd_workflows', icon: 'account_tree', title: '/workflows', sub: 'Abrir Workflows multi-etapas', keywords: 'workflows pipelines automacao', run: () => tryHandleSlashCommand('/workflows') },
      { id: 'cmd_hooks', icon: 'webhook', title: '/hooks', sub: 'Gerenciar Hooks & Bundles na Central IA', keywords: 'hooks bundles agents.md claude.md', run: () => tryHandleSlashCommand('/hooks') },
      { id: 'cmd_export', icon: 'download', title: '/export', sub: 'Exportar conversa atual (.md)', keywords: 'export exportar markdown json', run: () => tryHandleSlashCommand('/export md') },
      { id: 'cmd_swarm', icon: 'groups', title: '/swarm', sub: 'Abrir Orquestrador Multi-Agente (Swarm)', keywords: 'swarm multi agente equipe worktree', run: () => tryHandleSlashCommand('/swarm') },
      { id: 'cmd_schedules', icon: 'schedule', title: '/schedule', sub: 'Visualizar e gerenciar Agendamentos', keywords: 'schedule agendamento cron automacao', run: () => openSidePane('schedules') },
      { id: 'cmd_mcps', icon: 'hub', title: '/mcps', sub: 'Gerenciar servidores MCP', keywords: 'mcps mcp servidores tools', run: () => tryHandleSlashCommand('/mcps') },
      { id: 'cmd_opt_mcps', icon: 'bolt', title: 'Otimizar MCPs', sub: 'Pré-instalar pacotes MCP e aquecer o pool', keywords: 'otimizar mcps aquecer pool warmup', run: () => { if (optimizeMcpsBtn) { openMcpsModal('installed'); setTimeout(() => optimizeMcpsBtn.click(), 120); } else { fetch('/api/studio/mcps/optimize', { method: 'POST' }).then(() => showToast('Pool MCP otimizado!')).catch(() => {}); } } },
      { id: 'cmd_cache', icon: 'auto_awesome_mosaic', title: '/cache', sub: 'Abrir Cache de Contexto FTS5', keywords: 'cache memoria fts5 central', run: () => tryHandleSlashCommand('/cache') },
      { id: 'cmd_remote', icon: 'smartphone', title: '/remote', sub: 'Abrir Controle Remoto (QR Code / Túnel)', keywords: 'remote celular qr code tunel', run: () => tryHandleSlashCommand('/remote') },
    ];

    let cmdPaletteItems = [];
    let cmdPaletteActiveIdx = 0;
    let cmdPaletteFileResults = [];
    let cmdPaletteFtsResults = [];
    let cmdPaletteSearchSeq = 0;
    let cmdPaletteFileTimer = null;

    function isCmdPaletteOpen() {
      return !!(cmdPaletteModal && !cmdPaletteModal.classList.contains('hidden'));
    }

    function openCmdPalette() {
      if (!cmdPaletteModal) return;
      if (modelDropdown) modelDropdown.classList.add('hidden');
      cmdPaletteModal.classList.remove('hidden');
      cmdPaletteInput.value = '';
      cmdPaletteFileResults = [];
      cmdPaletteFtsResults = [];
      cmdPaletteActiveIdx = 0;
      renderCmdPalette();
      requestAnimationFrame(() => cmdPaletteInput.focus());
    }

    function closeCmdPalette(restoreFocus = true) {
      if (!cmdPaletteModal || cmdPaletteModal.classList.contains('hidden')) return;
      cmdPaletteModal.classList.add('hidden');
      clearTimeout(cmdPaletteFileTimer);
      if (restoreFocus && promptInput) promptInput.focus();
    }

    function toggleCmdPalette() {
      if (isCmdPaletteOpen()) closeCmdPalette(true);
      else openCmdPalette();
    }

    async function insertFileMentionFromPalette(f) {
      const prefix = (promptInput.value && !/\s$/.test(promptInput.value)) ? ' ' : '';
      promptInput.value = `${promptInput.value}${prefix}@${f.path} `;
      autoResizeTextarea();
      promptInput.focus();
      try {
        const r = await fetch('/api/studio/files/read', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: f.path, cwd: agentCwd || undefined, max_chars: 6000 }),
        });
        if (r.ok) {
          const sn = await r.json();
          addMentionChip(f.path, sn.content || '');
        }
      } catch {}
    }

    function renderCmdPalette() {
      if (!cmdPaletteResults) return;
      const qRaw = (cmdPaletteInput.value || '').trim();
      const q = qRaw.toLowerCase();

      const sections = [];
      const flat = [];

      const matchedCmds = CMD_PALETTE_QUICK_ACTIONS.filter(a =>
        !q || a.title.toLowerCase().includes(q) || a.sub.toLowerCase().includes(q) || a.keywords.includes(q)
      );
      if (matchedCmds.length) {
        sections.push({
          label: 'Comandos rápidos',
          items: matchedCmds.map(a => ({
            icon: a.icon,
            tone: 'text-primary',
            title: a.title,
            sub: a.sub,
            badge: '',
            onSelect: () => {
              closeCmdPalette(false);
              a.run();
            },
          })),
        });
      }

      const matchedConvs = conversations
        .filter(c => !q || (c.title || '').toLowerCase().includes(q) || (c.model || '').toLowerCase().includes(q))
        .slice(0, q ? 10 : 6);
      if (matchedConvs.length) {
        sections.push({
          label: 'Conversas recentes',
          items: matchedConvs.map(c => ({
            icon: 'chat_bubble_outline',
            tone: c.id === activeConvId ? 'text-primary' : 'text-on-surface-variant',
            title: c.title || 'Nova conversa',
            sub: c.model || '',
            badge: c.id === activeConvId ? 'Atual' : '',
            onSelect: () => {
              closeCmdPalette(false);
              selectConversation(c.id);
              if (typeof closeMobileSidebar === 'function') closeMobileSidebar();
            },
          })),
        });
      }

      if (qRaw.length >= 2 && cmdPaletteFtsResults.length > 0) {
        sections.push({
          label: 'Mensagens encontradas (FTS5)',
          items: cmdPaletteFtsResults.map(h => ({
            icon: 'forum',
            tone: 'text-primary',
            title: h.title || 'Conversa',
            sub: `${h.role === 'user' ? 'Você' : 'IA'}: ${(h.snippet || '').replace(/«|»/g, '')}`,
            badge: h.folder || 'FTS5',
            onSelect: () => {
              closeCmdPalette(false);
              selectConversation(h.conversation_id);
              if (typeof closeMobileSidebar === 'function') closeMobileSidebar();
            },
          })),
        });
      }

      if (qRaw.length >= 2 && cmdPaletteFileResults.length > 0) {
        sections.push({
          label: 'Arquivos do workspace',
          items: cmdPaletteFileResults.map(f => ({
            icon: f.is_dir ? 'folder' : 'description',
            tone: 'text-secondary',
            title: `@${f.path}`,
            sub: f.is_dir ? 'Pasta do workspace' : fmtBytes(f.size_bytes),
            badge: 'Inserir',
            onSelect: () => {
              closeCmdPalette(false);
              insertFileMentionFromPalette(f);
            },
          })),
        });
      }

      cmdPaletteResults.innerHTML = '';
      if (!sections.length) {
        cmdPaletteItems = [];
        cmdPaletteActiveIdx = 0;
        cmdPaletteResults.innerHTML = '<div class="py-8 text-center text-[12.5px] text-outline">Nenhum comando, conversa ou arquivo encontrado.</div>';
        return;
      }

      for (const sec of sections) {
        const hdr = document.createElement('div');
        hdr.className = 'px-2.5 pt-2 pb-1 text-[10px] font-semibold uppercase tracking-wider text-outline';
        hdr.textContent = sec.label;
        cmdPaletteResults.appendChild(hdr);
        for (const item of sec.items) {
          const idx = flat.length;
          flat.push(item);
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.dataset.cpIdx = String(idx);
          btn.className = 'cmd-palette-row w-full flex items-center justify-between gap-2.5 px-2.5 py-2 rounded-xl text-left transition-colors min-w-0';
          btn.innerHTML = `
            <span class="flex items-center gap-2.5 min-w-0 flex-1">
              <span class="material-symbols-outlined text-[17px] ${item.tone} shrink-0">${item.icon}</span>
              <span class="flex flex-col min-w-0">
                <span class="text-[12.5px] font-medium text-on-surface truncate">${escHtml(item.title)}</span>
                ${item.sub ? `<span class="text-[11px] text-on-surface-variant truncate">${escHtml(item.sub)}</span>` : ''}
              </span>
            </span>
            ${item.badge ? `<span class="px-1.5 py-0.5 rounded bg-surface-container-lowest border border-outline-variant/60 font-mono text-[10px] text-outline shrink-0">${escHtml(item.badge)}</span>` : ''}
          `;
          btn.addEventListener('mouseenter', () => {
            cmdPaletteActiveIdx = idx;
            highlightCmdPaletteRow();
          });
          btn.addEventListener('click', () => item.onSelect());
          cmdPaletteResults.appendChild(btn);
        }
      }

      cmdPaletteItems = flat;
      if (cmdPaletteActiveIdx >= cmdPaletteItems.length) cmdPaletteActiveIdx = 0;
      highlightCmdPaletteRow();
    }

    function highlightCmdPaletteRow() {
      const rows = cmdPaletteResults.querySelectorAll('.cmd-palette-row');
      rows.forEach((row, i) => {
        const active = i === cmdPaletteActiveIdx;
        row.classList.toggle('bg-primary/14', active);
        row.classList.toggle('border', active);
        row.classList.toggle('border-primary/30', active);
        row.classList.toggle('hover:bg-surface-container-high', !active);
        if (active) row.scrollIntoView({ block: 'nearest' });
      });
    }

    async function searchCmdPaletteFiles(q) {
      const seq = ++cmdPaletteSearchSeq;
      if (cmdPaletteHint) cmdPaletteHint.textContent = 'Buscando arquivos e mensagens (FTS5)...';
      try {
        const qs = new URLSearchParams({ q, limit: '10' });
        if (agentCwd) qs.set('cwd', agentCwd);
        const ftsQs = new URLSearchParams({ q, limit: '8' });
        const [filesRes, ftsRes] = await Promise.allSettled([
          fetch('/api/studio/files/search?' + qs.toString()),
          fetch('/api/studio/conversations/search?' + ftsQs.toString()),
        ]);
        if (seq !== cmdPaletteSearchSeq) return;
        cmdPaletteFileResults = (filesRes.status === 'fulfilled' && filesRes.value.ok)
          ? ((await filesRes.value.json()).files || []) : [];
        cmdPaletteFtsResults = (ftsRes.status === 'fulfilled' && ftsRes.value.ok)
          ? ((await ftsRes.value.json()).hits || []) : [];
        if (cmdPaletteHint) {
          cmdPaletteHint.textContent = (cmdPaletteFileResults.length || cmdPaletteFtsResults.length)
            ? `${cmdPaletteFileResults.length} arquivo(s) · ${cmdPaletteFtsResults.length} mensagem(ns) FTS5`
            : 'Nenhum resultado correspondente';
        }
        renderCmdPalette();
      } catch {
        if (seq === cmdPaletteSearchSeq && cmdPaletteHint) {
          cmdPaletteHint.textContent = 'Digite ≥ 2 letras para buscar';
        }
      }
    }

    if (cmdPaletteModal && cmdPaletteInput) {
      cmdPaletteModal.addEventListener('click', () => closeCmdPalette(true));
      if (openCmdPaletteBtn) openCmdPaletteBtn.addEventListener('click', openCmdPalette);
      if (closeCmdPaletteBtn) closeCmdPaletteBtn.addEventListener('click', () => closeCmdPalette(true));
      cmdPaletteInput.addEventListener('input', () => {
        const q = cmdPaletteInput.value.trim();
        cmdPaletteActiveIdx = 0;
        clearTimeout(cmdPaletteFileTimer);
        if (q.length >= 2) {
          cmdPaletteFileTimer = setTimeout(() => searchCmdPaletteFiles(q), 140);
        } else {
          cmdPaletteSearchSeq++;
          cmdPaletteFileResults = [];
          cmdPaletteFtsResults = [];
          if (cmdPaletteHint) cmdPaletteHint.textContent = 'Digite ≥ 2 letras para buscar arquivos e mensagens';
        }
        renderCmdPalette();
      });
      cmdPaletteInput.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowDown') {
          e.preventDefault();
          if (cmdPaletteItems.length) {
            cmdPaletteActiveIdx = (cmdPaletteActiveIdx + 1) % cmdPaletteItems.length;
            highlightCmdPaletteRow();
          }
        } else if (e.key === 'ArrowUp') {
          e.preventDefault();
          if (cmdPaletteItems.length) {
            cmdPaletteActiveIdx = (cmdPaletteActiveIdx - 1 + cmdPaletteItems.length) % cmdPaletteItems.length;
            highlightCmdPaletteRow();
          }
        } else if (e.key === 'Enter') {
          e.preventDefault();
          const sel = cmdPaletteItems[cmdPaletteActiveIdx];
          if (sel) sel.onSelect();
        } else if (e.key === 'Escape') {
          e.preventDefault();
          e.stopPropagation();
          closeCmdPalette(true);
        }
      });
    }

    // 5E. Workspaces
    async function loadWorkspacesHub() {
      const res = await fetch('/api/studio/workspaces');
      if (!res.ok) return;
      const data = await res.json();
      const list = document.getElementById('workspaces-list');
      const items = data.workspaces || [];
      if (!items.length) { list.innerHTML = '<div class="py-6 text-center text-[12px] text-outline">Nenhum workspace salvo ainda.</div>'; return; }
      list.innerHTML = '';
      for (const w of items) {
        const isCur = agentCwd === w.cwd;
        const row = document.createElement('div');
        row.className = `p-3 rounded-xl bg-surface-container-low border ${isCur ? 'border-secondary/60' : 'border-outline-variant/60'} flex items-center justify-between gap-3`;
        row.innerHTML = `<div class="min-w-0 flex-1"><div class="text-[12.5px] font-semibold text-on-surface">${escHtml(w.name)} ${isCur ? '<span class="text-[10px] text-secondary font-mono">(ativo)</span>' : ''}</div><div class="font-mono text-[11px] text-outline truncate">${escHtml(w.cwd)}</div></div><div class="flex gap-1.5 shrink-0"><button type="button" class="use-ws-btn px-2.5 py-1 rounded-lg bg-secondary/15 hover:bg-secondary/25 text-secondary text-[11.5px] font-semibold">Usar</button><button type="button" class="del-ws-btn px-2 py-1 rounded-lg bg-surface-container hover:text-error text-[11px]">Excluir</button></div>`;
        row.querySelector('.use-ws-btn').addEventListener('click', async () => {
          if (typeof window.activateStudioProject === 'function') {
            await window.activateStudioProject(w.cwd, w.name);
          } else {
            agentCwd = w.cwd;
            agentCwdInput.value = w.cwd;
            localStorage.setItem(AGENT_PREF_CWD, w.cwd);
            showToast(`Workspace ativo: ${w.name}`);
            if (activeSideTab === 'files') loadExplorerTree('');
          }
          loadWorkspacesHub();
        });
        row.querySelector('.del-ws-btn').addEventListener('click', async () => {
          await fetch(`/api/studio/workspaces/${encodeURIComponent(w.id)}`, { method: 'DELETE' });
          loadWorkspacesHub();
        });
        list.appendChild(row);
      }
    }
    document.getElementById('ws-add-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const name = document.getElementById('ws-name').value.trim();
      const cwd = document.getElementById('ws-cwd').value.trim();
      if (!name || !cwd) return;
      const id = name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 48) || ('ws_' + Date.now());
      await fetch('/api/studio/workspaces', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id, name, cwd, model: selectedModel || null, approval_mode: agentApprovalMode || 'workspace', description: '' }),
      });
      document.getElementById('ws-name').value = '';
      document.getElementById('ws-cwd').value = '';
      loadWorkspacesHub();
      if (typeof window.refreshProjectsUi === 'function') window.refreshProjectsUi();
      showToast('Workspace salvo!');
    });

    // ---------- 6. Mobile Zoom Lock + PWA Service Worker & Native Install Prompt ----------
    ['gesturestart', 'gesturechange', 'gestureend'].forEach(ev => {
      document.addEventListener(ev, (e) => e.preventDefault(), { passive: false });
    });
    document.addEventListener('touchstart', (e) => {
      if (e.touches && e.touches.length > 1) e.preventDefault();
    }, { passive: false });
    let lastTouchEndAt = 0;
    document.addEventListener('touchend', (e) => {
      const now = Date.now();
      if (now - lastTouchEndAt <= 300) {
        e.preventDefault();
      }
      lastTouchEndAt = now;
    }, { passive: false });

    const pwaInstallBtn = document.getElementById('pwa-install-btn');
    let deferredPwaPrompt = null;
    if ('serviceWorker' in navigator) {
      window.addEventListener('load', () => {
        navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch(() => {});
      });
    }
    window.addEventListener('beforeinstallprompt', (e) => {
      e.preventDefault();
      deferredPwaPrompt = e;
      if (pwaInstallBtn) {
        pwaInstallBtn.classList.remove('hidden');
        pwaInstallBtn.classList.add('flex');
      }
    });
    window.addEventListener('appinstalled', () => {
      deferredPwaPrompt = null;
      if (pwaInstallBtn) {
        pwaInstallBtn.classList.add('hidden');
        pwaInstallBtn.classList.remove('flex');
      }
      showToast('TensX Studio instalado como aplicativo PWA!');
    });
    if (pwaInstallBtn) {
      pwaInstallBtn.addEventListener('click', async () => {
        if (!deferredPwaPrompt) return;
        deferredPwaPrompt.prompt();
        const choice = await deferredPwaPrompt.userChoice;
        if (choice && choice.outcome === 'accepted') {
          pwaInstallBtn.classList.add('hidden');
          pwaInstallBtn.classList.remove('flex');
        }
        deferredPwaPrompt = null;
      });
    }

    // ---------- Sincronização em Tempo Real entre Dispositivos (PC <-> Celular) ----------
    function isUntouchedEmptyDraftConv(conv) {
      if (!conv) return true;
      const count = conv.messages ? conv.messages.length : (conv.messageCount || 0);
      const hasInput = !!(promptInput && promptInput.value && promptInput.value.trim().length > 0);
      return count === 0 && !isGenerating && !hasInput && !pendingImg;
    }

    let pendingSync = false;
    let pendingSyncId = null;
    async function syncConversationsFromServer(changedId = null) {
      if (syncRefreshInFlight) {
        pendingSync = true;
        pendingSyncId = changedId || pendingSyncId;
        return;
      }
      syncRefreshInFlight = true;
      try {
        const res = await fetch('/api/studio/conversations', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        const serverList = (data.conversations || []).map(normalizeConvFromServer);

        const prevById = new Map(conversations.map(c => [c.id, c]));
        const curActiveBefore = getActiveConv();
        const untouchedEmpty = isUntouchedEmptyDraftConv(curActiveBefore);

        let activeNeedsReload = false;
        const merged = serverList.map(sc => {
          const prev = prevById.get(sc.id);
          const sameVersion = prev && prev.revision === sc.revision;
          // Uma atualização remota nunca substitui a geração ou um conflito local pendente.
          if (prev && (sameVersion || isConvGenerating(sc.id) || prev.syncConflict || conversationSaves.has(prev))) {
            return prev;
          }
          if (sc.id === activeConvId) {
            activeNeedsReload = true;
          }
          return sc;
        });

        // Se o dispositivo estava em um rascunho vazio não salvo e chegou mensagem em outro dispositivo, acompanha automaticamente
        let targetSwitchId = null;
        if (untouchedEmpty && merged.length > 0) {
          if (changedId && merged.some(c => c.id === changedId)) {
            targetSwitchId = changedId;
          } else if (curActiveBefore && merged[0].updatedAt > (curActiveBefore.createdAt || 0) && merged[0].messageCount > 0) {
            targetSwitchId = merged[0].id;
          }
        }

        for (const prev of conversations) {
          if (!merged.some(c => c.id === prev.id) && (isConvGenerating(prev.id) || prev.syncConflict || conversationSaves.has(prev))) {
            merged.unshift(prev);
          }
        }
        if (targetSwitchId) {
          activeConvId = targetSwitchId;
          activeNeedsReload = true;
        } else if (curActiveBefore && !merged.some(c => c.id === curActiveBefore.id)) {
          // Mantém o rascunho local ativo (ou conversa em geração)
          merged.unshift(curActiveBefore);
        }

        conversations = merged;
        if (activeNeedsReload && activeConvId && !isConvGenerating(activeConvId)) {
          const reloadId = activeConvId;
          const detail = await fetchConversationDetail(reloadId);
          const current = conversations.find(c => c.id === reloadId);
          if (detail && activeConvId === reloadId && !isConvGenerating(reloadId) &&
              !current?.syncConflict && !conversationSaves.has(current || {})) {
            const idx = conversations.findIndex(c => c.id === reloadId);
            if (idx >= 0) conversations[idx] = detail;
            else conversations.unshift(detail);
            const nearBottom = (chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight) < 220;
            renderActiveConversation();
            if (nearBottom || targetSwitchId) {
              chatScroll.scrollTop = chatScroll.scrollHeight;
            }
          }
        }
        renderSidebar();
      } catch (e) {
        // Silencioso em quedas momentâneas de rede móvel
      } finally {
        syncRefreshInFlight = false;
        if (pendingSync) {
          const nextId = pendingSyncId;
          pendingSync = false;
          pendingSyncId = null;
          queueMicrotask(() => syncConversationsFromServer(nextId));
        }
      }
    }

    async function handleRemoteStreamEvent(ev) {
      if (!ev || !ev.id || isGenerating) return;
      const curActive = getActiveConv();
      if (ev.id !== activeConvId) {
        if (isUntouchedEmptyDraftConv(curActive)) {
          await syncConversationsFromServer(ev.id);
        } else {
          return;
        }
      }
      if (ev.id !== activeConvId) return;

      const nearBottom = (chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight) < 220;
      welcomeView.classList.add('hidden');
      messagesFeed.classList.remove('hidden');

      if (!remoteStreamUi || remoteStreamUi.convId !== ev.id || !remoteStreamUi.ui.root.isConnected) {
        const stubMsg = {
          role: 'assistant',
          content: ev.content || '',
          thinking: ev.thinking || '',
          meta: 'Sincronizando ao vivo de outro dispositivo...',
          attachments: [],
        };
        const ui = buildAssistantBlock(stubMsg, false);
        messagesFeed.appendChild(ui.root);
        remoteStreamUi = { convId: ev.id, ui };
      }

      const ui = remoteStreamUi.ui;
      if (ev.thinking) {
        ui.thinkBox.classList.remove('hidden');
        ui.thinkBody.textContent = ev.thinking;
        ui.thinkLabel.textContent = 'Raciocínio (ao vivo)';
      }
      if (ev.content) {
        ui.mdBody.innerHTML = renderMarkdown(ev.content);
      } else if (!ev.thinking) {
        ui.mdBody.innerHTML = `<span class="inline-flex items-center gap-1.5 text-outline text-[13px]"><span class="w-2 h-2 rounded-full bg-primary stream-dot"></span>Respondendo em outro dispositivo...</span>`;
      }
      ui.metaStrip.textContent = ev.done ? (ev.meta || 'Sincronizado') : 'Sincronizando ao vivo de outro dispositivo...';
      if (nearBottom) {
        chatScroll.scrollTop = chatScroll.scrollHeight;
      }
      if (ev.done && typeof hydrateRichBlocks === 'function') {
        hydrateRichBlocks(ui.mdBody);
      }
    }

    function startRealtimeSync() {
      if (syncEventSource) {
        try { syncEventSource.close(); } catch {}
        syncEventSource = null;
      }
      if (syncReconnectTimer) {
        clearTimeout(syncReconnectTimer);
        syncReconnectTimer = null;
      }
      try {
        const es = new EventSource('/api/studio/sync/events');
        syncEventSource = es;
        let hasConnectedOnce = false;
        es.onmessage = (msg) => {
          let ev;
          try { ev = JSON.parse(msg.data); } catch { return; }
          if (!ev || !ev.type) return;
          if (ev.type === 'connected') {
            if (hasConnectedOnce && !isGenerating) {
              syncConversationsFromServer(null);
            }
            hasConnectedOnce = true;
            return;
          }
          if (ev.client_id && ev.client_id === STUDIO_CLIENT_ID) return;
          if (ev.type === 'conversation_updated') {
            syncConversationsFromServer(ev.id || null);
          } else if (ev.type === 'conversation_deleted') {
            const delId = ev.id;
            conversations = conversations.filter(c => c.id !== delId);
            if (conversations.length === 0) {
              createNewConversation(false);
            } else if (activeConvId === delId) {
              selectConversation(conversations[0].id);
            } else {
              renderSidebar();
            }
          } else if (ev.type === 'conversation_stream') {
            handleRemoteStreamEvent(ev);
          } else if (ev.type === 'notification') {
            if (typeof window.dispatchStudioNotification === 'function') {
              window.dispatchStudioNotification(ev.title || 'TensX Studio', ev.body || '', ev.tag || 'tensx_sse');
            }
          } else if (ev.type === 'resync') {
            syncConversationsFromServer(null);
          }
        };
        es.onerror = () => {
          try { es.close(); } catch {}
          if (syncEventSource === es) syncEventSource = null;
          if (!syncReconnectTimer) {
            syncReconnectTimer = setTimeout(() => {
              syncReconnectTimer = null;
              startRealtimeSync();
              if (!document.hidden && !isGenerating) syncConversationsFromServer(null);
            }, 3000);
          }
        };
      } catch {}
    }

    let telemetryPollTimer = null;
    function startTelemetryPolling() {
      if (telemetryPollTimer) return;
      telemetryPollTimer = setInterval(() => {
        if (!document.hidden) pollTelemetry();
      }, 5000);
    }
    function stopTelemetryPolling() {
      if (telemetryPollTimer) {
        clearInterval(telemetryPollTimer);
        telemetryPollTimer = null;
      }
    }

    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        stopTelemetryPolling();
        return;
      }
      pollTelemetry();
      startTelemetryPolling();
      if (!isGenerating) {
        syncConversationsFromServer(null);
        if (!syncEventSource || syncEventSource.readyState === 2) {
          startRealtimeSync();
        }
      }
    });
    window.addEventListener('focus', () => {
      if (!document.hidden) {
        pollTelemetry();
        startTelemetryPolling();
      }
      if (!isGenerating) syncConversationsFromServer(null);
    });
    setInterval(() => {
      // Alguns proxies mantêm o SSE aberto sem entregar eventos. Reconciliar também nesse caso.
      if (!document.hidden) {
        syncConversationsFromServer(null);
      }
    }, 10000);

    // ---------- Web Notifications Toggle & Dispatcher ----------
    const notifyToggleBtn = document.getElementById('btn-notify-toggle');
    const NOTIFY_PREF_KEY = 'tensx_notify_enabled';
    let notifyEnabled = localStorage.getItem(NOTIFY_PREF_KEY) === '1';

    function renderNotifyButton() {
      if (!notifyToggleBtn) return;
      const on = notifyEnabled && typeof Notification !== 'undefined' && Notification.permission === 'granted';
      notifyToggleBtn.classList.toggle('text-primary', on);
      notifyToggleBtn.classList.toggle('bg-primary/15', on);
      notifyToggleBtn.title = on ? 'Notificações ativas (clique para desativar)' : 'Ativar notificações do navegador';
    }

    window.dispatchStudioNotification = async function (title, body, tag = 'tensx') {
      if (!notifyEnabled || typeof Notification === 'undefined' || Notification.permission !== 'granted') return;
      if (!document.hidden && tag !== 'tensx_test') return;
      try {
        if ('serviceWorker' in navigator) {
          const reg = await navigator.serviceWorker.getRegistration();
          if (reg && reg.showNotification) {
            await reg.showNotification(title, { body, tag, icon: '/icon-192.png' });
            return;
          }
        }
        new Notification(title, { body, tag, icon: '/icon-192.png' });
      } catch {}
    };

    if (notifyToggleBtn) {
      renderNotifyButton();
      notifyToggleBtn.addEventListener('click', async () => {
        if (typeof Notification === 'undefined') {
          showToast('Este navegador não suporta Web Notifications.');
          return;
        }
        if (notifyEnabled && Notification.permission === 'granted') {
          notifyEnabled = false;
          localStorage.setItem(NOTIFY_PREF_KEY, '0');
          renderNotifyButton();
          showToast('Notificações desativadas.');
          return;
        }
        const perm = await Notification.requestPermission();
        if (perm === 'granted') {
          notifyEnabled = true;
          localStorage.setItem(NOTIFY_PREF_KEY, '1');
          renderNotifyButton();
          showToast('Notificações ativadas!');
          window.dispatchStudioNotification('TensX Studio', 'Notificações ativadas para conclusões do agente e agendamentos.', 'tensx_test');
        } else {
          showToast('Permissão de notificação negada pelo navegador.');
        }
      });
    }

    // ---------- Boot ----------
    setThink(false);
    setAgentMode(agentModeEnabled);
    loadAgentInfo();
    loadRemoteStatus();
    loadRulesHub().catch(() => {});
    loadSchedulesHub().catch(() => {});
    loadConversations().then(() => startRealtimeSync());
    loadModels();
    pollTelemetry();
    checkForUpdates(false, true);
    if (!document.hidden) startTelemetryPolling();
