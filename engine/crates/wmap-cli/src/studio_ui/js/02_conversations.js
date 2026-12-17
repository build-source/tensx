    // ---------- Conversations Persistence (Local SQLite API) ----------
    const MIGRATED_KEY = 'wmap_studio_sqlite_migrated_v1';

    function fmtBytes(bytes) {
      if (!bytes && bytes !== 0) return '';
      if (bytes < 1024) return `${bytes} B`;
      if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    function openLightbox(src, caption) {
      const lb = document.getElementById('img-lightbox');
      document.getElementById('lightbox-img').src = src;
      document.getElementById('lightbox-caption').textContent = caption || '';
      lb.classList.remove('hidden');
    }
    function closeLightbox() {
      const lb = document.getElementById('img-lightbox');
      lb.classList.add('hidden');
      document.getElementById('lightbox-img').src = '';
    }
    document.getElementById('img-lightbox').addEventListener('click', closeLightbox);
    document.getElementById('lightbox-close').addEventListener('click', closeLightbox);
    document.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (typeof toggleCmdPalette === 'function') toggleCmdPalette();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && !e.altKey && e.key.toLowerCase() === 'f') {
        e.preventDefault();
        if (typeof window.openWorkspaceGrep === 'function') window.openWorkspaceGrep();
        return;
      }
      if (e.key === 'Escape') {
        if (typeof clearPendingDeleteConv === 'function') clearPendingDeleteConv();
        if (typeof closeCmdPalette === 'function') closeCmdPalette(false);
        if (modelDropdown) modelDropdown.classList.add('hidden');
        if (typeof remoteModal !== 'undefined' && remoteModal) remoteModal.classList.add('hidden');
        if (typeof hubModal !== 'undefined' && hubModal) hubModal.classList.add('hidden');
        closeLightbox();
        closeDeleteModelModal();
        closeModelsModal();
        closeUpdateModal();
        if (typeof closeMcpsModal === 'function') closeMcpsModal();
        if (typeof closeAuditModal === 'function') closeAuditModal();
      }
    });

    function normalizeMessageFromServer(m) {
      return {
        role: m.role,
        content: m.content || '',
        thinking: m.thinking || '',
        meta: m.meta || '',
        attachments: Array.isArray(m.attachments) ? m.attachments : [],
      };
    }

    function normalizeConvFromServer(c) {
      return {
        id: c.id,
        title: c.title || 'Nova conversa',
        model: c.model || '',
        createdAt: c.created_at || Date.now(),
        updatedAt: c.updated_at || Date.now(),
        pinned: !!c.pinned,
        starred: !!c.starred,
        tags: Array.isArray(c.tags) ? c.tags : [],
        folder: c.folder || '',
        messageCount: typeof c.message_count === 'number' ? c.message_count : (Array.isArray(c.messages) ? c.messages.length : 0),
        messages: Array.isArray(c.messages) ? c.messages.map(normalizeMessageFromServer) : null,
      };
    }

    function sortConversationsList() {
      conversations.sort((a, b) => {
        const pa = a.pinned ? 1 : 0;
        const pb = b.pinned ? 1 : 0;
        if (pa !== pb) return pb - pa;
        return (b.updatedAt || 0) - (a.updatedAt || 0);
      });
    }

    const STUDIO_CLIENT_ID = 'cli_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 8);
    let lastLiveSyncSentAt = 0;
    let remoteStreamUi = null;
    let syncEventSource = null;
    let syncReconnectTimer = null;
    let syncRefreshInFlight = false;

    function pushLiveSyncSnapshot(conv, thinking, content, meta, done = false, force = false) {
      if (!conv || !conv.id) return;
      const now = Date.now();
      if (!done && !force && now - lastLiveSyncSentAt < 250) return;
      lastLiveSyncSentAt = now;
      fetch('/api/studio/sync/live', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-WMap-Client-Id': STUDIO_CLIENT_ID,
        },
        body: JSON.stringify({
          id: conv.id,
          title: conv.title || 'Nova conversa',
          model: selectedModel || conv.model || '',
          thinking: thinking || '',
          content: content || '',
          meta: meta || 'Gerando...',
          done: !!done,
        }),
      }).catch(() => {});
    }

    async function fetchConversationDetail(id) {
      const res = await fetch(`/api/studio/conversations/${encodeURIComponent(id)}`, { cache: 'no-store' });
      if (!res.ok) return null;
      const data = await res.json();
      return normalizeConvFromServer(data);
    }

    async function persistConversation(conv) {
      if (!conv) return;
      const payload = {
        title: conv.title || 'Nova conversa',
        model: conv.model || selectedModel || '',
        created_at: conv.createdAt || Date.now(),
        updated_at: conv.updatedAt || Date.now(),
        pinned: typeof conv.pinned === 'boolean' ? conv.pinned : undefined,
        starred: typeof conv.starred === 'boolean' ? conv.starred : undefined,
        tags: Array.isArray(conv.tags) ? conv.tags : undefined,
        folder: typeof conv.folder === 'string' ? conv.folder : undefined,
        messages: (conv.messages || []).map(m => ({
          role: m.role,
          content: m.content || '',
          thinking: m.thinking || '',
          meta: m.meta || '',
          attachments: (m.attachments || []).map(att => {
            if (att.id && !att.pendingDataBase64) {
              return { id: att.id, filename: att.filename, mime_type: att.mime_type };
            }
            return {
              id: att.id || null,
              filename: att.filename || 'imagem.png',
              mime_type: att.mime_type || 'image/png',
              data_base64: att.pendingDataBase64 || null,
            };
          }),
        })),
      };
      try {
        const res = await fetch(`/api/studio/conversations/${encodeURIComponent(conv.id)}`, {
          method: 'PUT',
          headers: {
            'Content-Type': 'application/json',
            'X-WMap-Client-Id': STUDIO_CLIENT_ID,
          },
          body: JSON.stringify(payload),
        });
        if (res.ok) {
          const saved = await res.json();
          conv.updatedAt = saved.updated_at;
          conv.createdAt = saved.created_at;
          conv.messageCount = saved.messages.length;
          // Atualiza os anexos com os IDs e URLs persistidos no SQLite, preservando `images` em cache RAM
          saved.messages.forEach((sm, idx) => {
            if (conv.messages[idx]) {
              conv.messages[idx].attachments = sm.attachments || [];
            }
          });
        }
      } catch (e) {
        console.warn('Falha ao salvar conversa no SQLite:', e);
      }
    }

    async function migrateLegacyLocalStorage() {
      if (localStorage.getItem(MIGRATED_KEY)) return;
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) {
          localStorage.setItem(MIGRATED_KEY, '1');
          return;
        }
        const legacy = JSON.parse(raw);
        if (Array.isArray(legacy) && legacy.length > 0) {
          for (const c of legacy) {
            if (!c || !c.id || !Array.isArray(c.messages) || c.messages.length === 0) continue;
            await fetch(`/api/studio/conversations/${encodeURIComponent(c.id)}`, {
              method: 'PUT',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                title: c.title || 'Nova conversa',
                model: c.model || selectedModel || '',
                created_at: c.updatedAt || Date.now(),
                updated_at: c.updatedAt || Date.now(),
                messages: c.messages.map(m => ({
                  role: m.role,
                  content: m.content || '',
                  thinking: m.thinking || '',
                  meta: m.meta || '',
                  attachments: [],
                })),
              }),
            });
          }
        }
        localStorage.setItem(MIGRATED_KEY, '1');
      } catch (e) {
        console.warn('Migração localStorage->SQLite ignorada:', e);
      }
    }

    async function loadConversations() {
      try {
        let res = await fetch('/api/studio/conversations', { cache: 'no-store' });
        let list = res.ok ? ((await res.json()).conversations || []) : [];
        if (list.length === 0) {
          await migrateLegacyLocalStorage();
          res = await fetch('/api/studio/conversations');
          list = res.ok ? ((await res.json()).conversations || []) : [];
        }
        conversations = list.map(normalizeConvFromServer);
      } catch (e) {
        console.warn('Erro ao carregar SQLite:', e);
        conversations = [];
      }

      if (conversations.length === 0) {
        await createNewConversation(false);
      } else {
        activeConvId = conversations[0].id;
        const detail = await fetchConversationDetail(activeConvId);
        if (detail) {
          conversations[0] = detail;
        } else {
          conversations[0].messages = [];
        }
        renderSidebar();
        renderActiveConversation();
      }
    }

    function getActiveConv() {
      return conversations.find(c => c.id === activeConvId) || conversations[0];
    }

    function isConvGenerating(convId) {
      return !!(convId && activeRuns.has(convId));
    }

    function getConvQueue(convId) {
      if (!convId) return [];
      if (!convQueues.has(convId)) convQueues.set(convId, []);
      return convQueues.get(convId);
    }

    function renderQueueBar() {
      if (!queueBar) return;
      const q = getConvQueue(activeConvId);
      const runningHere = isConvGenerating(activeConvId);
      if (!q.length) {
        queueBar.classList.add('hidden');
        queueBar.classList.remove('flex');
        queueList.innerHTML = '';
        return;
      }
      queueBar.classList.remove('hidden');
      queueBar.classList.add('flex');
      queueCountLabel.textContent = runningHere
        ? `Na fila (${q.length}) · executará em sequência`
        : `Na fila (${q.length}) · pausada`;
      if (queueRunBtn) {
        queueRunBtn.classList.toggle('hidden', runningHere);
      }
      queueList.innerHTML = '';
      q.forEach((item, idx) => {
        const row = document.createElement('div');
        row.className = 'flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-surface-container border border-outline-variant/50 text-[11.5px]';
        const preview = (item.displayText || item.text || '').replace(/\s+/g, ' ').trim();
        row.innerHTML = `
          <div class="flex items-center gap-1.5 min-w-0 flex-1">
            <span class="px-1.5 py-0.5 rounded bg-primary/15 text-primary font-mono text-[10px] shrink-0">#${idx + 1}</span>
            <span class="truncate text-on-surface">${escHtml(preview || 'Mensagem na fila')}</span>
          </div>
          <div class="flex items-center gap-1 shrink-0">
            <button type="button" class="send-now-q-btn inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-primary/18 hover:bg-primary/30 border border-primary/40 text-primary text-[10.5px] font-semibold transition-colors" title="${runningHere ? 'Interromper resposta atual e enviar agora levando esta mensagem em consideração' : 'Enviar esta mensagem agora'}">
              <span class="material-symbols-outlined text-[13px]">arrow_upward</span>
              <span>Enviar</span>
            </button>
            <button type="button" class="remove-q-btn p-0.5 rounded text-on-surface-variant hover:text-error shrink-0" title="Remover da fila">
              <span class="material-symbols-outlined text-[14px]">close</span>
            </button>
          </div>
        `;
        row.querySelector('.send-now-q-btn').addEventListener('click', () => {
          sendQueuedItemNow(activeConvId, idx);
        });
        row.querySelector('.remove-q-btn').addEventListener('click', () => {
          q.splice(idx, 1);
          renderQueueBar();
          renderSidebar();
        });
        queueList.appendChild(row);
      });
    }

    function sendQueuedItemNow(convId, idx) {
      if (!convId) return;
      const q = getConvQueue(convId);
      if (idx < 0 || idx >= q.length) return;
      const [item] = q.splice(idx, 1);
      renderQueueBar();
      renderSidebar();

      const run = activeRuns.get(convId);
      if (run) {
        // Interrompe a preparação/geração atual e redireciona imediatamente levando a nova mensagem em consideração
        run.steerItem = item;
        showToast('Considerando sua nova mensagem para a resposta...');
        stopGeneration(convId);
        return;
      }

      const conv = conversations.find(c => c.id === convId);
      if (conv) {
        dispatchConversationPayload(conv, item);
      }
    }

    function syncComposerState() {
      isGenerating = activeRuns.size > 0;
      const runningHere = isConvGenerating(activeConvId);
      if (runningHere) {
        stopBtn.classList.remove('hidden');
        stopBtn.classList.add('flex');
        sendBtn.disabled = false;
        sendBtn.title = 'Adicionar mensagem à fila desta conversa (Enter)';
        sendBtn.innerHTML = '<span>Na fila</span><span class="material-symbols-outlined text-[16px]">playlist_add</span>';
      } else {
        stopBtn.classList.add('hidden');
        stopBtn.classList.remove('flex');
        sendBtn.disabled = false;
        sendBtn.title = 'Enviar mensagem (Enter)';
        sendBtn.innerHTML = '<span>Enviar</span><span class="material-symbols-outlined text-[16px]">arrow_upward</span>';
      }
      renderQueueBar();
    }

    if (queueClearBtn) {
      queueClearBtn.addEventListener('click', () => {
        if (activeConvId) convQueues.set(activeConvId, []);
        renderQueueBar();
        renderSidebar();
      });
    }
    if (queueRunBtn) {
      queueRunBtn.addEventListener('click', () => {
        if (activeConvId) drainConvQueue(activeConvId);
      });
    }

    async function selectConversation(id) {
      activeConvId = id;
      const idx = conversations.findIndex(c => c.id === id);
      if (idx >= 0 && conversations[idx].messages === null) {
        const detail = await fetchConversationDetail(id);
        if (detail) conversations[idx] = detail;
        else conversations[idx].messages = [];
      }
      renderSidebar();
      renderActiveConversation();
      syncComposerState();
    }

    async function createNewConversation(focus = true) {
      // Se já existe uma conversa vazia no topo que NÃO está gerando nem tem fila, seleciona ela
      const existingEmpty = conversations.find(
        c => (c.messages ? c.messages.length === 0 : c.messageCount === 0) && !activeRuns.has(c.id) && getConvQueue(c.id).length === 0
      );
      if (existingEmpty) {
        activeConvId = existingEmpty.id;
        if (existingEmpty.messages === null) existingEmpty.messages = [];
        clearAttachment();
        renderSidebar();
        renderActiveConversation();
        syncComposerState();
        if (focus) promptInput.focus();
        return;
      }
      const now = Date.now();
      const conv = {
        id: 'c_' + now + '_' + Math.random().toString(36).slice(2, 6),
        title: 'Nova conversa',
        model: selectedModel || '',
        createdAt: now,
        updatedAt: now,
        pinned: false,
        starred: false,
        tags: [],
        folder: '',
        messageCount: 0,
        messages: [],
      };
      conversations.unshift(conv);
      sortConversationsList();
      activeConvId = conv.id;
      clearAttachment();
      renderSidebar();
      renderActiveConversation();
      syncComposerState();
      if (focus) promptInput.focus();
    }

    let pendingDeleteConvId = null;
    let pendingDeleteTimer = null;

    function clearPendingDeleteConv(rerender = true) {
      if (pendingDeleteTimer) {
        clearTimeout(pendingDeleteTimer);
        pendingDeleteTimer = null;
      }
      if (pendingDeleteConvId !== null) {
        pendingDeleteConvId = null;
        if (rerender) renderSidebar();
      }
    }

    async function deleteConversation(id, ev) {
      ev.stopPropagation();
      // Confirmação rápida em 2 cliques para evitar exclusão acidental
      if (pendingDeleteConvId !== id) {
        clearPendingDeleteConv(false);
        pendingDeleteConvId = id;
        renderSidebar();
        pendingDeleteTimer = setTimeout(() => clearPendingDeleteConv(true), 4000);
        return;
      }
      clearPendingDeleteConv(false);
      if (activeRuns.has(id)) stopGeneration(id);
      convQueues.delete(id);
      try {
        await fetch(`/api/studio/conversations/${encodeURIComponent(id)}`, {
          method: 'DELETE',
          headers: { 'X-WMap-Client-Id': STUDIO_CLIENT_ID },
        });
      } catch {}
      conversations = conversations.filter(c => c.id !== id);
      if (conversations.length === 0) {
        await createNewConversation(false);
      } else if (activeConvId === id) {
        await selectConversation(conversations[0].id);
      } else {
        renderSidebar();
      }
      pollTelemetry();
    }

    let convFilterMode = 'all';
    let convFolderFilter = '';
    const convFilterAllBtn = document.getElementById('conv-filter-all');
    const convFilterPinnedBtn = document.getElementById('conv-filter-pinned');
    const convFilterStarredBtn = document.getElementById('conv-filter-starred');
    const convFolderFilterSelect = document.getElementById('conv-folder-filter');
    const btnGlobalGrep = document.getElementById('btn-global-grep');
    const btnExportConv = document.getElementById('btn-export-conv');

    function setConvFilterMode(mode) {
      convFilterMode = mode || 'all';
      [convFilterAllBtn, convFilterPinnedBtn, convFilterStarredBtn].forEach(b => {
        if (!b) return;
        b.classList.toggle('active', b.dataset.convFilter === convFilterMode);
      });
      renderSidebar();
    }

    [convFilterAllBtn, convFilterPinnedBtn, convFilterStarredBtn].forEach(b => {
      if (b) b.addEventListener('click', () => setConvFilterMode(b.dataset.convFilter));
    });
    if (convFolderFilterSelect) {
      convFolderFilterSelect.addEventListener('change', () => {
        convFolderFilter = convFolderFilterSelect.value || '';
        renderSidebar();
      });
    }
    if (btnGlobalGrep) {
      btnGlobalGrep.addEventListener('click', () => {
        if (typeof window.openWorkspaceGrep === 'function') window.openWorkspaceGrep();
      });
    }

    async function patchConversationMeta(id, patch) {
      try {
        const res = await fetch(`/api/studio/conversations/${encodeURIComponent(id)}/meta`, {
          method: 'PATCH',
          headers: {
            'Content-Type': 'application/json',
            'X-WMap-Client-Id': STUDIO_CLIENT_ID,
          },
          body: JSON.stringify(patch),
        });
        if (!res.ok) return false;
        const c = conversations.find(x => x.id === id);
        if (c) {
          if (typeof patch.pinned === 'boolean') c.pinned = patch.pinned;
          if (typeof patch.starred === 'boolean') c.starred = patch.starred;
          if (Array.isArray(patch.tags)) c.tags = patch.tags;
          if (typeof patch.folder === 'string') c.folder = patch.folder;
          if (typeof patch.title === 'string') c.title = patch.title;
        }
        sortConversationsList();
        renderSidebar();
        return true;
      } catch {
        return false;
      }
    }

    async function exportConversation(id = activeConvId, format = 'md') {
      const targetId = id || activeConvId;
      if (!targetId) return;
      const fmt = (format || 'md').toLowerCase() === 'json' ? 'json' : 'md';
      try {
        const res = await fetch(`/api/studio/conversations/${encodeURIComponent(targetId)}/export?format=${fmt}`);
        if (!res.ok) {
          showToast('Salve ou envie uma mensagem antes de exportar a conversa.');
          return;
        }
        const blob = await res.blob();
        const disp = res.headers.get('Content-Disposition') || '';
        const match = disp.match(/filename="([^"]+)"/i);
        const filename = match ? match[1] : `conversa-${targetId}.${fmt}`;
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        showToast(`Conversa exportada (${filename}).`);
      } catch (e) {
        showToast(`Erro ao exportar: ${e.message}`);
      }
    }
    window.exportConversation = exportConversation;

    if (btnExportConv) {
      btnExportConv.addEventListener('click', () => exportConversation(activeConvId, 'md'));
    }

    function refreshFolderFilterOptions() {
      if (!convFolderFilterSelect) return;
      const folders = new Set();
      const tags = new Set();
      conversations.forEach(c => {
        if (c.folder && c.folder.trim()) folders.add(c.folder.trim());
        (c.tags || []).forEach(t => { if (t && t.trim()) tags.add(t.trim()); });
      });
      const prev = convFolderFilterSelect.value;
      convFolderFilterSelect.innerHTML = '<option value="">Todas pastas/tags</option>';
      Array.from(folders).sort().forEach(f => {
        const opt = document.createElement('option');
        opt.value = `folder:${f}`;
        opt.textContent = `📁 ${f}`;
        convFolderFilterSelect.appendChild(opt);
      });
      Array.from(tags).sort().forEach(t => {
        const opt = document.createElement('option');
        opt.value = `tag:${t}`;
        opt.textContent = `# ${t}`;
        convFolderFilterSelect.appendChild(opt);
      });
      if (Array.from(convFolderFilterSelect.options).some(o => o.value === prev)) {
        convFolderFilterSelect.value = prev;
      } else {
        convFolderFilterSelect.value = '';
        convFolderFilter = '';
      }
    }

    function renderSidebar() {
      refreshFolderFilterOptions();
      convListEl.innerHTML = '';
      if (conversations.length > 1) cacheBadge.classList.remove('hidden');
      else cacheBadge.classList.add('hidden');

      sortConversationsList();
      const filtered = conversations.filter(c => {
        if (convFilterMode === 'pinned' && !c.pinned) return false;
        if (convFilterMode === 'starred' && !c.starred) return false;
        if (convFolderFilter.startsWith('folder:')) {
          if ((c.folder || '').trim() !== convFolderFilter.slice(7)) return false;
        } else if (convFolderFilter.startsWith('tag:')) {
          const want = convFolderFilter.slice(4);
          if (!Array.isArray(c.tags) || !c.tags.includes(want)) return false;
        }
        return true;
      });

      if (filtered.length === 0) {
        convListEl.innerHTML = '<div class="px-2 py-4 text-center text-[11px] text-outline">Nenhuma conversa neste filtro.</div>';
        return;
      }

      filtered.forEach((c, idx) => {
        const isActive = c.id === activeConvId;
        const isConfirmingDel = c.id === pendingDeleteConvId;
        const msgCount = c.messages ? c.messages.length : (c.messageCount || 0);
        const running = activeRuns.has(c.id);
        const qLen = getConvQueue(c.id).length;
        const btn = document.createElement('div');
        btn.className = `conv-list-item group flex flex-col gap-1 px-2.5 py-2 rounded-lg cursor-pointer transition-colors min-w-0 ${
          isActive
            ? 'bg-primary/12 border border-primary/25 text-on-surface'
            : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface border border-transparent'
        }`;
        const metaChips = [];
        if (c.pinned) metaChips.push('<span class="conv-badge-pin" title="Fixada">📌</span>');
        if (c.starred) metaChips.push('<span class="conv-badge-star" title="Favorita">★</span>');
        if (c.folder) metaChips.push(`<span class="conv-tag-chip">${escHtml(c.folder)}</span>`);
        if (Array.isArray(c.tags)) {
          c.tags.slice(0, 3).forEach(t => metaChips.push(`<span class="conv-tag-chip">#${escHtml(t)}</span>`));
        }

        btn.innerHTML = `
          <div class="flex items-center justify-between gap-1.5 min-w-0 w-full">
            <div class="flex items-center gap-1.5 min-w-0 flex-1">
              ${running
                ? '<span class="w-2 h-2 rounded-full bg-primary animate-pulse shrink-0" title="Gerando resposta"></span>'
                : `<span class="material-symbols-outlined text-[15px] ${isActive ? 'text-primary' : 'text-outline'} shrink-0">chat_bubble_outline</span>`}
              <span class="truncate text-[12.5px] ${isActive ? 'font-medium' : ''}">${escHtml(c.title)}</span>
            </div>
            <div class="flex items-center gap-0.5 shrink-0">
              ${!isConfirmingDel && qLen > 0 ? `<span class="inline-flex items-center px-1.5 py-0.5 rounded bg-primary/18 text-primary font-mono text-[9.5px]" title="${qLen} mensagem(ns) na fila">Q${qLen}</span>` : ''}
              ${!isConfirmingDel && !running && idx < 4 && msgCount > 0 ? '<span class="hidden sm:inline-flex group-hover:hidden items-center px-1 py-0.5 rounded bg-secondary/12 text-secondary font-mono text-[9.5px]" title="Elegível ao Prefix Cache RAM">RAM</span>' : ''}
              ${!isConfirmingDel ? `
                <button type="button" class="pin-conv-btn ${c.pinned ? 'text-primary opacity-100' : 'opacity-0 group-hover:opacity-100 text-outline'} p-0.5 rounded hover:text-primary transition-opacity" title="${c.pinned ? 'Desafixar' : 'Fixar conversa'}"><span class="material-symbols-outlined text-[13px]">push_pin</span></button>
                <button type="button" class="star-conv-btn ${c.starred ? 'text-amber-300 opacity-100' : 'opacity-0 group-hover:opacity-100 text-outline'} p-0.5 rounded hover:text-amber-300 transition-opacity" title="${c.starred ? 'Remover favorita' : 'Favoritar'}"><span class="material-symbols-outlined text-[13px]">star</span></button>
                <button type="button" class="tag-conv-btn opacity-0 group-hover:opacity-100 p-0.5 rounded text-outline hover:text-secondary transition-opacity" title="Definir pasta e tags"><span class="material-symbols-outlined text-[13px]">label</span></button>
              ` : ''}
              ${isConfirmingDel
                ? `<button type="button" class="del-conv-btn inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-md bg-error/20 border border-error/50 text-error hover:bg-error hover:text-black text-[10.5px] font-semibold transition-colors" title="Clique novamente para confirmar a exclusão">Excluir?</button>`
                : `<button type="button" class="del-conv-btn opacity-0 group-hover:opacity-100 focus:opacity-100 p-0.5 rounded hover:text-error transition-opacity" title="Remover conversa"><span class="material-symbols-outlined text-[14px]">close</span></button>`}
            </div>
          </div>
          ${metaChips.length ? `<div class="flex items-center gap-1 flex-wrap pl-5 min-w-0">${metaChips.join('')}</div>` : ''}
        `;
        btn.addEventListener('click', () => {
          if (pendingDeleteConvId !== null) clearPendingDeleteConv(false);
          selectConversation(c.id);
        });
        btn.querySelector('.pin-conv-btn')?.addEventListener('click', (e) => {
          e.stopPropagation();
          patchConversationMeta(c.id, { pinned: !c.pinned });
        });
        btn.querySelector('.star-conv-btn')?.addEventListener('click', (e) => {
          e.stopPropagation();
          patchConversationMeta(c.id, { starred: !c.starred });
        });
        btn.querySelector('.tag-conv-btn')?.addEventListener('click', async (e) => {
          e.stopPropagation();
          const folderVal = prompt('Pasta para esta conversa (vazio remove):', c.folder || '');
          if (folderVal === null) return;
          const tagsVal = prompt('Tags separadas por vírgula:', (c.tags || []).join(', '));
          if (tagsVal === null) return;
          const tags = tagsVal.split(',').map(t => t.trim()).filter(Boolean);
          await patchConversationMeta(c.id, { folder: folderVal.trim(), tags });
        });
        btn.querySelector('.del-conv-btn').addEventListener('click', (e) => deleteConversation(c.id, e));
        convListEl.appendChild(btn);
      });
    }

    function renderActiveConversation() {
      remoteStreamUi = null;
      const conv = getActiveConv();
      messagesFeed.innerHTML = '';
      if (!conv || !conv.messages || conv.messages.length === 0) {
        welcomeView.classList.remove('hidden');
        messagesFeed.classList.add('hidden');
        return;
      }
      welcomeView.classList.add('hidden');
      messagesFeed.classList.remove('hidden');
      const liveRun = activeRuns.get(conv.id);
      conv.messages.forEach((m, idx) => {
        if (m.role === 'user') {
          messagesFeed.appendChild(buildUserBubble(m));
        } else {
          const isLast = idx === conv.messages.length - 1;
          const block = buildAssistantBlock(m, isLast);
          if (liveRun && m === liveRun.assistantMsg) {
            liveRun.ui = block;
            if (!m.content && !m.thinking) {
              if (liveRun.prefill && liveRun.prefill.total > 0) {
                renderPrefillProgress(block, liveRun.prefill.done, liveRun.prefill.total, liveRun.prefill.cached);
              } else {
                block.mdBody.innerHTML = `<span class="inline-flex items-center gap-1.5 text-outline text-[13px]"><span class="w-2 h-2 rounded-full bg-primary stream-dot"></span>${escHtml(liveRun.statusText || ('Processando na ' + detectedGpuName + '...'))}</span>`;
              }
            }
          }
          messagesFeed.appendChild(block.root);
        }
      });
      chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    function buildUserBubble(m) {
      const row = document.createElement('div');
      row.className = 'chat-msg-item flex justify-end w-full min-w-0';
      const inner = document.createElement('div');
      inner.className = 'max-w-[90%] sm:max-w-[82%] min-w-0 overflow-hidden p-3 sm:p-3.5 rounded-2xl rounded-tr-sm bg-primary/14 border border-primary/28 shadow-sm flex flex-col gap-2.5';
      const atts = Array.isArray(m.attachments) ? m.attachments : [];
      if (atts.length > 0) {
        const gallery = document.createElement('div');
        gallery.className = 'flex flex-wrap gap-2 max-w-full';
        atts.forEach(att => {
          const src = att.url || att.dataUrl;
          if (!src) return;
          const card = document.createElement('div');
          card.className = 'flex flex-col gap-1.5 p-1.5 rounded-xl bg-surface-container-lowest/85 border border-outline-variant/65 max-w-full sm:max-w-[300px] min-w-0';
          const im = document.createElement('img');
          im.src = src;
          im.alt = att.filename || 'imagem';
          im.loading = 'lazy';
          im.className = 'w-full max-w-full sm:max-w-[280px] max-h-[240px] rounded-lg object-contain bg-black/20 cursor-zoom-in hover:opacity-95 transition-opacity';
          const caption = `${att.filename || 'imagem.png'}${att.size_bytes ? ' · ' + fmtBytes(att.size_bytes) : ''}`;
          im.addEventListener('click', () => openLightbox(src, caption));
          card.appendChild(im);
          const meta = document.createElement('div');
          meta.className = 'flex items-center justify-between gap-2 px-1';
          meta.innerHTML = `<span class="font-mono text-[11px] text-on-surface-variant truncate">${escHtml(att.filename || 'imagem.png')}</span>` +
                           (att.size_bytes ? `<span class="text-[10px] text-outline shrink-0">${escHtml(fmtBytes(att.size_bytes))}</span>` : '');
          card.appendChild(meta);
          gallery.appendChild(card);
        });
        inner.appendChild(gallery);
      } else if (m.imgDataUrl || m.imgName) {
        const chip = document.createElement('div');
        chip.className = 'flex items-center gap-2.5 p-2 rounded-xl bg-surface-container-lowest/80 border border-outline-variant/65';
        if (m.imgDataUrl) {
          const im = document.createElement('img');
          im.src = m.imgDataUrl;
          im.className = 'max-w-[260px] max-h-[220px] rounded-lg object-contain border border-outline-variant/60 cursor-zoom-in';
          im.addEventListener('click', () => openLightbox(m.imgDataUrl, m.imgName || 'imagem.png'));
          chip.appendChild(im);
        } else {
          chip.innerHTML = '<span class="material-symbols-outlined text-secondary">image</span>';
        }
        const meta = document.createElement('div');
        meta.className = 'flex flex-col pr-2 min-w-0';
        meta.innerHTML = `<span class="font-mono text-[12px] text-on-surface truncate">${escHtml(m.imgName || 'imagem.png')}</span>` +
                         (m.imgSize ? `<span class="text-[10.5px] text-on-surface-variant">${escHtml(m.imgSize)}</span>` : '');
        chip.appendChild(meta);
        inner.appendChild(chip);
      }
      const p = document.createElement('div');
      p.className = 'text-[14px] text-on-surface leading-relaxed whitespace-pre-wrap break-words [overflow-wrap:anywhere]';
      p.textContent = m.content;
      inner.appendChild(p);
      row.appendChild(inner);
      return row;
    }

    function buildAssistantBlock(m, allowRegen) {
      const root = document.createElement('div');
      root.className = 'chat-msg-item flex items-start gap-2.5 sm:gap-3.5 w-full min-w-0 max-w-full';

      root.innerHTML = `
        <div class="shrink-0 w-7 h-7 sm:w-8 sm:h-8 rounded-lg bg-surface-container-high border border-primary/30 flex items-center justify-center mt-0.5 shadow-sm">
          <span class="material-symbols-outlined text-primary text-[16px] sm:text-[18px]" style="font-variation-settings:'FILL' 1;">bolt</span>
        </div>
        <div class="flex-1 flex flex-col gap-2.5 min-w-0 max-w-full overflow-hidden">
          <div class="prefill-box hidden flex flex-col gap-1.5 px-3 py-2 rounded-xl bg-surface-container-low/90 border border-outline-variant/65 max-w-md">
            <div class="flex items-center justify-between gap-2 text-[11.5px] min-w-0">
              <span class="prefill-label text-on-surface-variant font-medium truncate">Lendo contexto...</span>
              <span class="prefill-pct font-mono text-[11px] text-primary shrink-0">0%</span>
            </div>
            <div class="w-full h-1.5 rounded-full bg-surface-container-lowest overflow-hidden">
              <div class="prefill-bar h-full rounded-full bg-gradient-to-r from-primary-container via-primary to-tertiary transition-all duration-150" style="width:0%"></div>
            </div>
          </div>
          <div class="think-box hidden rounded-xl bg-surface-container-low/90 border border-outline-variant/65 overflow-hidden">
            <button type="button" class="think-toggle w-full flex items-center justify-between px-3.5 py-2 text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high/50 transition-colors">
              <div class="flex items-center gap-2">
                <span class="material-symbols-outlined text-primary text-[16px]">psychology</span>
                <span class="think-label text-[12px] font-medium">Raciocínio</span>
              </div>
              <span class="think-chev material-symbols-outlined text-[18px] transition-transform duration-150">expand_more</span>
            </button>
            <div class="think-body hidden px-3.5 pb-3 pt-2 border-t border-outline-variant/40 text-on-surface-variant text-[12.5px] italic whitespace-pre-wrap break-words [overflow-wrap:anywhere] leading-relaxed"></div>
          </div>
          <div class="md-body text-[14px] text-on-surface leading-relaxed break-words min-w-0 max-w-full"></div>
          <div class="flex items-center justify-between pt-1 text-outline gap-2 min-w-0">
            <div class="flex items-center gap-1.5 min-w-0 flex-wrap">
              <span class="prefix-cache-badge hidden inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-tertiary/12 border border-tertiary/30 text-tertiary font-mono text-[10.5px] shrink-0"></span>
              <span class="meta-strip font-mono text-[11.5px] truncate"></span>
            </div>
            <div class="flex items-center gap-1 shrink-0">
              <button type="button" class="copy-msg-btn p-1.5 rounded-lg hover:bg-surface-container-high text-on-surface-variant hover:text-on-surface transition-colors" title="Copiar resposta">
                <span class="material-symbols-outlined text-[15px]">content_copy</span>
              </button>
              ${allowRegen ? '<button type="button" class="regen-btn p-1.5 rounded-lg hover:bg-surface-container-high text-on-surface-variant hover:text-on-surface transition-colors" title="Regenerar resposta"><span class="material-symbols-outlined text-[15px]">refresh</span></button>' : ''}
            </div>
          </div>
        </div>
      `;

      const prefillBox = root.querySelector('.prefill-box');
      const prefillLabel = root.querySelector('.prefill-label');
      const prefillPct = root.querySelector('.prefill-pct');
      const prefillBar = root.querySelector('.prefill-bar');
      const thinkBox = root.querySelector('.think-box');
      const thinkToggle = root.querySelector('.think-toggle');
      const thinkLabel = root.querySelector('.think-label');
      const thinkChev = root.querySelector('.think-chev');
      const thinkBody = root.querySelector('.think-body');
      const mdBody = root.querySelector('.md-body');
      const prefixCacheBadge = root.querySelector('.prefix-cache-badge');
      const metaStrip = root.querySelector('.meta-strip');
      const copyMsgBtn = root.querySelector('.copy-msg-btn');
      const regenBtn = root.querySelector('.regen-btn');

      thinkToggle.addEventListener('click', () => {
        thinkBody.classList.toggle('hidden');
        thinkChev.classList.toggle('rotate-180');
      });

      if (m.thinking) {
        thinkBox.classList.remove('hidden');
        thinkBody.textContent = m.thinking;
      }
      if (m.prefixCached && m.prefixCached > 0) {
        prefixCacheBadge.textContent = `⚡ ${Number(m.prefixCached).toLocaleString('pt-BR')} tok em cache`;
        prefixCacheBadge.classList.remove('hidden');
      }
      mdBody.innerHTML = renderMarkdown(m.content || '');
      metaStrip.textContent = m.meta || '';

      copyMsgBtn.addEventListener('click', () => {
        navigator.clipboard?.writeText(m.content || '');
        const ic = copyMsgBtn.querySelector('.material-symbols-outlined');
        ic.textContent = 'check';
        setTimeout(() => { ic.textContent = 'content_copy'; }, 1500);
      });

      if (regenBtn) {
        regenBtn.addEventListener('click', () => regenerateLast());
      }

      return { root, prefillBox, prefillLabel, prefillPct, prefillBar, thinkBox, thinkLabel, thinkBody, mdBody, prefixCacheBadge, metaStrip };
    }

    function formatPrefillLabel(done, total, cached) {
      const pct = total > 0 ? Math.max(0, Math.min(100, Math.round((done / total) * 100))) : 0;
      if (cached > 0) {
        const newToks = Math.max(0, total - cached);
        const cachedStr = cached.toLocaleString('pt-BR');
        if (newToks > 0) {
          return {
            text: `⚡ ${cachedStr} tok em cache · Lendo ${newToks.toLocaleString('pt-BR')} novos...`,
            pct,
          };
        }
        return { text: `⚡ ${cachedStr} tok em cache · Pronto!`, pct: 100 };
      }
      return {
        text: `Lendo contexto: ${done.toLocaleString('pt-BR')} / ${total.toLocaleString('pt-BR')} tokens (${pct}%)`,
        pct,
      };
    }

    function renderPrefillProgress(ui, done, total, cached) {
      if (!ui || !ui.prefillBox || !(total > 0)) return;
      const info = formatPrefillLabel(done, total, cached);
      ui.prefillBox.classList.remove('hidden');
      if (ui.prefillLabel) ui.prefillLabel.textContent = info.text;
      if (ui.prefillPct) ui.prefillPct.textContent = `${info.pct}%`;
      if (ui.prefillBar) ui.prefillBar.style.width = `${info.pct}%`;
      if (ui.mdBody && ui.mdBody.querySelector('.stream-dot')) {
        ui.mdBody.innerHTML = '';
      }
    }

    function hidePrefillProgress(ui, prefixCached) {
      if (!ui) return;
      if (ui.prefillBox) ui.prefillBox.classList.add('hidden');
      if (prefixCached > 0 && ui.prefixCacheBadge) {
        ui.prefixCacheBadge.textContent = `⚡ ${Number(prefixCached).toLocaleString('pt-BR')} tok em cache`;
        ui.prefixCacheBadge.classList.remove('hidden');
      }
    }

    // Event delegation for code block Copy buttons
    messagesFeed.addEventListener('click', (e) => {
      const btn = e.target.closest('.copy-code-btn');
      if (!btn) return;
      const code = decodeURIComponent(btn.dataset.code || '');
      navigator.clipboard?.writeText(code);
      const sp = btn.querySelector('span:last-child');
      if (sp) { sp.textContent = 'Copiado!'; setTimeout(() => { sp.textContent = 'Copiar'; }, 1600); }
    });

