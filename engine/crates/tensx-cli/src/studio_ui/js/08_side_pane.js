    // =========================================================================
    // TensX Studio v2.1 — Superpoderes estilo Antigravity:
    // Mermaid + Widgets, Comandos /, @arquivo, Voz, Painel Lateral (Navegador
    // Interno, Terminal, Arquivos, Multi-Agente Swarm), Controle Remoto Mobile
    // (QR Code) e Central Inteligente (Cache FTS5, Regras, Checkpoints, Schedule, Workspaces)
    // =========================================================================

    // ---------- 1. Mermaid Diagrams & Generative UI Widget Toggle ----------
    let mermaidInited = false;
    async function hydrateRichBlocks(container) {
      if (!container) return;
      container.querySelectorAll('.toggle-widget-code-btn').forEach(btn => {
        if (btn.dataset.bound) return;
        btn.dataset.bound = '1';
        btn.addEventListener('click', () => {
          const card = btn.closest('.tensx-widget-card');
          const iframe = card.querySelector('.tensx-widget-frame');
          const pre = card.querySelector('.tensx-widget-code');
          const showCode = pre.classList.contains('hidden');
          pre.classList.toggle('hidden', !showCode);
          iframe.classList.toggle('hidden', showCode);
          btn.textContent = showCode ? 'Ver Preview' : 'Ver Código';
        });
      });
      if (window.katex && typeof window.katex.renderToString === 'function') {
        container.querySelectorAll('.tensx-math-display:not([data-rendered="1"]), .tensx-math-inline:not([data-rendered="1"])').forEach(el => {
          const tex = decodeURIComponent(el.dataset.tex || '');
          const isDisplay = el.classList.contains('tensx-math-display');
          if (!tex) return;
          try {
            el.innerHTML = window.katex.renderToString(tex, {
              displayMode: isDisplay,
              throwOnError: false,
              strict: false,
            });
            el.dataset.rendered = '1';
          } catch {}
        });
      } else if (container.querySelector('.tensx-math-display:not([data-rendered="1"]), .tensx-math-inline:not([data-rendered="1"])')) {
        window.addEventListener('load', () => { hydrateRichBlocks(container); }, { once: true });
      }
      if (window.mermaid) {
        if (!mermaidInited) {
          try {
            window.mermaid.initialize({ startOnLoad: false, theme: 'dark', securityLevel: 'loose' });
            mermaidInited = true;
          } catch {}
        }
        const boxes = container.querySelectorAll('.tensx-mermaid-box:not([data-rendered="1"])');
        let idx = 0;
        for (const box of boxes) {
          box.dataset.rendered = '1';
          const code = decodeURIComponent(box.dataset.mermaid || '');
          try {
            const id = `mmd_${Date.now()}_${idx++}`;
            const res = await window.mermaid.render(id, code);
            box.innerHTML = res.svg;
          } catch {}
        }
      }
    }

    // ---------- 2. Side Pane Controller (Navegador · Terminal · Arquivos · Swarm · Agendamentos) ----------
    const studioSidePane = document.getElementById('studio-side-pane');
    const toggleSidepaneBtn = document.getElementById('toggle-sidepane-btn');
    const closeSidepaneBtn = document.getElementById('close-sidepane-btn');
    const spTabBtns = document.querySelectorAll('.sp-tab-btn');
    const spViews = {
      browser: document.getElementById('sp-view-browser'),
      terminal: document.getElementById('sp-view-terminal'),
      files: document.getElementById('sp-view-files'),
      artifacts: document.getElementById('side-panel-artifacts'),
      review: document.getElementById('side-panel-review'),
      workflows: document.getElementById('side-panel-workflows'),
      swarm: document.getElementById('sp-view-swarm'),
      schedules: document.getElementById('sp-view-schedules'),
    };
    let activeSideTab = 'browser';
    let ibPollTimer = null;
    let termPollTimer = null;

    function openSidePane(tab) {
      if (tab) activeSideTab = tab;
      studioSidePane.classList.remove('hidden');
      studioSidePane.classList.add('flex');
      switchSideTab(activeSideTab);
    }
    window.openSidePaneTab = (tab) => openSidePane(tab);

    function closeSidePane() {
      studioSidePane.classList.add('hidden');
      studioSidePane.classList.remove('flex');
      stopIbPolling();
      stopTermPolling();
    }

    function switchSideTab(tab) {
      activeSideTab = tab;
      Object.entries(spViews).forEach(([k, el]) => {
        if (!el) return;
        el.classList.toggle('hidden', k !== tab);
        if (k === tab) el.classList.add('flex'); else el.classList.remove('flex');
      });
      spTabBtns.forEach(btn => {
        const active = btn.dataset.spTab === tab;
        btn.classList.toggle('bg-secondary/15', active);
        btn.classList.toggle('border-secondary/40', active);
        btn.classList.toggle('text-secondary', active);
        btn.classList.toggle('font-semibold', active);
        btn.classList.toggle('bg-surface-container-low', !active);
        btn.classList.toggle('border-outline-variant/50', !active);
        btn.classList.toggle('text-on-surface-variant', !active);
      });
      if (tab === 'browser') startIbPolling(); else stopIbPolling();
      if (tab === 'terminal') { loadBgTasks(); loadPtySessions(); startTermPolling(); } else stopTermPolling();
      if (tab === 'files') loadExplorerTree(expCurRel);
      if (tab === 'artifacts') loadArtifactsList();
      if (tab === 'review') loadGitReview();
      if (tab === 'workflows') loadWorkflowsList();
      if (tab === 'schedules' && typeof loadSchedulesHub === 'function') loadSchedulesHub();
    }

    toggleSidepaneBtn.addEventListener('click', () => {
      if (studioSidePane.classList.contains('hidden')) openSidePane(activeSideTab);
      else closeSidePane();
    });
    closeSidepaneBtn.addEventListener('click', closeSidePane);
    spTabBtns.forEach(b => b.addEventListener('click', () => switchSideTab(b.dataset.spTab)));

    // ---------- 2A. Navegador Interno ao Vivo (Chrome CDP) ----------
    const ibNavForm = document.getElementById('ib-nav-form');
    const ibUrlInput = document.getElementById('ib-url-input');
    const ibBackBtn = document.getElementById('ib-back-btn');
    const ibFwdBtn = document.getElementById('ib-fwd-btn');
    const ibReloadBtn = document.getElementById('ib-reload-btn');
    const ibStatusText = document.getElementById('ib-status-text');
    const ibEmpty = document.getElementById('ib-empty');
    const ibCanvasImg = document.getElementById('ib-canvas-img');
    const ibKeyForm = document.getElementById('ib-key-form');
    const ibKeyInput = document.getElementById('ib-key-input');
    const ibSendVisionBtn = document.getElementById('ib-send-vision-btn');
    const ibCloseChromeBtn = document.getElementById('ib-close-chrome-btn');
    let ibLastFrame = null;
    let ibBusy = false;

    function applyIbFrame(data) {
      if (!data || !data.active || !data.image_base64) {
        if (data && data.active === false) {
          ibCanvasImg.classList.add('hidden');
          ibEmpty.classList.remove('hidden');
          ibStatusText.textContent = data.error ? `Chrome parado (${data.error})` : 'Navegador pronto · digite uma URL ou peça ao Agente';
          ibLastFrame = null;
        }
        return;
      }
      ibLastFrame = data;
      ibEmpty.classList.add('hidden');
      ibCanvasImg.classList.remove('hidden');
      const mime = data.mime || 'image/jpeg';
      ibCanvasImg.src = `data:${mime};base64,${data.image_base64}`;
      if (document.activeElement !== ibUrlInput && data.url) ibUrlInput.value = data.url;
      ibStatusText.textContent = `${data.title || data.url || 'Ativo'} · ${data.width || ''}×${data.height || ''}`;
    }

    async function pollIbFrame() {
      if (ibBusy || studioSidePane.classList.contains('hidden') || activeSideTab !== 'browser') return;
      ibBusy = true;
      try {
        const res = await fetch('/api/studio/browser/frame');
        if (res.ok) applyIbFrame(await res.json());
      } catch {} finally { ibBusy = false; }
    }

    function startIbPolling() {
      stopIbPolling();
      pollIbFrame();
      ibPollTimer = setInterval(() => {
        if (!document.hidden) pollIbFrame();
      }, 900);
    }
    function stopIbPolling() {
      if (ibPollTimer) { clearInterval(ibPollTimer); ibPollTimer = null; }
    }

    async function navigateInternalBrowser(url) {
      if (!url || !url.trim()) return;
      ibStatusText.textContent = `Abrindo ${url.trim()}...`;
      ibBusy = true;
      try {
        const res = await fetch('/api/studio/browser/navigate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url: url.trim() }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        applyIbFrame(data);
      } catch (e) {
        ibStatusText.textContent = `Erro: ${e.message}`;
        showToast(e.message);
      } finally { ibBusy = false; }
    }

    ibNavForm.addEventListener('submit', (e) => { e.preventDefault(); navigateInternalBrowser(ibUrlInput.value); });
    document.querySelectorAll('.ib-quick-url').forEach(btn => btn.addEventListener('click', () => {
      ibUrlInput.value = btn.dataset.url;
      navigateInternalBrowser(btn.dataset.url);
    }));
    async function ibDoAction(action) {
      ibBusy = true;
      try {
        const res = await fetch('/api/studio/browser/action', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action }),
        });
        if (res.ok) applyIbFrame(await res.json());
      } catch {} finally { ibBusy = false; }
    }
    ibBackBtn.addEventListener('click', () => ibDoAction('back'));
    ibFwdBtn.addEventListener('click', () => ibDoAction('forward'));
    ibReloadBtn.addEventListener('click', () => ibDoAction('reload'));
    ibCloseChromeBtn.addEventListener('click', () => ibDoAction('close'));

    ibCanvasImg.addEventListener('click', async (e) => {
      if (!ibLastFrame) return;
      const rect = ibCanvasImg.getBoundingClientRect();
      const vw = ibLastFrame.width || ibCanvasImg.naturalWidth || rect.width;
      const vh = ibLastFrame.height || ibCanvasImg.naturalHeight || rect.height;
      const x = Math.round(((e.clientX - rect.left) / rect.width) * vw);
      const y = Math.round(((e.clientY - rect.top) / rect.height) * vh);
      ibBusy = true;
      try {
        const res = await fetch('/api/studio/browser/click', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ x, y }),
        });
        if (res.ok) applyIbFrame(await res.json());
      } catch {} finally { ibBusy = false; }
    });

    let ibWheelTimer = null;
    ibCanvasImg.addEventListener('wheel', (e) => {
      if (!ibLastFrame) return;
      e.preventDefault();
      if (ibWheelTimer) return;
      ibWheelTimer = setTimeout(async () => {
        ibWheelTimer = null;
        try {
          const res = await fetch('/api/studio/browser/scroll', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ delta_y: e.deltaY, x: 400, y: 300 }),
          });
          if (res.ok) applyIbFrame(await res.json());
        } catch {}
      }, 140);
    }, { passive: false });

    ibKeyForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const txt = ibKeyInput.value;
      if (!txt) return;
      ibKeyInput.value = '';
      try {
        const res = await fetch('/api/studio/browser/key', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: txt }),
        });
        if (res.ok) applyIbFrame(await res.json());
      } catch {}
    });
    document.querySelectorAll('.ib-special-key').forEach(btn => btn.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/studio/browser/key', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ key: btn.dataset.key }),
        });
        if (res.ok) applyIbFrame(await res.json());
      } catch {}
    }));
    ibSendVisionBtn.addEventListener('click', async () => {
      if (!ibLastFrame || !ibLastFrame.image_base64) { showToast('Abra uma página no Navegador Interno primeiro.'); return; }
      if (!ensureVisionModelIfNeeded()) { explainVisionUnavailable(); return; }
      const mime = ibLastFrame.mime || 'image/jpeg';
      const dataUrl = `data:${mime};base64,${ibLastFrame.image_base64}`;
      pendingImg = { name: 'navegador_interno.jpg', base64: ibLastFrame.image_base64, dataUrl, mimeType: mime, sizeBytes: Math.round(ibLastFrame.image_base64.length * 0.75) };
      attachmentThumb.src = dataUrl;
      attachmentName.textContent = pendingImg.name;
      attachmentSize.textContent = fmtBytes(pendingImg.sizeBytes);
      attachmentBar.classList.remove('hidden');
      attachmentBar.classList.add('flex');
      showToast('Tela do Navegador Interno anexada para visão.');
      promptInput.focus();
    });

    // ---------- 2B. Terminal Integrado (PTY Interativo WebSocket + Background Tasks) ----------
    const btnTermModePty = document.getElementById('btn-term-mode-pty');
    const btnTermModeTasks = document.getElementById('btn-term-mode-tasks');
    const termPtyView = document.getElementById('term-pty-view');
    const termTasksView = document.getElementById('term-tasks-view');
    const btnPtyNew = document.getElementById('btn-pty-new');
    const ptySessionSelect = document.getElementById('pty-session-select');
    const ptyStatusBadge = document.getElementById('pty-status-badge');
    const btnPtyKill = document.getElementById('btn-pty-kill');
    const ptyTerminalScreen = document.getElementById('pty-terminal-screen');
    const ptyQuickInput = document.getElementById('pty-quick-input');
    const btnPtySend = document.getElementById('btn-pty-send');
    const btnPtyCtrlC = document.getElementById('btn-pty-ctrlc');

    let ptySocket = null;
    let activePtyId = null;
    let ptyBuffer = '';

    function switchTermMode(mode) {
      const isPty = mode === 'pty';
      if (termPtyView) termPtyView.classList.toggle('hidden', !isPty);
      if (termTasksView) termTasksView.classList.toggle('hidden', isPty);
      if (btnTermModePty && btnTermModeTasks) {
        btnTermModePty.className = isPty
          ? 'flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold bg-primary/15 border border-primary/35 text-primary transition-colors'
          : 'flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium text-on-surface-variant hover:text-on-surface transition-colors';
        btnTermModeTasks.className = !isPty
          ? 'flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold bg-primary/15 border border-primary/35 text-primary transition-colors'
          : 'flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium text-on-surface-variant hover:text-on-surface transition-colors';
      }
    }
    btnTermModePty?.addEventListener('click', () => switchTermMode('pty'));
    btnTermModeTasks?.addEventListener('click', () => switchTermMode('tasks'));

    function renderAnsiToHtml(raw) {
      const text = String(raw || '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
      const stripped = text.replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, '').replace(/\x1b\[[0-9;?]*[A-HJ-Za-ln-z]/g, '');
      const parts = stripped.split(/(\x1b\[[0-9;]*m)/g);
      let fg = '';
      let bold = false;
      let dim = false;
      let out = '';
      for (const p of parts) {
        if (p.startsWith('\x1b[') && p.endsWith('m')) {
          const codes = p.slice(2, -1).split(';').filter(Boolean).map(Number);
          if (!codes.length) { fg = ''; bold = false; dim = false; continue; }
          for (const c of codes) {
            if (c === 0) { fg = ''; bold = false; dim = false; }
            else if (c === 1) bold = true;
            else if (c === 2) dim = true;
            else if (c === 22) { bold = false; dim = false; }
            else if ((c >= 30 && c <= 37) || (c >= 90 && c <= 97)) fg = `ansi-fg-${c}`;
            else if (c === 39) fg = '';
          }
          continue;
        }
        if (!p) continue;
        const cls = [fg, bold ? 'ansi-bold' : '', dim ? 'ansi-dim' : ''].filter(Boolean).join(' ');
        out += cls ? `<span class="${cls}">${escHtml(p)}</span>` : escHtml(p);
      }
      return out + '<span class="pty-cursor"></span>';
    }

    function setPtyBadge(text, alive) {
      if (!ptyStatusBadge) return;
      ptyStatusBadge.textContent = text;
      ptyStatusBadge.className = alive
        ? 'px-2 py-0.5 rounded-full bg-tertiary/15 border border-tertiary/40 text-tertiary font-mono text-[10px] shrink-0'
        : 'px-2 py-0.5 rounded-full bg-surface-container-high border border-outline-variant/60 text-outline font-mono text-[10px] shrink-0';
    }

    function connectPtyWs(id) {
      if (ptySocket) {
        try { ptySocket.close(); } catch {}
        ptySocket = null;
      }
      activePtyId = id;
      if (!id) {
        setPtyBadge('Inativo', false);
        if (ptyTerminalScreen) ptyTerminalScreen.innerHTML = '<span class="text-outline">Clique em "+ Nova Sessão" para iniciar um shell PTY interativo.</span>';
        return;
      }
      ptyBuffer = '';
      if (ptyTerminalScreen) ptyTerminalScreen.innerHTML = '<span class="text-outline">Conectando ao PTY...</span>';
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const tok = new URLSearchParams(location.search).get('token') || '';
      const wsUrl = `${proto}//${location.host}/api/studio/pty/${encodeURIComponent(id)}/ws${tok ? '?token=' + encodeURIComponent(tok) : ''}`;
      const ws = new WebSocket(wsUrl);
      ptySocket = ws;
      ws.onopen = () => {
        setPtyBadge('Conectado', true);
        try { ws.send(JSON.stringify({ type: 'resize', cols: 90, rows: 24 })); } catch {}
        ptyTerminalScreen?.focus();
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'output' && typeof msg.data === 'string') {
            ptyBuffer += msg.data;
            if (ptyBuffer.length > 50000) ptyBuffer = ptyBuffer.slice(-45000);
            if (ptyTerminalScreen) {
              ptyTerminalScreen.innerHTML = renderAnsiToHtml(ptyBuffer);
              ptyTerminalScreen.scrollTop = ptyTerminalScreen.scrollHeight;
            }
          }
        } catch {}
      };
      ws.onclose = () => {
        if (ptySocket === ws) setPtyBadge('Desconectado', false);
      };
      ws.onerror = () => setPtyBadge('Erro WS', false);
    }

    function sendPtyInput(data) {
      if (ptySocket && ptySocket.readyState === WebSocket.OPEN) {
        ptySocket.send(JSON.stringify({ type: 'input', data }));
      }
    }

    async function loadPtySessions() {
      if (!ptySessionSelect) return;
      try {
        const res = await fetch('/api/studio/pty/list');
        if (!res.ok) return;
        const data = await res.json();
        const sessions = data.sessions || [];
        ptySessionSelect.innerHTML = '';
        if (!sessions.length) {
          ptySessionSelect.innerHTML = '<option value="">Sem sessão ativa</option>';
          connectPtyWs(null);
          return;
        }
        sessions.forEach(s => {
          const opt = document.createElement('option');
          opt.value = s.id;
          opt.textContent = `${s.id} · ${s.shell.split('/').pop()} (${s.alive ? 'ativo' : 'encerrado'})`;
          ptySessionSelect.appendChild(opt);
        });
        if (!activePtyId || !sessions.some(s => s.id === activePtyId)) {
          activePtyId = sessions[0].id;
        }
        ptySessionSelect.value = activePtyId;
        if (!ptySocket || ptySocket.readyState !== WebSocket.OPEN) {
          connectPtyWs(activePtyId);
        }
      } catch {}
    }

    btnPtyNew?.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/studio/pty/create', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ cwd: agentCwd || undefined, cols: 90, rows: 24 }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        activePtyId = data.id;
        await loadPtySessions();
        connectPtyWs(data.id);
      } catch (e) { showToast(`Erro ao criar PTY: ${e.message}`); }
    });
    ptySessionSelect?.addEventListener('change', () => connectPtyWs(ptySessionSelect.value || null));
    btnPtyKill?.addEventListener('click', async () => {
      if (!activePtyId) return;
      await fetch(`/api/studio/pty/${encodeURIComponent(activePtyId)}`, { method: 'DELETE' });
      activePtyId = null;
      await loadPtySessions();
    });
    ptyTerminalScreen?.addEventListener('keydown', (e) => {
      if (!ptySocket || ptySocket.readyState !== WebSocket.OPEN) return;
      if (e.ctrlKey && !e.altKey) {
        const k = e.key.toLowerCase();
        if (k === 'c') { e.preventDefault(); sendPtyInput('\x03'); return; }
        if (k === 'd') { e.preventDefault(); sendPtyInput('\x04'); return; }
        if (k === 'l') { e.preventDefault(); sendPtyInput('\x0c'); return; }
      }
      if (e.key === 'Enter') { e.preventDefault(); sendPtyInput('\r'); }
      else if (e.key === 'Backspace') { e.preventDefault(); sendPtyInput('\x7f'); }
      else if (e.key === 'Tab') { e.preventDefault(); sendPtyInput('\t'); }
      else if (e.key === 'Escape') { e.preventDefault(); sendPtyInput('\x1b'); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); sendPtyInput('\x1b[A'); }
      else if (e.key === 'ArrowDown') { e.preventDefault(); sendPtyInput('\x1b[B'); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); sendPtyInput('\x1b[C'); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); sendPtyInput('\x1b[D'); }
      else if (e.key.length === 1 && !e.metaKey) { e.preventDefault(); sendPtyInput(e.key); }
    });
    const sendQuickPty = () => {
      if (!ptyQuickInput) return;
      const cmd = ptyQuickInput.value;
      ptyQuickInput.value = '';
      if (!activePtyId) {
        btnPtyNew?.click();
        setTimeout(() => sendPtyInput(cmd + '\r'), 350);
        return;
      }
      sendPtyInput(cmd + '\r');
    };
    btnPtySend?.addEventListener('click', sendQuickPty);
    ptyQuickInput?.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); sendQuickPty(); } });
    btnPtyCtrlC?.addEventListener('click', () => sendPtyInput('\x03'));

    const termRunForm = document.getElementById('term-run-form');
    const termCmdInput = document.getElementById('term-cmd-input');
    const termTasksList = document.getElementById('term-tasks-list');
    const termActiveTitle = document.getElementById('term-active-title');
    const termKillBtn = document.getElementById('term-kill-btn');
    const termLogOutput = document.getElementById('term-log-output');
    const termStdinForm = document.getElementById('term-stdin-form');
    const termStdinInput = document.getElementById('term-stdin-input');
    let activeBgTaskId = null;
    let activeBgNextLine = 0;

    async function loadBgTasks() {
      try {
        const res = await fetch('/api/studio/tasks');
        if (!res.ok) return;
        const data = await res.json();
        const tasks = data.tasks || [];
        if (!tasks.length) {
          termTasksList.innerHTML = '<div class="text-[11.5px] text-outline text-center py-2">Nenhuma tarefa em segundo plano ainda.</div>';
          return;
        }
        termTasksList.innerHTML = '';
        for (const t of tasks) {
          const btn = document.createElement('button');
          btn.type = 'button';
          const isSel = t.id === activeBgTaskId;
          const badgeCls = t.status === 'running' ? 'bg-secondary/20 text-secondary' : (t.exit_code === 0 ? 'bg-emerald-500/20 text-emerald-300' : 'bg-error/20 text-error');
          btn.className = `w-full text-left px-2.5 py-1.5 rounded-lg border transition-colors flex items-center justify-between gap-2 ${isSel ? 'bg-surface-container-high border-secondary/50' : 'bg-surface-container border-outline-variant/50 hover:border-outline'}`;
          btn.innerHTML = `<span class="font-mono text-[11px] text-on-surface truncate">$ ${escHtml(t.command)}</span><span class="px-1.5 py-0.5 rounded font-mono text-[10px] shrink-0 ${badgeCls}">${escHtml(t.status === 'running' ? 'rodando' : (t.status === 'killed' ? 'parado' : `exit ${t.exit_code ?? '?'}`))}</span>`;
          btn.addEventListener('click', () => selectBgTask(t.id));
          termTasksList.appendChild(btn);
        }
      } catch {}
    }

    function selectBgTask(id) {
      activeBgTaskId = id;
      activeBgNextLine = 0;
      termLogOutput.textContent = '';
      pollActiveBgLogs();
      loadBgTasks();
    }

    async function pollActiveBgLogs() {
      if (!activeBgTaskId) return;
      try {
        const res = await fetch(`/api/studio/tasks/${encodeURIComponent(activeBgTaskId)}/logs?after=${activeBgNextLine}`);
        if (!res.ok) return;
        const data = await res.json();
        termActiveTitle.textContent = `$ ${data.command} (${data.status})`;
        const running = data.status === 'running';
        termKillBtn.classList.toggle('hidden', !running);
        termStdinForm.classList.toggle('hidden', !running);
        if (running) termStdinForm.classList.add('flex');
        if (Array.isArray(data.lines) && data.lines.length > 0) {
          termLogOutput.textContent += data.lines.map(l => l.text).join('\n') + '\n';
          termLogOutput.scrollTop = termLogOutput.scrollHeight;
        }
        activeBgNextLine = data.next_line || activeBgNextLine;
      } catch {}
    }

    function startTermPolling() {
      stopTermPolling();
      termPollTimer = setInterval(() => {
        if (document.hidden) return;
        loadBgTasks();
        pollActiveBgLogs();
      }, 1000);
    }
    function stopTermPolling() {
      if (termPollTimer) { clearInterval(termPollTimer); termPollTimer = null; }
    }

    async function startBackgroundCommand(cmd) {
      if (!cmd || !cmd.trim()) return;
      switchTermMode('tasks');
      try {
        const res = await fetch('/api/studio/tasks', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ command: cmd.trim(), cwd: agentCwd || undefined }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        selectBgTask(data.task.id);
      } catch (e) { showToast(`Erro no terminal: ${e.message}`); }
    }

    termRunForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const cmd = termCmdInput.value.trim();
      if (!cmd) return;
      termCmdInput.value = '';
      await startBackgroundCommand(cmd);
    });
    termKillBtn.addEventListener('click', async () => {
      if (!activeBgTaskId) return;
      await fetch(`/api/studio/tasks/${encodeURIComponent(activeBgTaskId)}/kill`, { method: 'POST' });
      loadBgTasks(); pollActiveBgLogs();
    });
    termStdinForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (!activeBgTaskId || !termStdinInput.value) return;
      const val = termStdinInput.value;
      termStdinInput.value = '';
      await fetch(`/api/studio/tasks/${encodeURIComponent(activeBgTaskId)}/input`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ input: val }),
      });
    });

    // ---------- 2C. Explorador de Arquivos, Busca Global (Ctrl+Shift+F) & Editor Inline ----------
    const btnFilesModeTree = document.getElementById('btn-files-mode-tree');
    const btnFilesModeGrep = document.getElementById('btn-files-mode-grep');
    const filesTreeView = document.getElementById('files-tree-view');
    const filesGrepView = document.getElementById('files-grep-view');
    const filesGrepInput = document.getElementById('files-grep-input');
    const btnFilesGrepRun = document.getElementById('btn-files-grep-run');
    const filesGrepResults = document.getElementById('files-grep-results');
    const btnFileEditToggle = document.getElementById('btn-file-edit-toggle');
    const btnFileSave = document.getElementById('btn-file-save');
    const fileSaveStatus = document.getElementById('file-save-status');
    const fileEditorTextarea = document.getElementById('file-editor-textarea');
    const expUpBtn = document.getElementById('exp-up-btn');
    const expCurPath = document.getElementById('exp-cur-path');
    const expRefreshBtn = document.getElementById('exp-refresh-btn');
    const expTreeList = document.getElementById('exp-tree-list');
    const expViewerName = document.getElementById('exp-viewer-name');
    const expAttachBtn = document.getElementById('exp-attach-btn');
    const expViewerCode = document.getElementById('exp-viewer-code');
    let expCurRel = '';
    let expViewedFile = null;
    let fileEditing = false;

    function switchFilesMode(mode) {
      const isGrep = mode === 'grep';
      if (filesTreeView) filesTreeView.classList.toggle('hidden', isGrep);
      if (filesGrepView) filesGrepView.classList.toggle('hidden', !isGrep);
      if (btnFilesModeTree && btnFilesModeGrep) {
        btnFilesModeTree.className = !isGrep
          ? 'flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold bg-primary/15 border border-primary/35 text-primary transition-colors'
          : 'flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium text-on-surface-variant hover:text-on-surface transition-colors';
        btnFilesModeGrep.className = isGrep
          ? 'flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold bg-primary/15 border border-primary/35 text-primary transition-colors'
          : 'flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium text-on-surface-variant hover:text-on-surface transition-colors';
      }
    }
    btnFilesModeTree?.addEventListener('click', () => switchFilesMode('tree'));
    btnFilesModeGrep?.addEventListener('click', () => { switchFilesMode('grep'); filesGrepInput?.focus(); });
    window.openWorkspaceGrep = () => {
      openSidePane('files');
      switchFilesMode('grep');
      setTimeout(() => filesGrepInput?.focus(), 60);
    };

    async function runWorkspaceGrep() {
      const q = (filesGrepInput?.value || '').trim();
      if (!q || !filesGrepResults) return;
      filesGrepResults.innerHTML = '<div class="text-outline text-center py-3">Pesquisando no workspace...</div>';
      try {
        const qs = new URLSearchParams({ q, limit: '100' });
        if (agentCwd) qs.set('cwd', agentCwd);
        const res = await fetch('/api/studio/files/grep?' + qs.toString());
        const data = await res.json();
        const hits = data.hits || [];
        if (!hits.length) {
          filesGrepResults.innerHTML = '<div class="text-outline text-center py-3">Nenhuma ocorrência encontrada.</div>';
          return;
        }
        filesGrepResults.innerHTML = '';
        for (const h of hits) {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'w-full text-left px-2 py-1.5 rounded hover:bg-surface-container-high flex flex-col gap-0.5 border border-transparent hover:border-outline-variant/50';
          btn.innerHTML = `<div class="font-mono text-[11px] text-secondary truncate">${escHtml(h.path)}:${h.line}:${h.col}</div><div class="font-mono text-[10.5px] text-on-surface-variant truncate">${escHtml(h.preview)}</div>`;
          btn.addEventListener('click', () => viewExplorerFile(h.path));
          filesGrepResults.appendChild(btn);
        }
      } catch (e) {
        filesGrepResults.innerHTML = `<div class="text-error text-center py-3">${escHtml(e.message)}</div>`;
      }
    }
    btnFilesGrepRun?.addEventListener('click', runWorkspaceGrep);
    filesGrepInput?.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); runWorkspaceGrep(); } });

    function setFileEditMode(editing) {
      if (!expViewedFile || expViewedFile.is_binary) editing = false;
      fileEditing = !!editing;
      expViewerCode?.classList.toggle('hidden', fileEditing);
      fileEditorTextarea?.classList.toggle('hidden', !fileEditing);
      btnFileSave?.classList.toggle('hidden', !fileEditing);
      if (btnFileEditToggle) {
        btnFileEditToggle.innerHTML = fileEditing
          ? '<span class="material-symbols-outlined text-[13px]">visibility</span><span>Visualizar</span>'
          : '<span class="material-symbols-outlined text-[13px]">edit</span><span>Editar</span>';
      }
      if (fileEditing && fileEditorTextarea && expViewedFile) {
        fileEditorTextarea.value = expViewedFile.content || '';
        fileEditorTextarea.focus();
      }
    }
    btnFileEditToggle?.addEventListener('click', () => {
      if (!expViewedFile || expViewedFile.is_binary) {
        showToast('Selecione um arquivo de texto primeiro.');
        return;
      }
      setFileEditMode(!fileEditing);
    });
    btnFileSave?.addEventListener('click', async () => {
      if (!expViewedFile || !fileEditorTextarea) return;
      const content = fileEditorTextarea.value;
      try {
        const res = await fetch('/api/studio/files/write', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ cwd: agentCwd || undefined, path: expViewedFile.rel_path, content }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        expViewedFile.content = content;
        expViewerCode.textContent = content;
        if (fileSaveStatus) fileSaveStatus.textContent = data.checkpoint_id ? 'Salvo (checkpoint criado)' : 'Salvo ✓';
        showToast(`Arquivo ${expViewedFile.rel_path} salvo com sucesso!`);
      } catch (e) { showToast(`Erro ao salvar: ${e.message}`); }
    });

    async function loadExplorerTree(rel) {
      expCurRel = rel || '';
      try {
        const qs = new URLSearchParams({ path: expCurRel });
        if (agentCwd) qs.set('cwd', agentCwd);
        const res = await fetch('/api/studio/files/tree?' + qs.toString());
        if (!res.ok) return;
        const data = await res.json();
        expCurPath.textContent = data.rel_path ? `/${data.rel_path}` : (data.cwd || '/');
        expTreeList.innerHTML = '';
        for (const item of (data.entries || [])) {
          const row = document.createElement('button');
          row.type = 'button';
          row.className = 'w-full text-left px-2 py-1 rounded hover:bg-surface-container-high flex items-center justify-between gap-2 text-[11.5px]';
          row.innerHTML = `<span class="flex items-center gap-1.5 min-w-0 truncate"><span class="material-symbols-outlined text-[15px] ${item.is_dir ? 'text-secondary' : 'text-on-surface-variant'}">${item.is_dir ? 'folder' : 'description'}</span><span class="font-mono truncate text-on-surface">${escHtml(item.name)}</span></span><span class="text-[10px] font-mono text-outline shrink-0">${item.is_dir ? '' : fmtBytes(item.size_bytes)}</span>`;
          row.addEventListener('click', () => {
            if (item.is_dir) loadExplorerTree(item.rel_path);
            else viewExplorerFile(item.rel_path);
          });
          expTreeList.appendChild(row);
        }
      } catch {}
    }

    async function viewExplorerFile(relPath) {
      try {
        const qs = new URLSearchParams({ path: relPath });
        if (agentCwd) qs.set('cwd', agentCwd);
        const res = await fetch('/api/studio/files/view?' + qs.toString());
        if (!res.ok) return;
        const data = await res.json();
        expViewedFile = data;
        setFileEditMode(false);
        if (fileSaveStatus) fileSaveStatus.textContent = '';
        expViewerName.textContent = `${data.rel_path} (${data.lines || 0} linhas)`;
        expViewerCode.textContent = data.is_binary ? '[Arquivo binário não exibível]' : (data.content || '');
        expAttachBtn.classList.toggle('hidden', !!data.is_binary);
      } catch {}
    }

    expUpBtn.addEventListener('click', () => {
      if (!expCurRel) return;
      const parts = expCurRel.split('/').filter(Boolean);
      parts.pop();
      loadExplorerTree(parts.join('/'));
    });
    expRefreshBtn.addEventListener('click', () => loadExplorerTree(expCurRel));
    expAttachBtn.addEventListener('click', () => {
      if (!expViewedFile || expViewedFile.is_binary) return;
      addMentionChip(expViewedFile.rel_path, (expViewedFile.content || '').slice(0, 12000));
      showToast(`Anexado @${expViewedFile.rel_path} no chat!`);
    });

    // ---------- 2D. Multi-Agente Visual (Swarm) ----------
    const swarmGoalInput = document.getElementById('swarm-goal-input');
    const swarmStartBtn = document.getElementById('swarm-start-btn');
    const swarmStopBtn = document.getElementById('swarm-stop-btn');
    const swarmStatusPill = document.getElementById('swarm-status-pill');
    const swarmAgentsCards = document.getElementById('swarm-agents-cards');
    const swarmBoardBox = document.getElementById('swarm-board-box');
    const swarmBoardLog = document.getElementById('swarm-board-log');
    let activeSwarmId = null;
    let swarmPollTimer = null;

    function renderSwarmState(data) {
      swarmStatusPill.textContent = data.status === 'running' ? 'Executando...' : (data.status === 'done' ? 'Concluído' : data.status);
      const running = data.status === 'running';
      swarmStartBtn.disabled = running;
      swarmStopBtn.classList.toggle('hidden', !running);
      swarmAgentsCards.innerHTML = '';
      for (const ag of (data.agents || [])) {
        const card = document.createElement('div');
        const stCls = ag.status === 'done' ? 'text-emerald-300 bg-emerald-500/15' : (ag.status === 'running' ? 'text-secondary bg-secondary/15' : (ag.status === 'waiting_approval' ? 'text-amber-300 bg-amber-500/20' : 'text-outline bg-surface-container-high'));
        card.className = 'p-3 rounded-xl bg-surface-container border border-outline-variant/60 flex flex-col gap-2';
        let approveHtml = '';
        if (ag.pending_approval && ag.run_id) {
          approveHtml = `<div class="p-2 rounded-lg bg-amber-500/10 border border-amber-400/40 flex flex-col gap-1.5"><div class="text-[11px] font-semibold text-amber-200">Aprovação necessária: <code>${escHtml(ag.pending_approval.name || '')}</code></div><pre class="text-[10.5px] font-mono text-on-surface-variant whitespace-pre-wrap max-h-24 overflow-y-auto">${escHtml(ag.pending_approval.preview || '')}</pre><div class="flex gap-1.5"><button type="button" class="swarm-app-btn px-2.5 py-1 rounded bg-secondary text-[#070a14] text-[11px] font-semibold" data-rid="${escHtml(ag.run_id)}" data-cid="${escHtml(ag.pending_approval.call_id)}" data-dec="allow">Permitir</button><button type="button" class="swarm-app-btn px-2.5 py-1 rounded bg-surface-container-high text-on-surface text-[11px]" data-rid="${escHtml(ag.run_id)}" data-cid="${escHtml(ag.pending_approval.call_id)}" data-dec="allow_all">Tudo</button><button type="button" class="swarm-app-btn px-2.5 py-1 rounded bg-error/20 text-error text-[11px]" data-rid="${escHtml(ag.run_id)}" data-cid="${escHtml(ag.pending_approval.call_id)}" data-dec="deny">Negar</button></div></div>`;
        }
        card.innerHTML = `<div class="flex items-center justify-between gap-2"><div><span class="text-[12.5px] font-semibold text-on-surface">${escHtml(ag.title)}</span> <span class="text-[10.5px] text-outline">· ${escHtml(ag.badge)}</span></div><span class="px-2 py-0.5 rounded-full font-mono text-[10px] ${stCls}">${escHtml(ag.status)}</span></div>${approveHtml}${ag.output ? `<div class="text-[11.5px] text-on-surface-variant whitespace-pre-wrap max-h-40 overflow-y-auto bg-surface-container-lowest p-2 rounded-lg border border-outline-variant/40">${escHtml(ag.output)}</div>` : ''}${ag.worktree_diff ? `<details class="text-[11px]"><summary class="cursor-pointer text-tertiary font-mono">Diff isolado (worktree)</summary><pre class="mt-1 p-2 rounded bg-black/30 font-mono text-[10.5px] overflow-x-auto max-h-32">${escHtml(ag.worktree_diff)}</pre></details>` : ''}`;
        swarmAgentsCards.appendChild(card);
      }
      swarmAgentsCards.querySelectorAll('.swarm-app-btn').forEach(btn => btn.addEventListener('click', async () => {
        await fetch(`/api/studio/agent/approve/${encodeURIComponent(btn.dataset.rid)}`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ call_id: btn.dataset.cid, decision: btn.dataset.dec }),
        });
      }));
      if (Array.isArray(data.board_messages) && data.board_messages.length) {
        swarmBoardBox.classList.remove('hidden');
        swarmBoardLog.innerHTML = data.board_messages.map(m => `<div><strong class="text-primary">${escHtml(m.from)}:</strong> ${escHtml(m.text)}</div>`).join('');
      }
    }

    async function startSwarmRun(goalText) {
      const goal = (goalText || swarmGoalInput.value || '').trim();
      if (!goal) { showToast('Descreva o objetivo do Swarm.'); return; }
      swarmGoalInput.value = goal;
      const roles = Array.from(document.querySelectorAll('.swarm-role-cb:checked')).map(c => c.value);
      try {
        const res = await fetch('/api/studio/swarm/start', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            goal,
            model: selectedModel || undefined,
            cwd: agentCwd || undefined,
            approval_mode: agentApprovalMode || 'workspace',
            roles: roles.length ? roles : ['planner', 'coder', 'reviewer'],
            enable_browser: agentBrowserEnabled,
            enable_mcp: agentMcpEnabled,
            parallel: !!document.getElementById('swarm-parallel')?.checked,
            use_worktrees: !!document.getElementById('swarm-worktrees')?.checked,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        activeSwarmId = data.swarm_id;
        renderSwarmState(data);
        if (swarmPollTimer) clearInterval(swarmPollTimer);
        swarmPollTimer = setInterval(async () => {
          if (!activeSwarmId) return;
          const r = await fetch(`/api/studio/swarm/${encodeURIComponent(activeSwarmId)}`);
          if (!r.ok) return;
          const st = await r.json();
          renderSwarmState(st);
          if (st.status !== 'running') { clearInterval(swarmPollTimer); swarmPollTimer = null; }
        }, 650);
      } catch (e) { showToast(`Erro no Swarm: ${e.message}`); }
    }

    swarmStartBtn.addEventListener('click', () => startSwarmRun());
    swarmStopBtn.addEventListener('click', async () => {
      if (!activeSwarmId) return;
      await fetch(`/api/studio/swarm/${encodeURIComponent(activeSwarmId)}/stop`, { method: 'POST' });
    });

    // ---------- 2E. Artifacts Versionados (Planos, Specs, Diffs) ----------
    const artifactsListEl = document.getElementById('artifacts-list');
    const artifactMetaBadge = document.getElementById('artifact-meta-badge');
    const artifactVerSelect = document.getElementById('artifact-version-select');
    const btnArtifactViewMode = document.getElementById('btn-artifact-view-mode');
    const btnArtifactEditMode = document.getElementById('btn-artifact-edit-mode');
    const btnArtifactDiffMode = document.getElementById('btn-artifact-diff-mode');
    const artifactRenderView = document.getElementById('artifact-render-view');
    const artifactEditorTextarea = document.getElementById('artifact-editor-textarea');
    const artifactDiffView = document.getElementById('artifact-diff-view');
    let activeArtifact = null;

    function switchArtifactMode(mode) {
      artifactRenderView?.classList.toggle('hidden', mode !== 'view');
      artifactEditorTextarea?.classList.toggle('hidden', mode !== 'edit');
      artifactDiffView?.classList.toggle('hidden', mode !== 'diff');
      [
        [btnArtifactViewMode, 'view'],
        [btnArtifactEditMode, 'edit'],
        [btnArtifactDiffMode, 'diff'],
      ].forEach(([b, k]) => {
        if (!b) return;
        b.className = k === mode
          ? 'px-2 py-0.5 rounded text-[10.5px] font-semibold bg-primary/15 text-primary'
          : 'px-2 py-0.5 rounded text-[10.5px] font-medium text-on-surface-variant hover:text-on-surface';
      });
      if (mode === 'diff' && activeArtifact) loadArtifactDiff();
    }
    btnArtifactViewMode?.addEventListener('click', () => switchArtifactMode('view'));
    btnArtifactEditMode?.addEventListener('click', () => switchArtifactMode('edit'));
    btnArtifactDiffMode?.addEventListener('click', () => switchArtifactMode('diff'));

    async function loadArtifactDiff() {
      if (!activeArtifact || !artifactDiffView) return;
      const vers = Array.isArray(activeArtifact.versions) ? activeArtifact.versions : [1];
      const cur = Number(artifactVerSelect?.value || activeArtifact.version || 1);
      const prev = vers.filter(v => v < cur).pop() || cur;
      try {
        const res = await fetch(`/api/studio/artifacts/${encodeURIComponent(activeArtifact.conv_id)}/${encodeURIComponent(activeArtifact.artifact_id)}/diff?from=${prev}&to=${cur}`);
        const data = await res.json();
        const txt = data.diff || '(sem diferenças entre versões)';
        artifactDiffView.innerHTML = txt.split('\n').map(l => {
          if (l.startsWith('+')) return `<div class="diff-line-add">${escHtml(l)}</div>`;
          if (l.startsWith('-')) return `<div class="diff-line-del">${escHtml(l)}</div>`;
          return `<div class="diff-line-ctx">${escHtml(l)}</div>`;
        }).join('');
      } catch (e) { artifactDiffView.textContent = e.message; }
    }

    async function openArtifactDetail(convId, artifactId) {
      try {
        const res = await fetch(`/api/studio/artifacts/${encodeURIComponent(convId)}/${encodeURIComponent(artifactId)}`);
        if (!res.ok) return;
        activeArtifact = await res.json();
        if (artifactMetaBadge) artifactMetaBadge.textContent = `${activeArtifact.title} · ${activeArtifact.kind} v${activeArtifact.version}`;
        if (artifactVerSelect) {
          const vers = activeArtifact.versions || [activeArtifact.version || 1];
          artifactVerSelect.innerHTML = vers.map(v => `<option value="${v}">v${v}</option>`).join('');
          artifactVerSelect.value = String(activeArtifact.version || vers[vers.length - 1]);
        }
        if (artifactRenderView) artifactRenderView.innerHTML = renderMarkdown(activeArtifact.content || '');
        if (artifactEditorTextarea) artifactEditorTextarea.value = activeArtifact.content || '';
        switchArtifactMode('view');
      } catch {}
    }

    window.openArtifactInSidePane = async (convId, artifactId) => {
      openSidePane('artifacts');
      await loadArtifactsList();
      await openArtifactDetail(convId || activeConvId || 'global', artifactId);
    };

    async function loadArtifactsList() {
      if (!artifactsListEl) return;
      try {
        const res = await fetch(`/api/studio/artifacts?conv_id=${encodeURIComponent('*')}`);
        if (!res.ok) return;
        const data = await res.json();
        const items = data.artifacts || [];
        if (!items.length) {
          artifactsListEl.innerHTML = '<div class="text-[11.5px] text-outline text-center py-3">Nenhum artifact salvo ainda.</div>';
          return;
        }
        artifactsListEl.innerHTML = '';
        for (const a of items) {
          const btn = document.createElement('button');
          btn.type = 'button';
          const sel = activeArtifact && activeArtifact.artifact_id === a.artifact_id && activeArtifact.conv_id === a.conv_id;
          btn.className = `w-full text-left px-2.5 py-1.5 rounded-lg border flex items-center justify-between gap-2 text-[11.5px] ${sel ? 'bg-primary/14 border-primary/40 text-on-surface' : 'bg-surface-container border-outline-variant/50 hover:border-outline text-on-surface-variant'}`;
          btn.innerHTML = `<span class="truncate font-medium">${escHtml(a.title)}</span><span class="font-mono text-[10px] text-primary shrink-0">${escHtml(a.kind)} · v${a.version}</span>`;
          btn.addEventListener('click', () => openArtifactDetail(a.conv_id, a.artifact_id));
          artifactsListEl.appendChild(btn);
        }
      } catch {}
    }

    document.getElementById('btn-refresh-artifacts')?.addEventListener('click', loadArtifactsList);
    document.getElementById('btn-new-artifact')?.addEventListener('click', async () => {
      const title = prompt('Título do novo Artifact:', 'Plano de Implementação');
      if (!title || !title.trim()) return;
      const res = await fetch('/api/studio/artifacts', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ conv_id: activeConvId || 'global', title: title.trim(), kind: 'plan', content: `# ${title.trim()}\n\n- [ ] Etapa 1\n` }),
      });
      if (res.ok) {
        const doc = await res.json();
        await loadArtifactsList();
        await openArtifactDetail(doc.conv_id, doc.artifact_id);
        switchArtifactMode('edit');
      }
    });
    document.getElementById('btn-artifact-save')?.addEventListener('click', async () => {
      if (!activeArtifact || !artifactEditorTextarea) return;
      const res = await fetch('/api/studio/artifacts', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          conv_id: activeArtifact.conv_id,
          artifact_id: activeArtifact.artifact_id,
          title: activeArtifact.title,
          kind: activeArtifact.kind,
          content: artifactEditorTextarea.value,
        }),
      });
      if (res.ok) {
        const doc = await res.json();
        showToast(`Artifact salvo (v${doc.version})!`);
        await loadArtifactsList();
        await openArtifactDetail(doc.conv_id, doc.artifact_id);
      }
    });
    document.getElementById('btn-artifact-delete')?.addEventListener('click', async () => {
      if (!activeArtifact) return;
      await fetch(`/api/studio/artifacts/${encodeURIComponent(activeArtifact.conv_id)}/${encodeURIComponent(activeArtifact.artifact_id)}`, { method: 'DELETE' });
      activeArtifact = null;
      if (artifactMetaBadge) artifactMetaBadge.textContent = 'Selecione um artifact';
      if (artifactRenderView) artifactRenderView.innerHTML = '';
      if (artifactEditorTextarea) artifactEditorTextarea.value = '';
      loadArtifactsList();
      showToast('Artifact removido.');
    });
    document.getElementById('btn-artifact-approve')?.addEventListener('click', () => {
      if (!activeArtifact) return;
      const planPrompt = `Execute o plano aprovado abaixo passo a passo:\n\n${activeArtifact.content}`;
      if (typeof window.runAgentWithOptions === 'function') window.runAgentWithOptions(planPrompt, { goal_mode: true });
    });

    // ---------- 2F. Review (Git Status & Diff Hunks Interativos) ----------
    const reviewBranchBadge = document.getElementById('review-branch-badge');
    const reviewCountBadge = document.getElementById('review-count-badge');
    const reviewFilesList = document.getElementById('review-files-list');

    async function loadGitReview() {
      if (!reviewFilesList) return;
      try {
        const qs = agentCwd ? `?cwd=${encodeURIComponent(agentCwd)}` : '';
        const res = await fetch('/api/studio/git/review' + qs);
        if (!res.ok) return;
        const data = await res.json();
        if (reviewBranchBadge) reviewBranchBadge.textContent = data.branch || 'git';
        const files = data.files || [];
        if (reviewCountBadge) reviewCountBadge.textContent = `${files.length} arquivo(s)`;
        if (!data.is_git_repo) {
          reviewFilesList.innerHTML = '<div class="py-8 text-center text-[12px] text-outline">O workspace atual não é um repositório Git.</div>';
          return;
        }
        if (!files.length) {
          reviewFilesList.innerHTML = '<div class="py-8 text-center text-[12px] text-tertiary">Working tree limpo — nenhuma alteração pendente.</div>';
          return;
        }
        reviewFilesList.innerHTML = '';
        for (const f of files) {
          const card = document.createElement('div');
          card.className = 'diff-hunk-box flex flex-col gap-2 p-2.5';
          let pendingRev = false;
          const hunksHtml = (f.hunks || []).map(h => {
            const linesHtml = (h.lines || []).map((l, lineIndex) => {
              const cls = l.startsWith('+') ? 'diff-line-add' : (l.startsWith('-') ? 'diff-line-del' : 'diff-line-ctx');
              return `<div class="${cls} review-code-line" data-line="${lineIndex}" title="Clique para comentar esta linha">${escHtml(l)}</div>`;
            }).join('');
            return `
              <div class="rounded-lg border border-outline-variant/45 overflow-hidden bg-surface-container-lowest">
                <div class="diff-line-hdr flex items-center justify-between gap-2">
                  <span class="truncate">${escHtml(h.header)}</span>
                  <div class="flex items-center gap-1 shrink-0">
                    <button type="button" class="review-comment-btn px-1.5 py-0.5 rounded bg-surface-container text-[10px]" data-hunk="${h.hunk_index}">Comentar</button>
                    ${f.staged
                      ? `<button type="button" class="hunk-act-btn px-1.5 py-0.5 rounded bg-surface-container hover:text-amber-300 text-[10px]" data-hunk="${h.hunk_index}" data-act="unstage">Unstage</button>`
                      : `<button type="button" class="hunk-act-btn px-1.5 py-0.5 rounded bg-tertiary/20 text-tertiary text-[10px] font-semibold" data-hunk="${h.hunk_index}" data-act="stage">Stage</button>`}
                    <button type="button" class="hunk-act-btn px-1.5 py-0.5 rounded bg-error/15 text-error text-[10px]" data-hunk="${h.hunk_index}" data-act="revert">Reverter</button>
                  </div>
                </div>
                <div class="overflow-x-auto">${linesHtml}</div>
              </div>
            `;
          }).join('');
          card.innerHTML = `
            <div class="flex items-center justify-between gap-2 flex-wrap">
              <div class="flex items-center gap-1.5 min-w-0">
                <span class="px-1.5 py-0.5 rounded font-mono text-[10px] ${f.staged ? 'bg-tertiary/20 text-tertiary' : 'bg-amber-500/15 text-amber-300'}">${escHtml(f.status || (f.staged ? 'staged' : 'M'))}</span>
                <span class="font-mono text-[11.5px] font-semibold text-on-surface truncate">${escHtml(f.path)}</span>
                <span class="font-mono text-[10px] text-tertiary">+${f.additions || 0}</span>
                <span class="font-mono text-[10px] text-error">-${f.deletions || 0}</span>
              </div>
              <button type="button" class="rev-file-btn px-2 py-0.5 rounded bg-surface-container hover:bg-error/20 border border-outline-variant/60 text-[10.5px] text-on-surface-variant hover:text-error shrink-0">Reverter Arquivo</button>
            </div>
            ${hunksHtml || '<div class="text-[11px] font-mono text-outline">(arquivo novo não rastreado ou binário)</div>'}
          `;
          const sendReviewComment = (hunkIndex, lineIndex = null) => {
            const hunk = (f.hunks || []).find(h => Number(h.hunk_index) === hunkIndex);
            if (!hunk) return;
            const comment = window.prompt('Comentário para o agente');
            if (!comment || !comment.trim()) return;
            const line = lineIndex === null ? '' : `\nLinha do diff ${lineIndex + 1}: ${(hunk.lines || [])[lineIndex] || ''}`;
            const text = `Revise ${f.path}, ${hunk.header}.${line}\nComentário: ${comment.trim()}`;
            window.runAgentWithOptions(text);
          };
          card.querySelectorAll('.review-comment-btn').forEach(btn =>
            btn.addEventListener('click', () => sendReviewComment(Number(btn.dataset.hunk))));
          card.querySelectorAll('.review-code-line').forEach(line => {
            line.style.cursor = 'pointer';
            line.addEventListener('click', () => {
              const hunkBox = line.closest('.rounded-lg');
              const button = hunkBox?.querySelector('.review-comment-btn');
              if (button) sendReviewComment(Number(button.dataset.hunk), Number(line.dataset.line));
            });
          });
          card.querySelectorAll('.hunk-act-btn').forEach(btn => {
            btn.addEventListener('click', async () => {
              const r = await fetch('/api/studio/git/hunk', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ cwd: agentCwd || undefined, file: f.path, hunk_index: Number(btn.dataset.hunk), action: btn.dataset.act }),
              });
              const d = await r.json();
              if (r.ok) { showToast(d.message || 'Hunk atualizado'); loadGitReview(); }
              else showToast(d.error || 'Erro no hunk');
            });
          });
          const revBtn = card.querySelector('.rev-file-btn');
          revBtn.addEventListener('click', async () => {
            if (!pendingRev) {
              pendingRev = true;
              revBtn.textContent = 'Confirmar?';
              revBtn.classList.add('text-error', 'border-error/50');
              setTimeout(() => { pendingRev = false; revBtn.textContent = 'Reverter Arquivo'; revBtn.classList.remove('text-error', 'border-error/50'); }, 3500);
              return;
            }
            const r = await fetch('/api/studio/git/revert-file', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ cwd: agentCwd || undefined, file: f.path }),
            });
            const d = await r.json();
            if (r.ok) { showToast(d.message || 'Arquivo revertido'); loadGitReview(); }
            else showToast(d.error || 'Erro ao reverter');
          });
          reviewFilesList.appendChild(card);
        }
      } catch {}
    }
    document.getElementById('btn-refresh-review')?.addEventListener('click', loadGitReview);

    // ---------- 2G. Workflows Multi-Etapas ----------
    const workflowsListEl = document.getElementById('workflows-list');
    const workflowCreateForm = document.getElementById('workflow-create-form');
    const workflowRunOutput = document.getElementById('workflow-run-output');

    document.getElementById('btn-toggle-wf-form')?.addEventListener('click', () => {
      workflowCreateForm?.classList.toggle('hidden');
    });

    async function loadWorkflowsList() {
      if (!workflowsListEl) return;
      try {
        const qs = agentCwd ? `?cwd=${encodeURIComponent(agentCwd)}` : '';
        const res = await fetch('/api/studio/workflows' + qs);
        if (!res.ok) return;
        const data = await res.json();
        const items = data.workflows || [];
        if (!items.length) {
          workflowsListEl.innerHTML = '<div class="py-6 text-center text-[12px] text-outline">Nenhum workflow encontrado. Clique em "+ Novo Workflow" para criar.</div>';
          return;
        }
        workflowsListEl.innerHTML = '';
        for (const wf of items) {
          const card = document.createElement('div');
          card.className = 'p-2.5 rounded-xl bg-surface-container border border-outline-variant/60 flex flex-col gap-1.5';
          card.innerHTML = `
            <div class="flex items-center justify-between gap-2">
              <div class="min-w-0">
                <div class="text-[12.5px] font-semibold text-on-surface truncate">${escHtml(wf.name)}</div>
                ${wf.description ? `<div class="text-[11px] text-on-surface-variant truncate">${escHtml(wf.description)}</div>` : ''}
              </div>
              <span class="px-1.5 py-0.5 rounded bg-tertiary/15 text-tertiary font-mono text-[10px] shrink-0">${(wf.steps || []).length} etapa(s)</span>
            </div>
            <div class="flex items-center justify-end gap-1.5 pt-1 border-t border-outline-variant/40">
              <button type="button" class="wf-run-btn px-2.5 py-1 rounded-lg bg-tertiary/20 hover:bg-tertiary/30 border border-tertiary/40 text-tertiary text-[11px] font-semibold">Executar</button>
              <button type="button" class="wf-del-btn px-2 py-1 rounded-lg bg-surface-container-low hover:text-error text-[11px]">Excluir</button>
            </div>
          `;
          card.querySelector('.wf-run-btn').addEventListener('click', async () => {
            if (workflowRunOutput) workflowRunOutput.textContent = `Executando "${wf.name}"...`;
            const r = await fetch(`/api/studio/workflows/${encodeURIComponent(wf.id)}/run`, {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ cwd: agentCwd || undefined }),
            });
            const rep = await r.json();
            if (workflowRunOutput) {
              if (!r.ok) { workflowRunOutput.textContent = `Erro: ${rep.error || r.status}`; return; }
              workflowRunOutput.textContent = (rep.steps || []).map(s => `[${s.status}] ${s.name} (${s.duration_ms}ms)\n${s.output}`).join('\n---\n');
              const promptStep = (rep.steps || []).find(s => s.status === 'pending_prompt');
              if (promptStep && promptStep.output) {
                showToast(`Workflow concluiu shell; envie o prompt da etapa "${promptStep.name}" se desejar.`);
              }
            }
          });
          card.querySelector('.wf-del-btn').addEventListener('click', async () => {
            await fetch(`/api/studio/workflows/${encodeURIComponent(wf.id)}`, { method: 'DELETE' });
            loadWorkflowsList();
          });
          workflowsListEl.appendChild(card);
        }
      } catch {}
    }

    document.getElementById('btn-save-workflow')?.addEventListener('click', async () => {
      const name = (document.getElementById('wf-name')?.value || '').trim();
      const description = (document.getElementById('wf-desc')?.value || '').trim();
      const rawSteps = (document.getElementById('wf-steps-json')?.value || '').trim();
      if (!name || !rawSteps) { showToast('Preencha nome e etapas do workflow.'); return; }
      let steps = [];
      if (rawSteps.startsWith('[')) {
        try {
          steps = JSON.parse(rawSteps).map((s, idx) => ({
            id: s.id || `s_${idx + 1}`,
            name: s.name || `Etapa ${idx + 1}`,
            kind: s.kind || 'shell',
            command_or_prompt: s.command_or_prompt || s.command || s.prompt || '',
            cwd_override: s.cwd_override || null,
            continue_on_error: !!s.continue_on_error,
          }));
        } catch (e) { showToast(`JSON inválido: ${e.message}`); return; }
      } else {
        steps = rawSteps.split('\n').map(l => l.trim()).filter(Boolean).map((line, idx) => {
          const isPrompt = /^prompt:/i.test(line);
          return {
            id: `s_${idx + 1}`,
            name: isPrompt ? `Prompt ${idx + 1}` : `Shell ${idx + 1}`,
            kind: isPrompt ? 'prompt' : 'shell',
            command_or_prompt: isPrompt ? line.replace(/^prompt:\s*/i, '') : line,
            cwd_override: null,
            continue_on_error: false,
          };
        });
      }
      const id = name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 48) || ('wf_' + Date.now());
      const res = await fetch('/api/studio/workflows', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id, name, description, steps, source: 'global', created_at: Date.now() }),
      });
      if (res.ok) {
        document.getElementById('wf-name').value = '';
        document.getElementById('wf-desc').value = '';
        document.getElementById('wf-steps-json').value = '';
        workflowCreateForm?.classList.add('hidden');
        loadWorkflowsList();
        showToast('Workflow salvo!');
      } else {
        showToast('Erro ao salvar workflow.');
      }
    });

