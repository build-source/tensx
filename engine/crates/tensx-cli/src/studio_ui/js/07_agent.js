    // ---------- Modo Agente Local (estilo Codex) ----------
    const AGENT_PREF_ENABLED = 'tensx_studio_agent_enabled_v1';
    const AGENT_PREF_MODE = 'tensx_studio_agent_mode_v1';
    const AGENT_PREF_CWD = 'tensx_studio_agent_cwd_v1';
    const AGENT_PREF_BROWSER = 'tensx_studio_agent_browser_v1';
    const AGENT_PREF_MCP = 'tensx_studio_agent_mcp_v1';

    const headerAgentBtn = document.getElementById('header-agent-btn');
    const agentToolbar = document.getElementById('agent-toolbar');
    const agentApprovalSelect = document.getElementById('agent-approval-select');
    const agentFullWarn = document.getElementById('agent-full-warn');
    const agentCwdInput = document.getElementById('agent-cwd-input');
    const agentBrowserToggle = document.getElementById('agent-browser-toggle');
    const agentMcpToggle = document.getElementById('agent-mcp-toggle');
    const agentToolbarMcpsBtn = document.getElementById('agent-toolbar-mcps-btn');
    const openAuditBtn = document.getElementById('open-audit-btn');
    const agentAuditModal = document.getElementById('agent-audit-modal');
    const closeAuditModalBtn = document.getElementById('close-audit-modal');
    const refreshAuditBtn = document.getElementById('refresh-audit-btn');
    const agentAuditBody = document.getElementById('agent-audit-body');

    let agentModeEnabled = localStorage.getItem(AGENT_PREF_ENABLED) === '1';
    let agentApprovalMode = localStorage.getItem(AGENT_PREF_MODE) || 'ask';
    let savedCwd = localStorage.getItem(AGENT_PREF_CWD) || '';
    if (savedCwd.startsWith('/tmp/tensx-')) {
      savedCwd = '';
      localStorage.removeItem(AGENT_PREF_CWD);
    }
    let agentCwd = savedCwd;
    let agentBrowserEnabled = localStorage.getItem(AGENT_PREF_BROWSER) !== '0';
    let agentMcpEnabled = localStorage.getItem(AGENT_PREF_MCP) !== '0';

    function updateAgentWarningPill() {
      const isFull = agentApprovalSelect.value === 'full';
      agentFullWarn.classList.toggle('hidden', !isFull);
      agentFullWarn.classList.toggle('inline-flex', isFull);
    }

    const modeChatBtn = document.getElementById('mode-chat-btn');
    const agentToolbarUndoBtn = document.getElementById('agent-toolbar-undo-btn');
    const composerMentionBtn = document.getElementById('composer-mention-btn');

    function setAgentMode(enabled) {
      agentModeEnabled = !!enabled;
      localStorage.setItem(AGENT_PREF_ENABLED, agentModeEnabled ? '1' : '0');
      if (agentModeEnabled) {
        headerAgentBtn.classList.add('bg-primary', 'text-[#070709]', 'font-semibold', 'shadow-[0_0_14px_rgba(254,200,3,0.22)]');
        headerAgentBtn.classList.remove('text-on-surface-variant', 'hover:text-on-surface', 'font-medium');
        if (modeChatBtn) {
          modeChatBtn.classList.remove('bg-surface-container-high', 'text-on-surface', 'font-semibold');
          modeChatBtn.classList.add('text-on-surface-variant', 'hover:text-on-surface', 'font-medium');
        }
        agentToolbar.classList.remove('hidden');
        agentToolbar.classList.add('flex');
        promptInput.placeholder = 'Descreva a tarefa para o Agente Local (arquivos, terminal, Chrome CDP, MCPs)... (Enter envia)';
      } else {
        headerAgentBtn.classList.remove('bg-primary', 'text-[#070709]', 'font-semibold', 'shadow-[0_0_14px_rgba(254,200,3,0.22)]');
        headerAgentBtn.classList.add('text-on-surface-variant', 'hover:text-on-surface', 'font-medium');
        if (modeChatBtn) {
          modeChatBtn.classList.add('bg-surface-container-high', 'text-on-surface', 'font-semibold');
          modeChatBtn.classList.remove('text-on-surface-variant', 'hover:text-on-surface', 'font-medium');
        }
        agentToolbar.classList.add('hidden');
        agentToolbar.classList.remove('flex');
        promptInput.placeholder = 'Envie uma mensagem, use /comandos ou @arquivos, cole uma imagem... (Enter envia)';
      }
    }

    if (modeChatBtn) {
      modeChatBtn.addEventListener('click', () => setAgentMode(false));
    }
    headerAgentBtn.addEventListener('click', () => {
      setAgentMode(true);
      if (!agentCwd) loadAgentInfo();
    });
    if (agentToolbarUndoBtn) {
      agentToolbarUndoBtn.addEventListener('click', () => { if (typeof openHubModal === 'function') openHubModal('checkpoints'); });
    }
    if (composerMentionBtn) {
      composerMentionBtn.addEventListener('click', () => {
        if (typeof mentionPalette !== 'undefined' && !mentionPalette.classList.contains('hidden')) {
          mentionPalette.classList.add('hidden');
          promptInput.focus({ preventScroll: true });
          return;
        }
        const cur = promptInput.value;
        if (!/(?:^|\s)@[^\s@]*$/.test(cur)) {
          promptInput.value = cur && !cur.endsWith(' ') ? (cur + ' @') : (cur + '@');
          autoResizeTextarea();
        }
        if (typeof slashPalette !== 'undefined') slashPalette.classList.add('hidden');
        if (typeof openMentionPalette === 'function') {
          openMentionPalette('');
        }
        promptInput.focus({ preventScroll: true });
      });
    }

    agentApprovalSelect.value = ['ask', 'workspace', 'full'].includes(agentApprovalMode) ? agentApprovalMode : 'ask';
    updateAgentWarningPill();
    agentApprovalSelect.addEventListener('change', () => {
      agentApprovalMode = agentApprovalSelect.value;
      localStorage.setItem(AGENT_PREF_MODE, agentApprovalMode);
      updateAgentWarningPill();
    });

    agentCwdInput.value = agentCwd;
    agentCwdInput.addEventListener('input', () => {
      agentCwd = agentCwdInput.value.trim();
      localStorage.setItem(AGENT_PREF_CWD, agentCwd);
      if (typeof window.refreshProjectsUi === 'function') window.refreshProjectsUi();
    });
    agentCwdInput.addEventListener('change', () => {
      if (typeof window.loadAllSkills === 'function') window.loadAllSkills(agentCwd);
    });

    window.activateStudioProject = async function (cwdPath, projName) {
      const cleanCwd = (cwdPath || '').trim();
      agentCwd = cleanCwd;
      agentCwdInput.value = cleanCwd;
      if (cleanCwd) {
        localStorage.setItem(AGENT_PREF_CWD, cleanCwd);
      } else {
        localStorage.removeItem(AGENT_PREF_CWD);
      }
      if (typeof window.refreshProjectsUi === 'function') window.refreshProjectsUi(projName);
      if (typeof window.loadAllSkills === 'function') await window.loadAllSkills(cleanCwd);
      if (typeof activeSideTab !== 'undefined') {
        if (activeSideTab === 'files' && typeof loadExplorerTree === 'function') loadExplorerTree('');
        if (activeSideTab === 'review' && typeof loadGitReview === 'function') loadGitReview();
      }
      if (cleanCwd) {
        const label = projName || cleanCwd.split(/[\\/]/).filter(Boolean).pop() || cleanCwd;
        showToast(`Projeto ativo: ${label}`);
      } else {
        showToast('Modo Global ativo (sem projeto específico).');
      }
    };

    agentBrowserToggle.checked = agentBrowserEnabled;
    agentBrowserToggle.addEventListener('change', () => {
      agentBrowserEnabled = agentBrowserToggle.checked;
      localStorage.setItem(AGENT_PREF_BROWSER, agentBrowserEnabled ? '1' : '0');
    });

    agentMcpToggle.checked = agentMcpEnabled;
    agentMcpToggle.addEventListener('change', () => {
      agentMcpEnabled = agentMcpToggle.checked;
      localStorage.setItem(AGENT_PREF_MCP, agentMcpEnabled ? '1' : '0');
    });

    agentToolbarMcpsBtn.addEventListener('click', () => openMcpsModal('installed'));

    async function loadAgentInfo() {
      try {
        const res = await fetch('/api/studio/agent/info');
        if (!res.ok) return;
        const info = await res.json();
        if (info.default_cwd && !agentCwd) {
          agentCwd = info.default_cwd;
          agentCwdInput.value = agentCwd;
        }
        if (info.mcp_config_path && mcpConfigPathEl) {
          mcpConfigPathEl.textContent = info.mcp_config_path;
        }
        if (typeof info.mcp_enabled === 'number') {
          if (info.mcp_enabled > 0) {
            mcpsCountBadge.textContent = String(info.mcp_enabled);
            mcpsCountBadge.classList.remove('hidden');
          } else {
            mcpsCountBadge.classList.add('hidden');
          }
          const tbCount = document.getElementById('agent-toolbar-mcp-count');
          if (tbCount) tbCount.textContent = info.mcp_enabled > 0 ? `(${info.mcp_enabled})` : '';
        }
      } catch {}
    }

    // ---------- Agent Audit Log Modal ----------
    function fmtAuditTime(ms) {
      if (!ms) return '--';
      try {
        const d = new Date(ms);
        return d.toLocaleString('pt-BR', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit' });
      } catch {
        return String(ms);
      }
    }

    async function loadAuditLog() {
      agentAuditBody.innerHTML = `<div class="py-10 text-center text-on-surface-variant text-[13px]">Carregando registros de auditoria...</div>`;
      try {
        const res = await fetch('/api/studio/agent/audit?limit=50');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const entries = Array.isArray(data.entries) ? data.entries : [];
        if (entries.length === 0) {
          agentAuditBody.innerHTML = `<div class="py-12 text-center text-on-surface-variant text-[13px]">Nenhuma execução de ferramenta registrada ainda.</div>`;
          return;
        }
        agentAuditBody.innerHTML = entries.map(e => {
          const decBadge = e.decision === 'denied'
            ? `<span class="px-2 py-0.5 rounded-full bg-error/15 border border-error/35 text-error text-[10.5px] font-medium">Negado</span>`
            : e.decision === 'approved'
              ? `<span class="px-2 py-0.5 rounded-full bg-tertiary/15 border border-tertiary/35 text-tertiary text-[10.5px] font-medium">Aprovado</span>`
              : `<span class="px-2 py-0.5 rounded-full bg-secondary/15 border border-secondary/35 text-secondary text-[10.5px] font-medium">${escHtml(e.decision || 'auto')}</span>`;
          const okBadge = e.ok
            ? `<span class="px-1.5 py-0.5 rounded bg-tertiary/15 text-tertiary font-mono text-[10.5px]">✓ OK</span>`
            : `<span class="px-1.5 py-0.5 rounded bg-error/15 text-error font-mono text-[10.5px]">✗ Erro</span>`;
          return `
            <div class="p-3 rounded-xl bg-surface-container-low border border-outline-variant/60 flex flex-col gap-1.5">
              <div class="flex items-center justify-between gap-2 flex-wrap">
                <div class="flex items-center gap-2 flex-wrap">
                  <span class="font-mono text-[12.5px] font-semibold text-primary">${escHtml(e.tool_name || '')}</span>
                  <span class="px-1.5 py-0.5 rounded bg-surface-container-high border border-outline-variant/50 font-mono text-[10.5px] text-on-surface-variant">${escHtml(e.approval_mode || '')}</span>
                  ${decBadge}
                  ${okBadge}
                </div>
                <span class="font-mono text-[11px] text-outline shrink-0">${escHtml(fmtAuditTime(e.created_at))}</span>
              </div>
              ${e.args_preview ? `<div class="font-mono text-[11px] text-on-surface-variant bg-surface-container-lowest/90 border border-outline-variant/40 rounded-lg px-2.5 py-1.5 overflow-x-auto whitespace-pre-wrap break-all">${escHtml(e.args_preview)}</div>` : ''}
              ${e.output_preview ? `<details class="text-[11.5px] text-on-surface-variant"><summary class="cursor-pointer hover:text-on-surface select-none">Ver saída</summary><pre class="mt-1 p-2 rounded-lg bg-black/30 border border-outline-variant/40 font-mono text-[11px] text-on-surface-variant overflow-x-auto whitespace-pre-wrap max-h-40">${escHtml(e.output_preview)}</pre></details>` : ''}
            </div>
          `;
        }).join('');
      } catch (err) {
        agentAuditBody.innerHTML = `<div class="py-10 text-center text-error text-[13px]">Erro ao carregar auditoria: ${escHtml(err.message)}</div>`;
      }
    }

    function openAuditModal() {
      agentAuditModal.classList.remove('hidden');
      loadAuditLog();
    }
    function closeAuditModal() {
      agentAuditModal.classList.add('hidden');
    }

    openAuditBtn.addEventListener('click', openAuditModal);
    closeAuditModalBtn.addEventListener('click', closeAuditModal);
    agentAuditModal.addEventListener('click', closeAuditModal);
    refreshAuditBtn.addEventListener('click', loadAuditLog);

    // ---------- Agent Execution Helpers & Live Tool Cards ----------
    function formatDiffPreviewHtml(text) {
      if (!text) return '';
      return String(text).split('\n').map(line => {
        if (line.startsWith('@@')) return `<span class="diff-line-hunk">${escHtml(line)}</span>`;
        if (line.startsWith('+') && !line.startsWith('+++')) return `<span class="diff-line-add">${escHtml(line)}</span>`;
        if (line.startsWith('-') && !line.startsWith('---')) return `<span class="diff-line-del">${escHtml(line)}</span>`;
        return `<span class="diff-line-ctx">${escHtml(line)}</span>`;
      }).join('');
    }

    function agentToolIcon(name) {
      const n = String(name || '').toLowerCase();
      if (n.includes('shell') || n.includes('bash') || n.includes('cmd') || n.includes('exec') || n.includes('run')) return 'terminal';
      if (n.includes('browser') || n.includes('chrome') || n.includes('page') || n.includes('screenshot')) return 'language';
      if (n.includes('write') || n.includes('edit') || n.includes('patch') || n.includes('replace')) return 'edit_document';
      if (n.includes('read') || n.includes('list') || n.includes('find') || n.includes('grep') || n.includes('search')) return 'description';
      if (n.includes('mcp') || n.includes('__')) return 'hub';
      return 'build';
    }

    function agentRiskBadge(risk) {
      if (risk === 'read_only') {
        return `<span class="px-2 py-0.5 rounded-full bg-tertiary/15 border border-tertiary/30 text-tertiary text-[10.5px] font-medium">Leitura</span>`;
      }
      if (risk === 'workspace_write') {
        return `<span class="px-2 py-0.5 rounded-full bg-amber-500/15 border border-amber-400/35 text-amber-300 text-[10.5px] font-medium">Projeto</span>`;
      }
      return `<span class="px-2 py-0.5 rounded-full bg-error/15 border border-error/35 text-error text-[10.5px] font-medium">Externo / Risco</span>`;
    }

    function sleepMs(ms) {
      return new Promise(resolve => setTimeout(resolve, ms));
    }

    window.runAgentWithOptions = async function (promptText, agentOpts = {}) {
      setAgentMode(true);
      const conv = getActiveConv();
      if (!conv) return;
      const text = (promptText || '').trim();
      if (!text) return;
      const payload = {
        text,
        displayText: text,
        images: [],
        attachments: [],
        agentMode: true,
        thinkEnabled,
        model: selectedModel,
        agentOpts,
      };
      if (isConvGenerating(conv.id)) {
        const q = getConvQueue(conv.id);
        q.push(payload);
        renderQueueBar();
        renderSidebar();
        showToast(`Tarefa adicionada à fila (#${q.length}).`);
        return;
      }
      dispatchConversationPayload(conv, payload);
    };

    async function runAgentTurn(conv, userPrompt, agentOpts = {}) {
      activeAgentStopped = false;
      messagesFeed.querySelectorAll('.regen-btn').forEach(b => b.remove());
      const prevStepsContainer = document.getElementById('agent-steps-container');
      if (prevStepsContainer) prevStepsContainer.removeAttribute('id');

      const assistantMsg = { role: 'assistant', content: '', thinking: '', meta: 'Agente inicializando...', attachments: [] };
      conv.messages.push(assistantMsg);
      const ui = buildAssistantBlock(assistantMsg, true, conv.messages.length - 1);
      if (conv.id === activeConvId) {
        messagesFeed.appendChild(ui.root);
      }

      const agentRunRec = {
        abort: null,
        agentRunId: null,
        agentStopped: false,
        stoppedByUser: false,
        assistantMsg,
        ui,
        isAgent: true,
        statusText: 'Agente inicializando...',
      };
      activeRuns.set(conv.id, agentRunRec);
      syncComposerState();
      renderSidebar();

      // Troca o avatar do bloco para ícone de agente
      const avatarIcon = ui.root.querySelector('.material-symbols-outlined');
      if (avatarIcon) {
        avatarIcon.textContent = 'smart_toy';
        avatarIcon.classList.remove('text-primary');
        avatarIcon.classList.add('text-secondary');
      }

      // Live Agent Status Pill + Steps Container acima do mdBody
      const statusWrap = document.createElement('div');
      statusWrap.className = 'flex items-center gap-2 px-3 py-1.5 rounded-xl bg-surface-container-low/95 border border-secondary/35 text-[12px] text-secondary w-fit';
      statusWrap.innerHTML = `<span class="agent-status-dot w-2 h-2 rounded-full bg-secondary stream-dot shrink-0"></span><span class="agent-status-text font-medium">Inicializando ferramentas...</span>`;
      const statusDot = statusWrap.querySelector('.agent-status-dot');
      const statusText = statusWrap.querySelector('.agent-status-text');

      const stepsContainer = document.createElement('div');
      stepsContainer.id = 'agent-steps-container';
      stepsContainer.className = 'agent-steps-container hidden flex flex-col gap-2.5';

      const liveFocusEl = document.createElement('div');
      liveFocusEl.className = 'agent-focus-pill hidden';

      const liveChecklistEl = document.createElement('div');
      liveChecklistEl.className = 'agent-steps-card hidden';

      const liveSubagentsEl = document.createElement('div');
      liveSubagentsEl.className = 'hidden flex flex-wrap gap-1.5';

      ui.mdBody.parentElement.insertBefore(statusWrap, ui.mdBody);
      ui.mdBody.parentElement.insertBefore(liveFocusEl, ui.mdBody);
      ui.mdBody.parentElement.insertBefore(liveChecklistEl, ui.mdBody);
      ui.mdBody.parentElement.insertBefore(liveSubagentsEl, ui.mdBody);
      ui.mdBody.parentElement.insertBefore(stepsContainer, ui.mdBody);
      ui.mdBody.innerHTML = '';
      chatScrollController.follow();

      const setLiveStatus = (text, tone = 'running') => {
        statusText.textContent = text;
        if (tone === 'approval') {
          statusWrap.className = 'flex items-center gap-2 px-3 py-1.5 rounded-xl bg-amber-500/12 border border-amber-400/50 text-[12px] text-amber-300 w-fit';
          statusDot.className = 'agent-status-dot w-2 h-2 rounded-full bg-amber-400 stream-dot shrink-0';
        } else if (tone === 'done') {
          statusWrap.className = 'flex items-center gap-2 px-3 py-1.5 rounded-xl bg-tertiary/10 border border-tertiary/35 text-[12px] text-tertiary w-fit';
          statusDot.className = 'agent-status-dot w-2 h-2 rounded-full bg-tertiary shrink-0';
        } else if (tone === 'error') {
          statusWrap.className = 'flex items-center gap-2 px-3 py-1.5 rounded-xl bg-error/12 border border-error/40 text-[12px] text-error w-fit';
          statusDot.className = 'agent-status-dot w-2 h-2 rounded-full bg-error shrink-0';
        } else if (tone === 'stopped') {
          statusWrap.className = 'flex items-center gap-2 px-3 py-1.5 rounded-xl bg-surface-container-high border border-outline-variant/60 text-[12px] text-on-surface-variant w-fit';
          statusDot.className = 'agent-status-dot w-2 h-2 rounded-full bg-outline shrink-0';
        } else {
          statusWrap.className = 'flex items-center gap-2 px-3 py-1.5 rounded-xl bg-surface-container-low/95 border border-secondary/35 text-[12px] text-secondary w-fit';
          statusDot.className = 'agent-status-dot w-2 h-2 rounded-full bg-secondary stream-dot shrink-0';
        }
      };

      const t0 = performance.now();
      const toolCards = new Map(); // call_id -> { card, statusEl, approvalEl, resultEl }
      const toolSummaries = [];
      const mountedQuestions = new Set();
      const mountedArtifacts = new Set();
      const subagentPills = new Map();
      let fullThink = '';
      let fullContent = '';
      let finalSteps = 0;
      let runStopped = false;
      let runError = null;

      const renderLiveFocus = (focusText) => {
        if (!focusText) return;
        liveFocusEl.className = 'agent-focus-pill';
        liveFocusEl.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-primary animate-pulse shrink-0"></span><span class="truncate">${escHtml(focusText)}</span>`;
      };

      const renderLiveChecklist = (steps) => {
        if (!Array.isArray(steps) || !steps.length) return;
        liveChecklistEl.className = 'agent-steps-card';
        const doneCount = steps.filter(s => s.status === 'done').length;
        const rowsHtml = steps.map(s => {
          const st = s.status || 'pending';
          const icon = st === 'done' ? '✓' : (st === 'in_progress' ? '◉' : (st === 'failed' ? '✕' : (st === 'skipped' ? '–' : '○')));
          const cls = st === 'done' ? 'step-done' : (st === 'in_progress' ? 'step-in-progress' : (st === 'failed' ? 'step-failed' : (st === 'skipped' ? 'step-skipped' : '')));
          return `<div class="agent-step-row ${cls}"><span class="font-mono text-[12px] shrink-0">${icon}</span><span class="truncate">${escHtml(s.title || '')}</span></div>`;
        }).join('');
        liveChecklistEl.innerHTML = `
          <div class="flex items-center justify-between gap-2 pb-1.5 mb-1 border-b border-outline-variant/40 text-[11px]">
            <span class="font-semibold text-on-surface uppercase tracking-wider text-[10px]">Plano de Execução</span>
            <span class="font-mono text-primary">${doneCount}/${steps.length}</span>
          </div>
          <div class="flex flex-col gap-0.5">${rowsHtml}</div>
        `;
      };

      const renderSubagentBadge = (ev) => {
        const sid = ev.subagent_id || ev.role || 'subagent';
        liveSubagentsEl.classList.remove('hidden');
        let pill = subagentPills.get(sid);
        if (!pill) {
          pill = document.createElement('div');
          subagentPills.set(sid, pill);
          liveSubagentsEl.appendChild(pill);
        }
        const st = ev.status || 'started';
        const dotCls = st === 'completed' ? 'bg-tertiary' : (st === 'error' ? 'bg-error' : 'bg-secondary animate-pulse');
        pill.className = 'agent-subagent-pill';
        pill.title = ev.summary || '';
        pill.innerHTML = `<span class="w-1.5 h-1.5 rounded-full ${dotCls} shrink-0"></span><span class="font-semibold text-on-surface">${escHtml(ev.role || sid)}</span><span class="text-outline">(${escHtml(ev.workspace || 'inherit')})</span><span class="text-outline truncate max-w-[180px]">${escHtml(ev.summary || st)}</span>`;
      };

      const mountQuestionCard = (runId, qEv) => {
        const qid = qEv.question_id || 'q_' + Date.now();
        if (mountedQuestions.has(qid)) return;
        mountedQuestions.add(qid);
        stepsContainer.classList.remove('hidden');
        const questions = Array.isArray(qEv.questions) ? qEv.questions : [];
        const selections = new Map();

        const card = document.createElement('div');
        card.className = 'agent-question-card';
        const qHtml = questions.map((q, qi) => {
          const opts = Array.isArray(q.options) ? q.options : [];
          const optsHtml = opts.map(opt => `
            <button type="button" class="agent-question-opt" data-qi="${qi}" data-val="${escHtml(opt)}">${escHtml(opt)}</button>
          `).join('');
          return `
            <div class="flex flex-col gap-1.5" data-qblock="${qi}">
              <div class="text-[12.5px] font-semibold text-on-surface">${escHtml(q.question || 'Escolha uma opção:')}${q.is_multi_select ? ' <span class="text-[10px] font-mono text-outline">(múltipla escolha)</span>' : ''}</div>
              <div class="flex flex-wrap gap-1.5">${optsHtml}</div>
              <input type="text" class="agent-q-custom px-2.5 py-1 rounded-lg bg-surface-container-lowest border border-outline-variant/60 text-[11.5px] text-on-surface" data-qi="${qi}" placeholder="Ou digite outra resposta personalizada..." />
            </div>
          `;
        }).join('');
        card.innerHTML = `
          <div class="flex items-center gap-1.5 text-[11.5px] font-semibold text-primary">
            <span class="material-symbols-outlined text-[16px]">help</span>
            <span>O Agente precisa de sua decisão para continuar:</span>
          </div>
          ${qHtml}
          <div class="flex justify-end pt-1">
            <button type="button" class="agent-q-submit px-3.5 py-1.5 rounded-lg bg-primary text-[#070709] text-[12px] font-semibold hover:bg-primary/90 transition-colors">Enviar Respostas</button>
          </div>
        `;

        card.querySelectorAll('.agent-question-opt').forEach(btn => {
          btn.addEventListener('click', () => {
            const qi = Number(btn.dataset.qi);
            const val = btn.dataset.val;
            const multi = !!(questions[qi] && questions[qi].is_multi_select);
            if (!multi) {
              card.querySelectorAll(`.agent-question-opt[data-qi="${qi}"]`).forEach(b => b.classList.remove('selected'));
              btn.classList.add('selected');
              selections.set(qi, [val]);
            } else {
              btn.classList.toggle('selected');
              const picked = Array.from(card.querySelectorAll(`.agent-question-opt[data-qi="${qi}"].selected`)).map(b => b.dataset.val);
              selections.set(qi, picked);
            }
          });
        });

        const submitBtn = card.querySelector('.agent-q-submit');
        submitBtn.addEventListener('click', async () => {
          submitBtn.disabled = true;
          submitBtn.classList.add('opacity-50');
          const answers = questions.map((q, qi) => {
            const custom = (card.querySelector(`.agent-q-custom[data-qi="${qi}"]`)?.value || '').trim();
            const picked = selections.get(qi) || [];
            const combined = custom ? [...picked, custom] : picked;
            return {
              question: q.question,
              answers: combined.length ? combined : (q.options && q.options[0] ? [q.options[0]] : ['Prosseguir']),
            };
          });
          try {
            const r = await fetch(`/api/studio/agent/question/${encodeURIComponent(runId)}`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ question_id: qid, answers }),
            });
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            card.querySelectorAll('button, input').forEach(el => { el.disabled = true; });
            submitBtn.textContent = 'Respostas enviadas ✓';
            setLiveStatus('Respostas enviadas · retomando execução...', 'running');
          } catch (err) {
            submitBtn.disabled = false;
            submitBtn.classList.remove('opacity-50');
            showToast(`Erro ao responder pergunta: ${err.message}`);
          }
        });

        stepsContainer.appendChild(card);
        if (typeof window.dispatchStudioNotification === 'function') {
          window.dispatchStudioNotification('TensX Agente aguarda resposta', questions[0]?.question || 'Decisão pendente no chat', `q_${qid}`);
        }
      };

      const mountArtifactCard = (runId, aEv) => {
        const key = `${aEv.artifact_id}_v${aEv.version || 1}_${aEv.request_feedback ? 'fb' : 'ro'}`;
        if (mountedArtifacts.has(key)) return;
        mountedArtifacts.add(key);
        stepsContainer.classList.remove('hidden');

        const card = document.createElement('div');
        card.className = 'agent-artifact-card';
        const fbBar = aEv.request_feedback ? `
          <div class="artifact-fb-bar flex flex-col gap-2 pt-2 border-t border-outline-variant/45">
            <div class="flex flex-wrap items-center gap-2">
              <button type="button" class="art-approve-btn px-3 py-1 rounded-lg bg-tertiary text-[#070a12] text-[11.5px] font-semibold hover:bg-tertiary/90">Aprovar &amp; Executar</button>
              <button type="button" class="art-revise-btn px-3 py-1 rounded-lg bg-surface-container-high border border-outline-variant/60 text-on-surface text-[11.5px] font-medium hover:border-primary/45">Solicitar Ajustes</button>
              <input type="text" class="art-comment-input flex-1 min-w-[160px] px-2.5 py-1 rounded-lg bg-surface-container-lowest border border-outline-variant/60 text-[11.5px] text-on-surface" placeholder="Comentário opcional para ajustes..." />
            </div>
          </div>
        ` : '';
        card.innerHTML = `
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div class="flex items-center gap-2 min-w-0">
              <span class="material-symbols-outlined text-[16px] text-primary shrink-0">description</span>
              <span class="text-[12.5px] font-semibold text-on-surface truncate">${escHtml(aEv.title || 'Artifact')}</span>
              <span class="px-1.5 py-0.5 rounded bg-primary/15 text-primary font-mono text-[10px]">${escHtml(aEv.kind || 'report')} · v${aEv.version || 1}</span>
            </div>
            <button type="button" class="art-open-pane-btn px-2 py-1 rounded-lg bg-secondary/15 hover:bg-secondary/25 border border-secondary/35 text-secondary text-[11px] font-medium shrink-0">Abrir no Painel</button>
          </div>
          <details class="text-[12px] text-on-surface-variant" ${aEv.request_feedback ? 'open' : ''}>
            <summary class="cursor-pointer hover:text-on-surface select-none font-medium">Pré-visualizar conteúdo</summary>
            <div class="mt-2 p-2.5 rounded-lg bg-surface-container-lowest border border-outline-variant/45 max-h-60 overflow-y-auto md-body text-[12px]">${renderMarkdown(aEv.content || '')}</div>
          </details>
          ${fbBar}
        `;
        card.querySelector('.art-open-pane-btn').addEventListener('click', () => {
          if (typeof window.openArtifactInSidePane === 'function') {
            window.openArtifactInSidePane(aEv.conv_id || conv.id, aEv.artifact_id);
          } else if (typeof window.openSidePaneTab === 'function') {
            window.openSidePaneTab('artifacts');
          }
        });

        if (aEv.request_feedback) {
          const fbSlot = card.querySelector('.artifact-fb-bar');
          const approveBtn = card.querySelector('.art-approve-btn');
          const reviseBtn = card.querySelector('.art-revise-btn');
          const commentEl = card.querySelector('.art-comment-input');
          const sendFb = async (approved) => {
            approveBtn.disabled = true;
            reviseBtn.disabled = true;
            const comment = (commentEl?.value || '').trim() || null;
            try {
              const r = await fetch(`/api/studio/agent/artifact-feedback/${encodeURIComponent(runId)}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ artifact_id: aEv.artifact_id, approved, comment }),
              });
              if (!r.ok) throw new Error(`HTTP ${r.status}`);
              fbSlot.innerHTML = `<div class="text-[11.5px] font-semibold ${approved ? 'text-tertiary' : 'text-amber-300'}">${approved ? '✓ Plano aprovado — executando...' : '↻ Ajustes solicitados'}${comment ? ': ' + escHtml(comment) : ''}</div>`;
            } catch (err) {
              approveBtn.disabled = false;
              reviseBtn.disabled = false;
              showToast(`Erro no feedback: ${err.message}`);
            }
          };
          approveBtn.addEventListener('click', () => sendFb(true));
          reviseBtn.addEventListener('click', () => sendFb(false));
          if (typeof window.dispatchStudioNotification === 'function') {
            window.dispatchStudioNotification('Plano pronto para aprovação', aEv.title || 'Artifact criado', `art_${aEv.artifact_id}`);
          }
        }
        stepsContainer.appendChild(card);
      };

      const ensureToolCard = (ev) => {
        const cid = ev.call_id || `call_${toolCards.size + 1}`;
        if (toolCards.has(cid)) return toolCards.get(cid);
        stepsContainer.classList.remove('hidden');

        const card = document.createElement('div');
        card.className = 'rounded-xl bg-surface-container-low/95 border border-outline-variant/70 overflow-hidden transition-all';
        const previewHtml = ev.preview
          ? `<div class="px-3 py-2 border-t border-outline-variant/40 bg-surface-container-lowest/90 font-mono text-[11.5px] leading-relaxed overflow-x-auto max-h-48 overflow-y-auto">${formatDiffPreviewHtml(ev.preview)}</div>`
          : '';
        card.innerHTML = `
          <div class="flex items-center justify-between gap-2 px-3 py-2 bg-surface-container/80 flex-wrap">
            <div class="flex items-center gap-2 min-w-0">
              <span class="material-symbols-outlined text-[16px] text-secondary shrink-0">${agentToolIcon(ev.name)}</span>
              <span class="font-mono text-[12.5px] font-semibold text-on-surface truncate">${escHtml(ev.name || 'tool')}</span>
              ${agentRiskBadge(ev.risk)}
            </div>
            <span class="tool-status-badge inline-flex items-center gap-1 text-[11.5px] font-medium text-secondary shrink-0">
              <span class="material-symbols-outlined text-[14px] spin-icon">progress_activity</span>
              <span>Executando...</span>
            </span>
          </div>
          ${previewHtml}
          <div class="tool-approval-slot hidden"></div>
          <div class="tool-result-slot hidden"></div>
        `;
        stepsContainer.appendChild(card);

        const rec = {
          card,
          name: ev.name || 'tool',
          risk: ev.risk || '',
          statusEl: card.querySelector('.tool-status-badge'),
          approvalEl: card.querySelector('.tool-approval-slot'),
          resultEl: card.querySelector('.tool-result-slot'),
          approvalMounted: false,
          approvalResolved: false,
        };
        toolCards.set(cid, rec);
        return rec;
      };

      const mountApprovalBar = (runId, ev) => {
        const rec = ensureToolCard(ev);
        if (rec.approvalMounted || rec.approvalResolved) return;
        rec.approvalMounted = true;
        rec.card.classList.add('border-amber-400/65', 'shadow-[0_0_24px_rgba(251,191,36,0.12)]');
        rec.statusEl.className = 'tool-status-badge inline-flex items-center gap-1 text-[11.5px] font-medium text-amber-300 shrink-0';
        rec.statusEl.innerHTML = `<span class="material-symbols-outlined text-[14px]">gpp_maybe</span><span>Aguardando aprovação</span>`;

        rec.approvalEl.classList.remove('hidden');
        rec.approvalEl.className = 'tool-approval-slot px-3 py-2.5 border-t border-amber-400/40 bg-amber-500/8 flex flex-col gap-2';
        rec.approvalEl.innerHTML = `
          <div class="flex items-center gap-1.5 text-[11.5px] text-amber-200 font-medium">
            <span class="material-symbols-outlined text-[15px]">shield</span>
            <span>Esta ação requer sua autorização para prosseguir:</span>
          </div>
          <div class="flex items-center gap-1.5 flex-wrap">
            <button type="button" data-dec="allow" class="approval-btn px-3 py-1.5 rounded-lg bg-tertiary hover:bg-tertiary/90 text-surface-container-lowest text-[12px] font-semibold transition-colors">Permitir</button>
            <button type="button" data-dec="allow_tool" class="approval-btn px-3 py-1.5 rounded-lg bg-secondary/15 hover:bg-secondary/25 border border-secondary/45 text-secondary text-[12px] font-medium transition-colors">Permitir sempre esta ferramenta</button>
            <button type="button" data-dec="allow_all" class="approval-btn px-3 py-1.5 rounded-lg bg-primary/15 hover:bg-primary/25 border border-primary/45 text-primary text-[12px] font-medium transition-colors">Permitir tudo na sessão</button>
            <button type="button" data-dec="deny" class="approval-btn px-3 py-1.5 rounded-lg bg-error/10 hover:bg-error/20 border border-error/50 text-error text-[12px] font-medium transition-colors">Negar</button>
          </div>
        `;

        const btns = rec.approvalEl.querySelectorAll('.approval-btn');
        btns.forEach(btn => {
          btn.addEventListener('click', async () => {
            const decision = btn.dataset.dec;
            btns.forEach(b => { b.disabled = true; b.classList.add('opacity-50', 'cursor-not-allowed'); });
            try {
              await fetch(`/api/studio/agent/approve/${encodeURIComponent(runId)}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ call_id: ev.call_id, decision }),
              });
              resolveApprovalBar(ev.call_id, decision);
            } catch (err) {
              showToast(`Erro ao enviar decisão: ${err.message}`);
              btns.forEach(b => { b.disabled = false; b.classList.remove('opacity-50', 'cursor-not-allowed'); });
            }
          });
        });
      };

      const resolveApprovalBar = (callId, decision) => {
        const rec = toolCards.get(callId);
        if (!rec || rec.approvalResolved) return;
        rec.approvalResolved = true;
        rec.card.classList.remove('border-amber-400/65', 'shadow-[0_0_24px_rgba(251,191,36,0.12)]');
        const denied = decision === 'deny';
        const labelMap = {
          allow: 'Aprovado (uma vez)',
          allow_tool: 'Aprovado sempre para esta ferramenta',
          allow_all: 'Aprovado tudo na sessão',
          deny: 'Negado pelo usuário',
        };
        rec.approvalEl.className = `tool-approval-slot px-3 py-1.5 border-t ${denied ? 'border-error/35 bg-error/8 text-error' : 'border-tertiary/30 bg-tertiary/8 text-tertiary'} text-[11.5px] font-medium flex items-center gap-1.5`;
        rec.approvalEl.classList.remove('hidden');
        rec.approvalEl.innerHTML = `<span class="material-symbols-outlined text-[14px]">${denied ? 'block' : 'verified_user'}</span><span>${escHtml(labelMap[decision] || decision)}</span>`;
        if (!denied) {
          rec.statusEl.className = 'tool-status-badge inline-flex items-center gap-1 text-[11.5px] font-medium text-secondary shrink-0';
          rec.statusEl.innerHTML = `<span class="material-symbols-outlined text-[14px] spin-icon">progress_activity</span><span>Executando...</span>`;
          setLiveStatus('Executando ferramenta aprovada...', 'running');
        }
      };

      const history = conv.messages
        .slice(0, -2)
        .filter(m => m.role === 'user' || m.role === 'assistant')
        .map(m => ({ role: m.role, content: m.content || '' }));

      try {
        const regionForTurn = await window.tensxPrepareRegion?.(userPrompt);
        await window.loadAllSkills(agentCwd);
        const turnPlan = typeof window.planTensxTurn === 'function'
          ? await window.planTensxTurn(conv, userPrompt, { model: selectedModel, agent: true,
              browser: agentBrowserEnabled, mcp: agentMcpEnabled, web: true, thinking: thinkEnabled })
          : null;
        const turnSkills = typeof window.skillsForPlannedTurn === 'function'
          ? window.skillsForPlannedTurn(conv, userPrompt, turnPlan) : window.skillsForTurn(conv, userPrompt);
        const resumeId = agentOpts.resume_id;
        const startRes = await fetch(resumeId
          ? `/api/studio/agent/resume/${encodeURIComponent(resumeId)}`
          : '/api/studio/agent/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(resumeId ? {
            prompt: userPrompt, approval_mode: agentApprovalMode,
          } : {
            prompt: userPrompt,
            model: turnPlan?.model || selectedModel,
            approval_mode: agentApprovalMode,
            cwd: agentCwd || undefined,
            enable_browser: agentBrowserEnabled,
            enable_mcp: agentMcpEnabled,
            enable_thinking: turnPlan?.thinking ?? thinkEnabled,
            routing_tool_groups: turnPlan ? (turnPlan.tool_groups || []) : undefined,
            max_steps: agentOpts.goal_mode ? 50 : 20,
            session_id: conv.id,
            conv_id: conv.id,
            goal_mode: !!agentOpts.goal_mode,
            verification_command: agentOpts.verification_command || null,
            grill_mode: !!agentOpts.grill_mode,
            client_datetime: typeof formatLocalDateTimeForPrompt === 'function' ? formatLocalDateTimeForPrompt() : '',
            client_region: regionForTurn,
            active_skills: turnSkills.map(s => s.id),
            history,
          }),
        });
        const startData = await startRes.json();
        if (!startRes.ok || !startData.run_id) {
          throw new Error(startData.error || `HTTP ${startRes.status}`);
        }
        const runId = startData.run_id;
        const resolvedModel = startData.resolved_model || '';
        activeAgentRunId = runId;
        agentRunRec.agentRunId = runId;

        let seq = 0;
        let finished = false;
        while (!finished) {
          const evRes = await fetch(`/api/studio/agent/events/${encodeURIComponent(runId)}?after=${seq}`);
          if (!evRes.ok) {
            throw new Error(`Erro ao acompanhar agente (HTTP ${evRes.status})`);
          }
          const data = await evRes.json();
          if (typeof data.next_seq === 'number' && data.next_seq > seq) {
            seq = data.next_seq;
          }

          const events = Array.isArray(data.events) ? data.events : [];
          for (const ev of events) {
            if (typeof ev.seq === 'number' && ev.seq >= seq) seq = ev.seq + 1;

            if (ev.type === 'status') {
              setLiveStatus(ev.message || 'Processando...', 'running');
            } else if (ev.type === 'focus_updated') {
              renderLiveFocus(ev.focus);
            } else if (ev.type === 'steps_updated') {
              renderLiveChecklist(ev.steps);
            } else if (ev.type === 'question_required') {
              setLiveStatus('Aguardando sua resposta...', 'approval');
              mountQuestionCard(runId, ev);
            } else if (ev.type === 'artifact_created') {
              mountArtifactCard(runId, ev);
              if (ev.request_feedback) setLiveStatus('Aguardando aprovação do plano...', 'approval');
            } else if (ev.type === 'subagent_event') {
              renderSubagentBadge(ev);
            } else if (ev.type === 'step_start') {
              finalSteps = ev.step || finalSteps;
              fullContent = '';
              ui.mdBody.innerHTML = '';
              setLiveStatus(`Passo ${ev.step}/${ev.max_steps || 20}`, 'running');
            } else if (ev.type === 'generation_retry') {
              fullContent = '';
              ui.mdBody.innerHTML = '';
              fullThink = '';
              assistantMsg.thinking = '';
              ui.thinkBody.textContent = '';
              setLiveStatus(ev.message || 'Tentando novamente...', 'running');
            } else if (ev.type === 'content_replace') {
              fullContent = ev.text || '';
              ui.mdBody.innerHTML = renderMarkdown(fullContent);
            } else if (ev.type === 'thinking_delta') {
              ui.thinkBox.classList.remove('hidden');
              fullThink += ev.delta || '';
              assistantMsg.thinking = fullThink;
              ui.thinkBody.textContent = fullThink;
              ui.thinkLabel.textContent = `Raciocínio · ${((performance.now() - t0) / 1000).toFixed(1)}s`;
            } else if (ev.type === 'content_delta') {
              fullContent += ev.delta || '';
              ui.mdBody.innerHTML = renderMarkdown(fullContent);
            } else if (ev.type === 'tool_call') {
              ensureToolCard(ev);
            } else if (ev.type === 'approval_required') {
              setLiveStatus('Aguardando sua aprovação...', 'approval');
              mountApprovalBar(runId, ev);
            } else if (ev.type === 'approval_resolved') {
              resolveApprovalBar(ev.call_id, ev.decision);
            } else if (ev.type === 'tool_result') {
              const rec = ensureToolCard(ev);
              const isDenied = ev.decision === 'denied';
              if (isDenied) {
                rec.statusEl.className = 'tool-status-badge inline-flex items-center gap-1 text-[11.5px] font-semibold text-error shrink-0';
                rec.statusEl.innerHTML = `<span>✗ Negado</span>`;
              } else if (ev.ok) {
                rec.statusEl.className = 'tool-status-badge inline-flex items-center gap-1 text-[11.5px] font-semibold text-tertiary shrink-0';
                rec.statusEl.innerHTML = `<span>✓ OK</span>`;
              } else {
                rec.statusEl.className = 'tool-status-badge inline-flex items-center gap-1 text-[11.5px] font-semibold text-error shrink-0';
                rec.statusEl.innerHTML = `<span>✗ Erro</span>`;
              }

              const parts = [];
              if (ev.diff_preview) {
                parts.push(`<div class="rounded-lg bg-surface-container-lowest border border-outline-variant/55 overflow-x-auto max-h-56 overflow-y-auto font-mono text-[11.5px] leading-relaxed py-1.5">${formatDiffPreviewHtml(ev.diff_preview)}</div>`);
              }
              if (ev.image_base64) {
                const imgSrc = ev.image_base64.startsWith('data:') ? ev.image_base64 : `data:image/png;base64,${ev.image_base64}`;
                parts.push(`<div class="flex flex-col gap-1"><span class="text-[11px] text-outline">Captura de tela (clique para ampliar):</span><img data-lightbox-src="${escHtml(imgSrc)}" data-lightbox-cap="${escHtml(ev.name || 'Captura do Agente')}" src="${escHtml(imgSrc)}" alt="Captura do agente" class="agent-tool-shot max-w-[320px] max-h-[220px] rounded-lg border border-outline-variant/65 object-contain bg-black/25 cursor-zoom-in hover:opacity-95 transition-opacity" /></div>`);
              }
              if (ev.output) {
                parts.push(`<details class="text-[11.5px] text-on-surface-variant"><summary class="cursor-pointer hover:text-on-surface select-none font-medium">Saída da ferramenta</summary><pre class="mt-1.5 p-2.5 rounded-lg bg-black/30 border border-outline-variant/45 font-mono text-[11px] text-on-surface-variant overflow-x-auto whitespace-pre-wrap max-h-56 overflow-y-auto">${escHtml(ev.output)}</pre></details>`);
              }

              if (parts.length > 0) {
                rec.resultEl.className = 'tool-result-slot px-3 py-2.5 border-t border-outline-variant/40 bg-surface-container-lowest/60 flex flex-col gap-2';
                rec.resultEl.innerHTML = parts.join('');
                rec.resultEl.classList.remove('hidden');
                rec.resultEl.querySelectorAll('.agent-tool-shot').forEach(img => {
                  img.addEventListener('click', () => openLightbox(img.dataset.lightboxSrc, img.dataset.lightboxCap));
                });
              }

              toolSummaries.push({
                name: ev.name || rec.name,
                ok: !!ev.ok,
                decision: ev.decision || 'auto',
              });
            } else if (ev.type === 'done') {
              if (typeof ev.final_text === 'string' && (!ev.stopped || ev.final_text)) {
                fullContent = ev.final_text;
                ui.mdBody.innerHTML = renderMarkdown(fullContent);
              }
              finalSteps = ev.steps ?? finalSteps;
              runStopped = !!ev.stopped;
            } else if (ev.type === 'error') {
              runError = ev.message || 'Erro desconhecido no agente';
            }
          }

          if (data.pending_approval && data.status === 'waiting_approval') {
            setLiveStatus('Aguardando sua aprovação...', 'approval');
            mountApprovalBar(runId, data.pending_approval);
            if (typeof window.dispatchStudioNotification === 'function') {
              window.dispatchStudioNotification('Aprovação necessária', data.pending_approval.name || 'Ferramenta aguardando autorização', `app_${runId}`);
            }
          }
          if (data.pending_question) {
            mountQuestionCard(runId, data.pending_question);
          }
          if (data.pending_artifact_feedback) {
            mountArtifactCard(runId, data.pending_artifact_feedback);
          }

          if (events.length > 0) {
            pushLiveSyncSnapshot(conv, fullThink, fullContent, 'Agente executando...', false);
            chatScrollController.follow();
          }

          if (data.status === 'done' || data.status === 'error' || data.status === 'stopped') {
            finished = true;
            if (data.status === 'stopped') runStopped = true;
          } else {
            await sleepMs(150);
          }
        }

        const totalS = ((performance.now() - t0) / 1000).toFixed(2);
        if (runError) {
          setLiveStatus('Erro na execução do agente', 'error');
          if (!fullContent) {
            ui.mdBody.innerHTML = `<p class="text-error">${escHtml(runError)}</p>`;
          }
          assistantMsg.meta = `Agente · Erro · ${totalS}s`;
        } else if (runStopped || activeAgentStopped) {
          setLiveStatus(`Interrompido pelo usuário (${finalSteps || 1} passo(s))`, 'stopped');
          if (!fullContent) {
            ui.mdBody.innerHTML = '<p class="text-outline italic">Execução do agente interrompida pelo usuário.</p>';
          }
          assistantMsg.meta = `Agente · Interrompido · ${toolSummaries.length} ferramenta(s) · ${totalS}s`;
        } else {
          setLiveStatus(`Concluído em ${finalSteps || 1} passo(s) · ${toolSummaries.length} ferramenta(s)`, 'done');
          if (!fullContent) {
            ui.mdBody.innerHTML = '<p class="text-outline italic text-[13px]">Tarefa concluída pelo agente.</p>';
          }
          assistantMsg.meta = `Modo Agente (${agentApprovalMode})${resolvedModel ? ` · ${resolvedModel}` : ''} · ${finalSteps || 1} passo(s) · ${toolSummaries.length} ferramenta(s) · ${totalS}s`;
          if (typeof window.dispatchStudioNotification === 'function') {
            window.dispatchStudioNotification('TensX Agente concluiu', conv.title || 'Tarefa finalizada', `done_${conv.id}`);
          }
        }
        ui.metaStrip.textContent = assistantMsg.meta;
        if ((runError || runStopped || activeAgentStopped) && agentRunRec.agentRunId) {
          const resume = document.createElement('button');
          resume.type = 'button';
          resume.className = 'px-3 py-1 rounded-lg border border-secondary/40 text-secondary text-[12px]';
          resume.textContent = 'Retomar tarefa';
          resume.addEventListener('click', () => {
            if (isConvGenerating(conv.id)) return;
            resume.disabled = true;
            const text = 'Retome a tarefa anterior e confira o estado atual antes de repetir ações.';
            dispatchConversationPayload(conv, {
              text, displayText: text, images: [], attachments: [], agentMode: true,
              thinkEnabled, model: selectedModel, agentOpts: { resume_id: agentRunRec.agentRunId },
            });
          });
          statusWrap.insertAdjacentElement('afterend', resume);
        }

        // Monta resumo limpo em Markdown para persistir no SQLite (sem sobrescrever os cards ricos ao vivo)
        let persistedContent = fullContent || (runError ? `Erro: ${runError}` : '');
        if (toolSummaries.length > 0) {
          const summaryLines = toolSummaries.map(t => {
            const st = t.decision === 'denied' ? 'negado' : (t.ok ? 'ok' : 'erro');
            return `- \`${t.name}\` (${st})`;
          }).join('\n');
          persistedContent = `### Ferramentas executadas pelo Agente\n${summaryLines}\n\n${persistedContent}`.trim();
        }
        assistantMsg.content = persistedContent;
      } catch (err) {
        setLiveStatus('Falha ao iniciar agente', 'error');
        assistantMsg.content = 'Erro no Modo Agente: ' + err.message;
        assistantMsg.meta = 'Agente · Falha na requisição';
        ui.mdBody.innerHTML = `<p class="text-error">${escHtml(assistantMsg.content)}</p>`;
        ui.metaStrip.textContent = assistantMsg.meta;
      } finally {
        const steerItem = agentRunRec.steerItem || null;
        let steeredFromPartial = false;
        if (steerItem) {
          if (!assistantMsg.content || !assistantMsg.content.trim()) {
            const aIdx = conv.messages.lastIndexOf(assistantMsg);
            if (aIdx >= 0) conv.messages.splice(aIdx, 1);
            conv.messageCount = conv.messages.length;
            if (conv.id === activeConvId) renderActiveConversation();
          } else {
            steeredFromPartial = true;
          }
        }
        const wasStopped = !!(agentRunRec.agentStopped || agentRunRec.stoppedByUser || activeAgentStopped);
        activeRuns.delete(conv.id);
        if (activeAgentRunId === agentRunRec.agentRunId) activeAgentRunId = null;
        activeAgentStopped = false;
        conv.updatedAt = Date.now();
        conv.model = selectedModel || conv.model || '';
        conversations = [conv, ...conversations.filter(c => c.id !== conv.id)];
        try { await persistConversation(conv); } catch {}
        syncComposerState();
        renderSidebar();
        pollTelemetry();
        if (typeof hydrateRichBlocks === 'function') hydrateRichBlocks(ui.mdBody);
        if (conv.id === activeConvId) {
          chatScrollController.follow();
          promptInput.focus({ preventScroll: true });
        }
        if (steerItem) {
          setTimeout(() => dispatchConversationPayload(conv, { ...steerItem, steeredFromPartial }), 25);
        } else if (!wasStopped && getConvQueue(conv.id).length > 0) {
          setTimeout(() => drainConvQueue(conv.id), 30);
        }
      }
    }

