    // ---------- 4. Controle Remoto Mobile Modal (QR Code) ----------
    const openRemoteBtn = document.getElementById('open-remote-btn');
    const remoteLiveDot = document.getElementById('remote-live-dot');
    const remoteModal = document.getElementById('remote-modal');
    const closeRemoteModalBtn = document.getElementById('close-remote-modal');
    const remoteStatusDesc = document.getElementById('remote-status-desc');
    const remoteToggleBtn = document.getElementById('remote-toggle-btn');
    const remoteActiveBody = document.getElementById('remote-active-body');
    const remoteQrBox = document.getElementById('remote-qr-box');
    const remotePairUrl = document.getElementById('remote-pair-url');
    const remoteCopyUrlBtn = document.getElementById('remote-copy-url-btn');
    const remoteExtraLinks = document.getElementById('remote-extra-links');
    const remoteTunnelBtn = document.getElementById('remote-tunnel-btn');
    const remoteFixedBadge = document.getElementById('remote-fixed-badge');
    const remoteTunnelDesc = document.getElementById('remote-tunnel-desc');
    const remoteRegenBtn = document.getElementById('remote-regen-btn');
    const remoteErrorBox = document.getElementById('remote-error-box');
    let remoteState = null;

    function renderRemoteStatus(st) {
      remoteState = st;
      remoteLiveDot.classList.toggle('hidden', !st.enabled);
      remoteStatusDesc.textContent = st.enabled ? `Ativo na porta ${st.port} (autenticação obrigatória)` : 'Desativado (apenas 127.0.0.1)';
      remoteToggleBtn.textContent = st.enabled ? 'Desativar' : 'Ativar Remoto';
      remoteActiveBody.classList.toggle('hidden', !st.enabled);
      remoteErrorBox.classList.toggle('hidden', !st.last_error);
      if (st.last_error) remoteErrorBox.textContent = st.last_error;
      if (st.enabled) {
        remoteQrBox.innerHTML = st.qr_svg || '<span class="text-xs text-slate-600">Sem IP LAN</span>';
        remotePairUrl.value = st.active_pair_url || '';
        const extras = [];
        if (st.public_url) extras.push(`Domínio Fixo: ${st.public_url}`);
        else if (st.tunnel_url) extras.push(`Túnel HTTPS ativo!`);
        if (st.lan_url) extras.push(`Wi-Fi LAN: ${st.lan_ip}:${st.port}`);
        if (st.tailscale_url) extras.push(`Tailscale: ${st.tailscale_ip}:${st.port}`);
        remoteExtraLinks.textContent = extras.join(' · ');
        if (st.public_url) {
          remoteFixedBadge.classList.remove('hidden');
          remoteTunnelBtn.classList.add('hidden');
          remoteTunnelDesc.textContent = `Domínio permanente configurado (${st.public_url}) — já está online pelo túnel Cloudflare fixo.`;
        } else {
          remoteFixedBadge.classList.add('hidden');
          remoteTunnelBtn.classList.remove('hidden');
          remoteTunnelBtn.textContent = st.tunnel_running ? 'Parar Túnel HTTPS' : 'Iniciar Túnel HTTPS';
          remoteTunnelDesc.textContent = st.cloudflared_available ? 'cloudflared detectado · 1 clique para link HTTPS externo' : 'Instale cloudflared para link público (Wi-Fi/Tailscale já funcionam!)';
        }
      }
    }

    async function loadRemoteStatus() {
      try {
        const res = await fetch('/api/studio/remote/status');
        if (res.ok) renderRemoteStatus(await res.json());
      } catch {}
    }
    function openRemoteModal() { remoteModal.classList.remove('hidden'); loadRemoteStatus(); }
    openRemoteBtn.addEventListener('click', openRemoteModal);
    closeRemoteModalBtn.addEventListener('click', () => remoteModal.classList.add('hidden'));
    remoteModal.addEventListener('click', () => remoteModal.classList.add('hidden'));
    remoteToggleBtn.addEventListener('click', async () => {
      const ep = (remoteState && remoteState.enabled) ? '/api/studio/remote/disable' : '/api/studio/remote/enable';
      const res = await fetch(ep, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      const data = await res.json();
      if (res.ok) renderRemoteStatus(data); else showToast(data.error || 'Erro');
    });
    remoteCopyUrlBtn.addEventListener('click', () => {
      if (remotePairUrl.value) { navigator.clipboard.writeText(remotePairUrl.value); showToast('Link de pareamento copiado!'); }
    });
    remoteRegenBtn.addEventListener('click', async () => {
      const res = await fetch('/api/studio/remote/regenerate', { method: 'POST' });
      if (res.ok) { renderRemoteStatus(await res.json()); showToast('Novo token gerado! Sessões antigas revogadas.'); }
    });
    remoteTunnelBtn.addEventListener('click', async () => {
      const ep = (remoteState && remoteState.tunnel_running) ? '/api/studio/remote/tunnel/stop' : '/api/studio/remote/tunnel/start';
      remoteTunnelBtn.disabled = true;
      try {
        const res = await fetch(ep, { method: 'POST' });
        const data = await res.json();
        if (res.ok) renderRemoteStatus(data); else { remoteErrorBox.textContent = data.error || 'Erro no túnel'; remoteErrorBox.classList.remove('hidden'); }
      } finally { remoteTunnelBtn.disabled = false; }
    });

    // ---------- 5. Central de Inteligência Modal (Cache FTS5 · Regras · Checkpoints · Schedule · Workspaces) ----------
    const openHubBtn = document.getElementById('open-hub-btn');
    const hubModal = document.getElementById('hub-modal');
    const closeHubModalBtn = document.getElementById('close-hub-modal');
    const hubTabBtns = document.querySelectorAll('.hubtab-btn');
    const hubViews = {
      cache: document.getElementById('hub-view-cache'),
      rules: document.getElementById('hub-view-rules'),
      checkpoints: document.getElementById('hub-view-checkpoints'),
      schedules: document.getElementById('hub-view-schedules'),
      workspaces: document.getElementById('hub-view-workspaces'),
      hooks: document.getElementById('hub-panel-hooks'),
      bundles: document.getElementById('hub-panel-bundles'),
    };

    function openHubModal(tab = 'cache') {
      hubModal.classList.remove('hidden');
      switchHubTab(tab);
    }
    window.openHubTab = (tab) => openHubModal(tab);
    function switchHubTab(tab) {
      Object.entries(hubViews).forEach(([k, el]) => {
        if (el) el.classList.toggle('hidden', k !== tab);
      });
      hubTabBtns.forEach(btn => {
        const active = btn.dataset.hubtab === tab;
        btn.classList.toggle('bg-tertiary/15', active);
        btn.classList.toggle('border-tertiary/40', active);
        btn.classList.toggle('text-tertiary', active);
        btn.classList.toggle('font-semibold', active);
        btn.classList.toggle('bg-surface-container-low', !active);
        btn.classList.toggle('border-outline-variant/50', !active);
        btn.classList.toggle('text-on-surface-variant', !active);
      });
      if (tab === 'cache') loadCacheHub();
      if (tab === 'rules') loadRulesHub();
      if (tab === 'checkpoints') loadCheckpointsHub();
      if (tab === 'schedules') loadSchedulesHub();
      if (tab === 'workspaces') loadWorkspacesHub();
      if (tab === 'hooks') loadHooksHub();
      if (tab === 'bundles') loadBundlesHub();
    }
    openHubBtn.addEventListener('click', () => openHubModal('cache'));
    closeHubModalBtn.addEventListener('click', () => hubModal.classList.add('hidden'));
    hubModal.addEventListener('click', () => hubModal.classList.add('hidden'));
    hubTabBtns.forEach(b => b.addEventListener('click', () => switchHubTab(b.dataset.hubtab)));

    // 5A. Cache FTS5
    async function loadCacheHub() {
      const q = (document.getElementById('cache-search-input').value || '').trim();
      const [stRes, memRes] = await Promise.all([
        fetch('/api/studio/cache/stats'),
        fetch('/api/studio/cache/memories' + (q ? `?q=${encodeURIComponent(q)}` : '')),
      ]);
      if (stRes.ok) {
        const st = await stRes.json();
        document.getElementById('cache-stats-grid').innerHTML = [
          ['Memórias FTS5', st.memory_chunks_count],
          ['Fatos Fixados', st.pinned_count],
          ['Hits de Recall', `${st.recall_hits}/${st.recall_queries}`],
          ['Tokens Economizados', st.tokens_saved_total],
        ].map(([k, v]) => `<div class="p-2.5 rounded-xl bg-surface-container-low border border-outline-variant/60"><div class="text-[10.5px] text-outline">${k}</div><div class="font-mono text-[15px] font-semibold text-tertiary mt-0.5">${v}</div></div>`).join('');
      }
      if (memRes.ok) {
        const d = await memRes.json();
        const list = document.getElementById('cache-memories-list');
        const mems = d.memories || [];
        if (!mems.length) { list.innerHTML = '<div class="py-6 text-center text-[12px] text-outline">Nenhuma memória no cache ainda. Converse ou fixe um fato acima!</div>'; return; }
        list.innerHTML = '';
        for (const m of mems) {
          const row = document.createElement('div');
          row.className = 'p-3 rounded-xl bg-surface-container-low border border-outline-variant/60 flex items-start justify-between gap-3';
          row.innerHTML = `<div class="min-w-0 flex-1"><div class="flex items-center gap-1.5 flex-wrap"><span class="px-1.5 py-0.5 rounded bg-primary/15 text-primary font-mono text-[10px]">${escHtml(m.kind)}</span>${m.pinned ? '<span class="px-1.5 py-0.5 rounded bg-tertiary/15 text-tertiary text-[10px] font-semibold">Fixado</span>' : ''}<span class="text-[12.5px] font-semibold text-on-surface">${escHtml(m.title || 'Sem título')}</span></div><p class="text-[11.5px] text-on-surface-variant mt-1 whitespace-pre-wrap">${escHtml(m.content)}</p></div><div class="flex items-center gap-1 shrink-0"><button type="button" class="pin-mem-btn px-2 py-1 rounded bg-surface-container hover:bg-tertiary/15 text-[11px] text-on-surface-variant hover:text-tertiary">${m.pinned ? 'Desafixar' : 'Fixar'}</button><button type="button" class="del-mem-btn px-2 py-1 rounded bg-surface-container hover:bg-error/15 text-[11px] text-on-surface-variant hover:text-error">Excluir</button></div>`;
          row.querySelector('.pin-mem-btn').addEventListener('click', async () => {
            await fetch(`/api/studio/cache/memories/${m.id}/pin`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ pinned: !m.pinned }) });
            loadCacheHub();
          });
          row.querySelector('.del-mem-btn').addEventListener('click', async () => {
            await fetch(`/api/studio/cache/memories/${m.id}`, { method: 'DELETE' });
            loadCacheHub();
          });
          list.appendChild(row);
        }
      }
    }
    document.getElementById('cache-add-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const title = document.getElementById('cache-new-title').value.trim();
      const content = document.getElementById('cache-new-content').value.trim();
      if (!content) return;
      await fetch('/api/studio/cache/memories', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scope: agentCwd || 'global', kind: 'fact', title: title || content.slice(0, 40), content, pinned: true }),
      });
      document.getElementById('cache-new-title').value = '';
      document.getElementById('cache-new-content').value = '';
      loadCacheHub();
    });
    document.getElementById('cache-search-input').addEventListener('input', () => loadCacheHub());
    document.getElementById('cache-clear-unpinned-btn').addEventListener('click', async () => {
      await fetch('/api/studio/cache/clear', { method: 'POST' });
      loadCacheHub(); showToast('Entradas não fixadas removidas.');
    });

    // 5B. Regras & Skills
    async function loadRulesHub() {
      const res = await fetch('/api/studio/rules');
      if (!res.ok) return;
      const data = await res.json();
      const rules = data.rules || [];
      customSlashSkills = rules.filter(r => r.enabled && r.kind === 'skill' && r.trigger);
      const list = document.getElementById('rules-list');
      if (!rules.length) { list.innerHTML = '<div class="py-6 text-center text-[12px] text-outline">Nenhuma regra ou skill salva ainda. Use /learn ou o formulário acima!</div>'; return; }
      list.innerHTML = '';
      for (const r of rules) {
        const row = document.createElement('div');
        row.className = 'p-3 rounded-xl bg-surface-container-low border border-outline-variant/60 flex items-start justify-between gap-3';
        row.innerHTML = `<div class="min-w-0 flex-1"><div class="flex items-center gap-1.5"><span class="px-1.5 py-0.5 rounded ${r.kind === 'skill' ? 'bg-secondary/15 text-secondary' : 'bg-primary/15 text-primary'} font-mono text-[10px]">${escHtml(r.kind)}</span>${r.trigger ? `<span class="font-mono text-[11px] text-secondary">${escHtml(r.trigger)}</span>` : ''}<span class="text-[12.5px] font-semibold text-on-surface">${escHtml(r.name)}</span></div><p class="text-[11.5px] text-on-surface-variant mt-1 whitespace-pre-wrap">${escHtml(r.content)}</p></div><div class="flex gap-1 shrink-0"><button type="button" class="tog-rule-btn px-2 py-1 rounded bg-surface-container text-[11px] ${r.enabled ? 'text-tertiary' : 'text-outline'}">${r.enabled ? 'Ativa' : 'Inativa'}</button><button type="button" class="del-rule-btn px-2 py-1 rounded bg-surface-container hover:text-error text-[11px]">Excluir</button></div>`;
        row.querySelector('.tog-rule-btn').addEventListener('click', async () => {
          await fetch(`/api/studio/rules/${encodeURIComponent(r.id)}/toggle`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled: !r.enabled }) });
          loadRulesHub();
        });
        row.querySelector('.del-rule-btn').addEventListener('click', async () => {
          await fetch(`/api/studio/rules/${encodeURIComponent(r.id)}`, { method: 'DELETE' });
          loadRulesHub();
        });
        list.appendChild(row);
      }
    }
    document.getElementById('rule-add-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const name = document.getElementById('rule-name').value.trim();
      const kind = document.getElementById('rule-kind').value;
      const trigger = document.getElementById('rule-trigger').value.trim();
      const content = document.getElementById('rule-content').value.trim();
      if (!name || !content) return;
      const id = name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 48) || ('rule_' + Date.now());
      await fetch('/api/studio/rules', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id, name, kind, description: '', content, enabled: true, trigger }),
      });
      document.getElementById('rule-name').value = '';
      document.getElementById('rule-trigger').value = '';
      document.getElementById('rule-content').value = '';
      loadRulesHub(); showToast('Regra/Skill salva!');
    });

    // 5C. Checkpoints (1-Click Undo)
    async function loadCheckpointsHub() {
      const res = await fetch('/api/studio/checkpoints');
      if (!res.ok) return;
      const data = await res.json();
      const list = document.getElementById('checkpoints-list');
      const items = data.checkpoints || [];
      if (!items.length) { list.innerHTML = '<div class="py-6 text-center text-[12px] text-outline">Nenhum checkpoint de edição registrado ainda.</div>'; return; }
      list.innerHTML = '';
      for (const c of items) {
        const row = document.createElement('div');
        row.className = 'p-3 rounded-xl bg-surface-container-low border border-outline-variant/60 flex items-center justify-between gap-3';
        row.innerHTML = `<div class="min-w-0 flex-1"><div class="font-mono text-[12px] text-on-surface truncate">${escHtml(c.path)}</div><div class="text-[11px] text-outline mt-0.5">${escHtml(c.tool_name)} · ${c.existed_before ? 'Arquivo existente (restaurar conteúdo)' : 'Arquivo novo (remover arquivo)'} · ${fmtAuditTime(c.created_at)}</div></div><button type="button" class="restore-chk-btn px-3 py-1 rounded-lg ${c.restored ? 'bg-surface-container text-outline' : 'bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/40 text-amber-200'} text-[11.5px] font-semibold shrink-0" ${c.restored ? 'disabled' : ''}>${c.restored ? 'Desfeito ✓' : 'Desfazer'}</button>`;
        row.querySelector('.restore-chk-btn').addEventListener('click', async () => {
          const r = await fetch(`/api/studio/checkpoints/${encodeURIComponent(c.id)}/restore`, { method: 'POST' });
          const d = await r.json();
          if (r.ok) { showToast(`Checkpoint revertido (${d.action}): ${d.path}`); loadCheckpointsHub(); }
          else showToast(d.error || 'Erro ao restaurar');
        });
        list.appendChild(row);
      }
    }
    document.getElementById('checkpoints-refresh-btn').addEventListener('click', loadCheckpointsHub);

    // 5D. Automações Agendadas (/schedule) — sincroniza Sidebar + Side Pane + Hub Modal
    function formatScheduleInterval(mins) {
      const m = Number(mins) || 60;
      if (m >= 1440 && m % 1440 === 0) return `a cada ${m / 1440}d`;
      if (m >= 60 && m % 60 === 0) return `a cada ${m / 60}h`;
      return `a cada ${m} min`;
    }

    function formatScheduleLastRun(ts) {
      if (!ts || ts <= 0) return 'Nunca executado';
      try {
        return new Date(ts).toLocaleString('pt-BR', { dateStyle: 'short', timeStyle: 'short' });
      } catch {
        return '';
      }
    }

    function renderScheduleCardsInto(container, items) {
      if (!container) return;
      if (!items.length) {
        container.innerHTML = '<div class="py-8 text-center flex flex-col items-center gap-1.5 text-[12px] text-outline"><span class="material-symbols-outlined text-[24px] opacity-60">event_available</span><span>Nenhum agendamento criado ainda.</span><span class="text-[11px]">Clique em <b>+ Novo</b> acima para criar sua primeira automação.</span></div>';
        return;
      }
      container.innerHTML = '';
      for (const s of items) {
        const row = document.createElement('div');
        row.className = `p-3 rounded-xl bg-surface-container-low border ${s.enabled ? 'border-outline-variant/65' : 'border-outline-variant/40 opacity-80'} flex flex-col gap-2 min-w-0`;
        const statusTone = s.enabled
          ? 'bg-tertiary/15 border-tertiary/35 text-tertiary'
          : 'bg-surface-container-high border-outline-variant/60 text-outline';
        const lastRunLabel = formatScheduleLastRun(s.last_run_at);
        const lastStatus = s.last_status || 'idle';
        row.innerHTML = `
          <div class="flex items-start justify-between gap-2 min-w-0">
            <div class="flex flex-col gap-1 min-w-0">
              <div class="flex items-center gap-1.5 flex-wrap min-w-0">
                <span class="text-[12.5px] font-semibold text-on-surface truncate">${escHtml(s.name)}</span>
                <span class="px-1.5 py-0.5 rounded-md border text-[10px] font-medium shrink-0 ${statusTone}">${s.enabled ? 'Ativo' : 'Pausado'}</span>
                <span class="px-1.5 py-0.5 rounded bg-secondary/15 text-secondary font-mono text-[10px] shrink-0">${escHtml(s.cron_expr ? `cron: ${s.cron_expr}` : formatScheduleInterval(s.interval_minutes))}</span>
              </div>
              <div class="flex items-center gap-2 flex-wrap font-mono text-[10px] text-outline">
                <span>Última: ${escHtml(lastRunLabel)}</span>
                <span>·</span>
                <span>Status: ${escHtml(lastStatus)}</span>
              </div>
            </div>
          </div>
          <div class="text-[11.5px] text-on-surface-variant leading-relaxed break-words">${escHtml(s.prompt)}</div>
          ${s.last_output ? `<div class="px-2 py-1 rounded-lg bg-surface-container-lowest/80 border border-outline-variant/40 text-[10.5px] font-mono text-outline truncate" title="${escHtml(s.last_output)}">Resultado: ${escHtml(s.last_output)}</div>` : ''}
          <div class="flex items-center justify-end gap-1.5 flex-wrap pt-1 border-t border-outline-variant/40">
            <button type="button" class="run-sch-btn inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-primary/15 hover:bg-primary/25 border border-primary/35 text-primary text-[11px] font-medium transition-colors">
              <span class="material-symbols-outlined text-[13px]">play_arrow</span><span>Executar agora</span>
            </button>
            <button type="button" class="tog-sch-btn inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-surface-container hover:bg-surface-container-high border border-outline-variant/60 text-[11px] ${s.enabled ? 'text-tertiary' : 'text-on-surface-variant'} transition-colors">
              <span class="material-symbols-outlined text-[13px]">${s.enabled ? 'pause' : 'play_circle'}</span><span>${s.enabled ? 'Pausar' : 'Ativar'}</span>
            </button>
            <button type="button" class="del-sch-btn inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-surface-container hover:bg-error/15 border border-outline-variant/60 hover:border-error/40 text-on-surface-variant hover:text-error text-[11px] transition-colors">
              <span class="material-symbols-outlined text-[13px]">delete</span><span>Excluir</span>
            </button>
          </div>
        `;
        row.querySelector('.run-sch-btn').addEventListener('click', async () => {
          await fetch(`/api/studio/schedules/${encodeURIComponent(s.id)}/run`, { method: 'POST' });
          showToast(`Agendamento "${s.name}" iniciado!`);
          setTimeout(loadSchedulesHub, 700);
        });
        row.querySelector('.tog-sch-btn').addEventListener('click', async () => {
          await fetch(`/api/studio/schedules/${encodeURIComponent(s.id)}/toggle`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled: !s.enabled }) });
          loadSchedulesHub();
        });
        row.querySelector('.del-sch-btn').addEventListener('click', async () => {
          await fetch(`/api/studio/schedules/${encodeURIComponent(s.id)}`, { method: 'DELETE' });
          showToast(`Agendamento "${s.name}" excluído.`);
          loadSchedulesHub();
        });
        container.appendChild(row);
      }
    }

    async function loadSchedulesHub() {
      const res = await fetch('/api/studio/schedules');
      if (!res.ok) return;
      const data = await res.json();
      const items = data.schedules || [];
      const activeCount = items.filter(s => s.enabled).length;

      const sidebarBadge = document.getElementById('schedules-count-badge');
      const spBadge = document.getElementById('sp-schedules-badge');
      const spSummary = document.getElementById('sp-schedules-summary');
      for (const b of [sidebarBadge, spBadge]) {
        if (!b) continue;
        if (activeCount > 0) {
          b.textContent = String(activeCount);
          b.classList.remove('hidden');
        } else {
          b.classList.add('hidden');
        }
      }
      if (spSummary) {
        spSummary.textContent = items.length === 0
          ? 'Nenhum agendamento criado'
          : `${activeCount} ativo(s) · ${items.length} total`;
      }

      renderScheduleCardsInto(document.getElementById('schedules-list'), items);
      renderScheduleCardsInto(document.getElementById('sp-schedules-list'), items);
    }

    async function createScheduleFromFields(name, interval_minutes, approval_mode, prompt, enable_browser, cron_expr = null) {
      if (!name || !prompt) {
        showToast('Preencha nome e prompt do agendamento.');
        return false;
      }
      const id = name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 48) || ('sch_' + Date.now());
      const res = await fetch('/api/studio/schedules', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id, name, prompt, interval_minutes, cron_expr: cron_expr || null, model: selectedModel || null, approval_mode, cwd: agentCwd || null, enable_browser, enabled: true }),
      });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        showToast(d.error || 'Erro ao salvar agendamento.');
        return false;
      }
      await loadSchedulesHub();
      showToast('Agendamento salvo!');
      return true;
    }

    document.getElementById('sched-add-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const name = document.getElementById('sched-name').value.trim();
      const interval_minutes = Math.max(1, Number(document.getElementById('sched-interval').value) || 60);
      const approval_mode = document.getElementById('sched-mode').value;
      const prompt = document.getElementById('sched-prompt').value.trim();
      const enable_browser = document.getElementById('sched-browser').checked;
      if (await createScheduleFromFields(name, interval_minutes, approval_mode, prompt, enable_browser)) {
        document.getElementById('sched-name').value = '';
        document.getElementById('sched-prompt').value = '';
      }
    });

    const openSchedulesBtn = document.getElementById('open-schedules-btn');
    if (openSchedulesBtn) {
      openSchedulesBtn.addEventListener('click', () => openSidePane('schedules'));
    }
    const spSchedRefreshBtn = document.getElementById('sp-sched-refresh-btn');
    if (spSchedRefreshBtn) {
      spSchedRefreshBtn.addEventListener('click', () => loadSchedulesHub());
    }
    const spSchedForm = document.getElementById('sp-sched-form');
    const spSchedToggleFormBtn = document.getElementById('sp-sched-toggle-form-btn');
    const spSchedCancelFormBtn = document.getElementById('sp-sched-cancel-form-btn');
    if (spSchedToggleFormBtn && spSchedForm) {
      spSchedToggleFormBtn.addEventListener('click', () => {
        spSchedForm.classList.toggle('hidden');
        if (!spSchedForm.classList.contains('hidden')) {
          document.getElementById('sp-sched-name')?.focus();
        }
      });
    }
    if (spSchedCancelFormBtn && spSchedForm) {
      spSchedCancelFormBtn.addEventListener('click', () => spSchedForm.classList.add('hidden'));
    }
    if (spSchedForm) {
      spSchedForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const name = document.getElementById('sp-sched-name').value.trim();
        const interval_minutes = Math.max(1, Number(document.getElementById('sp-sched-interval').value) || 60);
        const approval_mode = document.getElementById('sp-sched-mode').value;
        const prompt = document.getElementById('sp-sched-prompt').value.trim();
        const enable_browser = document.getElementById('sp-sched-browser').checked;
        const cron_expr = (document.getElementById('sched-cron')?.value || '').trim() || null;
        if (await createScheduleFromFields(name, interval_minutes, approval_mode, prompt, enable_browser, cron_expr)) {
          document.getElementById('sp-sched-name').value = '';
          document.getElementById('sp-sched-prompt').value = '';
          if (document.getElementById('sched-cron')) document.getElementById('sched-cron').value = '';
          spSchedForm.classList.add('hidden');
        }
      });
    }

    // 5F. Hooks de Ciclo de Vida
    async function loadHooksHub() {
      const list = document.getElementById('hub-hooks-list');
      if (!list) return;
      try {
        const res = await fetch('/api/studio/hooks');
        if (!res.ok) return;
        const data = await res.json();
        const hooks = data.hooks || [];
        if (!hooks.length) {
          list.innerHTML = '<div class="py-6 text-center text-[12px] text-outline">Nenhum hook configurado ainda.</div>';
          return;
        }
        list.innerHTML = '';
        for (const h of hooks) {
          const row = document.createElement('div');
          row.className = 'p-3 rounded-xl bg-surface-container-low border border-outline-variant/60 flex items-start justify-between gap-3';
          row.innerHTML = `
            <div class="min-w-0 flex-1">
              <div class="flex items-center gap-1.5 flex-wrap">
                <span class="px-1.5 py-0.5 rounded bg-primary/15 text-primary font-mono text-[10px]">${escHtml(h.event)}</span>
                <span class="px-1.5 py-0.5 rounded bg-surface-container-high font-mono text-[10px] text-secondary">${escHtml(h.tool_pattern || '*')}</span>
                <span class="text-[12.5px] font-semibold text-on-surface">${escHtml(h.name)}</span>
              </div>
              <pre class="text-[11px] font-mono text-on-surface-variant mt-1 whitespace-pre-wrap break-all">${escHtml(h.command)}</pre>
            </div>
            <div class="flex items-center gap-1 shrink-0">
              <button type="button" class="tog-hook-btn px-2 py-1 rounded bg-surface-container text-[11px] ${h.enabled ? 'text-tertiary' : 'text-outline'}">${h.enabled ? 'Ativo' : 'Pausado'}</button>
              <button type="button" class="del-hook-btn px-2 py-1 rounded bg-surface-container hover:text-error text-[11px]">Excluir</button>
            </div>
          `;
          row.querySelector('.tog-hook-btn').addEventListener('click', async () => {
            await fetch('/api/studio/hooks', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ ...h, enabled: !h.enabled }),
            });
            loadHooksHub();
          });
          row.querySelector('.del-hook-btn').addEventListener('click', async () => {
            await fetch(`/api/studio/hooks/${encodeURIComponent(h.id)}`, { method: 'DELETE' });
            loadHooksHub();
          });
          list.appendChild(row);
        }
      } catch {}
    }

    const addHookBtn = document.getElementById('btn-add-hook');
    if (addHookBtn) {
      addHookBtn.addEventListener('click', async () => {
        const name = (document.getElementById('hook-name')?.value || '').trim();
        const event = document.getElementById('hook-event')?.value || 'pre_tool';
        const tool_pattern = (document.getElementById('hook-pattern')?.value || '*').trim() || '*';
        const command = (document.getElementById('hook-command')?.value || '').trim();
        if (!name || !command) { showToast('Preencha nome e comando do hook.'); return; }
        const id = name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 48) || ('hook_' + Date.now());
        const res = await fetch('/api/studio/hooks', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id, name, event, tool_pattern, command, enabled: true, timeout_secs: 15 }),
        });
        if (res.ok) {
          document.getElementById('hook-name').value = '';
          document.getElementById('hook-command').value = '';
          loadHooksHub();
          showToast('Hook adicionado!');
        } else {
          showToast('Erro ao salvar hook.');
        }
      });
    }

    // 5G. Bundles & Regras de Projeto Auto-Descobertas
    async function loadBundlesHub() {
      const rulesBox = document.getElementById('hub-project-rules-list');
      if (!rulesBox) return;
      try {
        const qs = agentCwd ? `?cwd=${encodeURIComponent(agentCwd)}` : '';
        const res = await fetch('/api/studio/rules/project-detected' + qs);
        if (!res.ok) return;
        const data = await res.json();
        const rules = data.rules || [];
        if (!rules.length) {
          rulesBox.innerHTML = '<div class="py-3 text-center text-outline text-[11.5px]">Nenhum AGENTS.md / CLAUDE.md / .cursorrules / .wmap/rules.md encontrado neste workspace.</div>';
          return;
        }
        rulesBox.innerHTML = rules.map(r => `
          <div class="p-2.5 rounded-lg bg-surface-container-lowest border border-outline-variant/55 flex flex-col gap-1">
            <div class="flex items-center justify-between gap-2">
              <span class="font-mono text-[11.5px] font-semibold text-tertiary truncate">${escHtml(r.filename)}</span>
              <span class="font-mono text-[10px] text-outline shrink-0">${r.chars} chars</span>
            </div>
            <div class="text-[11px] text-on-surface-variant line-clamp-2 font-mono">${escHtml(r.preview || '')}</div>
          </div>
        `).join('');
      } catch {}
    }

    document.getElementById('btn-refresh-project-rules')?.addEventListener('click', loadBundlesHub);
    document.getElementById('btn-export-bundle')?.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/studio/bundles/export');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const bundle = await res.json();
        const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'wmap-studio-bundle.json';
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        showToast('Bundle JSON exportado!');
      } catch (e) { showToast(`Erro ao exportar bundle: ${e.message}`); }
    });

    const bundleImportFile = document.getElementById('bundle-import-file');
    document.getElementById('btn-import-bundle')?.addEventListener('click', () => bundleImportFile?.click());
    bundleImportFile?.addEventListener('change', async () => {
      const f = bundleImportFile.files?.[0];
      bundleImportFile.value = '';
      if (!f) return;
      const statusEl = document.getElementById('bundle-status-msg');
      try {
        const bundle = JSON.parse(await f.text());
        const merge = !!document.getElementById('bundle-import-merge')?.checked;
        const res = await fetch('/api/studio/bundles/import', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ bundle, merge }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        if (statusEl) {
          statusEl.textContent = `Importado com sucesso: ${JSON.stringify(data.imported || {})}`;
          statusEl.classList.remove('hidden');
        }
        loadRulesHub();
        loadHooksHub();
        showToast('Bundle importado!');
      } catch (e) {
        if (statusEl) {
          statusEl.textContent = `Erro ao importar: ${e.message}`;
          statusEl.classList.remove('hidden');
        }
        showToast(`Erro ao importar bundle: ${e.message}`);
      }
    });

