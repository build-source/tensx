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
    const remoteDuration = document.getElementById('remote-session-duration');
    const remoteHours = document.getElementById('remote-session-hours');
    remoteDuration.addEventListener('change', () => remoteHours.classList.toggle('hidden', remoteDuration.value !== 'custom'));
    const remoteErrorBox = document.getElementById('remote-error-box');
    const remoteAdminStatus = document.getElementById('remote-admin-status');
    const remoteClientBody = document.getElementById('remote-client-body');
    const remoteDevices = document.getElementById('remote-devices');
    let remoteState = null;

    function renderRemoteStatus(st) {
      remoteState = st;
      remoteAdminStatus.classList.toggle('hidden', !!st.remote_client);
      remoteClientBody.classList.toggle('hidden', !st.remote_client);
      if (st.remote_client) { remoteActiveBody.classList.add('hidden'); return; }
      remoteLiveDot.classList.toggle('hidden', !st.enabled);
      remoteStatusDesc.textContent = st.enabled ? `Ativo na porta ${st.port} (autenticação obrigatória)` : 'Desativado (apenas 127.0.0.1)';
      remoteToggleBtn.textContent = st.enabled ? 'Desativar' : 'Ativar Remoto';
      remoteActiveBody.classList.toggle('hidden', !st.enabled);
      remoteErrorBox.classList.toggle('hidden', !st.last_error);
      if (st.last_error) remoteErrorBox.textContent = st.last_error;
      if (st.enabled) {
        const hours = String(st.session_duration_hours ?? 24);
        remoteDuration.value = ['24','168','720','0'].includes(hours) ? hours : 'custom';
        remoteHours.value = hours;
        remoteHours.classList.toggle('hidden', remoteDuration.value !== 'custom');
        remoteQrBox.innerHTML = st.qr_svg || '<span class="text-xs text-slate-600">Gere um novo QR Code</span>';
        remotePairUrl.value = st.active_pair_url || '';
        remoteDevices.replaceChildren();
        const expiry = document.createElement('p');
        expiry.textContent = st.pairing_expires_at
          ? 'QR de uso único, válido até ' + new Date(st.pairing_expires_at * 1000).toLocaleTimeString() + '.'
          : 'QR utilizado ou expirado. Gere outro para parear.';
        remoteDevices.append(expiry);
        if (!st.sessions?.length) {
          const empty = document.createElement('span'); empty.textContent = 'Nenhum dispositivo pareado.'; remoteDevices.append(empty);
        }
        for (const device of st.sessions || []) {
          const row = document.createElement('div');
          row.className = 'flex items-center justify-between gap-2';
          const name = document.createElement('span');
          const expiry = device.expires_at === 0 ? 'sem prazo' : 'até ' + new Date(device.expires_at * 1000).toLocaleString();
          name.textContent = device.label + ' · ' + expiry;
          const revoke = document.createElement('button');
          revoke.type = 'button'; revoke.textContent = 'Desconectar'; revoke.className = 'text-error';
          revoke.addEventListener('click', async () => {
            const res = await fetch('/api/studio/remote/sessions/' + encodeURIComponent(device.id), {method:'DELETE'});
            if (res.ok) { renderRemoteStatus(await res.json()); showToast('Dispositivo desconectado.'); }
            else showToast('Não foi possível desconectar.');
          });
          row.append(name, revoke); remoteDevices.append(row);
        }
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
        if (res.ok) {
          renderRemoteStatus(await res.json());
          if (remoteState.remote_client && !window.tensxRemoteSessionMonitor) {
            window.tensxRemoteSessionMonitor = setInterval(async () => {
              try {
                const check = await fetch('/api/studio/remote/status', {cache:'no-store'});
                if (check.status === 401) { clearInterval(window.tensxRemoteSessionMonitor); location.replace('/'); }
              } catch {}
            }, 15000);
          }
        } else if (res.status === 401 && window.tensxRemoteSessionMonitor) location.replace('/');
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
    document.getElementById('remote-refresh-devices').addEventListener('click', loadRemoteStatus);
    document.getElementById('remote-logout-btn').addEventListener('click', async () => {
      const res = await fetch('/api/studio/remote/session/logout', {method:'POST'});
      if (res.ok) location.replace('/');
      else showToast('Não foi possível encerrar a sessão.');
    });
    remoteRegenBtn.addEventListener('click', async () => {
      const hours = Number(remoteDuration.value === 'custom' ? remoteHours.value : remoteDuration.value);
      if (!Number.isInteger(hours) || hours < 0 || hours > 8760 || (remoteDuration.value === 'custom' && hours === 0)) {
        showToast('Informe de 1 a 8760 horas.'); return;
      }
      remoteRegenBtn.disabled = true;
      try {
        const res = await fetch('/api/studio/remote/regenerate', { method: 'POST',
          headers: {'Content-Type':'application/json'}, body: JSON.stringify({session_duration_hours: hours}) });
        const data = await res.json();
        if (res.ok) { renderRemoteStatus(data); showToast('Novo link de pareamento gerado.'); }
        else showToast(data.error || 'Não foi possível gerar o link.');
      } catch { showToast('Falha ao gerar o link.'); }
      finally { remoteRegenBtn.disabled = false; }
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
          rulesBox.innerHTML = '<div class="py-3 text-center text-outline text-[11.5px]">Nenhum AGENTS.md / CLAUDE.md / .cursorrules / .tensx/rules.md encontrado neste workspace.</div>';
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
        a.download = 'tensx-studio-bundle.json';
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

    // ---------- 6. Projetos, Navegador Visual de Pastas & Gerenciador de Skills (3 Níveis) ----------
    const projectsModal = document.getElementById('projects-modal');
    const folderPickerModal = document.getElementById('folder-picker-modal');
    const skillsModal = document.getElementById('skills-modal');

    let cachedWorkspaces = [];
    let fpCurrentPath = '';
    let fpParentPath = null;
    let fpCallback = null;

    function projectBaseName(p) {
      if (!p) return 'Global (Sem projeto)';
      const parts = String(p).replace(/[\\/]+$/, '').split(/[\\/]/).filter(Boolean);
      return parts.length ? parts[parts.length - 1] : p;
    }

    window.refreshProjectsUi = function (explicitName) {
      const nameEl = document.getElementById('active-project-name');
      const pathEl = document.getElementById('active-project-path');
      const pmLabel = document.getElementById('pm-active-label');
      const pmPath = document.getElementById('pm-active-path');
      const found = cachedWorkspaces.find(w => w.cwd === agentCwd);
      const label = agentCwd ? (explicitName || (found && found.name) || projectBaseName(agentCwd)) : 'Global (Sem projeto)';
      const sub = agentCwd || 'Escolha uma pasta do PC';
      if (nameEl) nameEl.textContent = label;
      if (pathEl) pathEl.textContent = sub;
      if (pmLabel) pmLabel.textContent = label;
      if (pmPath) pmPath.textContent = agentCwd || 'Modo global — nenhuma pasta fixa';
    };

    async function loadFolderPickerDir(targetPath) {
      const filter = (document.getElementById('fp-filter-input')?.value || '').trim();
      const hidden = !!document.getElementById('fp-hidden-toggle')?.checked;
      const qs = new URLSearchParams();
      if (targetPath) qs.set('path', targetPath);
      if (filter) qs.set('q', filter);
      if (hidden) qs.set('hidden', '1');
      const list = document.getElementById('fp-dir-list');
      if (list) list.innerHTML = '<div class="py-8 text-center text-[12px] text-outline">Lendo pastas do sistema...</div>';
      try {
        const res = await fetch('/api/studio/fs/browse?' + qs.toString());
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        fpCurrentPath = data.current_path || '';
        fpParentPath = data.parent_path || null;
        const pathInput = document.getElementById('fp-path-input');
        const previewEl = document.getElementById('fp-selected-preview');
        if (pathInput) pathInput.value = fpCurrentPath;
        if (previewEl) previewEl.textContent = fpCurrentPath;
        const upBtn = document.getElementById('fp-up-btn');
        if (upBtn) upBtn.disabled = !fpParentPath;

        const rootsWrap = document.getElementById('fp-quick-roots');
        if (rootsWrap) {
          rootsWrap.innerHTML = '';
          (data.quick_roots || []).forEach((r) => {
            const b = document.createElement('button');
            b.type = 'button';
            b.className = 'inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-surface-container hover:bg-surface-container-high border border-outline-variant/60 hover:border-primary/45 text-[11px] text-on-surface-variant hover:text-primary transition-colors';
            b.innerHTML = `<span class="material-symbols-outlined text-[13px] text-secondary">folder</span><span>${escHtml(r.name)}</span>`;
            b.addEventListener('click', () => loadFolderPickerDir(r.path));
            rootsWrap.appendChild(b);
          });
        }

        if (list) {
          const dirs = data.directories || [];
          if (!dirs.length) {
            list.innerHTML = '<div class="py-8 text-center text-[12px] text-outline">Nenhuma subpasta visível aqui. Você pode selecionar esta pasta ou criar uma nova.</div>';
          } else {
            list.innerHTML = '';
            dirs.forEach((d) => {
              const row = document.createElement('div');
              row.className = 'flex items-center justify-between gap-2 px-2.5 py-2 rounded-xl hover:bg-surface-container-high border border-transparent hover:border-outline-variant/60 cursor-pointer group transition-colors';
              const badges = [
                d.is_git ? '<span class="px-1.5 py-0.2 rounded bg-tertiary/15 text-tertiary font-mono text-[10px]">Git</span>' : '',
                d.has_skills ? '<span class="px-1.5 py-0.2 rounded bg-primary/15 text-primary font-mono text-[10px]">Skills</span>' : '',
              ].filter(Boolean).join('');
              row.innerHTML = `
                <div class="flex items-center gap-2 min-w-0 flex-1">
                  <span class="material-symbols-outlined text-[18px] text-secondary shrink-0">folder</span>
                  <span class="text-[12.5px] font-medium text-on-surface truncate">${escHtml(d.name)}</span>
                  ${badges}
                </div>
                <div class="flex items-center gap-1 shrink-0">
                  <button type="button" class="fp-pick-row-btn opacity-90 sm:opacity-0 sm:group-hover:opacity-100 px-2 py-1 rounded-lg bg-primary/15 hover:bg-primary/25 border border-primary/40 text-primary text-[11px] font-semibold transition-all">Abrir</button>
                  <span class="material-symbols-outlined text-[16px] text-outline">chevron_right</span>
                </div>
              `;
              row.addEventListener('click', (e) => {
                if (e.target.closest('.fp-pick-row-btn')) return;
                loadFolderPickerDir(d.path);
              });
              row.querySelector('.fp-pick-row-btn').addEventListener('click', (e) => {
                e.stopPropagation();
                finishFolderPicker(d.path);
              });
              list.appendChild(row);
            });
          }
        }
      } catch (e) {
        if (list) list.innerHTML = `<div class="py-8 text-center text-[12px] text-error">Erro ao listar pasta: ${escHtml(e.message)}</div>`;
      }
    }

    async function saveAndActivateProject(selectedPath) {
      const clean = (selectedPath || '').trim();
      if (!clean) return;
      const name = projectBaseName(clean);
      const id = name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 48) || ('proj_' + Date.now());
      if (!cachedWorkspaces.some(w => w.cwd === clean)) {
        try {
          const res = await fetch('/api/studio/workspaces', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id, name, cwd: clean, model: selectedModel || null, approval_mode: agentApprovalMode || 'workspace', description: '' }),
          });
          if (res.ok) {
            const d = await res.json();
            cachedWorkspaces = d.workspaces || cachedWorkspaces;
          }
        } catch {}
      }
      if (typeof window.activateStudioProject === 'function') {
        await window.activateStudioProject(clean, name);
      }
      if (projectsModal && !projectsModal.classList.contains('hidden')) {
        renderProjectsModalList();
      }
    }

    function finishFolderPicker(chosenPath) {
      folderPickerModal?.classList.add('hidden');
      if (typeof fpCallback === 'function') {
        fpCallback(chosenPath);
      } else {
        saveAndActivateProject(chosenPath);
      }
    }

    window.openFolderPicker = function (opts = {}) {
      if (!folderPickerModal) return;
      fpCallback = typeof opts.onSelect === 'function' ? opts.onSelect : null;
      const filterEl = document.getElementById('fp-filter-input');
      if (filterEl) filterEl.value = '';
      folderPickerModal.classList.remove('hidden');
      loadFolderPickerDir(opts.initialPath || agentCwd || '');
    };

    document.getElementById('close-folder-picker-btn')?.addEventListener('click', () => folderPickerModal?.classList.add('hidden'));
    document.getElementById('fp-cancel-btn')?.addEventListener('click', () => folderPickerModal?.classList.add('hidden'));
    folderPickerModal?.addEventListener('click', (e) => { if (e.target === folderPickerModal) folderPickerModal.classList.add('hidden'); });
    document.getElementById('fp-up-btn')?.addEventListener('click', () => { if (fpParentPath) loadFolderPickerDir(fpParentPath); });
    document.getElementById('fp-go-btn')?.addEventListener('click', () => {
      const p = document.getElementById('fp-path-input')?.value.trim();
      if (p) loadFolderPickerDir(p);
    });
    document.getElementById('fp-path-input')?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); loadFolderPickerDir(e.target.value.trim()); }
    });
    document.getElementById('fp-filter-input')?.addEventListener('input', () => loadFolderPickerDir(fpCurrentPath));
    document.getElementById('fp-hidden-toggle')?.addEventListener('change', () => loadFolderPickerDir(fpCurrentPath));
    document.getElementById('fp-select-current-btn')?.addEventListener('click', () => {
      if (fpCurrentPath) finishFolderPicker(fpCurrentPath);
    });
    document.getElementById('fp-mkdir-btn')?.addEventListener('click', async () => {
      if (!fpCurrentPath) return;
      const name = prompt('Nome da nova pasta em ' + fpCurrentPath + ':');
      if (!name || !name.trim()) return;
      try {
        const res = await fetch('/api/studio/fs/mkdir', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ parent: fpCurrentPath, name: name.trim() }),
        });
        const d = await res.json();
        if (!res.ok) throw new Error(d.error || `HTTP ${res.status}`);
        await loadFolderPickerDir(d.path || fpCurrentPath);
        showToast('Pasta criada!');
      } catch (e) { showToast('Erro ao criar pasta: ' + e.message); }
    });

    async function renderProjectsModalList() {
      const listEl = document.getElementById('pm-projects-list');
      if (!listEl) return;
      try {
        const res = await fetch('/api/studio/workspaces');
        if (res.ok) {
          const data = await res.json();
          cachedWorkspaces = data.workspaces || [];
        }
      } catch {}
      window.refreshProjectsUi();
      if (!cachedWorkspaces.length) {
        listEl.innerHTML = '<div class="py-8 text-center text-[12px] text-outline">Nenhum projeto salvo ainda. Clique em <b>Procurar Pasta no PC...</b> para abrir seu projeto!</div>';
        return;
      }
      listEl.innerHTML = '';
      cachedWorkspaces.forEach((w) => {
        const isActive = agentCwd === w.cwd;
        const row = document.createElement('div');
        row.className = `p-3 rounded-xl bg-surface-container-low border ${isActive ? 'border-secondary/60 bg-secondary/5' : 'border-outline-variant/60'} flex items-center justify-between gap-3`;
        row.innerHTML = `
          <div class="min-w-0 flex-1">
            <div class="flex items-center gap-1.5">
              <span class="material-symbols-outlined text-[16px] ${isActive ? 'text-secondary' : 'text-outline'}">folder_special</span>
              <span class="text-[13px] font-semibold text-on-surface truncate">${escHtml(w.name)}</span>
              ${isActive ? '<span class="px-1.5 py-0.2 rounded bg-secondary/20 text-secondary font-mono text-[10px]">Ativo</span>' : ''}
            </div>
            <div class="font-mono text-[11px] text-outline truncate mt-0.5">${escHtml(w.cwd)}</div>
          </div>
          <div class="flex items-center gap-1.5 shrink-0">
            <button type="button" class="pm-use-btn px-2.5 py-1 rounded-lg bg-secondary/15 hover:bg-secondary/25 border border-secondary/35 text-secondary text-[11.5px] font-semibold">Abrir</button>
            <button type="button" class="pm-del-btn px-2 py-1 rounded-lg bg-surface-container hover:text-error text-[11px] text-outline">Remover</button>
          </div>
        `;
        row.querySelector('.pm-use-btn').addEventListener('click', async () => {
          await window.activateStudioProject(w.cwd, w.name);
          renderProjectsModalList();
          projectsModal?.classList.add('hidden');
        });
        row.querySelector('.pm-del-btn').addEventListener('click', async () => {
          await fetch(`/api/studio/workspaces/${encodeURIComponent(w.id)}`, { method: 'DELETE' });
          renderProjectsModalList();
        });
        listEl.appendChild(row);
      });
    }

    window.openProjectsModal = async function () {
      projectsModal?.classList.remove('hidden');
      await renderProjectsModalList();
    };

    document.getElementById('project-switcher-btn')?.addEventListener('click', () => window.openProjectsModal());
    document.getElementById('quick-browse-project-btn')?.addEventListener('click', () => window.openFolderPicker());
    document.getElementById('close-projects-modal')?.addEventListener('click', () => projectsModal?.classList.add('hidden'));
    projectsModal?.addEventListener('click', (e) => { if (e.target === projectsModal) projectsModal.classList.add('hidden'); });
    document.getElementById('pm-browse-btn')?.addEventListener('click', () => window.openFolderPicker());
    document.getElementById('pm-global-btn')?.addEventListener('click', async () => {
      await window.activateStudioProject('', 'Global (Sem projeto)');
      renderProjectsModalList();
      projectsModal?.classList.add('hidden');
    });
    document.getElementById('ws-browse-btn')?.addEventListener('click', () => {
      window.openFolderPicker({
        onSelect: (chosen) => {
          const inp = document.getElementById('ws-cwd');
          const nameInp = document.getElementById('ws-name');
          if (inp) inp.value = chosen;
          if (nameInp && !nameInp.value.trim()) nameInp.value = projectBaseName(chosen);
        },
      });
    });
    document.getElementById('agent-cwd-browse-btn')?.addEventListener('click', () => {
      window.openFolderPicker();
    });

    // ---------- Skills Manager (Conversa · Projeto · Global · Templates) ----------
    window.studioAllSkills = [];
    let studioSkillTemplates = [];
    let activeSkillsTab = 'conversation';
    let editingSkillId = '';
    const skillModeKey = conv => `tensx_skill_mode_v1:${conv?.id || 'default'}`;
    function skillMode(conv) {
      try { return localStorage.getItem(skillModeKey(conv)) === 'manual' ? 'manual' : 'auto'; }
      catch { return 'auto'; }
    }
    window.skillsForTurn = function (conv, prompt) {
      return tensxSkillSelection.select(prompt, window.studioAllSkills, {
        mode: skillMode(conv), manualIds: Array.isArray(conv?.activeSkills) ? conv.activeSkills : [],
      });
    };
    // O servidor valida IDs e permissões. Se o seletor estiver indisponível, usa-se a seleção local.
    window.planTensxTurn = async function (conv, prompt, options = {}) {
      try {
        const history = (conv?.messages || []).filter(m => m.role === 'user' || m.role === 'assistant')
          .slice(-5, -1).map(m => String(m.content || '').slice(0, 600));
        const res = await fetch('/api/studio/routing/plan', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: options.signal,
          body: JSON.stringify({ prompt, history, cwd: agentCwd || null, model: options.model || null,
            agent: !!options.agent, browser: !!options.browser, mcp: !!options.mcp,
            web: !!options.web, vision: !!options.vision, thinking: options.thinking ?? null }),
        });
        if (!res.ok) return null;
        const plan = await res.json();
        return ['semantic', 'rules'].includes(plan.source) ? plan : null;
      } catch { return null; }
    };
    window.skillsForPlannedTurn = function (conv, prompt, plan) {
      if (!plan || plan.source === 'rules' || skillMode(conv) === 'manual') return window.skillsForTurn(conv, prompt);
      // Correspondências locais explícitas têm prioridade sobre sugestões adicionais do modelo.
      const local = window.skillsForTurn(conv, prompt);
      if (local.length) return local;
      const ids = new Set(Array.isArray(plan.skills) ? plan.skills : []);
      // Atalhos explícitos continuam funcionando mesmo se o seletor os omitir.
      const words = String(prompt || '').toLowerCase().split(/\s+/);
      return window.studioAllSkills.filter(s => s.enabled !== false && s.content && tensxSkillSelection.allows(s, prompt) &&
        (ids.has(s.id) || (s.trigger && words.includes(s.trigger.toLowerCase()))));
    };
    const routerSelect = document.getElementById('semantic-router-model');
    async function refreshRouterSettings() {
      if (!routerSelect) return;
      try {
        const res = await fetch('/api/studio/routing/settings');
        if (!res.ok) return;
        const data = await res.json();
        routerSelect.replaceChildren(new Option('Seleção local padrão', ''));
        for (const name of data.models || []) routerSelect.add(new Option(name, name));
        routerSelect.value = data.router_model || '';
      } catch {}
    }
    routerSelect?.addEventListener('change', async () => {
      routerSelect.disabled = true;
      try {
        const res = await fetch('/api/studio/routing/settings', { method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ router_model: routerSelect.value || null }) });
        if (!res.ok) throw new Error('Não foi possível salvar o seletor.');
        showToast('Roteamento atualizado.');
      } catch (e) { showToast(e.message); }
      finally { await refreshRouterSettings(); routerSelect.disabled = false; }
    });
    document.getElementById('skill-selection-mode')?.addEventListener('change', e => {
      const conv = typeof getActiveConv === 'function' ? getActiveConv() : null;
      try { localStorage.setItem(skillModeKey(conv), e.target.value === 'manual' ? 'manual' : 'auto'); } catch {}
      renderSkillsModalContent();
    });

    function resetSkillEditor() {
      editingSkillId = '';
      for (const id of ['sk-name', 'sk-trigger', 'sk-desc', 'sk-content']) {
        document.getElementById(id).value = '';
      }
      document.getElementById('sk-cancel-edit')?.classList.add('hidden');
    }

    document.getElementById('sk-cancel-edit')?.addEventListener('click', resetSkillEditor);

    window.syncComposerSkillsBadge = function () {
      const conv = typeof getActiveConv === 'function' ? getActiveConv() : null;
      const count = (conv && Array.isArray(conv.activeSkills)) ? conv.activeSkills.length : 0;
      const cBtn = document.getElementById('composer-skills-btn');
      const cBadge = document.getElementById('composer-skills-badge');
      const sBadge = document.getElementById('skills-count-badge');
      const total = Array.isArray(window.studioAllSkills) ? window.studioAllSkills.length : 0;
      if (sBadge) {
        sBadge.textContent = String(total);
        sBadge.classList.toggle('hidden', total === 0);
      }
      if (cBadge) {
        cBadge.textContent = String(count);
        cBadge.classList.toggle('hidden', count === 0);
      }
      if (cBtn) {
        cBtn.classList.toggle('bg-primary/15', count > 0);
        cBtn.classList.toggle('border-primary/40', count > 0);
        cBtn.classList.toggle('text-primary', count > 0);
        cBtn.classList.toggle('bg-surface-container-low', count === 0);
        cBtn.classList.toggle('border-outline-variant/60', count === 0);
        cBtn.classList.toggle('text-on-surface-variant', count === 0);
      }
    };

    window.loadAllSkills = async function (cwdPath = agentCwd) {
      try {
        const qs = cwdPath ? `?cwd=${encodeURIComponent(cwdPath)}` : '';
        const res = await fetch('/api/studio/skills' + qs);
        if (!res.ok) return;
        const data = await res.json();
        window.studioAllSkills = Array.isArray(data.skills) ? data.skills : [];
        studioSkillTemplates = Array.isArray(data.templates) ? data.templates : [];
        customSlashSkills = window.studioAllSkills.filter(s => s.enabled !== false && s.trigger);
        const hintEl = document.getElementById('skill-scope-hint');
        if (hintEl) {
          hintEl.textContent = data.project_dir ? `Projeto: ${data.project_dir}` : `Global: ${data.global_dir || ''}`;
        }
        window.syncComposerSkillsBadge();
        if (skillsModal && !skillsModal.classList.contains('hidden')) {
          renderSkillsModalContent();
        }
      } catch {}
    };

    async function toggleSkillInActiveConv(skillId) {
      const conv = typeof getActiveConv === 'function' ? getActiveConv() : null;
      if (!conv) return;
      const cur = new Set(Array.isArray(conv.activeSkills) ? conv.activeSkills : []);
      if (cur.has(skillId)) cur.delete(skillId);
      else cur.add(skillId);
      conv.activeSkills = Array.from(cur);
      window.syncComposerSkillsBadge();
      renderSkillsModalContent();
      await patchConversationMeta(conv.id, { active_skills: conv.activeSkills });
    }

    function renderSkillsModalContent() {
      const convList = document.getElementById('skills-conv-list');
      const libList = document.getElementById('skills-library-list');
      const tplList = document.getElementById('skills-view-templates');
      const conv = typeof getActiveConv === 'function' ? getActiveConv() : null;
      const activeIds = new Set((conv && Array.isArray(conv.activeSkills)) ? conv.activeSkills : []);
      const skills = window.studioAllSkills || [];

      const mode = skillMode(conv);
      const modeSelect = document.getElementById('skill-selection-mode');
      const hint = document.getElementById('skill-selection-hint');
      if (modeSelect) modeSelect.value = mode;
      const lastUser = [...(conv?.messages || [])].reverse().find(m => m.role === 'user');
      const selected = window.skillsForTurn(conv, lastUser?.content || '');
      if (hint) hint.textContent = mode === 'auto'
        ? 'Seleciona as Skills relevantes para cada mensagem. ' + (lastUser ? 'Para a última mensagem: ' + (selected.map(s => s.name).join(', ') || 'nenhuma') + '.' : 'Nenhuma é adicionada sem relação com a tarefa.')
        : 'Escolha abaixo as Skills que serão incluídas em todas as mensagens desta conversa neste navegador.';

      if (convList) {
        if (!skills.length) {
          convList.innerHTML = '<div class="py-8 text-center text-[12px] text-outline">Nenhuma skill criada ainda. Veja a aba <b>Templates Prontos</b> ou crie em <b>Minhas Skills</b>!</div>';
        } else {
          convList.innerHTML = '';
          skills.forEach((sk) => {
            const on = mode === 'auto' ? selected.some(s => s.id === sk.id) : activeIds.has(sk.id);
            const row = document.createElement('div');
            row.className = `p-3 rounded-xl bg-surface-container-low border ${on ? 'border-primary/50 bg-primary/5' : 'border-outline-variant/60'} flex items-start justify-between gap-3`;
            const scopeBadge = sk.scope === 'project'
              ? '<span class="px-1.5 py-0.2 rounded bg-tertiary/15 text-tertiary font-mono text-[10px]">Projeto</span>'
              : '<span class="px-1.5 py-0.2 rounded bg-secondary/15 text-secondary font-mono text-[10px]">Global</span>';
            row.innerHTML = `
              <div class="min-w-0 flex-1">
                <div class="flex items-center gap-1.5 flex-wrap">
                  ${scopeBadge}
                  <span class="text-[12.5px] font-semibold text-on-surface">${escHtml(sk.name)}</span>
                  ${sk.trigger ? `<span class="font-mono text-[11px] text-primary">${escHtml(sk.trigger)}</span>` : ''}
                </div>
                ${sk.description ? `<p class="text-[11.5px] text-on-surface-variant mt-0.5">${escHtml(sk.description)}</p>` : ''}
              </div>
              ${mode === 'manual' ? `<button type="button" class="conv-sk-toggle px-3 py-1 rounded-lg border text-[11.5px] font-semibold shrink-0 transition-colors ${on ? 'bg-primary text-[#070709] border-primary' : 'bg-surface-container hover:bg-surface-container-high border-outline-variant/60 text-on-surface-variant'}">${on ? 'Ativa ✓' : 'Ativar'}</button>` : `<span class="text-[11px] text-outline shrink-0">${on ? 'Selecionada' : 'Em espera'}</span>`}
            `;
            row.querySelector('.conv-sk-toggle')?.addEventListener('click', () => toggleSkillInActiveConv(sk.id));
            convList.appendChild(row);
          });
        }
      }

      if (libList) {
        if (!skills.length) {
          libList.innerHTML = '<div class="py-6 text-center text-[12px] text-outline">Nenhuma skill salva em SKILL.md ainda.</div>';
        } else {
          libList.innerHTML = '';
          skills.forEach((sk) => {
            const row = document.createElement('div');
            row.className = 'p-3 rounded-xl bg-surface-container-low border border-outline-variant/60 flex items-start justify-between gap-3';
            row.innerHTML = `
              <div class="min-w-0 flex-1">
                <div class="flex items-center gap-1.5 flex-wrap">
                  <span class="px-1.5 py-0.2 rounded ${sk.scope === 'project' ? 'bg-tertiary/15 text-tertiary' : 'bg-secondary/15 text-secondary'} font-mono text-[10px]">${escHtml(sk.scope)}</span>
                  <span class="text-[12.5px] font-semibold text-on-surface">${escHtml(sk.name)}</span>
                  ${sk.trigger ? `<span class="font-mono text-[11px] text-primary">${escHtml(sk.trigger)}</span>` : ''}
                </div>
                ${sk.description ? `<div class="text-[11px] text-on-surface-variant mt-0.5">${escHtml(sk.description)}</div>` : ''}
                <div class="font-mono text-[10px] text-outline truncate mt-1">${escHtml(sk.source_path || '')}</div>
              </div>
              <div class="flex items-center gap-1 shrink-0">
                <button type="button" class="lib-sk-edit px-2 py-1 rounded bg-surface-container hover:text-primary text-[11px]">Editar</button>
                <button type="button" class="lib-sk-del px-2 py-1 rounded bg-surface-container hover:text-error text-[11px]">Excluir</button>
              </div>
            `;
            row.querySelector('.lib-sk-edit').addEventListener('click', () => {
              editingSkillId = sk.id;
              document.getElementById('sk-cancel-edit')?.classList.remove('hidden');
              document.getElementById('sk-name').value = sk.name || '';
              document.getElementById('sk-trigger').value = sk.trigger || '';
              document.getElementById('sk-scope').value = sk.scope === 'project' ? 'project' : 'global';
              document.getElementById('sk-desc').value = sk.description || '';
              document.getElementById('sk-content').value = sk.content || '';
              document.getElementById('sk-name').focus();
            });
            row.querySelector('.lib-sk-del').addEventListener('click', async () => {
              const qs = new URLSearchParams({ scope: sk.scope || 'global' });
              if (agentCwd) qs.set('cwd', agentCwd);
              await fetch(`/api/studio/skills/${encodeURIComponent(sk.id)}?` + qs.toString(), { method: 'DELETE' });
              await window.loadAllSkills(agentCwd);
              showToast('Skill removida.');
            });
            libList.appendChild(row);
          });
        }
      }

      if (tplList) {
        tplList.innerHTML = '';
        (studioSkillTemplates || []).forEach((tpl) => {
          const installed = skills.some(s => s.id === tpl.id);
          const card = document.createElement('div');
          card.className = 'p-3 rounded-xl bg-surface-container-low border border-outline-variant/65 flex flex-col justify-between gap-2.5';
          card.innerHTML = `
            <div>
              <div class="flex items-center justify-between gap-2">
                <span class="text-[12.5px] font-semibold text-on-surface">${escHtml(tpl.name)}</span>
                <span class="px-1.5 py-0.2 rounded bg-surface-container-high font-mono text-[10px] text-primary">${escHtml(tpl.trigger)}</span>
              </div>
              <p class="text-[11.5px] text-on-surface-variant mt-1 leading-relaxed">${escHtml(tpl.description)}</p>
            </div>
            <div class="flex items-center justify-between gap-1.5 pt-2 border-t border-outline-variant/40">
              <span class="text-[10.5px] font-mono text-outline">${escHtml(tpl.category)}</span>
              <div class="flex items-center gap-1">
                <button type="button" class="tpl-inst-global px-2 py-1 rounded-lg bg-primary/15 hover:bg-primary/25 border border-primary/40 text-primary text-[11px] font-semibold">${installed ? 'Reinstalar Global' : 'Instalar Global'}</button>
                ${agentCwd ? `<button type="button" class="tpl-inst-proj px-2 py-1 rounded-lg bg-tertiary/15 hover:bg-tertiary/25 border border-tertiary/40 text-tertiary text-[11px] font-semibold">No Projeto</button>` : ''}
              </div>
            </div>
          `;
          const installTpl = async (scope) => {
            const res = await fetch('/api/studio/skills', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                id: tpl.id,
                name: tpl.name,
                description: tpl.description,
                trigger: tpl.trigger,
                content: tpl.content,
                scope,
                cwd: agentCwd || null,
              }),
            });
            if (res.ok) {
              await window.loadAllSkills(agentCwd);
              showToast(`Skill "${tpl.name}" instalada (${scope})!`);
            } else {
              const d = await res.json().catch(() => ({}));
              showToast(d.error || 'Erro ao instalar skill');
            }
          };
          card.querySelector('.tpl-inst-global').addEventListener('click', () => installTpl('global'));
          card.querySelector('.tpl-inst-proj')?.addEventListener('click', () => installTpl('project'));
          tplList.appendChild(card);
        });
      }
    }

    function switchSkillsTab(tab = 'conversation') {
      activeSkillsTab = tab;
      document.getElementById('skills-view-conversation')?.classList.toggle('hidden', tab !== 'conversation');
      document.getElementById('skills-view-library')?.classList.toggle('hidden', tab !== 'library');
      document.getElementById('skills-view-templates')?.classList.toggle('hidden', tab !== 'templates');
      document.querySelectorAll('.skilltab-btn').forEach((btn) => {
        const on = btn.dataset.skilltab === tab;
        btn.classList.toggle('bg-primary/20', on);
        btn.classList.toggle('text-primary', on);
        btn.classList.toggle('border-primary/40', on);
        btn.classList.toggle('bg-surface-container-low', !on);
        btn.classList.toggle('border-outline-variant/50', !on);
        btn.classList.toggle('text-on-surface-variant', !on);
      });
      renderSkillsModalContent();
    }

    window.openSkillsModal = async function (tab = 'conversation') {
      skillsModal?.classList.remove('hidden');
      await Promise.all([window.loadAllSkills(agentCwd), refreshRouterSettings()]);
      switchSkillsTab(tab);
    };

    document.querySelectorAll('.skilltab-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchSkillsTab(btn.dataset.skilltab));
    });
    document.getElementById('open-skills-btn')?.addEventListener('click', () => window.openSkillsModal('conversation'));
    document.getElementById('composer-skills-btn')?.addEventListener('click', () => window.openSkillsModal('conversation'));
    document.getElementById('close-skills-modal')?.addEventListener('click', () => skillsModal?.classList.add('hidden'));
    skillsModal?.addEventListener('click', (e) => { if (e.target === skillsModal) skillsModal.classList.add('hidden'); });

    document.getElementById('skill-save-form')?.addEventListener('submit', async (e) => {
      e.preventDefault();
      const name = document.getElementById('sk-name').value.trim();
      const trigger = document.getElementById('sk-trigger').value.trim();
      const scope = document.getElementById('sk-scope').value;
      const description = document.getElementById('sk-desc').value.trim();
      const content = document.getElementById('sk-content').value.trim();
      if (!name || !content) { showToast('Informe nome e instruções da skill.'); return; }
      const res = await fetch('/api/studio/skills', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: editingSkillId, name, description, trigger, content, scope, cwd: agentCwd || null }),
      });
      const d = await res.json().catch(() => ({}));
      if (!res.ok) {
        showToast(d.error || 'Erro ao salvar SKILL.md');
        return;
      }
      resetSkillEditor();
      await window.loadAllSkills(agentCwd);
      showToast('SKILL.md salvo!');
    });

    // Inicializa lista de workspaces + skills + projeto ativo no carregamento
    fetch('/api/studio/workspaces').then(r => r.ok ? r.json() : null).then(d => {
      if (d && Array.isArray(d.workspaces)) cachedWorkspaces = d.workspaces;
      window.refreshProjectsUi();
    }).catch(() => { window.refreshProjectsUi(); });
    window.loadAllSkills(agentCwd);

    // ---------- 7. Guia Interativo do TensX Studio (/guia) ----------
    const guideModal = document.getElementById('guide-modal');
    const guideContent = document.getElementById('guide-content');
    const guideSearchInput = document.getElementById('guide-search-input');
    let activeGuideTab = 'overview';

    const TENSX_GUIDE_SECTIONS = {
      overview: {
        label: 'Como Funciona',
        cards: [
          {
            icon: 'architecture',
            tone: 'primary',
            title: 'Arquitetura em 3 Camadas (100% Local e Privada)',
            badge: 'Núcleo',
            summary: 'Formato .tensx sem perdas + Motor Rust/CUDA + TensX Studio em um único binário.',
            bullets: [
              'Formato .tensx (BF16 Lossless): compacta checkpoints HuggingFace (.safetensors) com reversibilidade bit a bit e validação SHA-256.',
              'Motor Nativo Rust + CUDA: serve APIs compatíveis com OpenAI (/v1) e Ollama (/api) com MTP (spec-k) e baixa latência.',
              'TensX Studio: interface web + PWA com persistência SQLite WAL (studio.db e context_cache.db) totalmente sob seu controle.',
            ],
          },
          {
            icon: 'memory',
            tone: 'secondary',
            title: 'Como o Modelo Pensa & O que Significa o Selo "RAM"',
            badge: 'Performance',
            summary: 'Entenda por que o orquestrador dá internet/data ao modelo e como o Prefix Cache acelera as respostas.',
            bullets: [
              'Modelo offline × Orquestrador: modelos na GPU apenas processam texto; quem busca na internet, lê data/hora, abre pastas e roda comandos é o TensX Studio.',
              'Selo RAM na barra lateral: indica as 4 conversas mais recentes em cache LRU de Prefix Cache em RAM — ao voltar para elas, o histórico não precisa ser reprocessado do zero.',
              'Prompt estático no topo: Persona, Regras e Skills ficam fixos em messages[0] para manter até 100% do Prefix Cache válido.',
            ],
          },
          {
            icon: 'rocket_launch',
            tone: 'tertiary',
            title: 'Primeiros Passos em 4 Etapas',
            badge: 'Comece Aqui',
            bullets: [
              '1. Baixe ou selecione um modelo .tensx em Modelos no menu esquerdo (ou pelo seletor no topo).',
              '2. Escolha uma pasta de trabalho em Projetos (ícone de pasta) para sincronizar código, terminal e skills do repositório.',
              '3. Use o modo Chat para perguntas rápidas. Em Ferramentas, acesse anexos e ative Pesquisa web quando necessário.',
              '4. Troque para Agente no cabeçalho quando quiser que o TensX edite arquivos, rode testes e controle o navegador Chrome CDP.',
            ],
            actions: [
              { label: 'Abrir Projetos', action: 'projects' },
              { label: 'Gerenciar Skills', action: 'skills' },
            ],
          },
        ],
      },
      chat: {
        label: 'Chat & Web',
        cards: [
          {
            icon: 'language',
            tone: 'primary',
            title: 'Acesso à Internet em Tempo Real (Botão Web & /web)',
            badge: 'Tempo Real',
            summary: 'O Chat consulta a web em Rust puro, extrai páginas e cita fontes automaticamente.',
            bullets: [
              'Cadeia multi-provedor: SearXNG (TENSX_SEARCH_URL) → Brave API → Tavily API → Bing RSS (padrão sem chave) → Wikipedia → DuckDuckGo.',
              'Leitura automática de links: cole qualquer URL http(s):// na mensagem para o Studio extrair o conteúdo antes de enviar ao modelo.',
              'Data/hora local: injetada automaticamente no último turno para perguntas sobre hoje, prazos ou horários sem gastar busca web.',
              'Bloco Fontes Web: aparece recolhível acima da resposta com links clicáveis para conferência.',
            ],
          },
          {
            icon: 'forum',
            tone: 'secondary',
            title: 'Edição, Ramificação (Fork), Fila & Steer ao Vivo',
            badge: 'Produtividade',
            bullets: [
              'Editar e Reenviar: passe o mouse sobre uma mensagem sua, clique em Editar, ajuste o texto e reexecute a partir dali.',
              'Ramificar (Fork): crie uma cópia paralela da conversa a partir de qualquer mensagem preservando Persona e Skills.',
              'Fila + Redirecionar (Steer): envie mensagens enquanto a IA gera; você pode deixá-las na fila ou clicar em Enviar agora para redirecionar a resposta.',
            ],
          },
          {
            icon: 'auto_awesome',
            tone: 'tertiary',
            title: 'Previews HTML/SVG, KaTeX, Voz, Contexto & Personas',
            badge: 'Recursos Visuais',
            bullets: [
              'Preview Interativo: blocos html, svg e html-widget exibem o botão Visualizar com iframe isolado (sandbox) e modo Expandir.',
              'Fórmulas Matemáticas & Mermaid: renderização nativa de LaTeX/KaTeX ($$...$$, $...$) e diagramas Mermaid.',
              'Voz & Leitura (TTS): use o microfone no compositor para ditar ou clique no alto-falante das respostas para ouvir.',
              'Medidor de Contexto + /compact: barra acima do texto mostra uso da janela e sugere Compactar acima de 70%.',
              'Persona por Conversa: abra Parâmetros (topo direito) para aplicar presets (Engenheiro Rust, Revisor, Tradutor...) só nesta conversa.',
            ],
          },
        ],
      },
      projects: {
        label: 'Projetos & Skills',
        cards: [
          {
            icon: 'folder_special',
            tone: 'secondary',
            title: 'Projetos & Navegador Visual de Pastas (/project)',
            badge: 'Workspace',
            summary: 'Selecione qualquer pasta do computador e todo o TensX Studio passa a operar dentro dela.',
            bullets: [
              'Navegador visual: clique em Global / Pasta no topo da sidebar para navegar pelas pastas reais, criar subpastas (+ Nova) e ver selos Git e Skills.',
              'Sincronização total: ao ativar um projeto, @arquivos no Chat, busca Ctrl+Shift+F, Explorador, Review Git, Terminal PTY, Regras e Agente usam essa raiz.',
              'Modo Global: volte a qualquer momento para trabalhar sem pasta fixa.',
            ],
            actions: [{ label: 'Abrir Seletor de Projetos', action: 'projects' }],
          },
          {
            icon: 'auto_fix_high',
            tone: 'primary',
            title: 'Skills em 3 Níveis Compatíveis com SKILL.md (/skills)',
            badge: 'Antigravity Parity',
            summary: 'Organize instruções especializadas em Global, Projeto ou ativação pontual por Conversa.',
            bullets: [
              '1. Global (~/.config/tensx/skills/<id>/SKILL.md): disponível em todo o TensX Studio.',
              '2. Do Projeto (.tensx/skills/, .agents/skills/, .claude/skills/): descobertas automaticamente ao abrir o projeto e têm prioridade sobre a Global.',
              '3. Da Conversa (Ferramentas → Skills): ative apenas na conversa atual sem gastar contexto nas outras; ou invoque via /trigger.',
              'Templates Prontos: instale skills de Rust, Code Review, SQL/APIs, Tailwind, Debug e Docs em 1 clique.',
            ],
            code: "---\nname: \"Engenheiro Rust\"\ndescription: \"Boas práticas e zero-copy.\"\ntrigger: \"/rust\"\n---\n\n## Diretrizes\n- Evite unwrap() fora de testes e valide com cargo test.",
            actions: [{ label: 'Abrir Skills', action: 'skills' }],
          },
          {
            icon: 'rule',
            tone: 'tertiary',
            title: 'Regras Persistentes (/learn), Memória FTS5 (/remember) & Bundles',
            badge: 'Memória',
            bullets: [
              'Auto-descoberta de regras: AGENTS.md, CLAUDE.md, .cursorrules e .tensx/rules.md no projeto são carregados no prompt do sistema.',
              '/learn <regra> e /remember <fato>: salvam preferências permanentes e fatos fixados no Cache SQLite FTS5.',
              'Bundles JSON: exporte ou importe seu pacote completo (Regras + Skills + Hooks + MCPs) na Central IA.',
            ],
            actions: [{ label: 'Abrir Central IA', action: 'hub' }],
          },
        ],
      },
      agent: {
        label: 'Agente & Painel',
        cards: [
          {
            icon: 'smart_toy',
            tone: 'primary',
            title: 'Modo Agente Local, Permissões & Checkpoints (/undo)',
            badge: 'Autonomia',
            bullets: [
              'Permissões: ask (confirma ações externas/arriscadas), workspace (edita dentro do projeto com Auto-Checkpoint) e full (autônomo total).',
              'Checkpoints & Desfazer (/undo): cada edição de arquivo grava snapshot anterior para reverter em 1 clique.',
              'Artifacts & Perguntas: planos gerados em Artifacts possuem botão Aprovar & Executar e Diff entre versões; perguntas interativas pausam aguardando sua escolha.',
            ],
          },
          {
            icon: 'groups',
            tone: 'secondary',
            title: '/goal, /grill-me & Multi-Agente Swarm (/swarm)',
            badge: 'Orquestração',
            bullets: [
              '/goal <objetivo> --verify "<cmd>": itera automaticamente até o comando de verificação passar.',
              '/grill-me <ideia>: faz uma entrevista curta de múltipla escolha antes de codificar.',
              '/swarm <objetivo>: coordena Planejador → Implementador → Revisor → QA, com suporte a git worktree isolado.',
            ],
          },
          {
            icon: 'dock_to_left',
            tone: 'tertiary',
            title: 'Painel Lateral, MCPs, Hooks & Agendamentos Cron',
            badge: 'Ferramentas',
            bullets: [
              'Painel Lateral: Navegador Interno (Chrome CDP), Terminal PTY real via WebSocket, Explorador/Editor + Ctrl+Shift+F, Review Git hunk a hunk, Artifacts e Workflows.',
              'MCPs & Otimização: adicione servidores MCP na UI e aqueça o pool automaticamente para economizar tokens.',
              'Hooks & Cron: execute hooks (pre_tool, post_tool, pre_commit, on_stop) e agende tarefas recorrentes com expressão Cron de 5 campos.',
            ],
            actions: [
              { label: 'Gerenciar MCPs', action: 'mcps' },
              { label: 'Abrir Central IA', action: 'hub' },
            ],
          },
        ],
      },
      remote: {
        label: 'Remoto, PWA & API',
        cards: [
          {
            icon: 'smartphone',
            tone: 'tertiary',
            title: 'Controle Remoto Mobile, Túnel HTTPS, PWA & Notificações',
            badge: 'Mobilidade',
            bullets: [
              'Pareamento rápido: abra Remoto na barra lateral para gerar token + QR Code via Wi-Fi local, Tailscale ou Túnel Cloudflare.',
              'Sincronização em tempo real: conversas e streaming sincronizam automaticamente entre PC e celular via SSE.',
              'Instalar App (PWA) & Sino: instale o TensX Studio como aplicativo e ative notificações para ser avisado ao fim de tarefas longas.',
            ],
            actions: [{ label: 'Abrir Controle Remoto', action: 'remote' }],
          },
          {
            icon: 'api',
            tone: 'primary',
            title: 'APIs Compatíveis (OpenAI /v1 & Ollama /api) + IDEs',
            badge: 'Integração',
            summary: 'Use o TensX no Cursor, Cline, Continue, Roo Code, Open WebUI ou scripts Python/curl na porta 11434.',
            bullets: [
              'OpenAI Base URL: http://127.0.0.1:11434/v1 · Ollama URL: http://127.0.0.1:11434.',
              'Observabilidade: GET /health (JSON de status, modelos e fila) e GET /metrics (métricas Prometheus).',
              'Variáveis opcionais de busca web: TENSX_SEARCH_URL (SearXNG privado), TENSX_BRAVE_API_KEY e TENSX_TAVILY_API_KEY.',
            ],
            code: "curl http://127.0.0.1:11434/v1/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -d '{\"model\":\"seu-modelo-tensx\",\"temperature\":0.0,\"messages\":[{\"role\":\"user\",\"content\":\"Olá!\"}]}'",
          },
          {
            icon: 'terminal',
            tone: 'secondary',
            title: 'Comandos de Linha de Comando (CLI tensx)',
            badge: 'CLI',
            code: "tensx compile ./modelo-hf ./modelo-tensx   # .safetensors -> .tensx (BF16 lossless)\ntensx verify ./modelo-tensx                # Validação SHA-256 bit a bit\ntensx bench ./modelo-tensx                 # Benchmark TTFT, tok/s e VRAM\ntensx serve --models-dir ./models         # Sobe servidor HTTP + Studio",
          },
        ],
      },
      shortcuts: {
        label: 'Comandos & FAQ',
        cards: [
          {
            icon: 'keyboard_command_key',
            tone: 'primary',
            title: 'Comandos Nativos (/) & Atalhos de Teclado',
            badge: 'Referência',
            bullets: [
              'Ctrl+K · Ctrl+Shift+F · Esc: Busca rápida global · Busca no código do projeto · Fechar modais.',
              '/guia · /project · /skills · /web [consulta]: Abre Guia · Projetos · Skills · Força busca na web.',
              '/compact [foco] · /agent · /mode <ask|workspace|full> · /export [md|json] · /clear.',
              '/goal <obj> --verify "<cmd>" · /grill-me <ideia> · /plan <tarefa> · /swarm <obj>.',
              '/browser · /terminal · /files · /artifacts · /review · /review-ui · /workflows · /hooks · /schedule · /mcps · /cache · /remote · /undo.',
            ],
          },
          {
            icon: 'quiz',
            tone: 'secondary',
            title: 'Boas Práticas & Dúvidas Frequentes (FAQ)',
            badge: 'Dicas',
            bullets: [
              'Qual temperatura usar? Use 0.0 para código, ferramentas do Agente e velocidade máxima (MTP); use 0.6–0.8 para escrita criativa.',
              'Por que aparece "Nenhum modelo encontrado"? Baixe um modelo em Modelos na barra lateral ou aponte --models-dir para sua pasta de pacotes .tensx.',
              'Como manter respostas rápidas? Evite alterar Persona/Regras globais no meio de conversas longas para não invalidar o Prefix Cache VRAM/RAM.',
              'Como ter busca web 100% privada? Suba um container SearXNG local e defina TENSX_SEARCH_URL=http://127.0.0.1:8888.',
            ],
          },
        ],
      },
    };

    function runGuideQuickAction(action) {
      if (!action) return;
      guideModal?.classList.add('hidden');
      if (action === 'projects' && typeof window.openProjectsModal === 'function') window.openProjectsModal();
      else if (action === 'skills' && typeof window.openSkillsModal === 'function') window.openSkillsModal('conversation');
      else if (action === 'mcps' && typeof openMcpsModal === 'function') openMcpsModal('installed');
      else if (action === 'hub' && typeof openHubModal === 'function') openHubModal('cache');
      else if (action === 'remote' && typeof openRemoteModal === 'function') openRemoteModal();
    }

    function renderGuideCardsList(cards, showSectionBadge) {
      if (!cards.length) {
        return '<div class="py-10 text-center text-[12.5px] text-outline">Nenhum tópico encontrado para essa busca no guia.</div>';
      }
      return cards.map((card) => {
        const toneColor = card.tone === 'secondary'
          ? 'text-secondary border-secondary/30 bg-secondary/10'
          : (card.tone === 'tertiary'
            ? 'text-tertiary border-tertiary/30 bg-tertiary/10'
            : 'text-primary border-primary/30 bg-primary/10');
        const bulletsHtml = Array.isArray(card.bullets) && card.bullets.length
          ? `<ul class="flex flex-col gap-1.5 text-[12.5px] text-on-surface-variant leading-relaxed">${card.bullets.map(b => `<li class="flex items-start gap-2"><span class="text-primary mt-0.5 shrink-0">•</span><span>${escHtml(b)}</span></li>`).join('')}</ul>`
          : '';
        const codeHtml = card.code
          ? `<div class="rounded-xl bg-surface-container-lowest border border-outline-variant/70 overflow-hidden mt-1">
               <div class="flex items-center justify-between px-3 py-1 bg-surface-container-low border-b border-outline-variant/50 text-[10.5px] font-mono text-outline">
                 <span>Exemplo</span>
                 <button type="button" class="guide-copy-code px-2 py-0.5 rounded hover:bg-surface-container-high hover:text-on-surface transition-colors" data-copy="${encodeURIComponent(card.code)}">Copiar</button>
               </div>
               <pre class="p-3 overflow-x-auto font-mono text-[11.5px] text-on-surface leading-relaxed">${escHtml(card.code)}</pre>
             </div>`
          : '';
        const actionsHtml = Array.isArray(card.actions) && card.actions.length
          ? `<div class="flex flex-wrap gap-1.5 pt-1">${card.actions.map(a => `<button type="button" data-guide-action="${escHtml(a.action)}" class="px-2.5 py-1 rounded-lg bg-surface-container hover:bg-surface-container-high border border-outline-variant/70 hover:border-primary/45 text-[11.5px] font-medium text-on-surface hover:text-primary transition-colors">${escHtml(a.label)}</button>`).join('')}</div>`
          : '';
        return `
          <div class="p-4 rounded-xl bg-surface-container-low border border-outline-variant/65 flex flex-col gap-2.5">
            <div class="flex items-start justify-between gap-2">
              <div class="flex items-center gap-2.5 min-w-0">
                <div class="w-8 h-8 rounded-lg border flex items-center justify-center shrink-0 ${toneColor}">
                  <span class="material-symbols-outlined text-[18px]">${escHtml(card.icon || 'menu_book')}</span>
                </div>
                <div class="min-w-0">
                  <h3 class="text-[13.5px] sm:text-[14px] font-semibold text-on-surface leading-snug">${escHtml(card.title)}</h3>
                  ${card.summary ? `<p class="text-[11.5px] text-outline mt-0.5">${escHtml(card.summary)}</p>` : ''}
                </div>
              </div>
              <div class="flex items-center gap-1 shrink-0">
                ${showSectionBadge && card._sectionLabel ? `<span class="px-2 py-0.5 rounded-md bg-surface-container-high text-outline font-mono text-[10px]">${escHtml(card._sectionLabel)}</span>` : ''}
                ${card.badge ? `<span class="px-2 py-0.5 rounded-md border font-mono text-[10px] ${toneColor}">${escHtml(card.badge)}</span>` : ''}
              </div>
            </div>
            ${bulletsHtml}
            ${codeHtml}
            ${actionsHtml}
          </div>
        `;
      }).join('');
    }

    function renderGuideContent() {
      if (!guideContent) return;
      const q = (guideSearchInput?.value || '').trim().toLowerCase();
      if (q) {
        const matches = [];
        Object.values(TENSX_GUIDE_SECTIONS).forEach((sec) => {
          sec.cards.forEach((c) => {
            const hay = `${sec.label} ${c.title} ${c.summary || ''} ${(c.bullets || []).join(' ')} ${c.code || ''}`.toLowerCase();
            if (hay.includes(q)) {
              matches.push({ ...c, _sectionLabel: sec.label });
            }
          });
        });
        guideContent.innerHTML = renderGuideCardsList(matches, true);
      } else {
        const sec = TENSX_GUIDE_SECTIONS[activeGuideTab] || TENSX_GUIDE_SECTIONS.overview;
        guideContent.innerHTML = renderGuideCardsList(sec.cards, false);
      }
      guideContent.scrollTop = 0;
    }

    function switchGuideTab(tab = 'overview') {
      activeGuideTab = TENSX_GUIDE_SECTIONS[tab] ? tab : 'overview';
      document.querySelectorAll('.guidetab-btn').forEach((btn) => {
        const on = btn.dataset.guidetab === activeGuideTab;
        btn.classList.toggle('bg-primary/20', on);
        btn.classList.toggle('text-primary', on);
        btn.classList.toggle('border-primary/40', on);
        btn.classList.toggle('bg-surface-container-low', !on);
        btn.classList.toggle('border-outline-variant/50', !on);
        btn.classList.toggle('text-on-surface-variant', !on);
      });
      renderGuideContent();
    }

    window.openGuideModal = function (tab = 'overview', searchTerm = '') {
      if (!guideModal) return;
      guideModal.classList.remove('hidden');
      if (guideSearchInput) guideSearchInput.value = searchTerm || '';
      switchGuideTab(tab || 'overview');
    };

    document.getElementById('open-guide-btn')?.addEventListener('click', () => window.openGuideModal('overview'));
    document.getElementById('header-guide-btn')?.addEventListener('click', () => window.openGuideModal('overview'));
    document.getElementById('close-guide-modal')?.addEventListener('click', () => guideModal?.classList.add('hidden'));
    document.getElementById('guide-footer-close-btn')?.addEventListener('click', () => guideModal?.classList.add('hidden'));
    guideModal?.addEventListener('click', (e) => {
      if (e.target === guideModal) {
        guideModal.classList.add('hidden');
        return;
      }
      const actBtn = e.target.closest('[data-guide-action]');
      if (actBtn) {
        runGuideQuickAction(actBtn.dataset.guideAction);
        return;
      }
      const copyBtn = e.target.closest('.guide-copy-code');
      if (copyBtn) {
        navigator.clipboard?.writeText(decodeURIComponent(copyBtn.dataset.copy || ''));
        copyBtn.textContent = 'Copiado!';
        setTimeout(() => { copyBtn.textContent = 'Copiar'; }, 1400);
      }
    });
    document.querySelectorAll('.guidetab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (guideSearchInput) guideSearchInput.value = '';
        switchGuideTab(btn.dataset.guidetab);
      });
    });
    guideSearchInput?.addEventListener('input', renderGuideContent);



