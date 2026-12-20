    // ---------- 3. Comandos Nativos (/) + @arquivo Mentions + Voz ----------
    const slashPalette = document.getElementById('slash-palette');
    const slashPaletteList = document.getElementById('slash-palette-list');
    const mentionPalette = document.getElementById('mention-palette');
    const mentionPaletteList = document.getElementById('mention-palette-list');
    const mentionChipsBar = document.getElementById('mention-chips-bar');
    const composerSlashBtn = document.getElementById('composer-slash-btn');
    const voiceBtn = document.getElementById('voice-btn');

    let attachedMentions = [];
    let customSlashSkills = [];

    const BUILTIN_SLASH_CMDS = [
      { cmd: '/guia', hint: '[tema]', desc: 'Abre o Guia completo: como o TensX funciona e como usar' },
      { cmd: '/skills', hint: '', desc: 'Abre o Gerenciador de Skills (Conversa, Projeto e Global)' },
      { cmd: '/project', hint: '', desc: 'Abre o Seletor de Projetos e Pastas do PC' },
      { cmd: '/web', hint: '[consulta]', desc: 'Pesquisa imediatamente na internet no Chat (ou alterna Web)' },
      { cmd: '/compact', hint: '[foco opcional]', desc: 'Compacta o contexto (cria o foco automaticamente se vazio)' },
      { cmd: '/goal', hint: '<objetivo>', desc: 'Modo Autônomo estendido com verificação (--verify <cmd>)' },
      { cmd: '/grill-me', hint: '<ideia>', desc: 'Entrevista interativa para alinhar requisitos antes de codar' },
      { cmd: '/browser', hint: '[url]', desc: 'Abre o Navegador Interno ao vivo (e navega para a URL)' },
      { cmd: '/swarm', hint: '<objetivo>', desc: 'Aciona equipe Multi-Agente (Planejador → Implementador → Revisor)' },
      { cmd: '/plan', hint: '<tarefa>', desc: 'Gera um plano estruturado (ou Artifact aprovável) antes de editar' },
      { cmd: '/artifacts', hint: '', desc: 'Abre a aba de Artifacts versionados (planos, specs, diffs)' },
      { cmd: '/review-ui', hint: '', desc: 'Abre o painel visual de Review Git (hunk a hunk)' },
      { cmd: '/workflows', hint: '', desc: 'Abre os Workflows multi-etapas reutilizáveis' },
      { cmd: '/hooks', hint: '', desc: 'Abre a aba Hooks de ciclo de vida na Central IA' },
      { cmd: '/export', hint: '[md|json]', desc: 'Exporta a conversa atual em Markdown ou JSON' },
      { cmd: '/review', hint: '', desc: 'Analisa git status + git diff do workspace e sugere melhorias' },
      { cmd: '/learn', hint: '<regra>', desc: 'Salva uma regra persistente aplicada em futuras conversas' },
      { cmd: '/remember', hint: '<fato>', desc: 'Fixa um fato permanente no Cache Inteligente FTS5' },
      { cmd: '/undo', hint: '', desc: 'Abre Checkpoints para desfazer edições de arquivos em 1 clique' },
      { cmd: '/terminal', hint: '[cmd]', desc: 'Abre o Terminal Integrado (e executa o comando se informado)' },
      { cmd: '/files', hint: '', desc: 'Abre o Explorador de Arquivos do workspace' },
      { cmd: '/remote', hint: '', desc: 'Abre o Controle Remoto Mobile (QR Code)' },
      { cmd: '/schedule', hint: '', desc: 'Gerencia Automações Agendadas locais' },
      { cmd: '/cache', hint: '', desc: 'Abre o painel do Cache Inteligente FTS5' },
      { cmd: '/mcps', hint: '', desc: 'Abre o Gerenciador Visual de MCPs' },
      { cmd: '/agent', hint: '', desc: 'Liga/desliga o Modo Agente Local' },
      { cmd: '/mode', hint: 'ask|workspace|full', desc: 'Altera o nível de permissão do agente' },
      { cmd: '/clear', hint: '', desc: 'Limpa a conversa atual' },
    ];

    function hideComposerPalettes() {
      slashPalette.classList.add('hidden');
      mentionPalette.classList.add('hidden');
    }

    function renderMentionChips() {
      if (!attachedMentions.length) {
        mentionChipsBar.classList.add('hidden');
        mentionChipsBar.classList.remove('flex');
        mentionChipsBar.innerHTML = '';
        return;
      }
      mentionChipsBar.classList.remove('hidden');
      mentionChipsBar.classList.add('flex');
      mentionChipsBar.innerHTML = '';
      attachedMentions.forEach((m, idx) => {
        const chip = document.createElement('span');
        chip.className = 'inline-flex items-center gap-1.5 px-2 py-0.5 rounded-lg bg-secondary/15 border border-secondary/35 text-secondary font-mono text-[11px]';
        const kb = m.content ? ` · ${fmtBytes(m.content.length)}` : '';
        chip.innerHTML = `<span>@${escHtml(m.path)}${escHtml(kb)}</span><button type="button" class="hover:text-error" title="Remover">×</button>`;
        chip.querySelector('button').addEventListener('click', () => {
          attachedMentions.splice(idx, 1);
          renderMentionChips();
        });
        mentionChipsBar.appendChild(chip);
      });
    }

    function addMentionChip(path, content) {
      if (!attachedMentions.some(m => m.path === path)) {
        attachedMentions.push({ path, content });
        renderMentionChips();
      }
    }

    let mentionSearchSeq = 0;
    async function openMentionPalette(q = '') {
      const seq = ++mentionSearchSeq;
      try {
        const qs = new URLSearchParams({ q, limit: '12' });
        if (agentCwd) qs.set('cwd', agentCwd);
        const res = await fetch('/api/studio/files/search?' + qs.toString());
        if (!res.ok || seq !== mentionSearchSeq) return;
        const data = await res.json();
        const files = data.files || [];
        const qLower = (q || '').toLowerCase();
        const convMatches = (typeof conversations !== 'undefined' ? conversations : [])
          .filter(c => c && c.id !== activeConvId && (!qLower || 'conversa'.includes(qLower) || (c.title || '').toLowerCase().includes(qLower)))
          .slice(0, 5);
        if (!files.length && !convMatches.length) { mentionPalette.classList.add('hidden'); return; }
        mentionPaletteList.innerHTML = '';
        files.forEach(f => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'w-full text-left px-2.5 py-1.5 rounded-lg hover:bg-surface-container-high flex items-center justify-between gap-2 text-[11.5px]';
          btn.innerHTML = `<span class="font-mono text-secondary truncate">${f.is_dir ? '📁 ' : '📄 '}${escHtml(f.path)}</span><span class="text-[10px] font-mono text-outline shrink-0">${f.is_dir ? 'pasta' : fmtBytes(f.size_bytes)}</span>`;
          btn.addEventListener('click', async () => {
            mentionPalette.classList.add('hidden');
            promptInput.value = promptInput.value.replace(/(?:^|\s)@([^\s@]*)$/, ' ').trimStart();
            try {
              const r = await fetch('/api/studio/files/read', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ path: f.path, cwd: agentCwd || undefined, max_chars: 6000 }),
              });
              if (r.ok) {
                const sn = await r.json();
                addMentionChip(f.path, sn.content || '');
                if (sn.truncated) {
                  showToast(`${f.path} anexado (trecho inicial de ~6 KB para prefill rápido).`);
                }
              } else {
                showToast(`Não foi possível ler ${f.path}`);
              }
            } catch {
              showToast(`Falha de rede ao ler ${f.path}`);
            }
            promptInput.focus();
          });
          mentionPaletteList.appendChild(btn);
        });
        convMatches.forEach(c => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'w-full text-left px-2.5 py-1.5 rounded-lg hover:bg-surface-container-high flex items-center justify-between gap-2 text-[11.5px]';
          btn.innerHTML = `<span class="font-mono text-primary truncate">💬 conversa:${escHtml(c.title || 'Sem título')}</span><span class="text-[10px] font-mono text-outline shrink-0">conversa</span>`;
          btn.addEventListener('click', async () => {
            mentionPalette.classList.add('hidden');
            promptInput.value = promptInput.value.replace(/(?:^|\s)@([^\s@]*)$/, ' ').trimStart();
            try {
              const detail = typeof fetchConversationDetail === 'function' ? await fetchConversationDetail(c.id) : null;
              const msgs = (detail && detail.messages ? detail.messages : []).slice(-8);
              const excerpt = msgs.map(m => `[${m.role}]: ${(m.content || '').slice(0, 600)}`).join('\n\n') || '(conversa vazia)';
              addMentionChip(`conversa:${(c.title || c.id).slice(0, 32)}`, excerpt);
            } catch {
              showToast('Não foi possível ler a conversa referenciada.');
            }
            promptInput.focus();
          });
          mentionPaletteList.appendChild(btn);
        });
        mentionPalette.classList.remove('hidden');
      } catch {}
    }

    function showSlashPalette(filter) {
      const q = (filter || '').toLowerCase();
      const all = [...BUILTIN_SLASH_CMDS, ...customSlashSkills.map(s => ({ cmd: s.trigger, hint: '', desc: `Skill: ${s.name}` }))];
      const matches = all.filter(c => c.cmd.toLowerCase().includes(q) || c.desc.toLowerCase().includes(q));
      if (!matches.length) { slashPalette.classList.add('hidden'); return; }
      slashPaletteList.innerHTML = '';
      matches.slice(0, 12).forEach(c => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'w-full text-left px-2.5 py-1.5 rounded-lg hover:bg-surface-container-high flex items-center justify-between gap-3 text-[12px]';
        btn.innerHTML = `<span class="font-mono text-primary font-semibold">${escHtml(c.cmd)} <span class="text-outline font-normal">${escHtml(c.hint)}</span></span><span class="text-[11px] text-on-surface-variant truncate">${escHtml(c.desc)}</span>`;
        btn.addEventListener('click', () => {
          promptInput.value = c.hint ? `${c.cmd} ` : c.cmd;
          slashPalette.classList.add('hidden');
          promptInput.focus();
          if (!c.hint) composerForm.requestSubmit();
        });
        slashPaletteList.appendChild(btn);
      });
      slashPalette.classList.remove('hidden');
    }

    let mentionSearchTimer = null;
    promptInput.addEventListener('input', () => {
      const v = promptInput.value;
      if (v.startsWith('/') && !v.includes('\n')) {
        mentionPalette.classList.add('hidden');
        showSlashPalette(v.split(' ')[0]);
        return;
      }
      slashPalette.classList.add('hidden');
      const m = v.match(/(?:^|\s)@([^\s@]*)$/);
      if (m) {
        const q = m[1];
        clearTimeout(mentionSearchTimer);
        mentionSearchTimer = setTimeout(() => openMentionPalette(q), 110);
      } else {
        mentionPalette.classList.add('hidden');
      }
    });

    composerSlashBtn.addEventListener('click', () => {
      if (slashPalette.classList.contains('hidden')) {
        if (!promptInput.value.startsWith('/')) promptInput.value = '/';
        showSlashPalette('/');
        promptInput.focus();
      } else {
        slashPalette.classList.add('hidden');
      }
    });

    let compactInFlight = false;

    async function tryHandleSlashCommand(raw) {
      const parts = raw.trim().split(/\s+/);
      const cmd = parts[0].toLowerCase();
      const arg = raw.trim().slice(cmd.length).trim();

      if (cmd === '/guia' || cmd === '/help') {
        if (typeof window.openGuideModal === 'function') window.openGuideModal('overview', arg);
        return true;
      }
      if (cmd === '/skills') {
        if (typeof window.openSkillsModal === 'function') window.openSkillsModal('conversation');
        return true;
      }
      if (cmd === '/project' || cmd === '/projects') {
        if (typeof window.openProjectsModal === 'function') window.openProjectsModal();
        return true;
      }
      if (cmd === '/web') {
        if (!arg) {
          if (typeof setWebSearch === 'function') setWebSearch(!webSearchEnabled, true);
          return true;
        }
        if (!webSearchEnabled && typeof setWebSearch === 'function') setWebSearch(true, true);
        window._forceWebNextSend = true;
        promptInput.value = arg;
        return false;
      }
      if (cmd === '/compact') {
        const conv = getActiveConv();
        if (!conv || !conv.messages || conv.messages.length < 2) { showToast('Envie pelo menos 2 mensagens antes de usar /compact.'); return true; }
        if (isConvGenerating(conv.id)) { showToast('Aguarde a resposta atual terminar ou clique Parar antes de compactar.'); return true; }
        if (compactInFlight) { showToast('Compactação já está em andamento...'); return true; }
        compactInFlight = true;
        if (compactBtn) {
          compactBtn.disabled = true;
          compactBtn.classList.add('opacity-60', 'pointer-events-none');
        }
        showToast(arg ? `Compactando contexto (foco: ${arg})...` : 'Analisando contexto para criar foco automático e compactar...');
        try {
          const res = await fetch('/api/studio/cache/compact', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              conversation_id: conv.id,
              messages: conv.messages.map(m => ({ role: m.role, content: m.content || '' })),
              focus: arg || undefined,
              model: selectedModel || undefined,
              stream: true,
            }),
          });
          if (!res.ok) {
            const rawErr = await res.text().catch(() => '');
            let errMsg = '';
            try {
              const parsed = JSON.parse(rawErr);
              if (typeof parsed.error === 'string') errMsg = parsed.error;
              else if (parsed.error && typeof parsed.error.message === 'string') errMsg = parsed.error.message;
              else if (typeof parsed.message === 'string') errMsg = parsed.message;
            } catch {}
            if (!errMsg) {
              if (res.status === 502 || res.status === 503) errMsg = 'Servidor TensX temporariamente indisponível ou reiniciando. Tente novamente em alguns segundos.';
              else if (res.status === 504 || res.status === 524) errMsg = 'Tempo limite atingido na compactação. Tente novamente.';
              else errMsg = `HTTP ${res.status}`;
            }
            throw new Error(errMsg);
          }

          let data = null;
          const ct = (res.headers.get('content-type') || '').toLowerCase();
          if (ct.includes('ndjson') && res.body) {
            const reader = res.body.getReader();
            const dec = new TextDecoder();
            let buf = '';
            let lastToastAt = Date.now();
            while (true) {
              const { value, done } = await reader.read();
              if (done) break;
              buf += dec.decode(value, { stream: true });
              let nl;
              while ((nl = buf.indexOf('\n')) !== -1) {
                const line = buf.slice(0, nl).trim();
                buf = buf.slice(nl + 1);
                if (!line) continue;
                let ev;
                try { ev = JSON.parse(line); } catch { continue; }
                if (ev.error) throw new Error(typeof ev.error === 'string' ? ev.error : (ev.error.message || 'Erro na compactação'));
                if (ev.done) {
                  data = ev;
                } else if (ev.phase && Date.now() - lastToastAt > 2500) {
                  lastToastAt = Date.now();
                  if (ev.phase === 'prefill' && ev.prefill_total > 0) {
                    const pct = Math.min(99, Math.round((ev.prefill_done / ev.prefill_total) * 100));
                    showToast(`Compactando contexto · lendo histórico (${pct}%)...`);
                  } else if (ev.phase === 'generating') {
                    showToast(`Compactando contexto · gerando resumo (${ev.tokens || 0} tok)...`);
                  }
                }
              }
            }
            const tail = buf.trim();
            if (!data && tail) {
              try {
                const ev = JSON.parse(tail);
                if (ev.error) throw new Error(typeof ev.error === 'string' ? ev.error : (ev.error.message || 'Erro na compactação'));
                if (ev.done || ev.summary) data = ev;
              } catch (pe) {
                if (pe instanceof Error && pe.message && !pe.message.startsWith('Unexpected')) throw pe;
              }
            }
          } else {
            const rawBody = await res.text();
            try {
              data = JSON.parse(rawBody);
            } catch {
              throw new Error('Resposta inesperada do servidor ao compactar.');
            }
          }

          if (!data || !data.summary) throw new Error(data?.error || 'Resposta vazia ao compactar o contexto.');
          const focusLabel = data.focus
            ? `\n> **${data.auto_focus ? 'Foco automático' : 'Foco'}:** ${data.focus}\n`
            : '';
          conv.messages = [{
            role: 'assistant',
            content: `### Contexto Compactado (${data.original_messages} msgs → 1 resumo · ~${data.tokens_saved} tokens economizados${data.cache_hit ? ' · Cache Hit Instantâneo' : ''})${focusLabel}\n${data.summary}`,
            thinking: '',
            meta: `Compactação SQLite · ${data.auto_focus ? 'Foco automático' : 'Foco manual'} · ${data.cache_hit ? 'SHA-256 Hit' : 'Novo resumo'}`,
            attachments: [],
          }];
          conv.messageCount = 1;
          conv.updatedAt = Date.now();
          await persistConversation(conv);
          renderSidebar();
          renderActiveConversation();
          showToast(
            data.auto_focus && data.focus
              ? `Compactado (~${data.tokens_saved} tok economizados) · Foco automático: ${data.focus}`
              : `Contexto compactado! ~${data.tokens_saved} tokens economizados.`
          );
        } catch (e) { showToast(`Erro ao compactar: ${e.message}`); }
        finally {
          compactInFlight = false;
          if (compactBtn) {
            compactBtn.disabled = false;
            compactBtn.classList.remove('opacity-60', 'pointer-events-none');
          }
        }
        return true;
      }
      if (cmd === '/browser') {
        openSidePane('browser');
        if (arg) { ibUrlInput.value = arg; navigateInternalBrowser(arg); }
        return true;
      }
      if (cmd === '/terminal') {
        openSidePane('terminal');
        if (arg) startBackgroundCommand(arg);
        return true;
      }
      if (cmd === '/files') { openSidePane('files'); return true; }
      if (cmd === '/swarm') {
        openSidePane('swarm');
        if (arg) startSwarmRun(arg);
        return true;
      }
      if (cmd === '/remote') { openRemoteModal(); return true; }
      if (cmd === '/cache') { openHubModal('cache'); return true; }
      if (cmd === '/undo') { openHubModal('checkpoints'); return true; }
      if (cmd === '/schedule') { openSidePane('schedules'); return true; }
      if (cmd === '/mcps') { openMcpsModal('installed'); return true; }
      if (cmd === '/agent') { setAgentMode(!agentModeEnabled); showToast(`Modo Agente ${agentModeEnabled ? 'ativado' : 'desativado'}.`); return true; }
      if (cmd === '/mode' && ['ask', 'workspace', 'full'].includes(arg.toLowerCase())) {
        agentApprovalSelect.value = arg.toLowerCase();
        agentApprovalSelect.dispatchEvent(new Event('change'));
        setAgentMode(true);
        showToast(`Permissão do Agente alterada para: ${arg.toLowerCase()}`);
        return true;
      }
      if (cmd === '/clear') { clearBtn.click(); return true; }
      if (cmd === '/learn') {
        if (!arg) { openHubModal('rules'); return true; }
        const id = 'rule_' + Date.now().toString(36);
        await fetch('/api/studio/rules', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id, name: arg.slice(0, 40), kind: 'rule', description: 'Criada via /learn', content: arg, enabled: true, trigger: '' }),
        });
        showToast('Regra salva permanentemente! Será aplicada nas próximas respostas.');
        return true;
      }
      if (cmd === '/remember') {
        if (!arg) { openHubModal('cache'); return true; }
        await fetch('/api/studio/cache/memories', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ scope: agentCwd || 'global', kind: 'fact', title: arg.slice(0, 48), content: arg, pinned: true }),
        });
        showToast('Fato fixado permanentemente no Cache Inteligente FTS5!');
        return true;
      }
      if (cmd === '/review') {
        try {
          const qs = agentCwd ? ('?cwd=' + encodeURIComponent(agentCwd)) : '';
          const res = await fetch('/api/studio/git/diff' + qs);
          const d = await res.json();
          if (!d.is_git) { showToast('A pasta atual não é um repositório Git.'); return true; }
          promptInput.value = `Faça uma revisão técnica rigorosa (bugs, segurança, clareza e melhorias) do git diff abaixo:\n\nStatus:\n\`\`\`\n${d.status || '(limpo)'}\n\`\`\`\n\nDiff:\n\`\`\`diff\n${d.diff || '(sem alterações)'}\n\`\`\``;
          return false; // deixa enviar como prompt normal!
        } catch { return true; }
      }
      if (cmd === '/goal') {
        if (!arg) { showToast('Uso: /goal <objetivo> [--verify <comando>]'); return true; }
        let goal = arg;
        let verification_command = null;
        const vMatch = arg.match(/\s--verify\s+(.+)$/);
        if (vMatch) {
          verification_command = vMatch[1].trim();
          goal = arg.slice(0, vMatch.index).trim();
        }
        if (typeof window.runAgentWithOptions === 'function') {
          await window.runAgentWithOptions(goal, { goal_mode: true, verification_command });
          return true;
        }
        return false;
      }
      if (cmd === '/grill-me') {
        if (!arg) { showToast('Uso: /grill-me <sua ideia ou tarefa>'); return true; }
        if (typeof window.runAgentWithOptions === 'function') {
          await window.runAgentWithOptions(arg, { grill_mode: true });
          return true;
        }
        return false;
      }
      if (cmd === '/artifacts') { openSidePane('artifacts'); return true; }
      if (cmd === '/review-ui') { openSidePane('review'); return true; }
      if (cmd === '/workflows') { openSidePane('workflows'); return true; }
      if (cmd === '/hooks') { openHubModal('hooks'); return true; }
      if (cmd === '/export') {
        const fmt = arg.toLowerCase() === 'json' ? 'json' : 'md';
        if (typeof window.exportConversation === 'function') await window.exportConversation(activeConvId, fmt);
        return true;
      }
      if (cmd === '/plan' && arg) {
        if (agentModeEnabled) {
          promptInput.value = `Crie primeiro um plano detalhado como Artifact usando \`create_artifact(title=..., kind="plan", content=..., request_feedback=true)\` e aguarde aprovação antes de alterar arquivos. Tarefa: ${arg}`;
        } else {
          promptInput.value = `Crie um plano técnico passo a passo em checklist Markdown (sem editar arquivos ainda) para: ${arg}`;
        }
        return false;
      }
      // Verifica Skills customizadas salvas em Regras & Skills
      const matchedSkill = customSlashSkills.find(s => s.trigger && s.trigger.toLowerCase() === cmd);
      if (matchedSkill) {
        // A seleção por turno inclui a Skill explicitamente, uma única vez.
        promptInput.value = `${cmd} ${arg}`.trim();
        return false;
      }
      return false;
    }

    // Ditado por Voz (Web Speech API — PC & Celular)
    let speechRec = null;
    let voiceActive = false;
    voiceBtn.addEventListener('click', () => {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) { showToast('Seu navegador não suporta ditado de voz nativo.'); return; }
      if (voiceActive && speechRec) { speechRec.stop(); return; }
      speechRec = new SR();
      speechRec.lang = 'pt-BR';
      speechRec.interimResults = false;
      speechRec.onstart = () => {
        voiceActive = true;
        voiceBtn.classList.add('text-error', 'bg-error/15');
        showToast('Ouvindo... fale sua instrução');
      };
      speechRec.onresult = (ev) => {
        const txt = Array.from(ev.results).map(r => r[0].transcript).join(' ').trim();
        if (txt) {
          promptInput.value = (promptInput.value ? promptInput.value + ' ' : '') + txt;
          autoResizeTextarea();
        }
      };
      speechRec.onerror = () => { voiceActive = false; voiceBtn.classList.remove('text-error', 'bg-error/15'); };
      speechRec.onend = () => { voiceActive = false; voiceBtn.classList.remove('text-error', 'bg-error/15'); };
      speechRec.start();
    });

