    // ---------- Generation & Streaming (Multi-Conversa + Fila/Queue) ----------
    let activeAgentRunId = null;
    let activeAgentStopped = false;

    function stopGeneration(targetConvId = activeConvId) {
      const run = targetConvId ? activeRuns.get(targetConvId) : null;
      if (run) {
        run.stoppedByUser = true;
        if (run.abort) {
          try { run.abort.abort(); } catch {}
          run.abort = null;
        }
        if (run.agentRunId) {
          const rid = run.agentRunId;
          run.agentStopped = true;
          fetch(`/api/studio/agent/stop/${encodeURIComponent(rid)}`, { method: 'POST' }).catch(() => {});
        }
      } else {
        if (activeAbort) {
          try { activeAbort.abort(); } catch {}
          activeAbort = null;
        }
        if (activeAgentRunId) {
          const rid = activeAgentRunId;
          activeAgentStopped = true;
          fetch(`/api/studio/agent/stop/${encodeURIComponent(rid)}`, { method: 'POST' }).catch(() => {});
        }
      }
    }
    stopBtn.addEventListener('click', () => stopGeneration(activeConvId));
    if (compactBtn) {
      compactBtn.addEventListener('click', async () => {
        if (isConvGenerating(activeConvId)) {
          showToast('Aguarde a resposta atual terminar ou clique Parar antes de compactar.');
          return;
        }
        if (typeof tryHandleSlashCommand === 'function') {
          await tryHandleSlashCommand('/compact');
        }
      });
    }
    newChatBtn.addEventListener('click', () => createNewConversation(true));
    clearBtn.addEventListener('click', async () => {
      if (isConvGenerating(activeConvId)) stopGeneration(activeConvId);
      const conv = getActiveConv();
      if (conv) {
        convQueues.set(conv.id, []);
        conv.messages = [];
        conv.messageCount = 0;
        conv.title = 'Nova conversa';
        conv.updatedAt = Date.now();
        await persistConversation(conv);
        renderSidebar();
        renderActiveConversation();
        syncComposerState();
        pollTelemetry();
      }
      clearAttachment();
    });

    async function attachmentUrlToBase64(url) {
      const resp = await fetch(url);
      if (!resp.ok) return null;
      const blob = await resp.blob();
      return await new Promise((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => {
          const res = typeof reader.result === 'string' ? reader.result : '';
          resolve(res.includes(',') ? res.split(',')[1] : res);
        };
        reader.onerror = () => resolve(null);
        reader.readAsDataURL(blob);
      });
    }

    function shouldRunChatWebSearch(text, hasLocalAttachments, forceWeb, isWebEnabled) {
      if (!isWebEnabled) return false;
      if (forceWeb) return true;
      const trimmed = (text || '').trim();
      if (!trimmed) return false;
      if (/https?:\/\//i.test(trimmed)) return true;
      const lower = trimmed.toLowerCase();
      if (/^(oi|ol[aá]|bom dia|boa tarde|boa noite|tudo bem|obrigad[oa]|valeu|ok|beleza|sim|n[aã]o|thanks|hi|hello)[\s!?.]*$/i.test(lower)) {
        return false;
      }
      if (lower.length < 75 && /^(oi\s+)?(quero saber\s+)?(que dia(\s+[eé])?(\s+(hoje|hj))?|qual(\s+[eé])?(\s+a)?\s+data(\s+de)?(\s+(hoje|hj))?|que horas(\s+(s[aã]o|[eé]|tem))?|qual(\s+[eé])?\s+o\s+dia(\s+de)?(\s+(hoje|hj))?|dia de hoje|hora atual)[\s?!.,]*$/i.test(lower)) {
        return false;
      }
      if (hasLocalAttachments && !/(pesquis|busqu|internet|web|site|google|not[ií]cia|hoje|atual|vers[aã]o|cot[aã]|pre[cç]o)/i.test(lower)) {
        return false;
      }
      // Acesso Web permite pesquisar quando o pedido exige informação atual ou fontes externas.
      return /(pesquis|busqu|internet|\bweb\b|\bsite\b|google|not[ií]cia|\bhoje\b|\batual|cot[aã]|pre[cç]o|clima|previs[aã]o|em tempo real|fontes?\b|https?:\/\/)/i.test(lower);
    }

    async function runAssistantTurn(conv, turnOpts = {}) {
      const runAbort = new AbortController();
      const useThink = typeof turnOpts.thinkEnabled === 'boolean' ? turnOpts.thinkEnabled : thinkEnabled;
      const useWeb = typeof turnOpts.webEnabled === 'boolean' ? turnOpts.webEnabled : webSearchEnabled;
      const forceWeb = !!turnOpts.forceWeb;
      const runModel = turnOpts.model || selectedModel;
      const requestThink = runModel === 'auto' ? (turnOpts.autoThinkOverride ?? (useThink ? true : undefined)) : useThink;
      // Capture the request history before adding the streaming assistant placeholder.
      const historyMsgs = conv.messages.slice();
      const lastUserMsg = [...historyMsgs].reverse().find(message => message.role === 'user');

      const assistantMsg = { role: 'assistant', content: '', thinking: '', meta: 'Gerando...', attachments: [] };
      conv.messages.push(assistantMsg);

      let ui = null;
      if (conv.id === activeConvId) {
        messagesFeed.querySelectorAll('.regen-btn').forEach(b => b.remove());
        ui = buildAssistantBlock(assistantMsg, true, conv.messages.length - 1);
        messagesFeed.appendChild(ui.root);
        ui.mdBody.innerHTML = `<span class="inline-flex items-center gap-1.5 text-outline text-[13px]"><span class="w-2 h-2 rounded-full bg-primary stream-dot"></span>Processando na ${escHtml(detectedGpuName)}...</span>`;
        chatScroll.scrollTop = chatScroll.scrollHeight;
      }

      const runRec = {
        abort: runAbort,
        agentRunId: null,
        agentStopped: false,
        stoppedByUser: false,
        assistantMsg,
        ui,
        isAgent: false,
        statusText: `Processando na ${detectedGpuName}...`,
      };
      activeRuns.set(conv.id, runRec);
      activeAbort = runAbort;
      syncComposerState();
      renderSidebar();
      pushLiveSyncSnapshot(conv, '', '', 'Processando...', false, true);

      const getLiveUi = () => (conv.id === activeConvId ? runRec.ui : null);
      const t0 = performance.now();
      const temp = Number(tempSlider.value);
      const topP = Number(toppSlider.value);
      const maxTokens = Number(tokensSlider.value);
      const opts = { num_predict: maxTokens, temperature: temp };
      if (temp > 0) { opts.top_p = topP; opts.top_k = 20; }
      if (stopSequences.length > 0) { opts.stop = stopSequences; }

      // Imagens antigas são omitidas ao usar um modelo somente textual.
      const curModelObj = availableModels.find(m => m.name === runModel);
      const modelCanSee = runModel === 'auto' ? availableModels.some(supportsVision) : supportsVision(curModelObj);

      let fullThink = '', fullContent = '', firstTokenAt = null;
      let prefillDone = 0, prefillTotal = 0, prefixCached = 0;
      let wasAborted = false;
      let streamRafId = 0;
      let streamLastMdRenderAt = 0;
      let streamMdDirty = false;
      let streamThinkDirty = false;
      let streamScrollDirty = false;
      const MD_RENDER_MIN_MS = 40;

      const flushStreamFrame = (force = false) => {
        if (streamRafId) {
          cancelAnimationFrame(streamRafId);
          streamRafId = 0;
        }
        const liveUi = getLiveUi();
        if (!liveUi) {
          streamMdDirty = false;
          streamThinkDirty = false;
          streamScrollDirty = false;
          return;
        }
        const now = performance.now();
        if (streamThinkDirty) {
          hidePrefillProgress(liveUi, prefixCached);
          liveUi.thinkBox.classList.remove('hidden');
          liveUi.thinkBody.textContent = fullThink;
          liveUi.thinkLabel.textContent = `Raciocínio · ${((now - t0) / 1000).toFixed(1)}s`;
          streamThinkDirty = false;
        }
        if (streamMdDirty && (force || (now - streamLastMdRenderAt) >= MD_RENDER_MIN_MS)) {
          hidePrefillProgress(liveUi, prefixCached);
          liveUi.mdBody.innerHTML = renderMarkdown(fullContent);
          streamLastMdRenderAt = now;
          streamMdDirty = false;
        }
        if (streamScrollDirty) {
          chatScroll.scrollTop = chatScroll.scrollHeight;
          streamScrollDirty = false;
        }
        if (!force && streamMdDirty && !streamRafId) {
          streamRafId = requestAnimationFrame(() => flushStreamFrame(false));
        }
      };

      const scheduleStreamFrame = () => {
        if (!streamRafId) {
          streamRafId = requestAnimationFrame(() => flushStreamFrame(false));
        }
      };

      try {
        // Monta payload limpo para /api/chat:
        // - Regras persistentes (estáticas) vão em messages[0] para preservar 100% do Prefix Cache VRAM/RAM!
        // - Memórias FTS5 dinâmicas (compactas, até 280 tokens), data/hora local e Web Grounding são anexados
        //   apenas ao ÚLTIMO turno do usuário, evitando invalidar o Prefix Cache e mantendo TTFT ultrabaixo.
        const apiMessages = [];
      let staticRulesBlock = '';
      let dynamicRecallBlock = '';
      let webContextBlock = '';
      const qText = (lastUserMsg && lastUserMsg.content) ? lastUserMsg.content : '';
      const regionForTurn = await window.tensxPrepareRegion?.(qText);
      const hasLocalAttachFlag = typeof turnOpts.hasLocalAttachments === 'boolean'
        ? turnOpts.hasLocalAttachments
        : !!(lastUserMsg && ((lastUserMsg.images && lastUserMsg.images.length > 0) || (Array.isArray(lastUserMsg.attachments) && lastUserMsg.attachments.length > 0)));
      const directLocation = !!window.tensxDirectLocationQuestion?.(qText) && !hasLocalAttachFlag;
      try {
        const shouldRecall = !directLocation && qText.length >= 24 && !qText.startsWith('```');
        const rResp = await fetch('/api/studio/cache/recall', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: runAbort.signal,
          body: JSON.stringify({
            query: shouldRecall ? qText.slice(0, 400) : '',
            scope: agentCwd || 'global',
            max_tokens: shouldRecall ? 280 : 0,
          }),
        });
        if (rResp.ok) {
          const rData = await rResp.json();
          if (rData.rules_block && rData.rules_block.trim()) {
            staticRulesBlock = rData.rules_block.trim();
          }
          if (shouldRecall && rData.recalled_block && rData.recalled_block.trim()) {
            dynamicRecallBlock = rData.recalled_block.trim();
          }
        }
      } catch {}
      const sysParts = [];
      let turnPlan = null;
      if (conv.systemPrompt && conv.systemPrompt.trim()) {
        sysParts.push(conv.systemPrompt.trim());
      }
      {
        await window.loadAllSkills(agentCwd);
        if (typeof window.planTensxTurn === 'function') {
          turnPlan = await window.planTensxTurn(conv, qText, {
            model: runModel, web: useWeb, thinking: requestThink,
            vision: historyMsgs.some(m => !!(m.images?.length || m.attachments?.length)),
            signal: runAbort.signal,
          });
        }
        const activeSkillDocs = typeof window.skillsForPlannedTurn === 'function'
          ? window.skillsForPlannedTurn(conv, qText, turnPlan) : window.skillsForTurn(conv, qText);
        if (activeSkillDocs.length > 0) {
          sysParts.push('## Skills Ativas da Conversa\n' + activeSkillDocs.map(s => `\n### ${s.name}\n${s.content}`).join('\n'));
        }
      }
      if (staticRulesBlock) {
        sysParts.push(staticRulesBlock);
      }
      if (sysParts.length > 0) {
        apiMessages.push({ role: 'system', content: sysParts.join('\n\n') });
      }

      if ((!directLocation || forceWeb) && shouldRunChatWebSearch(qText, hasLocalAttachFlag, forceWeb || !!turnPlan?.tool_groups?.includes('web'), useWeb)) {
        const waitUi = getLiveUi();
        if (waitUi && waitUi.mdBody) {
          waitUi.mdBody.innerHTML = `<span class="inline-flex items-center gap-1.5 text-primary text-[13px]"><span class="material-symbols-outlined text-[16px] animate-spin">language</span>Pesquisando na web...</span>`;
        }
        try {
          const wResp = await fetch('/api/studio/web/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: runAbort.signal,
            body: JSON.stringify({
              query: (window.tensxRegionWebQuery?.(qText, regionForTurn) || qText).slice(0, 500),
              limit: 5,
              fetch_top: true,
            }),
          });
          if (wResp.ok) {
            const wData = await wResp.json();
            if (wData.context_block && wData.context_block.trim()) {
              webContextBlock = wData.context_block.trim();
              if (Array.isArray(wData.results) && wData.results.length) {
                assistantMsg.webSources = wData.results;
                assistantMsg.webProvider = wData.provider || '';
                if (typeof renderAssistantWebSources === 'function') {
                  renderAssistantWebSources(getLiveUi(), wData.results, wData.provider || '');
                }
              }
            }
          }
        } catch (err) {
          if (err && err.name === 'AbortError') throw err;
        } finally {
          const afterWebUi = getLiveUi();
          if (afterWebUi && afterWebUi.mdBody && !runAbort.signal.aborted && !fullContent) {
            afterWebUi.mdBody.innerHTML = `<span class="inline-flex items-center gap-1.5 text-outline text-[13px]"><span class="w-2 h-2 rounded-full bg-primary stream-dot"></span>Processando na ${escHtml(detectedGpuName)}...</span>`;
          }
        }
      }

      for (let hi = 0; hi < historyMsgs.length; hi++) {
        const m = historyMsgs[hi];
        let contentText = m.content || '';
        if (hi === historyMsgs.length - 1 && m.role === 'user' && m.steeredFromPartial) {
          contentText = `[O usuário interrompeu a resposta parcial acima e enviou esta nova instrução — reformule/continue a resposta levando em consideração o pedido anterior, o que já começou e este novo texto]:\n${contentText}`;
        }
        if (hi === historyMsgs.length - 1 && m.role === 'user') {
          const prefixParts = [];
          if (webContextBlock) prefixParts.push(webContextBlock);
          if (dynamicRecallBlock) prefixParts.push(dynamicRecallBlock);
          if (prefixParts.length) contentText = `${prefixParts.join('\n\n')}\n\n${contentText}`;
          // Mantém o texto exato enviado ao modelo nos próximos turnos, inclusive data e fontes.
          m.meta = studioSync.encodePromptContext(contentText);
        } else if (m.role === 'user') {
          contentText = studioSync.promptContext(m.meta) || contentText;
        }
        const o = { role: m.role, content: contentText };
        if (m.role === 'assistant' && m.thinking) o.thinking = m.thinking;
        if (modelCanSee) {
          if (m.images && m.images.length) {
            o.images = m.images;
          } else if (Array.isArray(m.attachments) && m.attachments.length > 0) {
            const loaded = [];
            for (const att of m.attachments) {
              if (att.url) {
                const b64 = await attachmentUrlToBase64(att.url);
                if (b64) loaded.push(b64);
              }
            }
            if (loaded.length > 0) {
              m.images = loaded;
              o.images = loaded;
            }
          }
        } else if (Array.isArray(m.attachments) && m.attachments.length > 0) {
          const names = m.attachments.map(a => a.filename || 'imagem').join(', ');
          o.content = `[Imagem anexada anteriormente: ${names}]\n${contentText}`;
        }
        // Quando há duas mensagens consecutivas de usuário (ex.: usuário redirecionou antes da resposta anterior sair),
        // mescla em um único turno de usuário válido para o modelo considerar o pedido original + o novo texto!
        if (apiMessages.length > 0 && apiMessages[apiMessages.length - 1].role === 'user' && o.role === 'user') {
          const prev = apiMessages[apiMessages.length - 1];
          prev.content = `${prev.content}\n\n[Nova instrução/complemento enviado pelo usuário enquanto você preparava a resposta — leve isto em consideração junto com o pedido anterior ao responder]:\n${o.content}`;
          if (o.images && o.images.length) {
            prev.images = [...(prev.images || []), ...o.images];
          }
          continue;
        }
        apiMessages.push(o);
      }

        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: runAbort.signal,
          body: JSON.stringify({
            model: turnPlan?.model || runModel,
            messages: apiMessages,
            stream: true,
            think: requestThink ?? turnPlan?.thinking ?? undefined,
            tensx_context: { timezone_offset_minutes: -new Date().getTimezoneOffset(),
              region: regionForTurn },
            options: opts
          })
        });
        if (!res.ok) {
          if (res.status === 524) {
            if (res.body) res.body.cancel().catch(() => {});
            throw new Error('A conexão com o servidor expirou (HTTP 524). O modelo pode estar carregando. Tente novamente.');
          }
          const contentType = res.headers?.get('content-type') || '';
          if (contentType.includes('text/html')) {
            if (res.body) res.body.cancel().catch(() => {});
            throw new Error(`O servidor ou a conexão retornou HTTP ${res.status}. Tente novamente.`);
          }
          const body = await res.text();
          let detail = '';
          try {
            const parsed = JSON.parse(body);
            detail = typeof parsed.error === 'string' ? parsed.error : (parsed.error?.message || '');
          } catch {}
          throw new Error(`HTTP ${res.status}${detail && !/[<>]/.test(detail) ? ': ' + detail.slice(0, 300) : '. Tente novamente.'}`);
        }

        const reader = res.body.getReader();
        const dec = new TextDecoder();
        let buf = '';
        let sawDone = false;
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split('\n');
          buf = lines.pop();
          for (const line of lines) {
            if (!line.trim()) continue;
            const obj = JSON.parse(line);
            if (obj.error) {
              const detail = typeof obj.error === 'string' ? obj.error : obj.error.message;
              throw new Error(typeof detail === 'string' && !/[<>]/.test(detail)
                ? detail.slice(0, 300) : 'Falha ao processar a conversa.');
            }
            if (obj.stage === 'waiting') runRec.statusText = 'Aguardando o modelo...';
            if (obj.stage === 'preparing') runRec.statusText = 'Preparando o modelo...';
            if (runModel === 'auto' && obj.model && obj.model !== 'auto') {
              assistantMsg.model = obj.model;
              runRec.statusText = `Modelo automático · ${obj.model}`;
            }
            const liveUi = getLiveUi();

            // Progresso real de Prefill e Prefix Cache (enquanto ainda não chegaram tokens de resposta)
            if (typeof obj.prefix_cached === 'number' && obj.prefix_cached > 0) {
              prefixCached = Math.max(prefixCached, obj.prefix_cached);
              assistantMsg.prefixCached = prefixCached;
            }
            if (typeof obj.prefill_total === 'number' && obj.prefill_total > 0) {
              prefillTotal = obj.prefill_total;
              if (typeof obj.prefill_done === 'number') {
                prefillDone = Math.max(0, Math.min(obj.prefill_done, prefillTotal));
              }
              if (!fullContent && !fullThink && !obj.message?.content && !obj.message?.thinking && prefillDone <= prefillTotal) {
                runRec.prefill = { done: prefillDone, total: prefillTotal, cached: prefixCached };
                runRec.statusText = formatPrefillLabel(prefillDone, prefillTotal, prefixCached).text;
                if (liveUi) {
                  renderPrefillProgress(liveUi, prefillDone, prefillTotal, prefixCached);
                  streamScrollDirty = true;
                  scheduleStreamFrame();
                }
              }
            }

            if (!firstTokenAt && (obj.message?.thinking || obj.message?.content)) {
              firstTokenAt = performance.now();
              runRec.prefill = null;
              if (liveUi) hidePrefillProgress(liveUi, prefixCached);
            }
            if (obj.message?.thinking) {
              fullThink += obj.message.thinking;
              assistantMsg.thinking = fullThink;
              runRec.prefill = null;
              runRec.statusText = `Raciocinando... ${((performance.now() - t0) / 1000).toFixed(1)}s`;
              streamThinkDirty = true;
              streamScrollDirty = true;
              scheduleStreamFrame();
              pushLiveSyncSnapshot(conv, fullThink, fullContent, 'Raciocinando...', false);
            }
            if (obj.message?.content) {
              fullContent += obj.message.content;
              assistantMsg.content = fullContent;
              runRec.prefill = null;
              runRec.statusText = 'Gerando...';
              streamMdDirty = true;
              streamScrollDirty = true;
              scheduleStreamFrame();
              pushLiveSyncSnapshot(conv, fullThink, fullContent, 'Gerando...', false);
            }
            if (obj.done) {
              sawDone = true;
              runRec.prefill = null;
              flushStreamFrame(true);
              if (liveUi) hidePrefillProgress(liveUi, prefixCached);
              if (!fullContent && fullThink) {
                fullContent = 'O limite de tokens foi atingido durante o raciocínio. Aumente Max Tokens ou desative Thinking.';
                assistantMsg.content = fullContent;
                if (liveUi) {
                  liveUi.mdBody.innerHTML = renderMarkdown(fullContent);
                  liveUi.thinkBody.classList.remove('hidden');
                }
              } else if (!fullContent && !fullThink) {
                if (liveUi) liveUi.mdBody.innerHTML = '';
              }
              const sec = (obj.eval_duration || 1) / 1e9;
              const tps = obj.eval_count > 1 ? ((obj.eval_count - 1) / sec).toFixed(1) : '-';
              const ttftMs = firstTokenAt ? Math.round(firstTokenAt - t0) : Math.round(performance.now() - t0);
              const totalS = ((performance.now() - t0) / 1000).toFixed(2);
              const routed = runModel === 'auto' && assistantMsg.model ? `${assistantMsg.model} · ` : '';
              assistantMsg.meta = `${routed}${tps} tok/s · ${obj.eval_count || 0} tokens · TTFT ${ttftMs} ms · temp ${temp.toFixed(1)} · ${totalS}s`;
              if (obj.done_reason === 'length') assistantMsg.meta += ' · limite de tokens atingido';
              if (liveUi) {
                liveUi.metaStrip.textContent = assistantMsg.meta;
                chatScroll.scrollTop = chatScroll.scrollHeight;
              }
              if (tps !== '-') speedHint.textContent = `${tps} tok/s · BF16`;
              pushLiveSyncSnapshot(conv, fullThink, fullContent, assistantMsg.meta, true, true);
            }
          }
        }
        if (!sawDone) throw new Error('A conexão com o servidor foi interrompida antes do fim da resposta.');
        flushStreamFrame(true);
      } catch (err) {
        if (streamRafId) {
          cancelAnimationFrame(streamRafId);
          streamRafId = 0;
        }
        runRec.prefill = null;
        const liveUi = getLiveUi();
        if (liveUi) hidePrefillProgress(liveUi, prefixCached);
        if (err.name === 'AbortError' || runRec.stoppedByUser) {
          wasAborted = true;
          if (runRec.steerItem) {
            assistantMsg.meta = `Redirecionado com nova instrução · ${((performance.now() - t0) / 1000).toFixed(2)}s`;
          } else {
            assistantMsg.meta = `Interrompido pelo usuário · ${((performance.now() - t0) / 1000).toFixed(2)}s`;
          }
          if (liveUi) {
            liveUi.metaStrip.textContent = assistantMsg.meta;
            if (!fullContent && !runRec.steerItem) liveUi.mdBody.innerHTML = '<p class="text-outline italic">Geração cancelada.</p>';
          }
        } else {
          const msg = !serverOnline
            ? 'Erro: Servidor TensX offline ou inacessível. Verifique a conexão e tente novamente.'
            : ('Erro: ' + err.message);
          assistantMsg.content = msg;
          assistantMsg.meta = 'Falha na requisição';
          if (liveUi) {
            liveUi.mdBody.innerHTML = `<p class="text-error">${escHtml(assistantMsg.content)}</p>`;
            liveUi.metaStrip.textContent = assistantMsg.meta;
          }
          showToast(msg);
        }
      } finally {
        const steerItem = runRec.steerItem || null;
        let steeredFromPartial = false;
        if (steerItem) {
          if (!assistantMsg.content || !assistantMsg.content.trim()) {
            // Assistente ainda não tinha emitido texto final: remove a bolha vazia para fundir o pedido anterior + nova instrução de forma limpa
            const aIdx = conv.messages.lastIndexOf(assistantMsg);
            if (aIdx >= 0) conv.messages.splice(aIdx, 1);
            conv.messageCount = conv.messages.length;
            if (conv.id === activeConvId) {
              renderActiveConversation();
            }
          } else {
            steeredFromPartial = true;
          }
        }
        activeRuns.delete(conv.id);
        if (activeAbort === runAbort) activeAbort = null;
        conv.updatedAt = Date.now();
        conv.model = runModel || conv.model || '';
        // Reordena conversa mais recente para o topo da sidebar
        conversations = [conv, ...conversations.filter(c => c.id !== conv.id)];
        try { await persistConversation(conv); } catch {}
        syncComposerState();
        renderSidebar();
        if (typeof updateContextMeter === 'function') updateContextMeter();
        pollTelemetry();
        const liveUi = getLiveUi();
        if (liveUi && typeof hydrateRichBlocks === 'function') hydrateRichBlocks(liveUi.mdBody);
        // Indexa automaticamente trocas relevantes no Cache Semântico FTS5 em segundo plano
        if (lastUserMsg && assistantMsg.content && assistantMsg.content.length >= 120 && !assistantMsg.content.startsWith('Erro:')) {
          fetch('/api/studio/cache/index', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ scope: agentCwd || 'global', user_prompt: lastUserMsg.content || '', assistant_reply: assistantMsg.content }),
          }).catch(() => {});
        }
        if (conv.id === activeConvId) promptInput.focus();
        // Se o usuário clicou "Enviar" em um item da fila durante a resposta, envia imediatamente considerando o contexto!
        if (steerItem) {
          setTimeout(() => dispatchConversationPayload(conv, { ...steerItem, steeredFromPartial }), 25);
        } else if (!wasAborted && getConvQueue(conv.id).length > 0) {
          // Drena automaticamente a próxima mensagem da fila desta conversa (se não foi cancelada manualmente)
          setTimeout(() => drainConvQueue(conv.id), 30);
        }
      }
    }

    async function dispatchConversationPayload(conv, payload) {
      if (!conv) return;
      if (!conv.messages) conv.messages = [];
      const userMsg = {
        role: 'user',
        content: payload.text || 'Descreva esta imagem em detalhes.',
        attachments: payload.attachments || [],
      };
      if (payload.steeredFromPartial) {
        userMsg.steeredFromPartial = true;
      }
      if (payload.images && payload.images.length) {
        userMsg.images = payload.images;
      }
      if (conv.messages.length === 0) {
        const cleanTitle = (payload.displayText || userMsg.content).replace(/\s+/g, ' ').trim();
        conv.title = cleanTitle.slice(0, 38) + (cleanTitle.length > 38 ? '…' : '');
      }
      conv.messages.push(userMsg);
      conv.messageCount = conv.messages.length;
      conv.model = payload.model || selectedModel || conv.model || '';
      conv.updatedAt = Date.now();
      conversations = [conv, ...conversations.filter(c => c.id !== conv.id)];

      if (conv.id === activeConvId) {
        welcomeView.classList.add('hidden');
        messagesFeed.classList.remove('hidden');
        messagesFeed.appendChild(buildUserBubble(userMsg, conv.messages.length - 1));
        chatScroll.scrollTop = chatScroll.scrollHeight;
        if (typeof updateContextMeter === 'function') updateContextMeter();
      }
      renderSidebar();
      // Salva imediatamente a mensagem do usuário + imagem no SQLite (sem travar envio caso offline)
      const saved = await persistConversation(conv);
      if (!saved && conv.syncConflict) return;

      if (payload.agentMode) {
        await runAgentTurn(conv, userMsg.content, payload.agentOpts || {});
      } else {
        await runAssistantTurn(conv, {
          thinkEnabled: payload.thinkEnabled,
          autoThinkOverride: payload.autoThinkOverride,
          webEnabled: payload.webEnabled,
          forceWeb: payload.forceWeb,
          hasLocalAttachments: payload.hasLocalAttachments,
          model: payload.model || selectedModel,
        });
      }
    }

    async function drainConvQueue(convId) {
      if (!convId || isConvGenerating(convId)) return;
      const q = getConvQueue(convId);
      if (!q.length) {
        renderQueueBar();
        renderSidebar();
        return;
      }
      const conv = conversations.find(c => c.id === convId);
      if (!conv) {
        convQueues.delete(convId);
        renderQueueBar();
        return;
      }
      const nextItem = q.shift();
      renderQueueBar();
      renderSidebar();
      await dispatchConversationPayload(conv, nextItem);
    }

    async function regenerateLast() {
      const conv = getActiveConv();
      if (!conv || conv.messages.length === 0 || isConvGenerating(conv.id)) return;
      if (conv.messages[conv.messages.length - 1].role === 'assistant') {
        conv.messages.pop();
      }
      renderActiveConversation();
      if (agentModeEnabled) {
        const lastUser = [...conv.messages].reverse().find(m => m.role === 'user');
        if (lastUser) {
          await runAgentTurn(conv, lastUser.content || '');
          return;
        }
      }
      await runAssistantTurn(conv, { autoThinkOverride });
    }

    composerForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (isSubmitting) return;
      isSubmitting = true;
      try {
        let rawText = promptInput.value.trim();
        if (pendingImg && !ensureVisionModelIfNeeded()) {
          explainVisionUnavailable();
          return;
        }
        const hasPendingDocs = Array.isArray(window.pendingDocuments) && window.pendingDocuments.some(d => !d.loading);
        if (!rawText && !pendingImg && attachedMentions.length === 0 && !hasPendingDocs) return;

        hideComposerPalettes();

        // Intercepta comandos nativos iniciados com '/' (ex: /compact, /browser, /swarm, /review, /learn...)
        if (rawText.startsWith('/') && !pendingImg && attachedMentions.length === 0 && !hasPendingDocs && typeof tryHandleSlashCommand === 'function') {
          promptInput.value = '';
          autoResizeTextarea();
          const handled = await tryHandleSlashCommand(rawText);
          if (handled) {
            promptInput.value = '';
            autoResizeTextarea();
            return;
          }
          // Se o comando expandiu o promptInput (ex: /plan, /review, skill), lê o texto expandido
          rawText = promptInput.value.trim();
          if (!rawText) return;
        }

        const docNames = (window.pendingDocuments || []).filter(d => !d.loading).map(d => '📄 ' + d.filename);
        const displayText = rawText || (attachedMentions.length ? attachedMentions.map(m => '@' + m.path).join(' ') : (docNames.length ? docNames.join(', ') : 'Imagem anexada'));
        let text = rawText;

        // Expande documentos/PDFs/áudios anexados diretamente no contexto da mensagem
        const docsCtx = typeof window.consumePendingDocumentsContext === 'function' ? window.consumePendingDocumentsContext() : '';
        if (docsCtx) {
          text = `${docsCtx}\n\n${text || 'Analise os documentos anexados acima.'}`.trim();
        }

        // Expande chips @arquivo anexados diretamente no contexto da mensagem
        const hadMentions = attachedMentions.length > 0;
        if (hadMentions) {
          const ctxBlocks = attachedMentions.map(m => `\`\`\`\n// @${m.path}\n${m.content}\n\`\`\``).join('\n\n');
          text = `${ctxBlocks}\n\n${text || 'Analise os arquivos anexados acima.'}`.trim();
          attachedMentions = [];
          renderMentionChips();
        }

        const images = pendingImg ? [pendingImg.base64] : [];
        const attachments = pendingImg ? [{
          filename: pendingImg.name,
          mime_type: pendingImg.mimeType || 'image/png',
          size_bytes: pendingImg.sizeBytes || 0,
          dataUrl: pendingImg.dataUrl,
          pendingDataBase64: pendingImg.dataUrl,
        }] : [];
        const hasLocalAttachments = images.length > 0 || hadMentions || !!docsCtx;
        const forceWeb = !!window._forceWebNextSend;
        window._forceWebNextSend = false;

        // Limpa o compositor IMEDIATAMENTE (antes de qualquer await) para impedir envio duplicado!
        promptInput.value = '';
        autoResizeTextarea();
        clearAttachment();

        const conv = getActiveConv();
        const payload = {
          text,
          displayText,
          images,
          attachments,
          agentMode: agentModeEnabled,
          thinkEnabled,
          autoThinkOverride: selectedModel === 'auto' ? autoThinkOverride : null,
          webEnabled: webSearchEnabled,
          forceWeb,
          hasLocalAttachments,
          model: selectedModel,
        };

        // Se a conversa atual já está gerando, coloca na Fila (Queue) em vez de bloquear ou duplicar!
        if (isConvGenerating(conv.id)) {
          const q = getConvQueue(conv.id);
          q.push(payload);
          renderQueueBar();
          renderSidebar();
          showToast(`Mensagem adicionada à fila (#${q.length}). Executará em sequência.`);
          promptInput.focus();
          return;
        }

        if (!serverOnline) {
          showToast('Servidor parece offline — tentando enviar...');
        }

        // Dispara sem segurar isSubmitting durante todo o stream (permite enfileirar a próxima mensagem na hora!)
        dispatchConversationPayload(conv, payload);
      } finally {
        isSubmitting = false;
      }
    });

