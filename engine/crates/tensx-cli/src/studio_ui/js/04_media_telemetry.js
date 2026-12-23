    // ---------- Image Attachment (Click, Paste & Drag-Drop) ----------
    function handleImageFile(file) {
      if (!file || !file.type.startsWith('image/')) return;
      if (!ensureVisionModelIfNeeded()) {
        explainVisionUnavailable();
        imgInput.value = '';
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        const dataUrl = reader.result;
        pendingImg = {
          dataUrl,
          base64: dataUrl.split(',')[1],
          mimeType: file.type || 'image/png',
          name: file.name || 'imagem_colada.png',
          sizeBytes: file.size || 0,
          size: `${(file.size / 1024).toFixed(1)} KB`
        };
        attachmentThumb.src = dataUrl;
        attachmentName.textContent = pendingImg.name;
        attachmentSize.textContent = pendingImg.size;
        attachmentBar.classList.remove('hidden');
        attachmentBar.classList.add('flex');
      };
      reader.readAsDataURL(file);
    }

    function clearAttachment() {
      pendingImg = null;
      imgInput.value = '';
      attachmentBar.classList.add('hidden');
      attachmentBar.classList.remove('flex');
    }

    attachBtn.addEventListener('click', () => {
      if (!ensureVisionModelIfNeeded()) {
        explainVisionUnavailable();
        return;
      }
      imgInput.click();
    });
    imgInput.addEventListener('change', () => handleImageFile(imgInput.files[0]));
    removeAttachmentBtn.addEventListener('click', clearAttachment);

    // ---------- PDF / Document / Audio Attachment ----------
    const docInput = document.getElementById('doc-input');
    const btnAttachDoc = document.getElementById('btn-attach-doc');
    const docChipsBar = document.getElementById('doc-chips-bar');
    window.pendingDocuments = [];

    function renderDocChips() {
      if (!docChipsBar) return;
      const docs = window.pendingDocuments || [];
      if (!docs.length) {
        docChipsBar.classList.add('hidden');
        docChipsBar.classList.remove('flex');
        docChipsBar.innerHTML = '';
        return;
      }
      docChipsBar.classList.remove('hidden');
      docChipsBar.classList.add('flex');
      docChipsBar.innerHTML = '';
      docs.forEach((d, idx) => {
        const chip = document.createElement('span');
        chip.className = 'inline-flex items-center gap-1.5 px-2 py-0.5 rounded-lg bg-primary/14 border border-primary/35 text-primary font-mono text-[11px] max-w-full';
        const icon = d.kind === 'audio' ? '🎵' : '📄';
        const extra = d.loading
          ? 'extraindo...'
          : (d.pages ? `${d.pages} pág · ${fmtBytes(d.chars)}` : fmtBytes(d.chars));
        chip.innerHTML = `<span class="truncate">${icon} ${escHtml(d.filename)} <span class="text-outline">(${escHtml(extra)})</span></span><button type="button" class="hover:text-error shrink-0" title="Remover documento">×</button>`;
        chip.querySelector('button').addEventListener('click', () => {
          window.pendingDocuments.splice(idx, 1);
          renderDocChips();
        });
        docChipsBar.appendChild(chip);
      });
    }

    async function handleDocumentFiles(fileList) {
      for (const file of Array.from(fileList || [])) {
        if (!file) continue;
        if (file.type && file.type.startsWith('image/')) {
          handleImageFile(file);
          continue;
        }
        const entry = { filename: file.name, kind: 'text', chars: 0, pages: null, text: '', truncated: false, loading: true };
        window.pendingDocuments.push(entry);
        renderDocChips();
        try {
          const b64 = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => {
              const s = typeof reader.result === 'string' ? reader.result : '';
              resolve(s.includes(',') ? s.split(',')[1] : s);
            };
            reader.onerror = () => reject(new Error('Falha ao ler arquivo local'));
            reader.readAsDataURL(file);
          });
          const res = await fetch('/api/studio/documents/extract', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename: file.name, content_base64: b64 }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
          entry.kind = data.kind || 'text';
          entry.chars = data.chars || (data.text || '').length;
          entry.pages = data.pages || null;
          entry.text = data.text || '';
          entry.truncated = !!data.truncated;
          entry.loading = false;
          renderDocChips();
        } catch (err) {
          const idx = window.pendingDocuments.indexOf(entry);
          if (idx >= 0) window.pendingDocuments.splice(idx, 1);
          renderDocChips();
          showToast(`Erro ao extrair ${file.name}: ${err.message}`);
        }
      }
    }

    window.consumePendingDocumentsContext = function () {
      const docs = (window.pendingDocuments || []).filter(d => !d.loading && d.text);
      window.pendingDocuments = [];
      renderDocChips();
      if (!docs.length) return '';
      return docs.map(d => {
        const meta = d.pages ? `${d.pages} páginas, ${d.chars} chars` : `${d.chars} chars`;
        return `[Documento anexado: ${d.filename} (${meta})${d.truncated ? ' · trecho inicial' : ''}]\n\`\`\`\n${d.text}\n\`\`\``;
      }).join('\n\n');
    };

    if (btnAttachDoc && docInput) {
      btnAttachDoc.addEventListener('click', () => docInput.click());
      docInput.addEventListener('change', () => {
        handleDocumentFiles(docInput.files);
        docInput.value = '';
      });
    }

    promptInput.addEventListener('paste', (e) => {
      const items = e.clipboardData?.items || [];
      for (const it of items) {
        if (it.type && it.type.startsWith('image/')) {
          handleImageFile(it.getAsFile());
          break;
        }
      }
    });

    ['dragenter', 'dragover'].forEach(ev => {
      composerForm.addEventListener(ev, (e) => { e.preventDefault(); composerForm.classList.add('drag-over'); });
    });
    ['dragleave', 'drop'].forEach(ev => {
      composerForm.addEventListener(ev, (e) => { e.preventDefault(); composerForm.classList.remove('drag-over'); });
    });
    composerForm.addEventListener('drop', (e) => {
      const files = Array.from(e.dataTransfer?.files || []);
      if (files.length) handleDocumentFiles(files);
    });

    // Suggestion Cards
    document.querySelectorAll('.suggestion-card').forEach(card => {
      card.addEventListener('click', () => {
        if (card.dataset.think === 'true') setThink(true);
        if (card.dataset.action === 'agent') setAgentMode(true);
        if (card.dataset.action === 'swarm') {
          if (typeof openSidePane === 'function') openSidePane('swarm');
          return;
        }
        promptInput.value = card.dataset.prompt || '';
        autoResizeTextarea();
        promptInput.focus();
        if (card.dataset.action === 'image') imgInput.click();
      });
    });

    // Auto-resize textarea
    function autoResizeTextarea() {
      promptInput.style.height = 'auto';
      promptInput.style.height = Math.min(promptInput.scrollHeight, 180) + 'px';
    }
    promptInput.addEventListener('input', autoResizeTextarea);
    promptInput.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if (typeof hideComposerPalettes === 'function') hideComposerPalettes();
        return;
      }
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (typeof slashPalette !== 'undefined' && !slashPalette.classList.contains('hidden')) {
          const raw = promptInput.value.trim();
          const cmdOnly = raw.split(/\s+/)[0].toLowerCase();
          const exact = typeof BUILTIN_SLASH_CMDS !== 'undefined' && (
            BUILTIN_SLASH_CMDS.some(c => c.cmd === cmdOnly) ||
            (typeof customSlashSkills !== 'undefined' && customSlashSkills.some(s => s.trigger && s.trigger.toLowerCase() === cmdOnly))
          );
          if (!exact) {
            const firstBtn = slashPaletteList.querySelector('button');
            if (firstBtn) {
              firstBtn.click();
              return;
            }
          }
          slashPalette.classList.add('hidden');
        }
        if (typeof mentionPalette !== 'undefined' && !mentionPalette.classList.contains('hidden')) {
          const firstMention = mentionPaletteList.querySelector('button');
          if (firstMention) {
            firstMention.click();
            return;
          }
        }
        composerForm.requestSubmit();
      }
    });

    // ---------- Telemetry (/health + /metrics) ----------
    function parseProm(txt) {
      const map = {};
      for (const line of txt.split('\n')) {
        if (!line || line.startsWith('#')) continue;
        const parts = line.trim().split(/\s+/);
        if (parts.length >= 2) map[parts[0]] = Number(parts[1]);
      }
      return map;
    }

    function fmtUptime(sec) {
      if (!sec && sec !== 0) return '';
      if (sec < 60) return `${sec}s`;
      if (sec < 3600) return `${Math.floor(sec / 60)}m`;
      return `${Math.floor(sec / 3600)}h${Math.floor((sec % 3600) / 60)}m`;
    }

    async function pollTelemetry() {
      const dot = document.getElementById('gpu-dot');
      const drawerDot = document.getElementById('drawer-status-dot');
      try {
        const [hRes, mRes] = await Promise.allSettled([fetch('/health'), fetch('/metrics')]);
        const hOk = hRes.status === 'fulfilled' && hRes.value.ok;
        const mOk = mRes.status === 'fulfilled' && mRes.value.ok;
        if (hOk) {
          serverOnline = true;
          const h = await hRes.value.json();
          window.tensxLocalVoiceTranscription = h.local_voice_transcription === true;
          if (Number.isFinite(h.max_seq) && h.max_seq > 0) {
            serverContextLimit = h.max_seq;
            if (typeof updateContextMeter === 'function') updateContextMeter();
          }
          dot.className = 'w-2 h-2 rounded-full bg-tertiary shadow-[0_0_8px_rgba(78,222,163,0.75)] shrink-0';
          if (drawerDot) drawerDot.className = 'w-1.5 h-1.5 rounded-full bg-tertiary';
          if (h.gpu_name) {
            detectedGpuName = h.gpu_name.replace(/^NVIDIA\s+GeForce\s+/i, '').replace(/^NVIDIA\s+/i, '');
          }
          document.getElementById('gpu-status-text').textContent = `Online · ${detectedGpuName}`;
          const totGib = (h.vram_total_mb || 0) / 1024;
          const usedGib = Math.max(0, (h.vram_total_mb || 0) - (h.vram_free_mb || 0)) / 1024;
          const pct = totGib > 0 ? Math.min(100, Math.round((usedGib / totGib) * 100)) : 0;
          document.getElementById('vram-text').textContent = totGib > 0 ? `${usedGib.toFixed(1)} / ${totGib.toFixed(1)} GiB` : '--';
          document.getElementById('vram-bar').style.width = `${pct}%`;
          const isLoaded = h.loaded === true || (h.vram_total_mb || 0) > 0;
          window.tensxModelLoaded = isLoaded;
          const unloadBtn = document.getElementById('unload-model-btn');
          const unloadLbl = document.getElementById('unload-model-label');
          if (unloadBtn) unloadBtn.disabled = !isLoaded;
          if (unloadLbl) {
            unloadLbl.textContent = isLoaded && h.active_model
              ? `Descarregar ${h.active_model}`
              : (isLoaded ? 'Descarregar da memória' : 'Sem modelo na memória');
          }
          document.getElementById('engine-tag').textContent = `Rust + CUDA · MTP k=${h.spec_k ?? 1}`;
          document.getElementById('uptime-tag').textContent = fmtUptime(h.uptime_seconds);
          if (h.version) {
            const vEl = document.getElementById('studio-version-text');
            if (vEl) vEl.textContent = `v${h.version}`;
          }
          document.getElementById('stat-queue').textContent = `${h.queue_in_flight ?? 0} / ${h.queue_max ?? 8}`;
          if (h.storage) {
            const st = h.storage;
            const dbEl = document.getElementById('stat-db');
            const dbPathEl = document.getElementById('stat-db-path');
            const dbCard = document.getElementById('stat-db-card');
            if (dbEl) dbEl.textContent = `${st.conversations_count} conv · ${st.attachments_count} img · ${fmtBytes(st.db_size_bytes)}`;
            if (dbPathEl) dbPathEl.textContent = st.db_path || '';
            if (dbCard) dbCard.title = st.db_path || 'SQLite local';
          }
        } else {
          serverOnline = false;
          dot.className = 'w-2 h-2 rounded-full bg-error shrink-0';
          if (drawerDot) drawerDot.className = 'w-1.5 h-1.5 rounded-full bg-error';
          document.getElementById('gpu-status-text').textContent = 'Offline';
        }
        if (mOk) {
          const pm = parseProm(await mRes.value.text());
          const ph = pm.tensx_prefix_cache_hits_total || 0;
          const ps = pm.tensx_prefix_cache_tokens_saved_total || 0;
          document.getElementById('stat-prefix').textContent = `${ph} (${ps} tok)`;
          const mh = pm.tensx_moe_cache_hits_total || 0;
          const mm = pm.tensx_moe_cache_misses_total || 0;
          const mrate = (mh + mm) > 0 ? ((mh / (mh + mm)) * 100).toFixed(1) + '%' : '--';
          document.getElementById('stat-moe').textContent = mrate;
          const tg = pm.tensx_tokens_generated_total || 0;
          const cc = pm.tensx_cancelled_total || 0;
          document.getElementById('stat-tokens').textContent = `${tg} tok · ${cc} canc`;
        }
      } catch {
        serverOnline = false;
        dot.className = 'w-2 h-2 rounded-full bg-error shrink-0';
        if (drawerDot) drawerDot.className = 'w-1.5 h-1.5 rounded-full bg-error';
        document.getElementById('gpu-status-text').textContent = 'Offline';
      }
    }

    let initialModelSelection = true;
    async function loadModels() {
      const [tagsSettled, healthSettled] = await Promise.allSettled([fetch('/api/tags'), fetch('/health')]);
      let tags = { models: [] };
      let health = {};
      if (tagsSettled.status === 'fulfilled' && tagsSettled.value.ok) {
        try { tags = await tagsSettled.value.json(); } catch {}
      }
      if (healthSettled.status === 'fulfilled' && healthSettled.value.ok) {
        try { health = await healthSettled.value.json(); } catch {}
      }
      availableModels = tags.models || [];
      let savedModel = '';
      try { savedModel = localStorage.getItem(SELECTED_MODEL_KEY) || ''; } catch {}
      const hasModel = (name) => !!(name && availableModels.some(m => m.name === name));
      if (initialModelSelection && savedModel === 'auto') {
        selectedModel = 'auto';
        initialModelSelection = false;
      } else if (initialModelSelection && hasModel(savedModel)) {
        selectedModel = savedModel;
        initialModelSelection = false;
      } else if (initialModelSelection && hasModel(health.active_model)) {
        setSelectedModel(health.active_model, true);
        initialModelSelection = false;
      } else if (selectedModel === 'auto' || hasModel(selectedModel)) {
        // Mantém o modelo selecionado atualmente em memória
      } else if (hasModel(savedModel)) {
        selectedModel = savedModel;
      } else if (hasModel(health.active_model)) {
        selectedModel = health.active_model;
      } else if (availableModels[0]) {
        selectedModel = availableModels[0].name;
      } else {
        selectedModel = '';
      }
      if (availableModels.length) initialModelSelection = false;
      if (availableModels.length > 0) {
        renderModelSelector();
      } else if (health.status === 'ok') {
        selectedModelNameEl.textContent = 'Nenhum modelo';
        selectedModelTagEl.textContent = 'Baixar';
        renderModelSelector();
      } else {
        selectedModelNameEl.textContent = 'Offline';
      }
    }

