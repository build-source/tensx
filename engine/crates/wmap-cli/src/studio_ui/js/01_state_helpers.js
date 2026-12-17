    // ---------- State ----------
    const STORAGE_KEY = 'wmap_studio_conversations_v1';
    const SELECTED_MODEL_KEY = 'wmap_selected_model';
    const WEB_SEARCH_KEY = 'wmap_studio_web_search_v1';
    let conversations = [];
    let activeConvId = null;
    let availableModels = [];
    let selectedModel = '';
    try {
      selectedModel = localStorage.getItem(SELECTED_MODEL_KEY) || '';
    } catch {}
    function setSelectedModel(name, persist = true) {
      selectedModel = name || '';
      if (persist && selectedModel) {
        try { localStorage.setItem(SELECTED_MODEL_KEY, selectedModel); } catch {}
      }
    }
    let thinkEnabled = false;
    let webSearchEnabled = true;
    try {
      webSearchEnabled = localStorage.getItem(WEB_SEARCH_KEY) !== '0';
    } catch {}
    function formatLocalDateTimeForPrompt() {
      try {
        return new Intl.DateTimeFormat('pt-BR', {
          weekday: 'long',
          day: '2-digit',
          month: '2-digit',
          year: 'numeric',
          hour: '2-digit',
          minute: '2-digit',
          timeZoneName: 'short',
        }).format(new Date());
      } catch {
        return new Date().toISOString();
      }
    }
    let stopSequences = [];
    let pendingImg = null; // { dataUrl, base64, name, size }
    let activeAbort = null;
    let isGenerating = false;
    let isSubmitting = false;
    let serverOnline = true;
    const activeRuns = new Map(); // convId -> { abort, agentRunId, agentStopped, assistantMsg, ui, isAgent, statusText }
    const convQueues = new Map(); // convId -> Array<QueuedPayload>
    let detectedGpuName = 'GPU CUDA';

    // ---------- DOM Refs ----------
    const sidebar = document.getElementById('left-sidebar');
    const collapseSidebarBtn = document.getElementById('collapse-sidebar-btn');
    const expandSidebarBtn = document.getElementById('expand-sidebar-btn');
    const newChatBtn = document.getElementById('new-chat-btn');
    const convListEl = document.getElementById('conv-list');
    const cacheBadge = document.getElementById('cache-badge');

    const modelBtn = document.getElementById('model-selector-btn');
    const modelDropdown = document.getElementById('model-dropdown');
    const selectedModelNameEl = document.getElementById('selected-model-name');
    const selectedModelTagEl = document.getElementById('selected-model-tag');

    const composerThinkBtn = document.getElementById('composer-think-btn');
    const composerWebBtn = document.getElementById('composer-web-btn');
    const toggleDrawerBtn = document.getElementById('toggle-drawer-btn');
    const closeDrawerBtn = document.getElementById('close-drawer-btn');
    const rightDrawer = document.getElementById('right-drawer');
    const compactBtn = document.getElementById('compact-btn');
    const clearBtn = document.getElementById('clear-btn');
    const queueBar = document.getElementById('message-queue-bar');
    const queueCountLabel = document.getElementById('queue-count-label');
    const queueList = document.getElementById('message-queue-list');
    const queueRunBtn = document.getElementById('queue-run-btn');
    const queueClearBtn = document.getElementById('queue-clear-btn');

    const chatScroll = document.getElementById('chat-scroll');
    const welcomeView = document.getElementById('welcome-view');
    const welcomeSubtitle = document.getElementById('welcome-subtitle');
    const messagesFeed = document.getElementById('messages-feed');

    const composerForm = document.getElementById('composer-form');
    const promptInput = document.getElementById('prompt-input');
    const imgInput = document.getElementById('img-input');
    const attachBtn = document.getElementById('attach-btn');
    const attachmentBar = document.getElementById('attachment-bar');
    const attachmentThumb = document.getElementById('attachment-thumb');
    const attachmentName = document.getElementById('attachment-name');
    const attachmentSize = document.getElementById('attachment-size');
    const removeAttachmentBtn = document.getElementById('remove-attachment-btn');
    const sendBtn = document.getElementById('send-btn');
    const stopBtn = document.getElementById('stop-btn');
    const speedHint = document.getElementById('speed-hint');

    const tempSlider = document.getElementById('temp-slider');
    const tempVal = document.getElementById('temp-val');
    const toppSlider = document.getElementById('topp-slider');
    const toppVal = document.getElementById('topp-val');
    const tokensSlider = document.getElementById('tokens-slider');
    const tokensVal = document.getElementById('tokens-val');
    const stopChipsWrap = document.getElementById('stop-chips-wrap');
    const stopInput = document.getElementById('stop-input');

    // ---------- Helpers ----------
    function escHtml(s) {
      return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }

    function supportsVision(m) {
      if (!m) return false;
      const fam = (m.details?.family || '').toLowerCase();
      const n = (m.name || '').toLowerCase();
      return fam === 'qwen4_moe' || n.includes('qwen4') || n.includes('vl') || n.includes('vision');
    }

    function findVisionModel() {
      return availableModels.find(m => supportsVision(m)) || null;
    }

    let toastTimer = null;
    function showToast(msg) {
      const box = document.getElementById('studio-toast');
      const txt = document.getElementById('studio-toast-text');
      if (!box || !txt) return;
      txt.textContent = msg;
      box.classList.remove('hidden');
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => box.classList.add('hidden'), 3600);
    }

    function ensureVisionModelIfNeeded() {
      const cur = availableModels.find(m => m.name === selectedModel);
      if (supportsVision(cur)) return true;
      const vm = findVisionModel();
      if (vm) {
        selectedModel = vm.name;
        renderModelSelector();
        showToast(`Alternado para ${vm.name} (suporte a imagens/visão)`);
        return true;
      }
      return false;
    }

    function modelBadgeFor(m) {
      const n = (m.name || '').toLowerCase();
      const vis = supportsVision(m);
      if (n.includes('35b') || vis) return { tag: '35B MoE · Visão', color: 'text-secondary', vision: true };
      if (n.includes('8b')) return { tag: '8B · Texto', color: 'text-tertiary', vision: false };
      if (n.includes('4b')) return { tag: '4B · Texto', color: 'text-tertiary', vision: false };
      if (n.includes('0.6b')) return { tag: '0.6B · Texto', color: 'text-primary', vision: false };
      return { tag: 'BF16 · Texto', color: 'text-tertiary', vision: false };
    }

    function renderTexExpr(tex, displayMode) {
      const clean = (tex || '').trim();
      if (!clean) return '';
      if (window.katex && typeof window.katex.renderToString === 'function') {
        try {
          const html = window.katex.renderToString(clean, {
            displayMode: !!displayMode,
            throwOnError: false,
            strict: false,
          });
          return displayMode
            ? `<div class="wmap-math-display my-2.5 overflow-x-auto text-center" data-rendered="1">${html}</div>`
            : `<span class="wmap-math-inline" data-rendered="1">${html}</span>`;
        } catch {}
      }
      const fallback = escHtml(displayMode ? `$$${clean}$$` : `$${clean}$`);
      return displayMode
        ? `<div class="wmap-math-display my-2.5 overflow-x-auto text-center font-mono text-[12.5px] text-primary" data-tex="${encodeURIComponent(clean)}">${fallback}</div>`
        : `<span class="wmap-math-inline font-mono text-[12.5px] text-primary" data-tex="${encodeURIComponent(clean)}">${fallback}</span>`;
    }

    // Safe lightweight Markdown + Code Block + HTML/SVG Preview + KaTeX renderer
    function renderMarkdown(md) {
      if (!md) return '';
      const blocks = [];
      let text = md.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
        const idx = blocks.length;
        const rawLang = (lang || 'text').trim().toLowerCase();
        const cleanLang = escHtml(lang || 'text');
        const trimmedCode = code.replace(/\n$/, '');
        const escapedCode = escHtml(trimmedCode);
        if (rawLang === 'mermaid') {
          blocks.push(
            `<div class="rounded-xl bg-surface-container-lowest border border-secondary/35 overflow-hidden my-3">` +
            `<div class="flex items-center justify-between px-3.5 py-1.5 bg-surface-container-low border-b border-outline-variant/50">` +
            `<span class="font-mono text-[11.5px] text-secondary flex items-center gap-1.5"><span class="material-symbols-outlined text-[14px]">account_tree</span>mermaid</span>` +
            `<button type="button" class="copy-code-btn flex items-center gap-1 px-2 py-0.5 rounded hover:bg-surface-container-high text-on-surface-variant hover:text-on-surface text-[11px] font-medium" data-code="${encodeURIComponent(trimmedCode)}">` +
            `<span class="material-symbols-outlined text-[14px]">content_copy</span><span>Copiar</span></button></div>` +
            `<div class="wmap-mermaid-box p-4 overflow-x-auto flex justify-center" data-mermaid="${encodeURIComponent(trimmedCode)}"><pre class="font-mono text-[12px] text-on-surface-variant">${escapedCode}</pre></div></div>`
          );
          return `\uE000CODEBLK_${idx}\uE001`;
        }
        if (rawLang === 'html-widget' || rawLang === 'widget') {
          const srcDoc = escHtml(trimmedCode);
          blocks.push(
            `<div class="wmap-widget-card rounded-xl bg-surface-container-lowest border border-primary/40 overflow-hidden my-3">` +
            `<div class="flex items-center justify-between px-3.5 py-1.5 bg-surface-container-low border-b border-outline-variant/50">` +
            `<span class="font-mono text-[11.5px] text-primary flex items-center gap-1.5"><span class="material-symbols-outlined text-[14px]">widgets</span>Widget Interativo</span>` +
            `<div class="flex items-center gap-1.5">` +
            `<button type="button" class="toggle-widget-code-btn px-2 py-0.5 rounded hover:bg-surface-container-high text-on-surface-variant hover:text-on-surface text-[11px]">Ver Código</button>` +
            `<button type="button" class="copy-code-btn flex items-center gap-1 px-2 py-0.5 rounded hover:bg-surface-container-high text-on-surface-variant hover:text-on-surface text-[11px]" data-code="${encodeURIComponent(trimmedCode)}"><span class="material-symbols-outlined text-[14px]">content_copy</span><span>Copiar</span></button>` +
            `</div></div>` +
            `<iframe class="wmap-widget-frame w-full h-72 bg-[#0b0e14] border-0" sandbox="allow-scripts" srcdoc="${srcDoc}"></iframe>` +
            `<pre class="wmap-widget-code hidden p-3.5 overflow-x-auto font-mono text-[12px] leading-relaxed text-on-surface"><code>${escapedCode}</code></pre></div>`
          );
          return `\uE000CODEBLK_${idx}\uE001`;
        }
        const canPreview = rawLang === 'html' || rawLang === 'htm' || rawLang === 'svg';
        const previewBtnHtml = canPreview
          ? `<button type="button" class="preview-code-btn flex items-center gap-1 px-2 py-0.5 rounded bg-primary/12 border border-primary/35 text-primary hover:bg-primary/20 text-[11px] font-medium transition-colors" data-preview-lang="${rawLang}" data-code="${encodeURIComponent(trimmedCode)}"><span class="material-symbols-outlined text-[14px]">visibility</span><span>Visualizar</span></button>`
          : '';
        blocks.push(
          `<div class="wmap-code-card rounded-xl bg-surface-container-lowest border border-outline-variant/75 overflow-hidden my-3">` +
          `<div class="flex items-center justify-between px-3.5 py-1.5 bg-surface-container-low border-b border-outline-variant/50 gap-2">` +
          `<span class="font-mono text-[11.5px] text-secondary">${cleanLang}</span>` +
          `<div class="flex items-center gap-1.5">` +
          previewBtnHtml +
          `<button type="button" class="copy-code-btn flex items-center gap-1 px-2 py-0.5 rounded hover:bg-surface-container-high text-on-surface-variant hover:text-on-surface text-[11px] font-medium transition-colors" data-code="${encodeURIComponent(trimmedCode)}">` +
          `<span class="material-symbols-outlined text-[14px]">content_copy</span><span>Copiar</span></button></div></div>` +
          `<pre class="wmap-code-pre p-3.5 overflow-x-auto font-mono text-[12.5px] leading-relaxed text-on-surface"><code>${escapedCode}</code></pre>` +
          (canPreview ? `<div class="wmap-code-preview-wrap hidden border-t border-outline-variant/50 bg-[#0b0e14]"></div>` : '') +
          `</div>`
        );
        return `\uE000CODEBLK_${idx}\uE001`;
      });

      // Extrai blocos matemáticos display (`$$...$$` e `\[...\]`) fora de code blocks
      text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => {
        const idx = blocks.length;
        blocks.push(renderTexExpr(tex, true));
        return `\n\uE000CODEBLK_${idx}\uE001\n`;
      });
      text = text.replace(/\\\[([\s\S]+?)\\\]/g, (_, tex) => {
        const idx = blocks.length;
        blocks.push(renderTexExpr(tex, true));
        return `\n\uE000CODEBLK_${idx}\uE001\n`;
      });

      const lines = text.split('\n');
      let out = [];
      let inUl = false, inOl = false;
      const closeLists = () => {
        if (inUl) { out.push('</ul>'); inUl = false; }
        if (inOl) { out.push('</ol>'); inOl = false; }
      };

      const inlineFmt = (str) => {
        const codeParts = String(str || '').split(/(`[^`]+`)/g);
        return codeParts.map((part) => {
          if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
            return `<code class="inline-code">${escHtml(part.slice(1, -1))}</code>`;
          }
          const inlineSlots = [];
          let working = part.replace(/\\\((.+?)\\\)/g, (_, tex) => {
            const idx = inlineSlots.length;
            inlineSlots.push(renderTexExpr(tex, false));
            return `\uE002ISLOT_${idx}\uE003`;
          });
          working = working.replace(/(^|[^\\$])\$([^\s$](?:[^$\n]*?[^\s$])?)\$(?!\$)/g, (full, lead, tex) => {
            // Evita falsos positivos com moeda (ex: "$100 ... $200")
            if (/^\d+(?:[.,]\d+)?$/.test(tex.trim())) return full;
            const idx = inlineSlots.length;
            inlineSlots.push(renderTexExpr(tex, false));
            return `${lead}\uE002ISLOT_${idx}\uE003`;
          });
          working = working.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
            const idx = inlineSlots.length;
            inlineSlots.push(`<a href="${escHtml(url)}" target="_blank" rel="noopener noreferrer" class="text-primary underline decoration-primary/40 hover:decoration-primary">${escHtml(label)}</a>`);
            return `\uE002ISLOT_${idx}\uE003`;
          });
          let s = escHtml(working);
          s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
          s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
          s = s.replace(/\uE002ISLOT_(\d+)\uE003/g, (_, idx) => inlineSlots[Number(idx)] || '');
          return s;
        }).join('');
      };

      for (const rawLine of lines) {
        const line = rawLine.trimEnd();
        const blkMatch = line.match(/^\uE000CODEBLK_(\d+)\uE001$/);
        if (blkMatch) { closeLists(); out.push(blocks[Number(blkMatch[1])]); continue; }
        if (/^###\s+(.+)/.test(line)) { closeLists(); out.push(`<h3>${inlineFmt(line.replace(/^###\s+/, ''))}</h3>`); continue; }
        if (/^##\s+(.+)/.test(line)) { closeLists(); out.push(`<h2>${inlineFmt(line.replace(/^##\s+/, ''))}</h2>`); continue; }
        if (/^#\s+(.+)/.test(line)) { closeLists(); out.push(`<h1>${inlineFmt(line.replace(/^#\s+/, ''))}</h1>`); continue; }
        if (/^>\s+(.+)/.test(line)) { closeLists(); out.push(`<blockquote>${inlineFmt(line.replace(/^>\s+/, ''))}</blockquote>`); continue; }
        if (/^[-*]\s+(.+)/.test(line)) {
          if (inOl) { out.push('</ol>'); inOl = false; }
          if (!inUl) { out.push('<ul>'); inUl = true; }
          out.push(`<li>${inlineFmt(line.replace(/^[-*]\s+/, ''))}</li>`);
          continue;
        }
        if (/^\d+\.\s+(.+)/.test(line)) {
          if (inUl) { out.push('</ul>'); inUl = false; }
          if (!inOl) { out.push('<ol>'); inOl = true; }
          out.push(`<li>${inlineFmt(line.replace(/^\d+\.\s+/, ''))}</li>`);
          continue;
        }
        if (!line.trim()) { closeLists(); continue; }
        closeLists();
        let p = inlineFmt(line).replace(/\uE000CODEBLK_(\d+)\uE001/g, (_, idx) => blocks[Number(idx)]);
        out.push(`<p>${p}</p>`);
      }
      closeLists();
      return out.join('');
    }

