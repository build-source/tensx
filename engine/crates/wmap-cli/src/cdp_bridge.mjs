#!/usr/bin/env node
// Zero-dependency Chrome DevTools Protocol (CDP) bridge for WMap Studio.
// Requires Node.js 22+ (built-in global `fetch` and `WebSocket`).
// Protocol: newline-delimited JSON commands on stdin -> one JSON object per line on stdout.

import readline from 'node:readline';

function parseArgs(argv) {
  let port = null;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--port' && i + 1 < argv.length) {
      port = Number(argv[++i]);
    } else if (arg.startsWith('--port=')) {
      port = Number(arg.slice('--port='.length));
    }
  }
  if (!Number.isInteger(port) || port <= 0 || port > 65535) {
    throw new Error('Missing or invalid --port <cdp_port> argument');
  }
  return { port };
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function normalizeUrl(raw) {
  const trimmed = String(raw ?? '').trim();
  if (!trimmed) {
    throw new Error('URL cannot be empty');
  }
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)) {
    return trimmed;
  }
  return `https://${trimmed}`;
}

class CdpSession {
  constructor(port) {
    this.port = port;
    this.baseHttp = `http://127.0.0.1:${port}`;
    this.ws = null;
    this.targetId = null;
    this.nextId = 1;
    this.pending = new Map();
    this.eventListeners = new Map();
  }

  isConnected() {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  onEvent(method, handler) {
    let set = this.eventListeners.get(method);
    if (!set) {
      set = new Set();
      this.eventListeners.set(method, set);
    }
    set.add(handler);
    return () => {
      set.delete(handler);
      if (set.size === 0) {
        this.eventListeners.delete(method);
      }
    };
  }

  waitForEvent(method, timeoutMs) {
    return new Promise((resolve) => {
      let done = false;
      const timer = setTimeout(() => {
        if (!done) {
          done = true;
          off();
          resolve(null);
        }
      }, timeoutMs);
      const off = this.onEvent(method, (params) => {
        if (!done) {
          done = true;
          clearTimeout(timer);
          off();
          resolve(params ?? {});
        }
      });
    });
  }

  async listPageTargets() {
    const resp = await fetch(`${this.baseHttp}/json/list`);
    if (!resp.ok) {
      throw new Error(`CDP /json/list failed with HTTP ${resp.status}`);
    }
    const targets = await resp.json();
    if (!Array.isArray(targets)) {
      return [];
    }
    return targets.filter((t) => t && t.type === 'page' && t.webSocketDebuggerUrl);
  }

  async createPageTarget() {
    const url = `${this.baseHttp}/json/new?about:blank`;
    let resp = await fetch(url, { method: 'PUT' });
    if (resp.status === 405) {
      resp = await fetch(url, { method: 'GET' });
    }
    if (!resp.ok) {
      throw new Error(`CDP /json/new failed with HTTP ${resp.status}`);
    }
    const target = await resp.json();
    if (!target || !target.webSocketDebuggerUrl) {
      throw new Error('CDP /json/new did not return a webSocketDebuggerUrl');
    }
    return target;
  }

  async pickTarget() {
    const pages = await this.listPageTargets();
    if (pages.length > 0) {
      // Prefer a non-devtools, non-extension visible page tab if present.
      const normal = pages.find(
        (p) =>
          typeof p.url === 'string' &&
          !p.url.startsWith('devtools://') &&
          !p.url.startsWith('chrome-extension://')
      );
      return normal || pages[0];
    }
    return await this.createPageTarget();
  }

  async ensureConnected() {
    if (this.isConnected()) {
      return;
    }
    this.closeSocket();
    const target = await this.pickTarget();
    await this.connectToTarget(target);
  }

  async connectToTarget(target) {
    this.closeSocket();
    const wsUrl = target.webSocketDebuggerUrl;
    const ws = new WebSocket(wsUrl);

    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(new Error(`Timed out connecting to CDP WebSocket ${wsUrl}`));
      }, 8000);

      const onOpen = () => {
        clearTimeout(timer);
        cleanup();
        resolve();
      };
      const onError = (err) => {
        clearTimeout(timer);
        cleanup();
        reject(new Error(`CDP WebSocket error: ${err?.message || 'connection failed'}`));
      };
      const onClose = () => {
        clearTimeout(timer);
        cleanup();
        reject(new Error('CDP WebSocket closed before open'));
      };
      const cleanup = () => {
        ws.removeEventListener('open', onOpen);
        ws.removeEventListener('error', onError);
        ws.removeEventListener('close', onClose);
      };

      ws.addEventListener('open', onOpen);
      ws.addEventListener('error', onError);
      ws.addEventListener('close', onClose);
    });

    this.ws = ws;
    this.targetId = target.id || null;

    ws.addEventListener('message', (event) => {
      let raw = event.data;
      if (typeof raw !== 'string') {
        if (raw instanceof ArrayBuffer) {
          raw = new TextDecoder().decode(raw);
        } else if (ArrayBuffer.isView(raw)) {
          raw = new TextDecoder().decode(raw);
        } else {
          raw = String(raw);
        }
      }
      let msg;
      try {
        msg = JSON.parse(raw);
      } catch {
        return;
      }
      if (typeof msg.id === 'number') {
        const entry = this.pending.get(msg.id);
        if (entry) {
          this.pending.delete(msg.id);
          clearTimeout(entry.timer);
          if (msg.error) {
            const detail = msg.error.message || JSON.stringify(msg.error);
            entry.reject(new Error(`CDP error (${msg.error.code ?? 'unknown'}): ${detail}`));
          } else {
            entry.resolve(msg.result ?? {});
          }
        }
      } else if (typeof msg.method === 'string') {
        const listeners = this.eventListeners.get(msg.method);
        if (listeners) {
          for (const fn of [...listeners]) {
            try {
              fn(msg.params ?? {});
            } catch {
              // Ignore listener errors
            }
          }
        }
      }
    });

    ws.addEventListener('close', () => {
      if (this.ws === ws) {
        this.ws = null;
        this.targetId = null;
      }
      this.rejectAllPending('CDP WebSocket closed');
    });

    ws.addEventListener('error', () => {
      // Close handler will clean up pending requests.
    });

    await this.send('Page.enable');
    await this.send('Runtime.enable');
    try {
      await this.send('Page.bringToFront');
    } catch {
      // Non-fatal if window manager rejects focus.
    }
  }

  rejectAllPending(reason) {
    for (const [, entry] of this.pending.entries()) {
      clearTimeout(entry.timer);
      entry.reject(new Error(reason));
    }
    this.pending.clear();
  }

  closeSocket() {
    if (this.ws) {
      const ws = this.ws;
      this.ws = null;
      this.targetId = null;
      try {
        ws.close();
      } catch {
        // Ignore close errors.
      }
    }
    this.rejectAllPending('CDP session reset');
  }

  async send(method, params = {}, timeoutMs = 15000) {
    if (!this.isConnected()) {
      await this.ensureConnected();
    }
    const id = this.nextId++;
    const payload = JSON.stringify({ id, method, params });

    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`CDP method ${method} timed out after ${timeoutMs}ms`));
      }, timeoutMs);

      this.pending.set(id, { resolve, reject, timer });
      try {
        this.ws.send(payload);
      } catch (err) {
        this.pending.delete(id);
        clearTimeout(timer);
        reject(err);
      }
    });
  }

  async evaluate(expression, { awaitPromise = true, timeoutMs = 15000 } = {}) {
    const res = await this.send(
      'Runtime.evaluate',
      {
        expression,
        returnByValue: true,
        awaitPromise,
      },
      timeoutMs
    );
    if (res.exceptionDetails) {
      const desc =
        res.exceptionDetails.exception?.description ||
        res.exceptionDetails.text ||
        'JavaScript evaluation exception';
      throw new Error(desc);
    }
    return res.result ? res.result.value : undefined;
  }

  async getPageMeta() {
    try {
      const meta = await this.evaluate(
        '(() => ({ url: String(location.href || ""), title: String(document.title || "") }))()',
        { awaitPromise: false, timeoutMs: 5000 }
      );
      return {
        url: meta?.url ?? '',
        title: meta?.title ?? '',
      };
    } catch {
      return { url: '', title: '' };
    }
  }
}

async function handleNavigate(cdp, cmd) {
  const url = normalizeUrl(cmd.url);
  await cdp.ensureConnected();

  const loadPromise = cdp.waitForEvent('Page.loadEventFired', 12000);
  const frameStopPromise = cdp.waitForEvent('Page.frameStoppedLoading', 12000);

  const navRes = await cdp.send('Page.navigate', { url }, 15000);
  if (navRes && navRes.errorText) {
    throw new Error(`Navigation failed: ${navRes.errorText}`);
  }

  // Wait for load event (or frameStoppedLoading if same-document / fast cache), max 12s.
  await Promise.race([
    loadPromise,
    (async () => {
      const stopped = await frameStopPromise;
      if (stopped) {
        await sleep(300);
      }
    })(),
    sleep(12000),
  ]);

  // Brief settle for client-rendered titles/redirects.
  await sleep(250);
  const meta = await cdp.getPageMeta();
  return { ok: true, url: meta.url || url, title: meta.title };
}

async function handleReadPage(cdp, cmd) {
  await cdp.ensureConnected();
  const maxCharsRaw = Number(cmd.max_chars);
  const maxChars =
    Number.isFinite(maxCharsRaw) && maxCharsRaw > 0
      ? Math.min(Math.floor(maxCharsRaw), 50000)
      : 6000;

  const script = `(() => {
    const maxChars = ${maxChars};
    const isVisible = (el) => {
      if (!el || el.nodeType !== 1) return false;
      const style = window.getComputedStyle(el);
      if (!style) return false;
      if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
        return false;
      }
      const rects = el.getClientRects();
      if (!rects || rects.length === 0) return false;
      const rect = el.getBoundingClientRect();
      return rect.width > 0 && rect.height > 0;
    };

    const clean = (s, limit = 120) => {
      const t = String(s || '').replace(/\\s+/g, ' ').trim();
      return t.length > limit ? t.slice(0, limit - 1) + '…' : t;
    };

    // Clear previous index markers.
    document.querySelectorAll('[data-wmap-idx]').forEach((el) => {
      el.removeAttribute('data-wmap-idx');
    });

    const selector = [
      'a[href]',
      'button',
      'input:not([type="hidden"])',
      'textarea',
      'select',
      'summary',
      '[role="button"]',
      '[role="link"]',
      '[role="tab"]',
      '[role="menuitem"]',
      '[role="checkbox"]',
      '[role="radio"]',
      '[contenteditable="true"]'
    ].join(',');

    const candidates = Array.from(document.querySelectorAll(selector));
    const elements = [];
    const maxElements = 120;

    for (const el of candidates) {
      if (elements.length >= maxElements) break;
      if (!isVisible(el)) continue;

      const idx = elements.length;
      el.setAttribute('data-wmap-idx', String(idx));

      const tag = el.tagName.toLowerCase();
      const attrs = [];
      if (tag === 'a') {
        const href = el.getAttribute('href');
        if (href) attrs.push('href=' + JSON.stringify(clean(href, 100)));
      } else if (tag === 'input') {
        const type = el.getAttribute('type') || 'text';
        attrs.push('type=' + JSON.stringify(type));
        const placeholder = el.getAttribute('placeholder');
        if (placeholder) attrs.push('placeholder=' + JSON.stringify(clean(placeholder, 80)));
        const name = el.getAttribute('name');
        if (name) attrs.push('name=' + JSON.stringify(clean(name, 40)));
        if (type === 'checkbox' || type === 'radio') {
          attrs.push('checked=' + String(Boolean(el.checked)));
        } else if (el.value && type !== 'password') {
          attrs.push('value=' + JSON.stringify(clean(el.value, 60)));
        }
      } else if (tag === 'textarea') {
        const placeholder = el.getAttribute('placeholder');
        if (placeholder) attrs.push('placeholder=' + JSON.stringify(clean(placeholder, 80)));
        if (el.value) attrs.push('value=' + JSON.stringify(clean(el.value, 60)));
      } else if (tag === 'select') {
        const name = el.getAttribute('name');
        if (name) attrs.push('name=' + JSON.stringify(clean(name, 40)));
        if (el.value) attrs.push('value=' + JSON.stringify(clean(el.value, 60)));
      } else {
        const role = el.getAttribute('role');
        if (role) attrs.push('role=' + JSON.stringify(role));
      }

      const label = clean(
        el.innerText ||
          el.textContent ||
          el.getAttribute('aria-label') ||
          el.getAttribute('title') ||
          el.getAttribute('alt') ||
          '',
        100
      );

      const openTag = attrs.length > 0 ? '<' + tag + ' ' + attrs.join(' ') + '>' : '<' + tag + '>';
      elements.push(label ? '[' + idx + '] ' + openTag + ' ' + label : '[' + idx + '] ' + openTag);
    }

    let rawText = document.body ? (document.body.innerText || '') : '';
    rawText = rawText.replace(/\\r\\n/g, '\\n').replace(/\\n{3,}/g, '\\n\\n').trim();
    const truncated = rawText.length > maxChars;
    const text = truncated ? rawText.slice(0, maxChars) + '\\n...[truncated]' : rawText;

    return {
      url: String(location.href || ''),
      title: String(document.title || ''),
      text,
      elements,
    };
  })()`;

  const data = await cdp.evaluate(script, { awaitPromise: false, timeoutMs: 15000 });
  return {
    ok: true,
    url: data?.url ?? '',
    title: data?.title ?? '',
    text: data?.text ?? '',
    elements: Array.isArray(data?.elements) ? data.elements : [],
  };
}

function buildLocatorExpr(cmd) {
  const hasIndex = cmd.index !== undefined && cmd.index !== null;
  const hasSelector = typeof cmd.selector === 'string' && cmd.selector.trim().length > 0;

  if (hasIndex) {
    const idx = Number(cmd.index);
    if (!Number.isInteger(idx) || idx < 0) {
      throw new Error(`Invalid element index: ${cmd.index}`);
    }
    return `document.querySelector(${JSON.stringify(`[data-wmap-idx="${idx}"]`)})`;
  }
  if (hasSelector) {
    return `document.querySelector(${JSON.stringify(cmd.selector.trim())})`;
  }
  return null;
}

async function handleClick(cdp, cmd) {
  await cdp.ensureConnected();
  const locator = buildLocatorExpr(cmd);
  if (!locator) {
    throw new Error('click requires either "selector" or "index"');
  }

  const locateScript = `(() => {
    const el = ${locator};
    if (!el) return { found: false };
    el.scrollIntoView({ behavior: 'instant', block: 'center', inline: 'center' });
    const rect = el.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const inViewport =
      rect.width > 0 &&
      rect.height > 0 &&
      cx >= 0 &&
      cy >= 0 &&
      cx <= window.innerWidth &&
      cy <= window.innerHeight;
    if (!inViewport) {
      try { el.focus(); } catch {}
      el.click();
      return { found: true, clickedViaDom: true };
    }
    return { found: true, clickedViaDom: false, x: cx, y: cy };
  })()`;

  const info = await cdp.evaluate(locateScript, { awaitPromise: false, timeoutMs: 10000 });
  if (!info || !info.found) {
    throw new Error(
      cmd.index !== undefined && cmd.index !== null
        ? `Element with index ${cmd.index} not found (call read_page first to refresh indices)`
        : `Element matching selector ${JSON.stringify(cmd.selector)} not found`
    );
  }

  if (!info.clickedViaDom) {
    const x = info.x;
    const y = info.y;
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
    await cdp.send('Input.dispatchMouseEvent', {
      type: 'mousePressed',
      x,
      y,
      button: 'left',
      clickCount: 1,
    });
    await cdp.send('Input.dispatchMouseEvent', {
      type: 'mouseReleased',
      x,
      y,
      button: 'left',
      clickCount: 1,
    });
  }

  await sleep(500);
  if (!cdp.isConnected()) {
    await cdp.ensureConnected();
  }
  const meta = await cdp.getPageMeta();
  return { ok: true, url: meta.url, title: meta.title };
}

async function handleType(cdp, cmd) {
  await cdp.ensureConnected();
  if (typeof cmd.text !== 'string') {
    throw new Error('type requires a string "text" field');
  }
  const locator = buildLocatorExpr(cmd);
  const textJson = JSON.stringify(cmd.text);

  const typeScript = `(() => {
    const el = ${locator ? locator : 'document.activeElement'};
    if (!el || el === document.body) {
      return { found: false };
    }
    el.scrollIntoView({ behavior: 'instant', block: 'center', inline: 'center' });
    el.focus();

    const text = ${textJson};
    const tag = el.tagName ? el.tagName.toLowerCase() : '';

    if (tag === 'input' || tag === 'textarea') {
      const proto = tag === 'textarea' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      const desc = Object.getOwnPropertyDescriptor(proto, 'value');
      if (desc && typeof desc.set === 'function') {
        desc.set.call(el, text);
      } else {
        el.value = text;
      }
      el.dispatchEvent(new Event('input', { bubbles: true, cancelable: true }));
      el.dispatchEvent(new Event('change', { bubbles: true, cancelable: true }));
    } else if (tag === 'select') {
      el.value = text;
      el.dispatchEvent(new Event('input', { bubbles: true, cancelable: true }));
      el.dispatchEvent(new Event('change', { bubbles: true, cancelable: true }));
    } else if (el.isContentEditable) {
      el.textContent = text;
      el.dispatchEvent(new Event('input', { bubbles: true, cancelable: true }));
    } else {
      return { found: true, unsupported: tag };
    }
    return { found: true };
  })()`;

  const res = await cdp.evaluate(typeScript, { awaitPromise: false, timeoutMs: 10000 });
  if (!res || !res.found) {
    throw new Error(
      cmd.index !== undefined && cmd.index !== null
        ? `Input element with index ${cmd.index} not found`
        : cmd.selector
          ? `Input element matching selector ${JSON.stringify(cmd.selector)} not found`
          : 'No focused input element found; provide "selector" or "index"'
    );
  }
  if (res.unsupported) {
    throw new Error(`Element <${res.unsupported}> is not a text input or contenteditable element`);
  }

  if (cmd.submit === true) {
    await cdp.send('Input.dispatchKeyEvent', {
      type: 'rawKeyDown',
      key: 'Enter',
      code: 'Enter',
      windowsVirtualKeyCode: 13,
      nativeVirtualKeyCode: 13,
    });
    await cdp.send('Input.dispatchKeyEvent', {
      type: 'char',
      text: '\r',
      unmodifiedText: '\r',
      key: 'Enter',
      code: 'Enter',
      windowsVirtualKeyCode: 13,
      nativeVirtualKeyCode: 13,
    });
    await cdp.send('Input.dispatchKeyEvent', {
      type: 'keyUp',
      key: 'Enter',
      code: 'Enter',
      windowsVirtualKeyCode: 13,
      nativeVirtualKeyCode: 13,
    });
    await sleep(400);
  }

  return { ok: true };
}

async function handleScroll(cdp, cmd) {
  await cdp.ensureConnected();
  const deltaY = Number.isFinite(Number(cmd.delta_y)) ? Number(cmd.delta_y) : 600;
  const deltaX = Number.isFinite(Number(cmd.delta_x)) ? Number(cmd.delta_x) : 0;

  await cdp.evaluate(
    `(() => { window.scrollBy({ left: ${deltaX}, top: ${deltaY}, behavior: 'smooth' }); return true; })()`,
    { awaitPromise: false, timeoutMs: 5000 }
  );
  await sleep(300);

  const pos = await cdp.evaluate(
    `(() => ({
      scroll_y: Math.round(window.scrollY || 0),
      scroll_height: Math.round(document.documentElement?.scrollHeight || document.body?.scrollHeight || 0)
    }))()`,
    { awaitPromise: false, timeoutMs: 5000 }
  );

  return {
    ok: true,
    scroll_y: pos?.scroll_y ?? 0,
    scroll_height: pos?.scroll_height ?? 0,
  };
}

async function handleEval(cdp, cmd) {
  await cdp.ensureConnected();
  if (typeof cmd.js !== 'string') {
    throw new Error('eval requires a string "js" field');
  }
  const value = await cdp.evaluate(cmd.js, { awaitPromise: true, timeoutMs: 15000 });
  return { ok: true, result: value === undefined ? null : value };
}

async function handleScreenshot(cdp) {
  await cdp.ensureConnected();
  const shot = await cdp.send('Page.captureScreenshot', { format: 'png' }, 15000);
  const meta = await cdp.getPageMeta();
  return {
    ok: true,
    base64: shot?.data ?? '',
    url: meta.url,
    title: meta.title,
  };
}

function writeResponse(obj) {
  process.stdout.write(`${JSON.stringify(obj)}\n`);
}

async function main() {
  const { port } = parseArgs(process.argv.slice(2));
  const cdp = new CdpSession(port);

  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  for await (const rawLine of rl) {
    const line = rawLine.trim();
    if (!line) continue;

    let cmd;
    try {
      cmd = JSON.parse(line);
    } catch (err) {
      writeResponse({ ok: false, error: `Invalid JSON command: ${err.message}` });
      continue;
    }

    const op = cmd?.op;
    if (op === 'close') {
      cdp.closeSocket();
      writeResponse({ ok: true });
      rl.close();
      process.exit(0);
    }

    try {
      let result;
      switch (op) {
        case 'navigate':
          result = await handleNavigate(cdp, cmd);
          break;
        case 'read_page':
          result = await handleReadPage(cdp, cmd);
          break;
        case 'click':
          result = await handleClick(cdp, cmd);
          break;
        case 'type':
          result = await handleType(cdp, cmd);
          break;
        case 'scroll':
          result = await handleScroll(cdp, cmd);
          break;
        case 'eval':
          result = await handleEval(cdp, cmd);
          break;
        case 'screenshot':
          result = await handleScreenshot(cdp);
          break;
        case 'ping':
          await cdp.ensureConnected();
          result = { ok: true };
          break;
        default:
          result = { ok: false, error: `Unknown op: ${String(op)}` };
      }
      writeResponse(result);
    } catch (err) {
      writeResponse({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  cdp.closeSocket();
}

main().catch((err) => {
  process.stderr.write(`[cdp_bridge] fatal: ${err instanceof Error ? err.stack || err.message : String(err)}\n`);
  process.exit(1);
});
