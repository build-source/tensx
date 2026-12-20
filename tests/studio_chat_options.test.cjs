const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const studioSync = require('../engine/crates/tensx-cli/src/studio_ui/js/01_sync_helpers.js');

const source = fs.readFileSync(require.resolve('../engine/crates/tensx-cli/src/studio_ui/js/05_chat_stream.js'), 'utf8');
const search = source.slice(source.indexOf('    function shouldRunChatWebSearch('), source.indexOf('    async function runAssistantTurn('));
const turn = source.slice(source.indexOf('    async function runAssistantTurn('), source.indexOf('    async function dispatchConversationPayload('));

function setup() {
  const requests = [], errors = [];
  const wire = new TextEncoder().encode([
    { stage: 'waiting', done: false },
    { message: { thinking: 'Análise ' }, done: false },
    { message: { thinking: 'concluída.' }, done: false },
    { message: { content: 'Olá, mundo!' }, done: false },
    { done: true, eval_count: 8, eval_duration: 1e9 },
  ].map(x => JSON.stringify(x) + '\n').join(''));
  // Split inside UTF-8 sequences and JSON records.
  const chunks = Array.from({ length: Math.ceil(wire.length / 7) }, (_, i) => wire.slice(i * 7, i * 7 + 7));
  const context = {
    AbortController, TextDecoder, TextEncoder, performance, studioSync,
    thinkEnabled: false, webSearchEnabled: true, selectedModel: 'test',
    activeConvId: 'other', activeRuns: new Map(), activeAbort: null, conversations: [],
    detectedGpuName: 'GPU', availableModels: [], supportsVision: () => true, speedHint: {},
    tempSlider: { value: 0 }, toppSlider: { value: 1 }, tokensSlider: { value: 64 },
    stopSequences: [], agentCwd: '', serverOnline: true,
    window: { loadAllSkills: async () => {}, skillsForTurn: () => [] },
    syncComposerState() {}, renderSidebar() {}, pushLiveSyncSnapshot() {},
    formatLocalDateTimeForPrompt: () => 'hoje',
    persistConversation: async () => true, pollTelemetry() {}, getConvQueue: () => [],
    requestAnimationFrame: () => 1, cancelAnimationFrame() {},
    showToast: msg => errors.push(msg),
    fetch: async (url, options) => {
      requests.push({ url, body: JSON.parse(options.body) });
      if (url === '/api/studio/cache/recall') return { ok: true, json: async () => ({ rules_block: 'Regra local', recalled_block: '' }) };
      if (url === '/api/studio/web/search') return { ok: true, json: async () => ({
        context_block: 'Fonte pública', results: [], provider: 'mock',
      }) };
      if (url === '/api/chat') return { ok: true, body: { getReader: () => ({
        read: async () => chunks.length ? { done: false, value: chunks.shift() } : { done: true },
      }) } };
      return { ok: false };
    },
  };
  vm.runInNewContext(search + turn + '\nthis.run = runAssistantTurn;', context);
  return { run: context.run, requests, errors };
}

test('thinking e resposta ficam separados mesmo com UTF-8 e JSON fragmentados', async () => {
  const { run, requests, errors } = setup();
  const conv = { id: 'think', messages: [{ role: 'user', content: 'Oi' }] };
  await run(conv, { thinkEnabled: true, webEnabled: false });
  const request = requests.find(r => r.url === '/api/chat').body;
  assert.equal(request.think, true);
  assert.equal(request.stream, true);
  assert.equal(conv.messages[1].thinking, 'Análise concluída.');
  assert.equal(conv.messages[1].content, 'Olá, mundo!');
  assert.deepEqual(errors, []);
});

test('web desligada impede pesquisa mesmo com forceWeb', async () => {
  const { run, requests, errors } = setup();
  await run({ id: 'off', messages: [{ role: 'user', content: 'Pesquise notícias atuais na web' }] },
    { webEnabled: false, forceWeb: true, thinkEnabled: false });
  assert.equal(requests.some(r => r.url === '/api/studio/web/search'), false);
  assert.equal(requests.find(r => r.url === '/api/chat').body.think, false);
  assert.deepEqual(errors, []);
});

test('web ligada injeta fontes e preserva instruções da conversa', async () => {
  const { run, requests, errors } = setup();
  const conv = { id: 'on', systemPrompt: 'Responda em português', messages: [
    { role: 'user', content: 'Pesquise notícias atuais na web' },
  ] };
  await run(conv, { webEnabled: true, thinkEnabled: false });
  assert.equal(requests.filter(r => r.url === '/api/studio/web/search').length, 1);
  const messages = requests.find(r => r.url === '/api/chat').body.messages;
  assert.equal(messages[0].role, 'system');
  assert.match(messages[0].content, /Responda em português/);
  assert.match(messages[0].content, /Regra local/);
  assert.match(messages[1].content, /Fonte pública/);
  assert.deepEqual(errors, []);
});

function toggleControls(models, selectedModel) {
  const code = fs.readFileSync(require.resolve('../engine/crates/tensx-cli/src/studio_ui/js/03_sidebar_models.js'), 'utf8');
  const controls = code.slice(0, code.indexOf('    // ---------- Sidebar (Desktop Collapse'));
  function element() {
    const listeners = {}, attributes = {}, classes = new Set();
    return {
      classList: {
        add: (...names) => names.forEach(n => classes.add(n)),
        remove: (...names) => names.forEach(n => classes.delete(n)),
        toggle: (name, enabled) => enabled ? classes.add(name) : classes.delete(name),
        contains: name => classes.has(name),
      },
      setAttribute: (key, value) => { attributes[key] = value; },
      addEventListener: (name, callback) => { listeners[name] = callback; },
      click: () => listeners.click(), attributes,
    };
  }
  const storage = new Map(), notices = [];
  const context = {
    selectedModel, availableModels: models, thinkEnabled: false, webSearchEnabled: false,
    composerThinkBtn: element(), composerWebBtn: element(), WEB_SEARCH_KEY: 'web',
    localStorage: { setItem: (key, value) => storage.set(key, value) },
    showToast: message => notices.push(message),
  };
  vm.runInNewContext(controls + '\nthis.syncThink = setThink;', context);
  return { context, storage, notices };
}

test('Thinking indisponível informa a limitação sem ativar o modo', () => {
  const { context, notices } = toggleControls([{ name: 'instruct', details: { thinking_mode: 'unsupported' } }], 'instruct');
  context.syncThink(true);
  context.composerThinkBtn.click();
  assert.equal(context.thinkEnabled, false);
  assert.equal(context.composerThinkBtn.attributes['aria-disabled'], 'true');
  assert.match(notices.at(-1), /não suporta Thinking/);
});

test('Thinking alternável e obrigatório respeitam capacidades', () => {
  const { context } = toggleControls([
    { name: 'switch', details: { thinking_mode: 'switchable' } },
    { name: 'reasoning', details: { thinking_mode: 'always' } },
  ], 'switch');
  context.syncThink(false);
  context.composerThinkBtn.click();
  assert.equal(context.thinkEnabled, true);
  context.composerThinkBtn.click();
  assert.equal(context.thinkEnabled, false);
  context.selectedModel = 'reasoning';
  context.syncThink(false);
  context.composerThinkBtn.click();
  assert.equal(context.thinkEnabled, true);
  assert.equal(context.composerThinkBtn.attributes['aria-disabled'], 'true');
});

test('Controle web persiste a escolha e informa a mudança', () => {
  const { context, storage, notices } = toggleControls([], 'none');
  context.composerWebBtn.click();
  assert.equal(context.webSearchEnabled, true);
  assert.equal(context.composerWebBtn.attributes['aria-pressed'], 'true');
  assert.equal(storage.get('web'), '1');
  context.composerWebBtn.click();
  assert.equal(context.webSearchEnabled, false);
  assert.equal(context.composerWebBtn.attributes['aria-pressed'], 'false');
  assert.equal(storage.get('web'), '0');
  assert.match(notices.at(-1), /desativado/);
});
