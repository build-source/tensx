const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const studioSync = require('../engine/crates/tensx-cli/src/studio_ui/js/01_sync_helpers.js');

const source = fs.readFileSync(require.resolve('../engine/crates/tensx-cli/src/studio_ui/js/05_chat_stream.js'), 'utf8');
const turn = source.slice(source.indexOf('    async function runAssistantTurn('), source.indexOf('    async function dispatchConversationPayload('));

function setup(chatResponse) {
  const requests = [], errors = [];
  const context = {
    AbortController, TextDecoder, TextEncoder, performance, studioSync,
    thinkEnabled: false, webSearchEnabled: false, selectedModel: 'test',
    activeConvId: 'other', activeRuns: new Map(), activeAbort: null, conversations: [],
    detectedGpuName: 'GPU', availableModels: [], supportsVision: () => false, speedHint: {},
    tempSlider: { value: 0 }, toppSlider: { value: 1 }, tokensSlider: { value: 64 },
    stopSequences: [], agentCwd: '', serverOnline: true,
    window: { loadAllSkills: async () => {}, skillsForTurn: () => [] },
    syncComposerState() {}, renderSidebar() {}, pushLiveSyncSnapshot() {},
    formatLocalDateTimeForPrompt: () => 'hoje', shouldRunChatWebSearch: () => false,
    persistConversation: async () => true, pollTelemetry() {}, getConvQueue: () => [],
    requestAnimationFrame: () => 1, cancelAnimationFrame() {},
    showToast: msg => errors.push(msg),
    fetch: async (url, options) => {
      requests.push({ url, body: JSON.parse(options.body) });
      if (url !== '/api/chat') return { ok: false };
      if (chatResponse) return chatResponse;
      let read = false;
      return { ok: true, body: { getReader: () => ({
        read: async () => {
          if (read) return { done: true };
          read = true;
          return { done: false, value: new TextEncoder().encode(JSON.stringify({
            message: { content: 'Resposta '.repeat(20) }, done: true, eval_count: 20, eval_duration: 1e9,
          }) + '\n') };
        },
      }) } };
    },
  };
  vm.runInNewContext(turn + '\nthis.runTurn = runAssistantTurn;', context);
  return { run: context.runTurn, requests, errors };
}

function streamResponse(chunks) {
  const data = chunks.map(chunk => new TextEncoder().encode(JSON.stringify(chunk) + '\n'));
  return { ok: true, body: { getReader: () => ({
    read: async () => data.length ? { done: false, value: data.shift() } : { done: true },
  }) } };
}

test('HTTP 524 não exibe o HTML da Cloudflare', async () => {
  const { run, errors } = setup({ ok: false, status: 524, body: { cancel: async () => {} } });
  const conv = { id: '524', messages: [{ role: 'user', content: 'Oi' }] };
  await run(conv);
  assert.match(errors[0], /HTTP 524/);
  assert.doesNotMatch(conv.messages[1].content, /<!DOCTYPE|<html/i);
});

test('erro enviado no stream encerra a geração com mensagem legível', async () => {
  const { run, errors } = setup(streamResponse([
    { stage: 'waiting', done: false }, { heartbeat: true, done: false },
    { error: { message: 'Contexto excedido', status: 400 }, done: true },
  ]));
  const conv = { id: 'err', messages: [{ role: 'user', content: 'Oi' }] };
  await run(conv);
  assert.match(errors[0], /Contexto excedido/);
});

test('stream interrompido não é considerado resposta completa', async () => {
  const { run, errors } = setup(streamResponse([{ message: { content: 'Parcial' }, done: false }]));
  const conv = { id: 'cut', messages: [{ role: 'user', content: 'Oi' }] };
  await run(conv);
  assert.match(errors[0], /interrompida/);
});

test('sinais de espera não alteram a resposta', async () => {
  const { run, errors } = setup(streamResponse([
    { stage: 'waiting', done: false }, { heartbeat: true, done: false },
    { stage: 'preparing', done: false },
    { message: { content: 'Olá' }, done: false }, { done: true, eval_count: 1 },
  ]));
  const conv = { id: 'ok', messages: [{ role: 'user', content: 'Oi' }] };
  await run(conv);
  assert.deepEqual(errors, []);
  assert.equal(conv.messages[1].content, 'Olá');
});

test('envia a pergunta e indexa a resposta sem incluir o placeholder', async () => {
  const { run, requests, errors } = setup();
  const conv = { id: '1', messages: [{ role: 'user', content: 'Qual é a resposta?' }] };
  await run(conv);
  assert.deepEqual(errors, []);
  const chat = requests.find(r => r.url === '/api/chat').body;
  assert.equal(chat.messages.length, 1);
  assert.match(chat.messages[0].content, /Qual é a resposta\?/);
  assert.equal(requests.find(r => r.url === '/api/studio/cache/index').body.user_prompt, 'Qual é a resposta?');
  assert.equal(conv.messages[1].role, 'assistant');
  assert.deepEqual(errors, []);
});

test('regeneração mantém o histórico e a pergunta mais recente', async () => {
  const { run, requests, errors } = setup();
  const conv = { id: '2', messages: [
    { role: 'user', content: 'Primeira' }, { role: 'assistant', content: 'Anterior' },
    { role: 'user', content: 'Segunda' },
  ] };
  await run(conv);
  assert.deepEqual(errors, []);
  const chat = requests.find(r => r.url === '/api/chat').body;
  assert.equal(chat.messages.length, 3);
  assert.match(chat.messages[2].content, /Segunda/);
  assert.equal(requests.find(r => r.url === '/api/studio/cache/index').body.user_prompt, 'Segunda');
  assert.deepEqual(errors, []);
});

test('automático delega o raciocínio e envia o fuso sem gravar um relógio antigo', async () => {
  const { run, requests, errors } = setup();
  const conv = { id: '3', messages: [{ role: 'user', content: 'Oi' }] };
  await run(conv, { model: 'auto' });
  assert.deepEqual(errors, []);
  const chat = requests.find(r => r.url === '/api/chat').body;
  assert.equal(chat.think, undefined);
  assert.equal(typeof chat.tensx_context.timezone_offset_minutes, 'number');
  assert.equal(chat.messages[0].content, 'Oi');
});

test('a escolha manual de desativar raciocínio é preservada', async () => {
  const { run, requests, errors } = setup();
  const conv = { id: '4', messages: [{ role: 'user', content: 'Implemente um algoritmo' }] };
  await run(conv, { model: 'auto', autoThinkOverride: false });
  assert.deepEqual(errors, []);
  assert.equal(requests.find(r => r.url === '/api/chat').body.think, false);
});
