// Isolated, read-only browser smoke tests. See docs/STUDIO_TESTING.md.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { createServer } from 'node:net';
import { mkdtemp, mkdir, rm } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { studioTestEnv } from './studio_test_env.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const temp = await mkdtemp(join(tmpdir(), 'tensx-interactions-'));
const models = join(temp, 'models');
await mkdir(models);
const socket = createServer();
await new Promise(r => socket.listen(0, '127.0.0.1', r));
const port = socket.address().port;
await new Promise(r => socket.close(r));
const base = 'http://127.0.0.1:' + port;
const server = spawn(process.env.TENSX_BINARY || resolve('engine/target/debug/tensx'),
  ['serve', '--models-dir', models, '--port', String(port), '--db-path', join(temp, 'studio.db')],
  { env: studioTestEnv(temp), stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let browser;
try {
  let ready = false;
  for (let i = 0; i < 150; i++) {
    if (server.exitCode !== null) throw Error('TensX exited before startup');
    try { ready = (await fetch(base)).ok; } catch {}
    if (ready) break;
    await sleep(100);
  }
  assert.ok(ready, 'TensX did not start');
  browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN || '/usr/bin/google-chrome',
    args: process.env.CHROME_NO_SANDBOX === '1' ? ['--no-sandbox'] : [],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base, { waitUntil: 'load', timeout: 60000 });
  await page.locator('#studio-header').waitFor();
  const click = async selector => { await page.locator(selector).click({ timeout: 8000 }); };
  const visible = async selector => { await page.locator(selector).waitFor({ state: 'visible', timeout: 8000 }); };
  const hidden = async selector => { await page.locator(selector).waitFor({ state: 'hidden', timeout: 8000 }); };
  const station = async open => {
    if (await page.locator('#sidebar-station').evaluate(el => el.open) !== open) await click('#sidebar-station summary');
  };
  const passed = [];
  const check = async (name, fn) => { await fn(); passed.push(name); };

  await check('modos chat e agente', async () => {
    await click('#header-agent-btn'); await visible('#agent-toolbar');
    await click('#mode-chat-btn'); await hidden('#agent-toolbar');
  });
  await check('compositor e opções', async () => {
    await click('#composer-web-btn'); await click('#composer-web-btn');
    await click('#composer-slash-btn'); await visible('#slash-palette');
    await page.keyboard.press('Escape');
    await click('#composer-mention-btn'); await visible('#mention-palette');
    await page.keyboard.press('Escape');
    await page.locator('#prompt-input').fill('');
    await click('#composer-skills-btn'); await visible('#skills-modal');
    await click('#close-skills-modal');
  });
  await check('menu e filtros de conversas', async () => {
    await page.setViewportSize({ width: 390, height: 844 });
    await click('#header-more-toggle'); await visible('#header-more-items');
    await click('#header-more-toggle'); await hidden('#header-more-items');
    await page.setViewportSize({ width: 1440, height: 900 });
    await station(true);
    await click('#conv-filter-pinned'); await click('#conv-filter-starred'); await click('#conv-filter-all');
    await station(false);
  });
  await check('painéis laterais', async () => {
    await click('#toggle-sidepane-btn'); await visible('#studio-side-pane');
    for (const [tab, panel] of Object.entries({
      browser: '#sp-view-browser', terminal: '#sp-view-terminal', files: '#sp-view-files',
      artifacts: '#side-panel-artifacts', review: '#side-panel-review', workflows: '#side-panel-workflows',
      swarm: '#sp-view-swarm', schedules: '#sp-view-schedules',
    })) {
      await click('[data-sp-tab="' + tab + '"]'); await visible(panel);
    }
    await click('#close-sidepane-btn'); await hidden('#studio-side-pane');
  });
  await check('modais da estação', async () => {
    await station(true);
    for (const [open, modal, close] of [
      ['open-models-btn', 'models-modal', 'close-models-modal'],
      ['open-mcps-btn', 'mcps-modal', 'close-mcps-modal'],
      ['open-hub-btn', 'hub-modal', 'close-hub-modal'],
      ['open-remote-btn', 'remote-modal', 'close-remote-modal'],
      ['open-skills-btn', 'skills-modal', 'close-skills-modal'],
      ['open-guide-btn', 'guide-modal', 'close-guide-modal'],
    ]) {
      await click('#' + open); await visible('#' + modal);
      await click('#' + close); await hidden('#' + modal);
    }
    await station(false);
  });
  await check('busca rápida e fechamento por Escape', async () => {
    await click('#open-cmd-palette-btn'); await visible('#cmd-palette-modal');
    await page.keyboard.press('Escape'); await hidden('#cmd-palette-modal');
  });
  await check('busca no gerenciador de modelos', async () => {
    await station(true); await click('#open-models-btn');
    await page.locator('#models-search').fill('ministral');
    assert.equal(await page.locator('#models-search').inputValue(), 'ministral');
    await click('#models-search-hf'); await click('#models-search-local');
    await click('#close-models-modal'); await station(false);
  });
  await check('parâmetros e persona', async () => {
    await click('#toggle-drawer-btn'); await visible('#right-drawer');
    for (const [slider, value, label, expected] of [
      ['#temp-slider', '0.7', '#temp-val', '0.7'],
      ['#topp-slider', '0.65', '#topp-val', '0.65'],
      ['#tokens-slider', '2048', '#tokens-val', '2048'],
    ]) {
      await page.locator(slider).fill(value);
      assert.equal(await page.locator(label).textContent(), expected);
    }
    await page.locator('#stop-input').fill('FIM');
    await page.locator('#stop-input').press('Enter');
    await visible('.stop-chip'); await click('.stop-chip button'); await hidden('.stop-chip');
    await click('#close-drawer-btn'); await hidden('#right-drawer');
  });
  await check('criar, fixar, favoritar e excluir conversa isolada', async () => {
    await click('#new-chat-btn');
    const item = page.locator('.conv-list-item').first();
    await item.waitFor();
    const pinResponse = page.waitForResponse(r => r.request().method() === 'PATCH' && r.url().endsWith('/meta'));
    await item.hover(); await item.locator('.pin-conv-btn').click();
    const pinned = await pinResponse;
    assert.ok(pinned.ok(), 'Falha ao fixar conversa recém-criada');
    const id = new URL(pinned.url()).pathname.split('/').at(-2);
    await item.locator('.pin-conv-btn[title="Desafixar"]').waitFor();
    await item.hover(); await item.locator('.star-conv-btn').click();
    await item.locator('.star-conv-btn[title="Remover favorita"]').waitFor();
    await click('#toggle-drawer-btn');
    await click('.persona-preset-btn[data-preset-prompt]:has-text("Professor")');
    assert.match(await page.locator('#conv-system-prompt').inputValue(), /passo a passo/);
    await click('#clear-system-prompt-btn');
    assert.equal(await page.locator('#conv-system-prompt').inputValue(), '');
    await click('#close-drawer-btn');
    let chatBody;
    await page.route('**/api/studio/web/search', route => route.fulfill({
      json: { context_block: '', results: [] },
    }));
    await page.route('**/api/chat', async route => {
      chatBody = route.request().postDataJSON();
      await route.fulfill({ contentType: 'application/x-ndjson', body: [
        { model: 'test-mock', message: { content: 'Resposta simulada.' }, done: false },
        { done: true, eval_count: 3, eval_duration: 1000000000 },
      ].map(JSON.stringify).join('\n') + '\n' });
    });
    await page.locator('#prompt-input').fill('Teste isolado de conversa');
    const savedResponse = page.waitForResponse(r => {
      if (r.request().method() !== 'PUT' || !r.url().endsWith('/' + id)) return false;
      try { return r.request().postDataJSON().messages.some(m => m.role === 'assistant' && m.content === 'Resposta simulada.'); }
      catch { return false; }
    });
    await click('#send-btn');
    await page.getByText('Resposta simulada.', { exact: true }).waitFor({ timeout: 15000 });
    assert.ok((await savedResponse).ok(), 'Falha ao salvar resposta simulada');
    assert.ok(chatBody?.messages?.some(m => m.role === 'user' && m.content.includes('Teste isolado')));
    assert.equal(chatBody.options.temperature, 0.7);
    const saved = await (await page.request.get(base + '/api/studio/conversations/' + id)).json();
    assert.equal(saved.pinned, true);
    assert.equal(saved.starred, true);
    await page.unroute('**/api/chat');
    await page.unroute('**/api/studio/web/search');
    await item.hover(); await item.locator('.del-conv-btn').click();
    const deletion = page.waitForResponse(r => r.request().method() === 'DELETE' && r.url().endsWith('/' + id));
    await item.locator('.del-conv-btn[title="Clique novamente para confirmar a exclusão"]').click();
    assert.ok((await deletion).ok(), 'Falha ao excluir a conversa de teste');
  });
  await check('navegação móvel', async () => {
    await page.setViewportSize({ width: 390, height: 844 });
    await click('#mobile-menu-btn'); await visible('#sidebar-station');
    await station(true); await click('#open-guide-btn');
    await visible('#guide-modal'); await click('#close-guide-modal');
  });
  assert.deepEqual(errors, [], 'Uncaught browser errors');
  console.log('PASS: ' + passed.join(' | '));
} finally {
  await browser?.close();
  server.kill();
  await sleep(300);
  await rm(temp, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
