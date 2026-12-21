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
    args: ['--use-fake-device-for-media-stream', ...(process.env.CHROME_NO_SANDBOX === '1' ? ['--no-sandbox'] : [])],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base, { waitUntil: 'load', timeout: 60000 });
  await page.locator('#studio-header').waitFor();
  const panelActions = new Set(['#attach-btn', '#btn-attach-doc', '#composer-web-btn',
    '#composer-think-btn', '#composer-region-btn', '#composer-slash-btn',
    '#composer-mention-btn', '#composer-skills-btn']);
  const click = async selector => {
    if (panelActions.has(selector) && !(await page.locator('#composer-tools-panel').isVisible())) {
      await page.locator('#composer-tools-toggle').click();
    }
    await page.locator(selector).click({ timeout: 8000 });
  };
  const visible = async selector => { await page.locator(selector).waitFor({ state: 'visible', timeout: 8000 }); };
  const hidden = async selector => { await page.locator(selector).waitFor({ state: 'hidden', timeout: 8000 }); };
  const station = async open => {
    if (await page.locator('#sidebar-station').evaluate(el => el.open) !== open) await click('#sidebar-station summary');
  };
  const passed = [];
  const check = async (name, fn) => { await fn(); passed.push(name); };

  await check('rolagem livre durante a geração', async () => {
    const scrollPage = await browser.newPage({ viewport: { width: 390, height: 740 } });
    try {
      await scrollPage.goto(base, { waitUntil: 'load' });
      await scrollPage.evaluate(() => {
        const feed = document.getElementById('messages-feed');
        document.getElementById('welcome-view').classList.add('hidden');
        feed.classList.remove('hidden');
        feed.innerHTML = '<div style="height:2000px">Resposta em andamento</div>';
        chatScrollController.jump();
        window.testAppend = () => {
          feed.firstElementChild.style.height = (feed.firstElementChild.offsetHeight + 100) + 'px';
          chatScrollController.follow();
        };
      });
      const scroller = scrollPage.locator('#chat-scroll');
      await scroller.hover();
      await scrollPage.mouse.wheel(0, -500);
      await scrollPage.locator('#chat-jump-bottom').waitFor({ state: 'visible' });
      await scrollPage.waitForTimeout(300);
      const top = await scroller.evaluate(el => el.scrollTop);
      await scrollPage.evaluate(() => { for (let i = 0; i < 5; i++) window.testAppend(); });
      assert.ok(Math.abs((await scroller.evaluate(el => el.scrollTop)) - top) < 5);
      await scrollPage.locator('#chat-jump-bottom').click();
      await scrollPage.evaluate(() => window.testAppend());
      assert.ok(await scroller.evaluate(el => el.scrollHeight - el.clientHeight - el.scrollTop < 5));
      await scrollPage.locator('#chat-jump-bottom').waitFor({ state: 'hidden' });
    } finally { await scrollPage.close(); }
  });

  await check('modos chat e agente', async () => {
    await click('#header-agent-btn'); await visible('#agent-toolbar');
    await click('#mode-chat-btn'); await hidden('#agent-toolbar');
  });
  await check('compositor e opções', async () => {
    await hidden('#composer-tools-panel');
    await click('#composer-tools-toggle'); await visible('#composer-tools-panel');
    assert.equal(await page.locator('#composer-tools-toggle').getAttribute('aria-expanded'), 'true');
    await page.keyboard.press('Escape'); await hidden('#composer-tools-panel');
    assert.equal(await page.locator('#composer-tools-toggle').getAttribute('aria-expanded'), 'false');
    await click('#composer-web-btn'); await click('#composer-web-btn');
    await click('#composer-slash-btn'); await visible('#slash-palette');
    await page.keyboard.press('Escape');
    await click('#composer-mention-btn'); await visible('#mention-palette');
    await page.keyboard.press('Escape');
    await page.locator('#prompt-input').fill('');
    await click('#composer-skills-btn'); await visible('#skills-modal');
    await click('#close-skills-modal');
  });
  await check('localização direta sem modal', async () => {
    await page.context().grantPermissions(['geolocation']);
    await page.context().setGeolocation({ latitude: -25.4284, longitude: -49.2733 });
    await click('#composer-region-btn');
    await page.getByText('Localização ativada.', {exact:true}).waitFor();
    assert.equal(await page.locator('#region-dialog').count(), 0);
    assert.deepEqual(await page.evaluate(() => window.tensxRegionForRequest('Qual o clima aqui?')),
      { latitude: -25.43, longitude: -49.27 });
    assert.equal(await page.evaluate(() => window.tensxRegionForRequest('Quanto é 2 + 2?')), undefined);
    assert.equal(await page.evaluate(() => window.tensxRegionWebQuery('Qual o clima aqui?')), 'Qual o clima aqui?');
    await page.reload(); await visible('#studio-header');
    assert.deepEqual(await page.evaluate(() => window.tensxPrepareRegion('Qual o clima aqui?')),
      { latitude: -25.43, longitude: -49.27 });
    await click('#composer-region-btn');
    await page.getByText('Localização desativada.', {exact:true}).waitFor();
  });
  await check('duração de pareamento configurável', async () => {
    let submitted;
    const status = { enabled: true, port: 11436, sessions: [], session_duration_hours: 24 };
    await page.route('**/api/studio/remote/status', route => route.fulfill({ json: status }));
    await page.route('**/api/studio/remote/regenerate', async route => {
      submitted = route.request().postDataJSON();
      await route.fulfill({ json: { ...status, session_duration_hours: submitted.session_duration_hours } });
    });
    await station(true); await click('#open-remote-btn'); await visible('#remote-session-duration');
    await page.locator('#remote-session-duration').selectOption('0');
    const firstRequest = page.waitForRequest(r => r.url().endsWith('/api/studio/remote/regenerate'));
    await click('#remote-regen-btn');
    assert.equal((await firstRequest).postDataJSON().session_duration_hours, 0);
    await page.waitForFunction(() => !document.querySelector('#remote-regen-btn').disabled);
    await page.locator('#remote-session-duration').selectOption('custom');
    await page.locator('#remote-session-hours').fill('48');
    const secondRequest = page.waitForRequest(r => r.url().endsWith('/api/studio/remote/regenerate'));
    await click('#remote-regen-btn');
    assert.equal((await secondRequest).postDataJSON().session_duration_hours, 48);
    await page.waitForFunction(() => !document.querySelector('#remote-regen-btn').disabled);
    await click('#close-remote-modal'); await station(false);
    await page.unroute('**/api/studio/remote/status');
    await page.unroute('**/api/studio/remote/regenerate');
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
  await check('templates e edição de Skills isoladas', async () => {
    await click('#composer-skills-btn');
    await click('[data-skilltab="templates"]');
    assert.equal(await page.locator('.tpl-inst-global').count(), 6);
    for (let i = 0; i < 6; i++) {
      const response = page.waitForResponse(r => r.url().endsWith('/api/studio/skills') && r.request().method() === 'POST');
      await page.locator('.tpl-inst-global').nth(i).click();
      assert.ok((await response).ok());
      await page.locator('.tpl-inst-global').nth(i).getByText('Reinstalar Global').waitFor();
    }
    const project = join(temp, 'skills-project');
    await mkdir(project);
    await page.evaluate(p => window.activateStudioProject(p, 'Projeto de teste'), project);
    const projectSave = page.waitForResponse(r => r.url().endsWith('/api/studio/skills') && r.request().method() === 'POST');
    await page.locator('.tpl-inst-proj').first().click();
    assert.ok((await projectSave).ok());
    await page.locator('[data-skilltab="library"]').click();
    const review = page.locator('#skills-library-list > div').filter({ hasText: 'Code Review Rigoroso' });
    await review.locator('.lib-sk-edit').click();
    await click('#sk-cancel-edit');
    assert.equal(await page.locator('#sk-name').inputValue(), '');
    await review.locator('.lib-sk-edit').click();
    await page.locator('#sk-desc').fill('Descrição editada de teste');
    const edit = page.waitForResponse(r => r.url().endsWith('/api/studio/skills') && r.request().method() === 'POST');
    await click('#skill-save-form button[type=submit]');
    assert.ok((await edit).ok());
    const data = await (await page.request.get(base + '/api/studio/skills')).json();
    const matches = data.skills.filter(s => s.name === 'Code Review Rigoroso');
    assert.equal(matches.length, 1, 'A edição duplicou a Skill');
    assert.equal(matches[0].id, 'code-review-pro');
    assert.equal(matches[0].description, 'Descrição editada de teste');
    await page.evaluate(() => window.activateStudioProject('', ''));
    await click('#close-skills-modal');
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
    await click('#composer-skills-btn');
    await click('[data-skilltab="conversation"]');
    await page.locator('#skill-selection-mode').selectOption('manual');
    const skillToggles = page.locator('#skills-conv-list .conv-sk-toggle');
    assert.equal(await skillToggles.count(), 6);
    for (let i = 0; i < 6; i++) {
      const activation = page.waitForResponse(r => r.request().method() === 'PATCH' && r.url().endsWith('/meta'));
      await skillToggles.nth(i).click();
      assert.ok((await activation).ok());
      await skillToggles.nth(i).getByText('Ativa ✓').waitFor();
    }
    const installedSkills = (await (await page.request.get(base + '/api/studio/skills')).json()).skills;
    await click('#close-skills-modal');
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
    const systemContent = chatBody?.messages?.filter(m => m.role === 'system').map(m => m.content).join('\n') || '';
    assert.ok(systemContent.includes('Skills Ativas da Conversa'));
    for (const skill of installedSkills) {
      assert.ok(systemContent.includes(skill.content), `A Skill ${skill.id} não foi enviada ao chat`);
    }
    assert.equal(chatBody.options.temperature, 0.7);
    const saved = await (await page.request.get(base + '/api/studio/conversations/' + id)).json();
    assert.equal(saved.pinned, true);
    assert.equal(saved.starred, true);
    await click('#composer-skills-btn');
    await page.locator('#skill-selection-mode').selectOption('auto');
    await click('#close-skills-modal');
    const autoRequest = page.waitForRequest(r => r.url().endsWith('/api/chat') && r.method() === 'POST');
    await page.locator('#prompt-input').fill('Crie uma migração SQL no PostgreSQL');
    await click('#send-btn');
    const autoBody = (await autoRequest).postDataJSON();
    const autoSystem = autoBody.messages.filter(m => m.role === 'system').map(m => m.content).join('\n');
    const sqlSkill = installedSkills.find(s => s.id === 'sql-api-architect');
    const rustSkill = installedSkills.find(s => s.id === 'rust-systems');
    assert.ok(autoSystem.includes(sqlSkill.content), 'A Skill SQL não foi selecionada');
    assert.ok(!autoSystem.includes(rustSkill.content), 'Uma Skill não relacionada foi enviada');
    await page.getByText('Resposta simulada.', { exact: true }).nth(1).waitFor({ timeout: 15000 });
    const settings = await (await page.request.get(base + '/api/studio/routing/settings')).json();
    assert.equal(settings.router_model, null);
    assert.equal((await page.request.post(base + '/api/studio/routing/settings', {
      data: { router_model: 'modelo-inexistente' },
    })).status(), 400);
    await page.route('**/api/studio/routing/plan', route => route.fulfill({
      json: { source: 'semantic', tier: 'quality', model: 'modelo-selecionado',
        thinking: false, skills: [rustSkill.id], tool_groups: ['calculate', 'files'] },
    }));
    const semanticChat = page.waitForRequest(r => r.url().endsWith('/api/chat') && r.method() === 'POST');
    await page.locator('#prompt-input').fill('Faça uma análise semântica');
    await click('#send-btn');
    const semanticBody = (await semanticChat).postDataJSON();
    assert.equal(semanticBody.model, 'modelo-selecionado');
    assert.ok(semanticBody.messages.some(m => m.role === 'system' && m.content.includes(rustSkill.content)));
    await page.getByText('Resposta simulada.', { exact: true }).nth(2).waitFor({ timeout: 15000 });
    await page.route('**/api/studio/agent/run', route => route.fulfill({ status: 400, json: { error: 'Teste isolado' } }));
    await click('#header-agent-btn');
    const agentRequest = page.waitForRequest(r => r.url().endsWith('/api/studio/agent/run') && r.method() === 'POST');
    await page.locator('#prompt-input').fill('Investigue o erro de timeout, revise Rust e SQL');
    await click('#send-btn');
    const agentBody = (await agentRequest).postDataJSON();
    assert.deepEqual(new Set(agentBody.active_skills), new Set(['systematic-debug', 'code-review-pro', 'rust-systems', 'sql-api-architect']));
    assert.deepEqual(agentBody.routing_tool_groups, ['calculate', 'files']);
    assert.equal(agentBody.model, 'modelo-selecionado');
    await click('#mode-chat-btn');
    await page.unroute('**/api/studio/agent/run');
    await page.unroute('**/api/studio/routing/plan');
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
  await check('voz e GPS em tela móvel', async () => {
    const context = await browser.newContext({viewport:{width:390,height:844}, isMobile:true,
      hasTouch:true, permissions:['microphone','geolocation'],
      geolocation:{latitude:-23.55052,longitude:-46.63331}});
    try {
      const mobile = await context.newPage();
      mobile.on('pageerror', error => errors.push(error.message));
      await mobile.addInitScript(() => {
        window.SpeechRecognition = class {
          start() { setTimeout(() => {
            if (window.testSpeechMode === 'segments') {
              const n = window.testSpeechCount = (window.testSpeechCount || 0) + 1;
              this.onstart?.();
              if (n === 1) {
                this.onresult?.({resultIndex:0, results:[{0:{transcript:'Primeira parte'}, isFinal:false}]});
                this.onend?.();
              } else if (n === 2) {
                this.onresult?.({resultIndex:0, results:[{0:{transcript:'Segunda parte'}, isFinal:true}]});
              }
            } else if (window.testSpeechSuccess) {
              this.onstart?.(); this.onresult?.({resultIndex:0, results:[{0:{transcript:'Teste de voz'}, isFinal:true}]});
            } else this.onerror?.({error:'network'});
          }, 20); }
          abort() {} stop() { this.onend?.(); }
        };
      });
      await mobile.goto(base, {waitUntil:'load', timeout:60000});
      await mobile.evaluate(() => { window.testSpeechSuccess = true; });
      await mobile.locator('#voice-btn').click();
      await mobile.getByText(/Ouvindo. Toque no microfone/).waitFor();
      assert.equal(await mobile.locator('#voice-dialog').count(), 0);
      assert.equal(await mobile.locator('#prompt-input').inputValue(), 'Teste de voz');
      await mobile.locator('#voice-btn').click();
      await mobile.locator('#prompt-input').fill('');
      await mobile.evaluate(() => { window.testSpeechSuccess = false; });
      await mobile.locator('#voice-btn').click();
      await mobile.getByText(/Gravando. Toque no microfone para parar/).waitFor();
      await new Promise(r => setTimeout(r, 700));
      let failUpload = false, uploadedName = '';
      await mobile.route('**/api/studio/documents/extract', async route => {
        const data = route.request().postDataJSON();
        uploadedName = data.filename;
        const bytes = Buffer.from(data.content_base64.split(',')[1], 'base64');
        if (data.filename === 'gravacao.wav') {
          assert.equal(bytes.toString('ascii',0,4), 'RIFF');
          assert.equal(bytes.readUInt32LE(24), 16000);
        } else assert.equal(data.filename, 'gravacao.m4a');
        if (failUpload) { await route.fulfill({status:503, json:{error:'Servidor ocupado.'}}); return; }
        await route.fulfill({json:{kind:'audio',text:'Olá pelo microfone.'}});
      });
      await mobile.locator('#voice-btn').click();
      await mobile.getByText('Texto pronto para enviar.').waitFor();
      assert.equal(await mobile.locator('#prompt-input').inputValue(), 'Olá pelo microfone.');
      assert.equal(uploadedName, 'gravacao.wav');
      await mobile.evaluate(() => {
        document.getElementById('composer-form').addEventListener('submit', event => {
          event.preventDefault();
          window.testSubmittedText = document.getElementById('prompt-input').value;
        }, {capture:true, once:true});
      });
      await mobile.locator('#send-btn').click();
      assert.equal(await mobile.evaluate(() => window.testSubmittedText), 'Olá pelo microfone.');
      await mobile.locator('#prompt-input').fill('');
      await mobile.evaluate(() => {
        window.testSpeechSuccess = true;
        document.getElementById('composer-form').addEventListener('submit', event => {
          event.preventDefault();
          window.testSubmittedText = document.getElementById('prompt-input').value;
        }, {capture:true, once:true});
      });
      await mobile.locator('#voice-btn').click();
      await mobile.getByText(/Ouvindo. Toque no microfone/).waitFor();
      await mobile.locator('#send-btn').click();
      await mobile.waitForFunction(() => window.testSubmittedText === 'Teste de voz');
      await mobile.locator('#prompt-input').fill('');
      await mobile.evaluate(() => { window.tensxLocalVoiceTranscription = true; });
      await mobile.locator('#voice-btn').click();
      await mobile.getByText(/Gravando. Toque no microfone para parar/).waitFor();
      await new Promise(r => setTimeout(r, 700));
      await mobile.locator('#voice-btn').click();
      await mobile.getByText('Texto pronto para enviar.').waitFor();
      assert.equal(await mobile.locator('#prompt-input').inputValue(), 'Olá pelo microfone.');
      await mobile.locator('#prompt-input').fill('');
      await mobile.evaluate(() => {
        window.tensxLocalVoiceTranscription = true;
        window.MediaRecorder = class {
          static isTypeSupported(type) { return type === 'audio/mp4'; }
          constructor(_stream, options) { this.mimeType = options.mimeType; this.state = 'inactive'; }
          start() { this.state = 'recording'; }
          stop() {
            this.state = 'inactive';
            this.ondataavailable?.({data:new Blob(['mobile audio'], {type:this.mimeType})});
            this.onstop?.();
          }
        };
      });
      failUpload = true;
      await mobile.locator('#voice-btn').click();
      await mobile.getByText(/Gravando. Toque no microfone para parar/).waitFor();
      await mobile.locator('#voice-btn').click();
      await mobile.getByText('Servidor ocupado.').waitFor();
      assert.equal(uploadedName, 'gravacao.m4a');
      failUpload = false;
      await mobile.locator('#voice-retry').click();
      await mobile.getByText('Texto pronto para enviar.').waitFor();
      assert.equal(await mobile.locator('#prompt-input').inputValue(), 'Olá pelo microfone.');
      await mobile.locator('#prompt-input').fill('');
      await mobile.evaluate(() => {
        window.tensxLocalVoiceTranscription = false;
        window.testSpeechMode = 'segments';
        window.testSpeechCount = 0;
      });
      await mobile.locator('#voice-btn').click();
      await mobile.waitForFunction(() => document.getElementById('prompt-input').value === 'Primeira parte Segunda parte');
      await mobile.locator('#voice-btn').click();
      await mobile.getByText('Texto pronto para enviar.').waitFor();
      assert.equal(await mobile.locator('#prompt-input').inputValue(), 'Primeira parte Segunda parte');
      await mobile.locator('#composer-tools-toggle').click();
      await mobile.locator('#composer-region-btn').click();
      await mobile.getByText('Localização ativada.', {exact:true}).waitFor();
      assert.deepEqual(await mobile.evaluate(() => window.tensxRegionForRequest('Clima aqui?')),
        {latitude:-23.55,longitude:-46.63});
      await mobile.locator('#composer-region-btn').click();
      await mobile.evaluate(() => {
        window.testSpeechSuccess = false;
        window.testSpeechMode = null;
        Object.defineProperty(navigator, 'geolocation', {configurable:true,
          value:{getCurrentPosition(_ok, fail) { fail({code:1}); }}});
        Object.defineProperty(navigator.mediaDevices, 'getUserMedia', {configurable:true,
          value:async () => { throw new DOMException('Denied','NotAllowedError'); }});
      });
      await mobile.locator('#composer-region-btn').click();
      await mobile.getByText(/Permissão negada. Permita a localização/).waitFor();
      await mobile.locator('#voice-btn').click();
      await mobile.getByText(/Permissão do microfone negada/).waitFor();
    } finally { await context.close(); }
  });
  assert.deepEqual(errors, [], 'Uncaught browser errors');
  console.log('PASS: ' + passed.join(' | '));
} finally {
  await browser?.close();
  server.kill();
  await sleep(300);
  await rm(temp, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
