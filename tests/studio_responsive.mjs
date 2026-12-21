// Build tensx first, then run with Node >= 22 and Chrome installed.
// TENSX_BINARY=/path/to/tensx CHROME_BIN=google-chrome node tests/studio_responsive.mjs
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { studioTestEnv } from './studio_test_env.mjs';

const sleep = ms => new Promise(r => setTimeout(r, ms));
const temp = await mkdtemp(join(tmpdir(), 'tensx-responsive-'));
const models = join(temp, 'models');
await mkdir(models);
const socket = createServer();
await new Promise(r => socket.listen(0, '127.0.0.1', r));
const port = socket.address().port;
await new Promise(r => socket.close(r));
const binary = process.env.TENSX_BINARY || resolve('engine/target/debug/tensx');
const server = spawn(binary, ['serve', '--models-dir', models, '--port', String(port),
  '--db-path', join(temp, 'studio.db')], {
    env: studioTestEnv(temp),
  stdio: 'ignore'
});
let chrome, ws;
try {
  let ready = false;
  for (let i = 0; i < 150; i++) {
    if (server.exitCode !== null) throw Error('TensX exited before serving the test UI');
    try { ready = (await (await fetch('http://127.0.0.1:' + port, {headers:{Accept:'text/html'}})).text()).includes('id="studio-header"'); } catch {}
    if (ready) break;
    await sleep(100);
  }
  assert.ok(ready, 'TensX Studio did not start');
  const profile = join(temp, 'chrome');
  const flags = ['--headless=new', '--disable-dev-shm-usage', '--remote-debugging-port=0',
    '--user-data-dir=' + profile, '--no-first-run', 'about:blank'];
  if (process.env.CHROME_NO_SANDBOX === '1') flags.unshift('--no-sandbox');
  chrome = spawn(process.env.CHROME_BIN || 'google-chrome', flags, { stdio: 'ignore' });
  let debugPort;
  for (let i = 0; i < 150; i++) {
    try { debugPort = (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0]; break; } catch {}
    await sleep(100);
  }
  assert.ok(debugPort, 'Chrome did not start');
  const tabs = await (await fetch('http://127.0.0.1:' + debugPort + '/json/list')).json();
  ws = new WebSocket(tabs.find(t => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const pending = new Map();
  ws.onmessage = e => {
    const msg = JSON.parse(e.data);
    const task = pending.get(msg.id);
    if (!task) return;
    pending.delete(msg.id);
    clearTimeout(task.timer);
    msg.error ? task.reject(Error(JSON.stringify(msg.error))) : task.resolve(msg.result);
  };
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const key = ++id;
    const timer = setTimeout(() => { pending.delete(key); reject(Error('CDP timeout: ' + method)); }, 20000);
    pending.set(key, {resolve, reject, timer});
    ws.send(JSON.stringify({id: key, method, params}));
  });
  const evaluate = async expression => {
    const result = await call('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
    if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails));
    return result.result.value;
  };
  const viewport = async (width, height = 800) => {
    await call('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: width < 768});
    await sleep(100);
  };
  const screenshot = async name => {
    if (!process.env.SCREENSHOT_DIR) return;
    const {data} = await call('Page.captureScreenshot', {format:'png'});
    await writeFile(join(process.env.SCREENSHOT_DIR, name + '.png'), Buffer.from(data, 'base64'));
  };
  await call('Page.enable');
  await viewport(360);
  await call('Page.navigate', {url: 'http://127.0.0.1:' + port + '/'});
  ready = false;
  for (let i = 0; i < 150; i++) {
    try { ready = await evaluate("document.readyState === 'complete' && !!document.getElementById('studio-header') && getComputedStyle(document.getElementById('studio-header')).display === 'flex'"); } catch {}
    if (ready) break;
    await sleep(200);
  }
  assert.ok(ready, 'Studio or its CSS did not load (Tailwind CDN must be reachable)');
  await evaluate(`document.getElementById('selected-model-name').textContent = 'qwen4-35b-a3b-tensx-long-model-name';
    document.getElementById('header-update-btn').classList.remove('hidden');
    document.getElementById('header-update-btn').classList.add('flex');
    document.getElementById('header-update-label').textContent = 'Atualizar v2.6.0';`);
  for (const width of [320, 360, 390, 430, 640, 767, 768, 850, 900, 907, 920, 950, 1000, 1024, 1100, 1280, 1440]) {
    await viewport(width);
    const result = await evaluate(`(() => {
      const header = document.getElementById('studio-header').getBoundingClientRect();
      const ids = ['model-selector-btn','mode-chat-btn','header-agent-btn','header-update-btn',
        'toggle-sidepane-btn','toggle-drawer-btn','header-more-toggle'];
      const rects = ids.map(id => {
        const el = document.getElementById(id), r = el.getBoundingClientRect();
        return {id, left:r.left, right:r.right, top:r.top, bottom:r.bottom, visible:getComputedStyle(el).display !== 'none'};
      }).filter(r => r.visible && r.right > r.left);
      return {header:{left:header.left,right:header.right,top:header.top,bottom:header.bottom}, rects};
    })()`);
    if (process.env.DEBUG_LAYOUT) console.log(width, JSON.stringify(result));
    for (const [i, r] of result.rects.entries()) {
      assert.ok(r.left >= result.header.left - 1 && r.right <= result.header.right + 1 &&
        r.top >= result.header.top - 1 && r.bottom <= result.header.bottom + 1, width + ': ' + r.id + ' clipped');
      if (i) assert.ok(r.left >= result.rects[i - 1].right - 1, width + ': header controls overlap');
    }
  }
  await viewport(320, 568);
  const composer = await evaluate(`(() => {
    const form = document.getElementById('composer-form').getBoundingClientRect();
    const send = document.getElementById('send-btn').getBoundingClientRect();
    const tools = [...document.querySelectorAll('.composer-tools > button')].map(el => el.getBoundingClientRect());
    return {form:form.toJSON(), send:send.toJSON(), tools:tools.map(r => r.toJSON())};
  })()`);
  assert.ok(composer.send.right <= composer.form.right && composer.send.left >= composer.form.left, 'Send button clipped');
  for (const tool of composer.tools) {
    assert.ok(tool.right <= composer.form.right && tool.left >= composer.form.left, 'Composer tool clipped');
    assert.ok(tool.right <= composer.send.left || tool.left >= composer.send.right ||
      tool.bottom <= composer.send.top || tool.top >= composer.send.bottom, 'Composer tool overlaps send');
  }
  assert.equal(await evaluate(`document.getElementById('welcome-suggestions').open`), false);
  await evaluate(`document.getElementById('composer-tools-toggle').click()`);
  const panel = await evaluate(`(() => {
    const p = document.getElementById('composer-tools-panel');
    const r = p.getBoundingClientRect();
    return {open: !p.hidden, expanded: document.getElementById('composer-tools-toggle').getAttribute('aria-expanded'),
      left:r.left, right:r.right, top:r.top, bottom:r.bottom, height:innerHeight,
      items:[...p.querySelectorAll('button')].map(b => b.id)};
  })()`);
  assert.ok(panel.open && panel.expanded === 'true', 'Tools panel did not open');
  assert.ok(panel.left >= 0 && panel.right <= 320 && panel.top >= 0 && panel.bottom <= panel.height,
    'Tools panel clipped on narrow viewport');
  assert.equal(panel.items.length, 8, 'Missing composer actions');
  await screenshot('composer-tools-mobile');
  await evaluate(`document.getElementById('composer-tools-toggle').click()`);
  assert.equal(await evaluate(`document.getElementById('header-more-toggle').click();
    document.getElementById('header-more-toggle').getAttribute('aria-expanded')`), 'true');
  if (process.env.DEBUG_LAYOUT) console.log('menu', await evaluate(`['header-more-items','header-guide-btn'].map(id => { const e=document.getElementById(id); return [id,e.className,getComputedStyle(e).display,e.getBoundingClientRect().toJSON()] })`));
  assert.equal(await evaluate(`document.getElementById('header-guide-btn').getBoundingClientRect().width > 0`), true);
  assert.equal(await evaluate(`document.body.click(); document.getElementById('header-more-toggle').getAttribute('aria-expanded')`), 'false');
  await screenshot('header');
  await evaluate(`document.getElementById('mobile-menu-btn').click()`);
  await screenshot('drawer');
  assert.equal(await evaluate(`document.getElementById('sidebar-station').open`), false);
  assert.equal(await evaluate(`document.querySelector('#sidebar-station summary').click();
    document.getElementById('sidebar-station').open`), true);
  assert.equal(await evaluate(`document.querySelector('#sidebar-station summary').click();
    document.getElementById('sidebar-station').open`), false);
  assert.equal(await evaluate(`document.querySelector('#sidebar-telemetry summary').click();
    document.getElementById('sidebar-telemetry').open`), true);
  await evaluate(`document.getElementById('update-modal').classList.remove('hidden');
    document.getElementById('upd-cur-ver').textContent = 'v2.6.1';
    document.getElementById('upd-latest-ver').textContent = 'v2.6.2';
    document.getElementById('upd-status-banner').textContent = 'Nova versão v2.6.2 disponível nas GitHub Releases (você está na v2.6.1).';
    document.getElementById('apply-update-btn').classList.remove('hidden');
    document.getElementById('apply-update-btn').classList.add('flex');
    document.getElementById('apply-update-btn').disabled = true;
    document.querySelector('#apply-update-btn span:last-child').textContent = 'Atualizando...';
    document.getElementById('upd-progress-wrap').classList.remove('hidden');
    document.getElementById('upd-progress-msg').textContent = 'Reiniciando TensX para v2.6.2...';
    document.getElementById('upd-progress-pct').textContent = '99%';`);
  for (const [width, height] of [[280, 500], [320, 568], [360, 640], [393, 873], [412, 915], [600, 700], [768, 500], [1024, 768]]) {
    await viewport(width, height);
    await evaluate(`document.getElementById('apply-update-btn').scrollIntoView({block:'nearest'});`);
    const actions = await evaluate(`(() => {
      const dialog = document.querySelector('#update-modal .update-dialog').getBoundingClientRect();
      return ['recheck-update-btn','upd-release-link','apply-update-btn'].map(id => {
        const el = document.getElementById(id), r = el.getBoundingClientRect();
        return {id, left:r.left, right:r.right, top:r.top, bottom:r.bottom,
          dialogLeft:dialog.left, dialogRight:dialog.right};
      });
    })()`);
    for (const r of actions) assert.ok(r.left >= r.dialogLeft - 1 && r.right <= r.dialogRight + 1 &&
      r.left >= 0 && r.right <= width, width + ': ' + r.id + ' clipped horizontally');
    assert.ok(actions[2].top >= 0 && actions[2].bottom <= height, width + ': Updating button cannot be reached');
    if (width === 360) await screenshot('update');
  }
  console.log('Studio responsive checks passed, including updating at 280–1024 px');
} finally {
  ws?.close();
  chrome?.kill();
  server.kill();
  await sleep(400);
  await rm(temp, {recursive: true, force: true, maxRetries: 5, retryDelay: 200});
}
