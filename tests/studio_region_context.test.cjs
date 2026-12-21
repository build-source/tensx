const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname,
  '../engine/crates/tensx-cli/src/studio_ui/js/00_region_context.js'), 'utf8');
const key = 'tensx_region_preferences_v2';
const plain = v => v === undefined ? undefined : JSON.parse(JSON.stringify(v));
const tick = () => new Promise(resolve => setImmediate(resolve));

function setup({stored = new Map(), secure = true, geo = true, permission = 'granted',
  hostname = 'example.com', fetchImpl = async () => { throw Error('offline'); }} = {}) {
  let click, success, failure, options, calls = 0;
  const messages = [], classes = new Set(), attrs = {};
  const button = {classList:{toggle(name, on) { if (on) classes.add(name); else classes.delete(name); }},
    setAttribute(name, value) { attrs[name] = value; },
    addEventListener(name, fn) { if (name === 'click') click = fn; }};
  const navigator = {permissions:{query:async () => ({state:permission})}};
  if (geo) navigator.geolocation = {getCurrentPosition(ok, fail, opts) {
    calls++; success = ok; failure = fail; options = opts;
  }};
  const localStorage = {getItem:k => stored.get(k) ?? null,
    setItem:(k,v) => stored.set(k,v), removeItem:k => stored.delete(k)};
  const window = {isSecureContext:secure, location:{hostname}};
  vm.runInNewContext(source, {window, document:{getElementById:id => id === 'composer-region-btn' ? button : null},
    navigator, localStorage, fetch:fetchImpl, showToast:msg => messages.push(msg)});
  return {window, stored, messages, attrs, button, get calls() { return calls; },
    get options() { return options; }, click:() => click(),
    succeed(lat, lon) { success({coords:{latitude:lat,longitude:lon}}); },
    fail(code) { failure({code}); }};
}

test('perguntas diretas de cidade são reconhecidas sem capturar outras tarefas', () => {
  const direct = setup().window.tensxDirectLocationQuestion;
  assert.equal(direct('Que cidade estou?'), true);
  assert.equal(direct('Qual é a minha região atual?'), true);
  assert.equal(direct('Qual é o clima na minha cidade?'), false);
});

test('clique solicita GPS diretamente, ativa e desativa sem modal', async () => {
  const s = setup();
  assert.equal(s.attrs['aria-pressed'], 'false');
  const action = s.click();
  assert.equal(s.calls, 1);
  s.succeed(-23.55052,-46.63331); await action;
  assert.equal(s.attrs['aria-pressed'], 'true');
  assert.deepEqual(plain(s.window.tensxRegionForRequest('Clima aqui?')), {latitude:-23.55,longitude:-46.63});
  assert.equal(s.window.tensxRegionForRequest('2 + 2'), undefined);
  assert.equal(s.window.tensxRegionWebQuery('Clima aqui?'), 'Clima aqui?');
  assert.deepEqual(JSON.parse(s.stored.get(key)), {mode:'gps',web:false});
  await s.click();
  assert.equal(s.attrs['aria-pressed'], 'false');
  assert.equal(s.stored.has(key), false);
});

test('permissão negada e contexto inseguro não ativam localização', async () => {
  const s = setup({hostname:'localhost'});
  const action = s.click(); s.fail(1); await action;
  assert.equal(s.stored.has(key), false);
  assert.match(s.messages.at(-1), /negada/);
  const insecure = setup({secure:false});
  await insecure.click();
  assert.equal(insecure.calls, 0);
  assert.match(insecure.messages.at(-1), /HTTPS/);
});

test('segunda tentativa de alta precisão e fallback local', async () => {
  const s = setup({hostname:'localhost', fetchImpl:async () =>
    ({ok:true,json:async () => ({latitude:-25.43,longitude:-49.27})})});
  const action = s.click(); s.fail(2); await tick();
  assert.equal(s.options.enableHighAccuracy, true);
  s.fail(3); await action;
  assert.deepEqual(JSON.parse(s.stored.get(key)), {mode:'system',web:false});
  assert.deepEqual(plain(await s.window.tensxPrepareRegion('Clima aqui?')), {latitude:-25.43,longitude:-49.27});
});

test('não usa localização do servidor no navegador remoto', async () => {
  let requests = 0;
  const s = setup({fetchImpl:async () => { requests++; return {ok:false}; }});
  const action = s.click(); s.fail(2); await tick(); s.fail(2); await action;
  assert.equal(requests, 0);
  assert.equal(s.stored.has(key), false);
});

test('cancelar durante a solicitação impede ativação tardia', async () => {
  const s = setup();
  const action = s.click(); await s.click(); s.succeed(10,20); await action;
  assert.equal(s.stored.has(key), false);
  assert.equal(s.window.tensxRegionForRequest('Clima aqui?'), undefined);
});

test('preferência anterior não ativa cidade manual nem compartilhamento web', async () => {
  const stored = new Map([[key,JSON.stringify({mode:'city',city:'Curitiba',web:true})]]);
  const s = setup({stored});
  assert.equal(s.attrs['aria-pressed'], 'false');
  assert.equal(stored.has(key), false);
  const gps = setup({stored:new Map([[key,JSON.stringify({mode:'gps',web:true})]]),permission:'denied'});
  assert.equal(await gps.window.tensxPrepareRegion('Clima aqui?'), undefined);
  assert.equal(gps.calls, 0);
  assert.equal(gps.window.tensxRegionWebQuery('Clima aqui?',{latitude:1,longitude:2}), 'Clima aqui?');
});

test('atualização regional recupera GPS após recarregar sem novo clique', async () => {
  const s = setup({stored:new Map([[key,JSON.stringify({mode:'gps'})]])});
  const action = s.window.tensxPrepareRegion('Qual o clima aqui?');
  await tick(); s.succeed(-25.4284,-49.2733);
  assert.deepEqual(plain(await action), {latitude:-25.43,longitude:-49.27});
  assert.equal(await s.window.tensxPrepareRegion('2 + 2'), undefined);
});
