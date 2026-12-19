const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const source = fs.readFileSync('engine/crates/tensx-cli/src/studio_ui/js/03_sidebar_models.js', 'utf8');
const section = source.slice(source.indexOf('    const localSourceBtn ='), source.indexOf('    function modelMatchesSearch'));

class Element {
  constructor() {
    this.children = [];
    this.events = {};
    this.attributes = {};
    this.classList = { toggle() {} };
    this.value = '';
  }
  set innerHTML(value) { this.html = value; this.children = []; }
  get innerHTML() { return this.html; }
  appendChild(child) { this.children.push(child); }
  setAttribute(key, value) { this.attributes[key] = value; }
  addEventListener(type, fn) { this.events[type] = fn; }
}

function setup(fetch) {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const context = {
    document: { getElementById: get, createElement: () => new Element() },
    modelsSearch: get('search'), modelsModalList: get('list'), modelsCountLabel: get('count'),
    fetch, encodeURIComponent, Map, Number, String,
    escHtml: x => String(x), fmtSizeLong: x => String(x || 'Tamanho sob consulta'),
    showToast() {}, setInterval() { return 1; }, clearInterval() {},
    renderModelsCatalog() {}, async loadModels() {}, async fetchCatalogAndRender() {}
  };
  return { api: vm.runInNewContext(section + `
    ({ setModelSearchSource, searchHfModels, inspectHfModel, installHfModel,
       results: () => hfResults, inspection: () => hfInspection })
  `, context), get };
}

const response = data => ({ ok: true, json: async () => data });
const findButton = (element, text) => {
  if (element.textContent === text) return element;
  for (const child of element.children) {
    const found = findButton(child, text);
    if (found) return found;
  }
};

test('pesquisa e inspeção exigem confirmação antes de instalar a revisão', async () => {
  const calls = [];
  const { api, get } = setup(async (url, options) => {
    calls.push([url, options]);
    if (url.includes('/search?')) return response({ models: [{ repo_id: 'org/model', supported: true }] });
    if (url.includes('/inspect?')) return response({
      repo_id: 'org/model', revision: 'abc123', supported: true, has_tokenizer: true, dtypes: ['BF16']
    });
    return response({ started: true, id: 'job' });
  });
  api.setModelSearchSource('hf');
  get('search').value = 'org/model';
  await api.searchHfModels();
  assert.equal(calls[0][0], '/api/studio/models/hf/search?q=org%2Fmodel');
  await api.inspectHfModel('org/model');
  assert.equal(calls.length, 2);
  const button = findButton(get('list'), 'Confirmar download e instalar');
  assert.ok(button);
  await button.events.click();
  assert.equal(calls[2][0], '/api/studio/models/hf/install');
  assert.deepEqual(JSON.parse(calls[2][1].body), { repo_id: 'org/model', revision: 'abc123' });
});

test('arquitetura sem suporte não oferece instalação', async () => {
  const { api, get } = setup(async url => response(url.includes('/search?')
    ? [{ repo_id: 'org/unknown', supported: false }]
    : { repo_id: 'org/unknown', revision: 'abc', supported: false, reason: 'Executor ausente' }));
  api.setModelSearchSource('hf');
  get('search').value = 'unknown';
  await api.searchHfModels();
  await api.inspectHfModel('org/unknown');
  assert.equal(findButton(get('list'), 'Confirmar download e instalar'), undefined);
});

test('resposta antiga não substitui a pesquisa mais recente', async () => {
  let resolveOld;
  const { api, get } = setup(async url => {
    if (url.includes('old')) return new Promise(resolve => { resolveOld = resolve; });
    return response([{ repo_id: 'org/new' }]);
  });
  api.setModelSearchSource('hf');
  get('search').value = 'old';
  const old = api.searchHfModels();
  get('search').value = 'new';
  await api.searchHfModels();
  resolveOld(response([{ repo_id: 'org/old' }]));
  await old;
  assert.equal(api.results()[0].repo_id, 'org/new');
});
