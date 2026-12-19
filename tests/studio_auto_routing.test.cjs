const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const dir = 'engine/crates/tensx-cli/src/studio_ui/js/';
const selector = fs.readFileSync(dir + '03_sidebar_models.js', 'utf8');
const state = fs.readFileSync(dir + '01_state_helpers.js', 'utf8');

class Element {
  constructor() {
    this.children = []; this.events = {}; this.attrs = {};
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  set innerHTML(v) { this.html = v; this.children = []; }
  get innerHTML() { return this.html; }
  appendChild(el) { this.children.push(el); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(k, fn) { this.events[k] = fn; }
}

function setup() {
  const els = new Map();
  const el = id => { if (!els.has(id)) els.set(id, new Element()); return els.get(id); };
  const context = {
    document: { createElement: () => new Element(), querySelector: () => null },
    selectedModel: 'manual', availableModels: [
      { name: 'manual', details: { capabilities: { vision: false } } },
      { name: 'visual', details: { capabilities: { vision: true } } }
    ],
    thinkingModelName: '', thinkEnabled: false, setThink() {},
    selectedModelNameEl: el('name'), selectedModelTagEl: el('tag'), welcomeSubtitle: el('sub'),
    attachBtn: el('attach'), modelDropdown: el('dropdown'),
    supportsVision: m => m?.details?.capabilities?.vision === true,
    modelBadgeFor: m => ({ tag: 'Texto', color: '', vision: m?.details?.capabilities?.vision === true }),
    setSelectedModel(name) { context.selectedModel = name; },
    escHtml: String, openModelsModal() {}
  };
  const visionFn = state.slice(state.indexOf('    function ensureVisionModelIfNeeded()'), state.indexOf('    function explainVisionUnavailable()'));
  const renderFn = selector.slice(selector.indexOf('    function renderModelSelector()'), selector.indexOf('    // ---------- Models Manager'));
  vm.runInNewContext(visionFn + renderFn + '\nthis.render = renderModelSelector; this.vision = ensureVisionModelIfNeeded;', context);
  return context;
}

test('automático persiste a seleção e permite visão quando há modelo compatível', () => {
  const ctx = setup();
  ctx.render();
  ctx.modelDropdown.children[0].events.click();
  assert.equal(ctx.selectedModel, 'auto');
  assert.equal(ctx.selectedModelNameEl.textContent, 'Automático');
  assert.equal(ctx.vision(), true);
  ctx.availableModels = ctx.availableModels.slice(0, 1);
  assert.equal(ctx.vision(), false);
});

test('seleção manual continua disponível', () => {
  const ctx = setup();
  ctx.render();
  ctx.modelDropdown.children[0].events.click();
  ctx.modelDropdown.children[2].events.click();
  assert.equal(ctx.selectedModel, 'visual');
  assert.equal(ctx.vision(), true);
});
