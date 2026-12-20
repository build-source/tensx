const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const source = fs.readFileSync(require.resolve('../engine/crates/tensx-cli/src/studio_ui/js/02_conversations.js'), 'utf8');
const start = source.indexOf('    function getActiveModelContextLimit()');
const end = source.indexOf('    function updateContextMeter()', start);

function limit(serverContextLimit, modelLimit, selectedModel = 'test') {
  const context = {
    serverContextLimit, selectedModel,
    availableModels: [{ name: 'test', context_length: modelLimit }],
  };
  return vm.runInNewContext(source.slice(start, end) + '\ngetActiveModelContextLimit()', context);
}

test('usa o limite configurado quando o modelo anuncia uma janela maior', () => {
  assert.equal(limit(2048, 16384), 2048);
});

test('respeita uma janela menor do modelo e cobre seleção automática', () => {
  assert.equal(limit(8192, 4096), 4096);
  assert.equal(limit(2048, 0, 'auto'), 2048);
  assert.equal(limit(0, 4096), 4096);
});
