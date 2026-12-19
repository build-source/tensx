const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const sync = require('../engine/crates/tensx-cli/src/studio_ui/js/01_sync_helpers.js');
const msg = (role, content) => ({ role, content, thinking: '', attachments: [] });

test('merge preserves both devices’ appended messages', () => {
  const base = [msg('user', 'A'), msg('assistant', 'B')];
  const local = [...base, msg('user', 'PC')], remote = [...base, msg('user', 'celular')];
  assert.deepEqual(sync.mergeAppend(sync.snapshot(base), local, remote), [...remote, local[2]]);
});
test('conflicting edits and responses are not silently overwritten', () => {
  const base = [msg('user', 'A')];
  assert.equal(sync.mergeAppend(sync.snapshot(base), [msg('user', 'editado')], [...base, msg('user', 'novo')]), null);
  assert.equal(sync.mergeAppend(sync.snapshot(base), [...base, msg('assistant', 'resposta')], [...base, msg('user', 'novo')]), null);
});
test('local edits are safe when remote messages are unchanged', () => {
  const base = [msg('user', 'A')], local = [msg('user', 'editado')];
  assert.deepEqual(sync.mergeAppend(sync.snapshot(base), local, base), local);
});
test('attachment identity is part of the snapshot', () => {
  assert.notDeepEqual(sync.snapshot([{...msg('user', 'A'), attachments: [{id:'1'}]}]), sync.snapshot([{...msg('user', 'A'), attachments: [{id:'2'}]}]));
});
test('prompt context survives history serialization', () => {
  const content = '[Data local]\n\nPergunta com fontes';
  assert.equal(sync.promptContext(sync.encodePromptContext(content)), content);
  assert.equal(sync.promptContext(''), null);
  assert.equal(sync.promptContext('23 tok/s'), null);
});
test('metadata changes from another device are preserved', () => {
  const base = {title:'A', model:'m', pinned:false, starred:false, tags:[], folder:'', systemPrompt:'', activeSkills:[]};
  const snapshot = sync.snapshotMeta(base);
  assert.equal(sync.mergeMeta(snapshot, base, {...base, pinned:true}).pinned, true);
  assert.equal(sync.mergeMeta(snapshot, {...base, title:'B'}, {...base, title:'C'}), null);
});
test('web disabled prevents searches even when forced', () => {
  const source = fs.readFileSync(require.resolve('../engine/crates/tensx-cli/src/studio_ui/js/05_chat_stream.js'), 'utf8');
  const fn = source.slice(source.indexOf('function shouldRunChatWebSearch'), source.indexOf('async function runAssistantTurn'));
  const shouldSearch = vm.runInNewContext(`(${fn})`);
  assert.equal(shouldSearch('pesquise na web https://example.com', false, true, false), false);
  assert.equal(shouldSearch('https://example.com', false, false, true), true);
  assert.equal(shouldSearch('que dia é hoje?', false, false, true), false);
  assert.equal(shouldSearch('Qual é a capital do Brasil?', false, false, true), false);
  assert.equal(shouldSearch('Escreva uma função Python para somar', false, false, true), false);
  assert.equal(shouldSearch('Qual a cotação do dólar hoje?', false, false, true), true);
  assert.equal(shouldSearch('pesquise fontes', false, true, true), true);
});
