const test = require('node:test');
const assert = require('node:assert/strict');
const { select } = require('../engine/crates/tensx-cli/src/studio_ui/js/00_skill_selection.js');

const skills = [
  ['rust-systems', 'Engenheiro Rust', '/rust'],
  ['code-review-pro', 'Code Review', '/code-review'],
  ['sql-api-architect', 'Arquiteto SQL & APIs', '/api-sql'],
  ['ui-tailwind-pro', 'UI/UX Responsivo', '/ui-pro'],
  ['systematic-debug', 'Debug Sistemático', '/debug'],
  ['technical-writer', 'Documentação', '/docs'],
].map(([id, name, trigger]) => ({ id, name, trigger, content: 'Instruções ' + id }));
const ids = (prompt, options) => select(prompt, skills, options).map(s => s.id);

test('seleciona por tarefa e ignora saudações', () => {
  assert.deepEqual(ids('Olá, tudo bem?'), []);
  assert.deepEqual(ids('Crie uma migração SQL no PostgreSQL'), ['sql-api-architect']);
  assert.deepEqual(ids('Investigue o erro de timeout'), ['systematic-debug']);
  assert.deepEqual(ids('Escreva a documentação no README'), ['technical-writer']);
  assert.deepEqual(ids('Ajuste a acessibilidade da interface'), ['ui-tailwind-pro']);
});

test('seleciona todas as áreas relevantes e respeita comandos explícitos', () => {
  assert.deepEqual(new Set(ids('Revise Rust, SQL, interface e documentação; investigue erros')),
    new Set(skills.map(s => s.id)));
  assert.deepEqual(new Set(ids('/rust revise SQL')), new Set(['rust-systems', 'code-review-pro', 'sql-api-architect']));
  assert.deepEqual(ids('Implemente em Rust sem SQL'), ['rust-systems']);
  assert.deepEqual(ids('/rust otimize este trecho'), ['rust-systems']);
  assert.deepEqual(ids('/docs escreva um guia', { mode: 'manual', manualIds: ['rust-systems'] }), ['technical-writer']);
});

test('modo manual e Skills personalizadas', () => {
  assert.deepEqual(ids('Olá', { mode: 'manual', manualIds: ['rust-systems'] }), ['rust-systems']);
  const custom = [{ id: 'receitas', name: 'Receitas culinárias', description: 'Preparar sobremesas', trigger: '/receitas', content: 'Receitas' }];
  assert.equal(select('Prepare sobremesas culinárias', custom)[0].id, 'receitas');
  assert.deepEqual(select('/receitas', [{ ...custom[0], enabled: false }]), []);
});
