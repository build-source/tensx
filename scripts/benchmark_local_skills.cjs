// Mede a seleção textual de fallback com metadados sintéticos das Skills padrão.
const fs = require('node:fs');
const { performance } = require('node:perf_hooks');
const selector = require('../engine/crates/tensx-cli/src/studio_ui/js/00_skill_selection.js');
const cases = JSON.parse(fs.readFileSync('tests/fixtures/semantic_routing_cases.json', 'utf8'));
const skills = [
  ['rust-systems','Engenheiro Rust & Performance','Foco em Rust idiomático, zero-copy, async seguro e testes unitários completos.','/rust'],
  ['code-review-pro','Code Review Rigoroso','Checklist de auditoria para bugs, segurança, edge cases e regressões.','/code-review'],
  ['sql-api-architect','Arquiteto SQL & APIs','Modelagem relacional, índices, migrações idempotentes e contratos REST claros.','/api-sql'],
  ['ui-tailwind-pro','UI/UX Tailwind & Responsivo','Interfaces responsivas mobile-first sem overflow horizontal e acessíveis.','/ui-pro'],
  ['systematic-debug','Debug Sistemático','Diagnóstico baseado em evidências e causa raiz antes de aplicar correções.','/debug'],
  ['technical-writer','Documentação & Specs','Especificações técnicas, READMEs e guias objetivos em Português ou Inglês.','/docs'],
].map(([id,name,description,trigger]) => ({id,name,description,trigger,content:'fixture',enabled:true}));
let tp = 0, fp = 0, fn = 0, exact = 0;
const mismatches = [];
const decisions = {};
for (const c of cases) {
  const actual = new Set(selector.select(c.prompt, skills).map(s => s.id));
  decisions[c.id] = [...actual];
  const expected = new Set(c.skills);
  tp += [...actual].filter(x => expected.has(x)).length;
  fp += [...actual].filter(x => !expected.has(x)).length;
  fn += [...expected].filter(x => !actual.has(x)).length;
  if (actual.size === expected.size && [...actual].every(x => expected.has(x))) exact++;
  else mismatches.push({id:c.id, expected:[...expected], actual:[...actual]});
}
const t = performance.now();
for (let i = 0; i < 500; i++) for (const c of cases) selector.select(c.prompt, skills);
const ms = (performance.now() - t) / (500 * cases.length);
console.log(JSON.stringify({cases:cases.length, skill_precision:tp+fp ? tp/(tp+fp) : null,
  skill_recall:tp+fn ? tp/(tp+fn) : null, exact, false_positive:fp, false_negative:fn,
  mean_ms:ms, mismatches, decisions}, null, 2));
