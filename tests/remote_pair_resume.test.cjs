const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const source = fs.readFileSync('engine/crates/tensx-cli/src/remote_access.rs', 'utf8');
const page = source.split('fn pair_login_page(')[1];
const script = page.match(/<script>([\s\S]*?)<\/script>/)[1];

async function runPair({authenticated, token, accepted = false}) {
  const calls = [], redirects = [], error = {textContent: ''};
  const input = {value: ''}, button = {disabled: false};
  const form = {addEventListener() {}};
  const elements = {pair: form, token: input, submit: button, error};
  vm.runInNewContext(script, {
    document: {getElementById: id => elements[id]},
    location: {hash: token ? '#token=' + token : '', pathname: '/pair', replace: p => redirects.push(p)},
    history: {replaceState() {}}, URLSearchParams,
    fetch: async (path, opts) => {
      calls.push({path, opts});
      if (path === '/api/studio/remote/status') return {ok: authenticated};
      return {ok: accepted, json: async () => accepted ? {ok:true} : {error:'Código expirado'}};
    },
  });
  await new Promise(resolve => setImmediate(resolve));
  return {calls, redirects, error};
}

test('link usado abre a sessão existente sem consumir o código novamente', async () => {
  const result = await runPair({authenticated: true, token: 'old'});
  assert.deepEqual(result.redirects, ['/']);
  assert.equal(result.calls.length, 1);
});

test('novo dispositivo ainda precisa do código de pareamento', async () => {
  const result = await runPair({authenticated: false, token: 'new', accepted: true});
  assert.equal(result.calls[1].path, '/pair');
  assert.deepEqual(result.redirects, ['/']);
});

test('código expirado sem sessão não concede acesso', async () => {
  const result = await runPair({authenticated: false, token: 'old'});
  assert.deepEqual(result.redirects, []);
  assert.equal(result.error.textContent, 'Código expirado');
});
