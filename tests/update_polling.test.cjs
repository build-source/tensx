const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const source = fs.readFileSync('engine/crates/tensx-cli/src/studio_ui/js/06_update_polling.js', 'utf8');
const poll = vm.runInNewContext(source + '\npollStudioUpdate;');

async function run(responses, options = {}) {
  let time = 0, index = 0;
  const events = [];
  await poll({
    oldVersion: '2.4.2', targetVersion: '2.5.1',
    now: () => time, sleep: async ms => { time += ms; },
    fetchStatus: async () => {
      const response = responses[Math.min(index++, responses.length - 1)];
      if (response instanceof Error) throw response;
      return response;
    },
    onProgress: job => events.push(['progress', job.state]),
    onComplete: version => events.push(['complete', version]),
    onError: error => events.push(['error', error]),
    ...options
  });
  return events;
}

test('confirma a versão mesmo quando a queda não foi observada', async () => {
  const events = await run([
    { current_version: '2.4.2', job: { state: 'restarting' } },
    { current_version: '2.5.1', job: { state: 'idle' } }
  ]);
  assert.deepEqual(events.at(-1), ['complete', '2.5.1']);
});

test('aguarda conexão durante o carregamento e confirma o destino', async () => {
  const events = await run([
    new Error('Failed to fetch'), new Error('HTTP 502'),
    { current_version: '2.5.1', job: { state: 'idle' } }
  ]);
  assert.deepEqual(events.at(-1), ['complete', '2.5.1']);
});

test('servidor antigo ocioso e conexão indisponível têm prazo', async () => {
  const idle = await run([{ current_version: '2.4.2', job: { state: 'idle' } }]);
  assert.equal(idle.at(-1)[0], 'error');
  const offline = await run([new Error('offline')], { timeoutMs: 3000 });
  assert.equal(offline.at(-1)[0], 'error');
});

test('falha do servidor e autenticação encerram as tentativas', async () => {
  const failed = await run([{ current_version: '2.4.2', job: { state: 'error', error: 'restart failed' } }]);
  assert.deepEqual(failed.at(-1), ['error', 'restart failed']);
  const error = Object.assign(new Error('Sessão expirada'), { permanent: true });
  assert.deepEqual((await run([error])).at(-1), ['error', 'Sessão expirada']);
});

test('uma versão inesperada não é anunciada como sucesso', async () => {
  const events = await run([{ current_version: '2.5.0', job: { state: 'idle' } }]);
  assert.equal(events.at(-1)[0], 'error');
});
