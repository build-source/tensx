// A atualização pode levar minutos enquanto o servidor prepara o modelo.
// Uma resposta com a versão de destino confirma o reinício mesmo se a queda
// de conexão não tiver sido observada pelo navegador.
async function pollStudioUpdate({
  oldVersion, targetVersion, fetchStatus, onProgress, onComplete, onError,
  isCurrent = () => true, now = Date.now,
  sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms)),
  timeoutMs = 10 * 60 * 1000
}) {
  const started = now();
  let idleSince = null;
  while (isCurrent()) {
    if (now() - started >= timeoutMs) {
      onError('O servidor não confirmou a atualização no prazo. Verifique o serviço e tente novamente.');
      return;
    }
    let data;
    try {
      data = await fetchStatus();
    } catch (error) {
      if (!isCurrent()) return;
      if (error.permanent) {
        onError(error.message);
        return;
      }
      idleSince = null;
      onProgress({ state: 'waiting', message: 'Aguardando conexão com o servidor...' });
      await sleep(1500);
      continue;
    }
    if (!isCurrent()) return;
    const version = data.current_version;
    if (version && ((targetVersion && version === targetVersion) ||
        (!targetVersion && oldVersion && version !== oldVersion))) {
      onComplete(version);
      return;
    }
    const job = data.job || {};
    if (job.state === 'error') {
      onError(job.error || job.message || 'Falha desconhecida ao atualizar.');
      return;
    }
    if (version && oldVersion && version !== oldVersion && targetVersion) {
      onError(`O servidor iniciou na versão ${version}, mas a versão esperada é ${targetVersion}.`);
      return;
    }
    if (job.state === 'idle') {
      if (idleSince === null) idleSince = now();
      if (now() - idleSince >= 30000) {
        onError('O servidor voltou sem confirmar a nova versão. Verifique o serviço antes de tentar novamente.');
        return;
      }
      onProgress({ state: 'waiting', message: 'Aguardando confirmação da nova versão...' });
    } else {
      idleSince = null;
      onProgress(job);
    }
    await sleep(1500);
  }
}
