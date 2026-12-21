;(() => {
  const button = document.getElementById('composer-region-btn');
  if (!button) return;
  const key = 'tensx_region_preferences_v2';
  const matches = text => (String(text).toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).some(w =>
    ['aqui','perto','próximo','próxima','proximo','proxima','região','regiao','regional','locais',
      'localização','localizacao','bairro','cidade','clima','previsão','previsao','trânsito','transito','nearby','weather'].includes(w));
  const local = () => ['localhost','127.0.0.1','[::1]','::1'].includes(window.location?.hostname);
  window.tensxDirectLocationQuestion = text => {
    const words = String(text).toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '')
      .split(/[^\p{L}\p{N}]+/u).filter(Boolean);
    if (['que cidade estou','que cidade eu estou','em que cidade estou','em qual cidade estou'].includes(words.join(' '))) return true;
    const allowed = new Set(['qual','e','a','o','minha','meu','regiao','cidade','estado','localizacao',
      'local','atual','agora','informe','apenas','aproximado','aproximada','aproximados','aproximadas',
      'referencia','usando','use','fornecida','disponivel','por','favor','de','da','do']);
    return words.length <= 22 && words[0] === 'qual' &&
      words.some(w => w === 'minha' || w === 'meu') &&
      words.some(w => ['regiao','cidade','estado','localizacao'].includes(w)) &&
      words.every(w => allowed.has(w));
  };
  let mode = null, position = null, pending = null, requesting = false, generation = 0;
  try {
    const saved = JSON.parse(localStorage.getItem(key) || 'null');
    if (saved?.mode === 'gps' || saved?.mode === 'system') mode = saved.mode;
    else if (saved) localStorage.removeItem(key);
  } catch {}
  const notify = text => { if (typeof showToast === 'function') showToast(text, 7000); };
  function render() {
    button.classList.toggle('text-primary', !!mode || requesting);
    button.setAttribute('aria-pressed', String(!!mode));
    const label = requesting ? 'Cancelar solicitação de localização' : mode ? 'Desativar localização' : 'Ativar localização';
    button.title = label; button.setAttribute('aria-label', label);
  }
  function save(value) {
    mode = value;
    if (!value) position = null;
    try {
      if (value) localStorage.setItem(key, JSON.stringify({mode:value,web:false}));
      else localStorage.removeItem(key);
    } catch {}
    render();
  }
  function remember(coords) {
    const {latitude, longitude} = coords || {};
    if (!Number.isFinite(latitude) || !Number.isFinite(longitude) ||
        Math.abs(latitude) > 90 || Math.abs(longitude) > 180) return null;
    const round = n => Math.round(n * 100) / 100;
    position = {latitude:round(latitude), longitude:round(longitude), at:Date.now()};
    return {latitude:position.latitude, longitude:position.longitude};
  }
  function getPosition() {
    if (pending) return pending;
    if (!navigator.geolocation || !window.isSecureContext) return Promise.resolve({error:0});
    const attempt = options => new Promise(resolve => {
      try {
        navigator.geolocation.getCurrentPosition(pos => resolve({coords:pos.coords}),
          error => resolve({error:error?.code || 0}), options);
      } catch { resolve({error:0}); }
    });
    pending = (async () => {
      let result = await attempt({enableHighAccuracy:false, timeout:12000, maximumAge:60000});
      if (result.error === 2 || result.error === 3) {
        result = await attempt({enableHighAccuracy:true, timeout:18000, maximumAge:60000});
      }
      if (result.coords) {
        const coords = remember(result.coords);
        return coords ? {coords} : {error:2};
      }
      return result;
    })().finally(() => { pending = null; });
    return pending;
  }
  async function getSystemPosition() {
    if (!local()) return null;
    try {
      const response = await fetch('/api/studio/location/system', {
        method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'
      });
      return response.ok ? remember(await response.json()) : null;
    } catch { return null; }
  }
  window.tensxRegionForRequest = text => {
    if (!mode || !matches(text) || !position || Date.now() - position.at >= 15 * 60 * 1000) return undefined;
    return {latitude:position.latitude, longitude:position.longitude};
  };
  window.tensxPrepareRegion = async text => {
    if (!mode || !matches(text)) return undefined;
    if (mode === 'gps' && navigator.permissions?.query) {
      try {
        const permission = await navigator.permissions.query({name:'geolocation'});
        if (permission.state !== 'granted') { position = null; return undefined; }
      } catch {}
    }
    const cached = window.tensxRegionForRequest(text);
    if (cached) return cached;
    const current = mode, version = generation;
    const coords = current === 'system' ? await getSystemPosition() : (await getPosition()).coords;
    return version === generation && mode === current ? coords || undefined : undefined;
  };
  // Location is never appended to third-party web searches.
  window.tensxRegionWebQuery = text => text;
  button.addEventListener('click', async () => {
    const version = ++generation;
    if (requesting || mode) {
      requesting = false; save(null); notify('Localização desativada.'); return;
    }
    if (!window.isSecureContext || !navigator.geolocation) {
      notify('Localização exige HTTPS ou localhost e suporte do navegador.'); return;
    }
    requesting = true; render();
    notify('Solicitando localização. Permita o acesso no navegador.');
    try {
      const result = await getPosition();
      if (version !== generation) return;
      if (result.coords) {
        save('gps'); notify('Localização ativada.'); return;
      }
      if ((result.error === 2 || result.error === 3) && local()) {
        const coords = await getSystemPosition();
        if (version !== generation) return;
        if (coords) { save('system'); notify('Localização do sistema ativada.'); return; }
      }
      notify(result.error === 1
        ? 'Permissão negada. Permita a localização nas configurações deste site.'
        : 'Localização indisponível. Verifique as configurações de localização do dispositivo.');
    } finally {
      if (version === generation) { requesting = false; render(); }
    }
  });
  render();
})();
