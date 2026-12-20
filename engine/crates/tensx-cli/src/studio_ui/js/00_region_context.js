;(() => {
  const key = 'tensx_region_preferences_v2';
  const byId = id => document.getElementById(id);
  const dialog = byId('region-dialog');
  if (!dialog) return;
  const status = byId('region-status'), web = byId('region-web');
  const matches = text => (String(text).toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).some(w =>
    ['aqui','perto','próximo','próxima','proximo','proxima','região','regiao','regional','locais',
      'localização','localizacao','bairro','cidade','clima','previsão','previsao','trânsito','transito','nearby','weather'].includes(w));
  const validCity = city => typeof city === 'string' && city.length > 0 && city.length <= 100 && /^[\p{L} ,.'-]+$/u.test(city);
  let preference = null, position = null, pending = null;
  try {
    const saved = JSON.parse(localStorage.getItem(key) || 'null');
    if (saved?.mode === 'gps' || (saved?.mode === 'city' && validCity(saved.city))) preference = saved;
  } catch {}
  function render() {
    web.checked = !!preference?.web;
    byId('composer-region-btn').classList.toggle('text-primary', !!preference);
    status.textContent = preference?.mode === 'city' ? 'Cidade: ' + preference.city :
      preference?.mode === 'gps' ? 'GPS automático ativo neste navegador.' : 'Localização desativada.';
  }
  function save(value) {
    preference = value;
    if (!value) position = null;
    try { if (value) localStorage.setItem(key, JSON.stringify(value)); else localStorage.removeItem(key); } catch {}
    render();
  }
  function getPosition() {
    if (pending) return pending;
    if (!navigator.geolocation || !window.isSecureContext) return Promise.resolve(null);
    pending = new Promise(resolve => {
      navigator.geolocation.getCurrentPosition(pos => {
        const round = n => Math.round(n * 100) / 100;
        position = {latitude:round(pos.coords.latitude), longitude:round(pos.coords.longitude), at:Date.now()};
        resolve({latitude:position.latitude, longitude:position.longitude});
      }, () => { position = null; resolve(null); },
      {enableHighAccuracy:false, timeout:5000, maximumAge:0});
    }).catch(() => { position = null; return null; }).finally(() => { pending = null; });
    return pending;
  }
  window.tensxRegionForRequest = text => {
    if (!preference || !matches(text)) return undefined;
    if (preference.mode === 'city') return {city:preference.city};
    if (position && Date.now() - position.at < 15 * 60 * 1000) {
      return {latitude:position.latitude, longitude:position.longitude};
    }
    return undefined;
  };
  // Respect the browser's permission state. Browsers without the permissions
  // API may show their own prompt even after the user opted into automatic GPS.
  window.tensxPrepareRegion = async text => {
    if (!preference || !matches(text)) return undefined;
    if (preference.mode === 'city') return {city:preference.city};
    if (!navigator.geolocation || !window.isSecureContext) return undefined;
    if (navigator.permissions?.query) {
      try {
        const permission = await navigator.permissions.query({name:'geolocation'});
        if (permission.state !== 'granted') { position = null; return undefined; }
      } catch {
        // Some browsers do not expose geolocation permission state.
        // The browser still controls any permission prompt.
      }
    }
    const cached = window.tensxRegionForRequest(text);
    if (cached) return cached;
    const fresh = await getPosition();
    return preference?.mode === 'gps' ? fresh || undefined : undefined;
  };
  window.tensxRegionWebQuery = (text, region = window.tensxRegionForRequest(text)) => {
    if (!preference?.web || !region) return text;
    return text + ' ' + (region.city || (region.latitude + ', ' + region.longitude));
  };
  byId('composer-region-btn').addEventListener('click', () => { render(); dialog.showModal(); });
  byId('region-close').addEventListener('click', () => dialog.close());
  byId('region-clear').addEventListener('click', () => save(null));
  web.addEventListener('change', () => { if (preference) save({...preference, web:web.checked}); else web.checked = false; });
  byId('region-save-city').addEventListener('click', () => {
    const city = byId('region-city').value.trim();
    if (!validCity(city)) { status.textContent = 'Informe uma cidade válida.'; return; }
    position = null;
    save({mode:'city', city, web:false});
  });
  byId('region-gps').addEventListener('click', async () => {
    if (!navigator.geolocation || !window.isSecureContext) {
      status.textContent = 'GPS requer HTTPS ou localhost. Informe a cidade manualmente.'; return;
    }
    status.textContent = 'Aguardando permissão de localização...';
    const coords = await getPosition();
    if (!coords) { status.textContent = 'Localização indisponível ou permissão negada. Informe a cidade manualmente.'; return; }
    save({mode:'gps', web:preference?.web || false});
  });
  render();
})();
