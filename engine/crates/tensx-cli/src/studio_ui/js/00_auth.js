    // Authenticate browser requests without storing the API key in browser storage.
    const nativeStudioFetch = window.fetch.bind(window);
    let studioLoginPromise = null;
    function requestStudioLogin() {
      if (studioLoginPromise) return studioLoginPromise;
      studioLoginPromise = new Promise(resolve => {
        const overlay = document.createElement('div');
        overlay.style.cssText = 'position:fixed;inset:0;z-index:2147483647;background:#000b;display:grid;place-items:center;padding:20px';
        const form = document.createElement('form');
        form.style.cssText = 'background:#16181c;color:#eee;border:1px solid #42454b;border-radius:16px;padding:24px;width:min(360px,100%);font:15px system-ui;display:grid;gap:12px';
        const title = document.createElement('strong'); title.textContent = 'Acessar TensX Studio';
        const label = document.createElement('label'); label.textContent = 'Chave de API';
        const key = document.createElement('input'); key.type = 'password'; key.autocomplete = 'current-password'; key.required = true;
        key.style.cssText = 'display:block;width:100%;margin-top:6px;padding:10px;background:#0e1013;color:#fff;border:1px solid #555;border-radius:8px';
        label.appendChild(key);
        const error = document.createElement('span'); error.setAttribute('role', 'alert'); error.style.color = '#ffb4ab';
        const submit = document.createElement('button'); submit.type = 'submit'; submit.textContent = 'Entrar';
        submit.style.cssText = 'padding:10px;background:#ffd23f;color:#111;border:0;border-radius:8px;font-weight:600';
        const cancel = document.createElement('button'); cancel.type = 'button'; cancel.textContent = 'Cancelar';
        cancel.style.cssText = 'padding:8px;background:transparent;color:#ccc;border:1px solid #555;border-radius:8px';
        function finish(ok) { key.value = ''; overlay.remove(); resolve(ok); }
        cancel.onclick = () => finish(false);
        form.onsubmit = async ev => {
          ev.preventDefault(); submit.disabled = true;
          try {
            const response = await nativeStudioFetch('/api/studio/auth/login', {
              method: 'POST', credentials: 'same-origin', headers: {'Content-Type':'application/json'},
              body: JSON.stringify({key: key.value})
            });
            if (response.ok) { finish(true); return; }
            error.textContent = response.status === 429 ? 'Limite de tentativas. Aguarde um minuto.' : 'Chave inválida.';
          } catch { error.textContent = 'Não foi possível conectar ao servidor.'; }
          finally { submit.disabled = false; }
        };
        form.append(title, label, error, submit, cancel); overlay.appendChild(form); document.body.appendChild(overlay); key.focus();
      }).finally(() => { studioLoginPromise = null; });
      return studioLoginPromise;
    }
    window.fetch = async function(input, options) {
      const response = await nativeStudioFetch(input, options);
      const raw = typeof input === 'string' || input instanceof URL ? input : input.url;
      const url = new URL(raw, location.href);
      if (response.status === 401 && url.origin === location.origin && url.pathname.startsWith('/api/')) {
        if (await requestStudioLogin()) return nativeStudioFetch(input, options);
      }
      return response;
    };
