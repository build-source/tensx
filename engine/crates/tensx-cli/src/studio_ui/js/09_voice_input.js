;(() => {
  const button = document.getElementById('voice-btn');
  const status = document.getElementById('voice-status');
  const input = document.getElementById('prompt-input');
  const form = document.getElementById('composer-form');
  const retry = document.getElementById('voice-retry');
  if (!button || !status || !input || !form) return;

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  let state = 'idle', recognition = null, recorder = null, stream = null;
  let timer, statusTimer, stopTimer, restartTimer, durationTimer, lastAudio;
  let pendingSend = false, received = false, stopRequested = false;

  function announce(text) {
    clearTimeout(statusTimer);
    status.textContent = text;
    status.hidden = !text;
  }
  function setState(next) {
    state = next;
    const active = next !== 'idle';
    button.setAttribute('aria-pressed', String(active));
    button.setAttribute('aria-label', active ? 'Parar entrada por voz' : 'Ditar mensagem');
    button.title = active ? 'Parar entrada por voz' : 'Ditar mensagem';
    button.querySelector('span').textContent = next === 'transcribing' ? 'hourglass_top' : active ? 'stop' : 'mic';
    button.disabled = next === 'transcribing';
  }
  function append(text) {
    const clean = text.trim();
    if (!clean) return;
    received = true;
    input.value = (input.value.trimEnd() + ' ' + clean).trimStart();
    input.dispatchEvent(new Event('input', {bubbles:true}));
  }
  function release() {
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
  }
  function finish(error) {
    clearTimeout(timer); clearTimeout(stopTimer); clearTimeout(restartTimer); clearTimeout(durationTimer);
    recognition = null; recorder = null; release();
    const submit = pendingSend && received && !error;
    pendingSend = false; stopRequested = false;
    setState('idle');
    if (error) { announce(error); return; }
    if (!received) { announce('Nenhuma fala detectada. Tente novamente.'); return; }
    announce('Texto pronto para enviar.');
    statusTimer = setTimeout(() => announce(''), 4000);
    // Submit after the original submit event has completed.
    if (submit) setTimeout(() => form.requestSubmit(), 0);
    else input.focus();
  }

  // MediaRecorder output is converted to mono 16 kHz PCM for the TensX transcriber.
  async function toWav(blob) {
    const Context = window.AudioContext || window.webkitAudioContext;
    if (!Context) throw Error('Conversão de áudio indisponível neste navegador.');
    const context = new Context();
    try {
      const audio = await context.decodeAudioData(await blob.arrayBuffer());
      const rate = 16000, count = Math.min(rate * 301, Math.floor(audio.duration * rate));
      if (!count) throw Error('A gravação está vazia.');
      const channels = Array.from({length:audio.numberOfChannels}, (_, i) => audio.getChannelData(i));
      const buffer = new ArrayBuffer(44 + count * 2), view = new DataView(buffer);
      const str = (offset, value) => { for (let i = 0; i < value.length; i++) view.setUint8(offset+i, value.charCodeAt(i)); };
      str(0,'RIFF'); view.setUint32(4,36+count*2,true); str(8,'WAVE'); str(12,'fmt ');
      view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
      view.setUint32(24,rate,true); view.setUint32(28,rate*2,true); view.setUint16(32,2,true);
      view.setUint16(34,16,true); str(36,'data'); view.setUint32(40,count*2,true);
      const ratio = audio.sampleRate / rate;
      for (let i=0; i<count; i++) {
        // Average the source interval when reducing the sample rate to limit aliasing.
        const begin = i * ratio, end = Math.min(audio.length, (i + 1) * ratio);
        let sum = 0;
        for (let j = Math.floor(begin); j < Math.ceil(end); j++) {
          const weight = Math.min(end, j + 1) - Math.max(begin, j);
          for (const channel of channels) sum += channel[j] * weight;
        }
        const sample = Math.max(-1, Math.min(1, sum / ((end - begin) * channels.length)));
        view.setInt16(44+i*2, sample < 0 ? sample*32768 : sample*32767, true);
      }
      return new Blob([buffer], {type:'audio/wav'});
    } finally { await context.close(); }
  }
  async function transcribe(blob) {
    lastAudio = blob;
    if (retry) retry.hidden = true;
    setState('transcribing');
    announce('Transcrevendo no servidor TensX...');
    try {
      // The local faster-whisper backend decodes mobile formats directly.
      // Avoid Web Audio decoding on iOS when the server can read the recording.
      const mime = (blob.type || '').toLowerCase();
      const ext = mime.includes('mp4') || mime.includes('m4a') ? 'm4a'
        : mime.includes('webm') ? 'webm' : mime.includes('ogg') ? 'ogg' : '';
      const direct = window.tensxLocalVoiceTranscription && !!ext;
      const audio = direct ? blob : await toWav(blob);
      const data = await new Promise((resolve,reject) => {
        const reader = new FileReader(); reader.onload = () => resolve(reader.result);
        reader.onerror = reject; reader.readAsDataURL(audio);
      });
      const response = await fetch('/api/studio/documents/extract', {method:'POST',
        headers:{'Content-Type':'application/json'}, body:JSON.stringify({filename:'gravacao.' + (direct ? ext : 'wav'),content_base64:data})});
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw Error(result.error || 'O servidor não concluiu a transcrição. Tente novamente.');
      if (result.kind !== 'audio' || !result.text?.trim() || result.text.startsWith('[Áudio anexado:')) {
        throw Error('Transcrição local indisponível. Execute setup-voice.py no servidor TensX e reinicie-o.');
      }
      append(result.text);
      lastAudio = null;
      finish();
    } catch (error) {
      finish(error.message || 'Falha na transcrição. Tente novamente.');
      if (retry) retry.hidden = false;
    }
  }
  async function startRecording(allowNative = false) {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      if (allowNative && SpeechRecognition) { startNative(); return; }
      finish('Captura de áudio indisponível neste navegador. Use HTTPS e um navegador atualizado.');
      return;
    }
    setState('starting');
    announce('Solicitando acesso ao microfone...');
    try {
      try {
        stream = await navigator.mediaDevices.getUserMedia({audio:{
          channelCount:{ideal:1}, echoCancellation:true, noiseSuppression:true, autoGainControl:true
        }});
      } catch (error) {
        if (!['OverconstrainedError','ConstraintNotSatisfiedError','TypeError'].includes(error.name)) throw error;
        stream = await navigator.mediaDevices.getUserMedia({audio:true});
      }
      const mime = ['audio/webm;codecs=opus','audio/mp4','audio/webm','audio/ogg;codecs=opus']
        .find(type => MediaRecorder.isTypeSupported?.(type));
      let rec;
      try { rec = mime ? new MediaRecorder(stream, {mimeType:mime}) : new MediaRecorder(stream); }
      catch { rec = new MediaRecorder(stream); }
      recorder = rec;
      const chunks = [];
      rec.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      rec.onerror = () => {
        if (recorder !== rec) return;
        recorder = null;
        if (rec.state === 'recording') rec.stop();
        finish('Falha na gravação. Verifique o microfone e tente novamente.');
      };
      rec.onstop = () => {
        if (recorder !== rec) return;
        clearTimeout(timer); recorder = null; release();
        if (!chunks.length) { finish('A gravação está vazia. Tente novamente.'); return; }
        transcribe(new Blob(chunks, {type:rec.mimeType || chunks[0]?.type || mime || ''}));
      };
      rec.start();
      setState('recording');
      announce('Gravando. Toque no microfone para parar. O áudio será transcrito no servidor TensX.');
      timer = setTimeout(() => { if (rec.state === 'recording') rec.stop(); }, 300000);
      if (stopRequested) rec.stop();
    } catch (error) {
      release();
      if (allowNative && SpeechRecognition && !['NotAllowedError','SecurityError'].includes(error.name)) {
        startNative(); return;
      }
      finish(error.name === 'NotAllowedError' || error.name === 'SecurityError'
        ? 'Permissão do microfone negada. Permita o acesso nas configurações deste site.'
        : 'Microfone indisponível. Verifique o dispositivo e tente novamente.');
    }
  }
  function startNative() {
    let silentEnds = 0;
    durationTimer = setTimeout(() => stop(), 300000);
    function launch() {
      if (stopRequested) { finish(); return; }
      let rec;
      try { rec = new SpeechRecognition(); }
      catch { clearTimeout(durationTimer); startRecording(); return; }
      recognition = rec;
      rec.lang = 'pt-BR'; rec.interimResults = true; rec.continuous = true;
      const finals = new Set(), interim = new Map();
      let heard = false;
      function flush() {
        for (const [i, text] of interim) {
          if (!finals.has(i)) { finals.add(i); append(text); }
        }
        interim.clear();
      }
      function fallback() {
        if (recognition !== rec) return;
        recognition = null; clearTimeout(timer); flush();
        try { rec.abort(); } catch {}
        if (stopRequested) finish();
        else { clearTimeout(durationTimer); startRecording(); }
      }
      function ended() {
        if (recognition !== rec) return;
        recognition = null; clearTimeout(timer); flush();
        if (stopRequested) { finish(); return; }
        silentEnds = heard ? 0 : silentEnds + 1;
        if (silentEnds >= 3) {
          finish(received ? null : 'Nenhuma fala detectada. Toque no microfone para tentar novamente.');
          return;
        }
        // Mobile browsers may end a recognition session even with continuous=true.
        setState('listening');
        restartTimer = setTimeout(launch, 250);
      }
      setState('starting');
      announce('Solicitando acesso ao microfone...');
      timer = setTimeout(fallback, 30000);
      rec.onstart = () => {
        if (recognition !== rec) return;
        clearTimeout(timer); setState('listening');
        announce('Ouvindo. Toque no microfone para parar. O ditado pode usar o serviço de voz do navegador.');
        if (stopRequested) stop();
      };
      rec.onresult = event => {
        if (recognition !== rec) return;
        for (const i of interim.keys()) if (i >= event.results.length) interim.delete(i);
        for (let i = event.resultIndex || 0; i < event.results.length; i++) {
          const result = event.results[i];
          if (result.isFinal !== false && !finals.has(i)) {
            heard = true; finals.add(i); interim.delete(i); append(result[0].transcript);
          } else if (!finals.has(i) && result[0].transcript.trim()) {
            heard = true; interim.set(i, result[0].transcript.trim());
          }
        }
        if (interim.size) announce('Ouvindo: ' + Array.from(interim.values()).join(' '));
      };
      rec.onerror = event => {
        if (recognition !== rec) return;
        if (['network','service-not-allowed','language-not-supported'].includes(event.error)) {
          fallback(); return;
        }
        if (event.error === 'no-speech') { ended(); return; }
        recognition = null; flush();
        finish(received ? null : event.error === 'not-allowed'
          ? 'Permissão do microfone negada. Permita o acesso nas configurações deste site.'
          : 'Não foi possível usar o microfone. Verifique a permissão e tente novamente.');
      };
      rec.onend = ended;
      try { rec.start(); } catch { fallback(); }
    }
    launch();
  }
  function start() {
    if (!window.isSecureContext) {
      announce('No celular, abra o Studio por HTTPS para usar o microfone.');
      return;
    }
    received = false; pendingSend = false; stopRequested = false; lastAudio = null;
    if (retry) retry.hidden = true;
    if (window.tensxLocalVoiceTranscription || !SpeechRecognition) startRecording(true);
    else startNative();
  }
  function stop() {
    stopRequested = true;
    if (!recognition && state === 'listening') { finish(); return; }
    if (recognition && state === 'listening') {
      setState('stopping'); announce('Finalizando ditado...');
      const rec = recognition;
      try { rec.stop(); } catch { finish(); return; }
      if (recognition !== rec) return;
      stopTimer = setTimeout(() => {
        if (recognition !== rec) return;
        recognition = null;
        try { rec.abort(); } catch {}
        finish();
      }, 3000);
    } else if (recorder?.state === 'recording') {
      setState('transcribing'); announce('Finalizando gravação...');
      clearTimeout(timer); recorder.stop();
    }
  }
  button.addEventListener('click', () => {
    if (state === 'idle') start();
    else if (state !== 'transcribing') stop();
  });
  retry?.addEventListener('click', () => {
    if (state !== 'idle' || !lastAudio) return;
    received = false; pendingSend = false; stopRequested = false;
    transcribe(lastAudio);
  });
  // A send while capture is active waits for its text before submitting once.
  form.addEventListener('submit', event => {
    if (state === 'idle') return;
    event.preventDefault(); event.stopImmediatePropagation();
    pendingSend = true;
    if (state !== 'transcribing') stop();
  }, true);
})();
