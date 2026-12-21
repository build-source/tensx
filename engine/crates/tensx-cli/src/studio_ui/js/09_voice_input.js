;(() => {
  const button = document.getElementById('voice-btn');
  const status = document.getElementById('voice-status');
  const input = document.getElementById('prompt-input');
  const form = document.getElementById('composer-form');
  if (!button || !status || !input || !form) return;

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  let state = 'idle', recognition = null, recorder = null, stream = null;
  let timer, statusTimer, stopTimer, pendingSend = false, received = false, stopRequested = false;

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
    clearTimeout(timer); clearTimeout(stopTimer);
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
      const rate = 16000, count = Math.min(rate * 61, Math.floor(audio.duration * rate));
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
    setState('transcribing');
    announce('Transcrevendo no servidor TensX...');
    try {
      const wav = await toWav(blob);
      const data = await new Promise((resolve,reject) => {
        const reader = new FileReader(); reader.onload = () => resolve(reader.result);
        reader.onerror = reject; reader.readAsDataURL(wav);
      });
      const response = await fetch('/api/studio/documents/extract', {method:'POST',
        headers:{'Content-Type':'application/json'}, body:JSON.stringify({filename:'gravacao.wav',content_base64:data})});
      const result = await response.json();
      if (!response.ok) throw Error(result.error || 'Falha na transcrição.');
      if (result.kind !== 'audio' || !result.text?.trim() || result.text.startsWith('[Áudio anexado:')) {
        throw Error('Transcrição local indisponível. Configure o Whisper no servidor TensX.');
      }
      append(result.text);
      finish();
    } catch (error) { finish(error.message || 'Falha na transcrição. Tente novamente.'); }
  }
  async function startRecording() {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      finish('Captura de áudio indisponível neste navegador. Use HTTPS e um navegador atualizado.');
      return;
    }
    setState('starting');
    announce('Solicitando acesso ao microfone...');
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio:{
        channelCount:{ideal:1}, echoCancellation:true, noiseSuppression:true, autoGainControl:true
      }});
      const rec = new MediaRecorder(stream); recorder = rec;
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
        transcribe(new Blob(chunks, {type:rec.mimeType}));
      };
      rec.start();
      setState('recording');
      announce('Gravando. Toque no microfone para parar. O áudio será transcrito no servidor TensX.');
      timer = setTimeout(() => { if (rec.state === 'recording') rec.stop(); }, 60000);
      if (stopRequested) rec.stop();
    } catch (error) {
      finish(error.name === 'NotAllowedError' || error.name === 'SecurityError'
        ? 'Permissão do microfone negada. Permita o acesso nas configurações deste site.'
        : 'Microfone indisponível. Verifique o dispositivo e tente novamente.');
    }
  }
  function start() {
    if (!window.isSecureContext) {
      announce('O microfone exige HTTPS ou localhost.');
      return;
    }
    received = false; pendingSend = false; stopRequested = false;
    if (window.tensxLocalVoiceTranscription || !SpeechRecognition) { startRecording(); return; }
    const rec = new SpeechRecognition(); recognition = rec;
    rec.lang = 'pt-BR'; rec.interimResults = false; rec.continuous = true;
    const finals = new Set();
    setState('starting');
    announce('Solicitando acesso ao microfone...');
    function fallback() {
      if (recognition !== rec) return;
      recognition = null; clearTimeout(timer);
      try { rec.abort(); } catch {}
      if (received) finish();
      else if (stopRequested) finish('Ditado encerrado sem texto.');
      else startRecording();
    }
    timer = setTimeout(fallback, 30000);
    rec.onstart = () => {
      if (recognition !== rec) return;
      clearTimeout(timer); setState('listening');
      announce('Ouvindo. Toque no microfone para parar. O ditado pode usar o serviço de voz do navegador.');
      if (stopRequested) stop();
    };
    rec.onresult = event => {
      if (recognition !== rec) return;
      for (let i = event.resultIndex || 0; i < event.results.length; i++) {
        const result = event.results[i];
        if (result.isFinal !== false && !finals.has(i)) {
          finals.add(i); append(result[0].transcript);
        }
      }
    };
    rec.onerror = event => {
      if (recognition !== rec) return;
      if (['network','service-not-allowed','language-not-supported'].includes(event.error)) { fallback(); return; }
      recognition = null;
      finish(received ? null : event.error === 'not-allowed'
        ? 'Permissão do microfone negada. Permita o acesso nas configurações deste site.'
        : event.error === 'no-speech' ? 'Nenhuma fala detectada. Tente novamente.'
        : 'Não foi possível usar o microfone. Verifique a permissão e tente novamente.');
    };
    rec.onend = () => { if (recognition === rec) finish(); };
    try { rec.start(); } catch { fallback(); }
  }
  function stop() {
    stopRequested = true;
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
  // A send while capture is active waits for its text before submitting once.
  form.addEventListener('submit', event => {
    if (state === 'idle') return;
    event.preventDefault(); event.stopImmediatePropagation();
    pendingSend = true;
    if (state !== 'transcribing') stop();
  }, true);
})();
