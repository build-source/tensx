// Seleção local por turno, sem chamada adicional ao modelo.
const tensxSkillSelection = (() => {
  const normalize = value => String(value || '').normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
  const stop = new Set(('para como uma com pelo pela dos das que por sem use usar criar fazer seu sua sobre ' +
    'the and for with from this that using skill skills codigo code modelo projeto').split(' '));
  const shortTopics = new Set(['sql', 'api', 'apis', 'ui', 'ux', 'css']);
  const words = value => new Set((normalize(value).match(/[a-z0-9]+/g) || []).filter(w => (w.length >= 4 || shortTopics.has(w)) && !stop.has(w)));
  const topics = {
    'rust-systems': 'rust cargo tokio ownership borrow lifetimes zero-copy',
    'code-review-pro': 'review revisar revise revisao auditoria auditar regressao regressions security seguranca',
    'sql-api-architect': 'sql postgres postgresql mysql database banco bancos migracao migracoes schema rest api apis endpoint endpoints',
    'ui-tailwind-pro': 'frontend tailwind interface interfaces responsivo responsiva responsividade acessibilidade accessibility css ui ux',
    'systematic-debug': 'debug debugging depurar depuracao erro erros bug bugs falha falhas diagnostico investigar investigue investigation timeout stacktrace',
    'technical-writer': 'documentacao documentar documente documentation readme readmes especificacao especificacoes specs manual guia'
  };

  function allows(skill, prompt) {
    const text = normalize(prompt);
    if (skill.trigger && text.split(/\s+/).includes(normalize(skill.trigger))) return true;
    if (/^(explique o que e|o que e)\b/.test(text)
      && !/\b(revise|revisar|implemente|crie|corrija|investigue|escreva|execute)\b/.test(text)) return false;
    return !(skill.id === 'technical-writer' && /\b(mcp|servidor|consulte|leia)\b/.test(text)
      && !/\b(escreva|redija|documente|documentar|crie|gerar|gere|atualize)\b/.test(text));
  }

  function select(prompt, skills, { mode = 'auto', manualIds = [] } = {}) {
    const available = (Array.isArray(skills) ? skills : []).filter(s => s && s.id && s.content && s.enabled !== false);
    const text = normalize(prompt);
    const explicit = available.filter(s => s.trigger && text.split(/\s+/).includes(normalize(s.trigger)));
    if (mode === 'manual') {
      if (explicit.length) return explicit;
      const ids = new Set(manualIds);
      return available.filter(s => ids.has(s.id));
    }
    // Explicações conceituais simples não precisam de uma Skill de implementação.
    if (!explicit.length && /^(explique o que e|o que e)\b/.test(text)
      && !/\b(revise|revisar|implemente|crie|corrija|investigue|escreva|execute)\b/.test(text)) return [];
    // Evita selecionar áreas que o pedido exclui explicitamente.
    const positiveText = text.replace(/\b(?:sem|without|nao (?:use|usar|utilize|utilizar|inclua|incluir|preciso de))\s+(?:(?:usar|use|utilizar|utilize|incluir|inclua)\s+)?[a-z0-9]+(?:\s+(?:ou|or|nem|nor)\s+[a-z0-9]+)*/g, ' ');
    const query = words(positiveText);
    return available.map(s => {
      if (!allows(s, prompt)) {
        return { skill: s, score: 0, explicit: false };
      }
      const topicWords = new Set((topics[s.id] || '').split(' ').filter(Boolean));
      const title = words(`${s.name || ''} ${s.trigger || ''}`);
      const metadata = words(s.description || '');
      let score = 0;
      for (const word of query) {
        if (topicWords.has(word)) score += 3;
        else if (title.has(word)) score += 3;
        else if (metadata.has(word)) score += 1;
      }
      return { skill: s, score, explicit: explicit.includes(s) };
    }).filter(x => x.explicit || x.score >= 3)
      .sort((a, b) => b.score - a.score || a.skill.id.localeCompare(b.skill.id))
      .map(x => x.skill);
  }

  return { select, allows };
})();
if (typeof module !== 'undefined' && module.exports) module.exports = tensxSkillSelection;
