    const studioSync = (() => {
      const messageKey = m => JSON.stringify([
        m.role, m.content || '', m.thinking || '',
        (m.attachments || []).map(a => a.id || a.pendingDataBase64 || a.dataUrl || ''),
      ]);
      const snapshot = messages => (messages || []).map(messageKey);
      const startsWith = (keys, prefix) => prefix.length <= keys.length && prefix.every((k, i) => k === keys[i]);
      function mergeAppend(base, local, remote) {
        const localKeys = snapshot(local), remoteKeys = snapshot(remote);
        if (remoteKeys.length === base.length && startsWith(remoteKeys, base)) return local;
        if (!startsWith(localKeys, base) || !startsWith(remoteKeys, base)) return null;
        const localTail = local.slice(base.length), remoteTail = remote.slice(base.length);
        // Uma resposta em geração pertence ao turno que a iniciou.
        if (localTail.length && remoteTail.length && localTail[0].role === 'assistant') return null;
        return [...remote, ...localTail];
      }
      function promptContext(meta) {
        try {
          const value = JSON.parse(meta || '{}').tensx_prompt_context_v1;
          return typeof value === 'string' ? value : null;
        } catch { return null; }
      }
      const encodePromptContext = content => JSON.stringify({ tensx_prompt_context_v1: content });
      const metaFields = ['title', 'model', 'pinned', 'starred', 'tags', 'folder', 'systemPrompt', 'activeSkills'];
      const snapshotMeta = conv => Object.fromEntries(metaFields.map(k => [k, JSON.stringify(conv[k])]));
      function mergeMeta(base, local, remote) {
        if (!base) return null;
        const l = snapshotMeta(local), r = snapshotMeta(remote), result = {};
        for (const k of metaFields) {
          if (l[k] !== base[k] && r[k] !== base[k] && l[k] !== r[k]) return null;
          result[k] = l[k] === base[k] ? remote[k] : local[k];
        }
        return result;
      }
      return { snapshot, mergeAppend, promptContext, encodePromptContext, snapshotMeta, mergeMeta };
    })();
    if (typeof module !== 'undefined' && module.exports) module.exports = studioSync;
