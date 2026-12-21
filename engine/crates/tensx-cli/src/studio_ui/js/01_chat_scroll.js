    // Keep following streamed content until the reader moves away from the end.
    function createChatScrollController(scroller, button) {
      let following = true;
      let lastTop = scroller.scrollTop;
      let touchY = null;
      let conversationId;
      const distance = () => Math.max(0, scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop);
      const updateButton = () => { button.hidden = following || distance() <= 4; };
      const pause = () => { following = false; updateButton(); };
      const jump = () => {
        following = true;
        scroller.scrollTop = scroller.scrollHeight;
        lastTop = scroller.scrollTop;
        updateButton();
      };
      const follow = () => {
        if (following) jump();
        else updateButton();
      };
      scroller.addEventListener('scroll', () => {
        const top = scroller.scrollTop;
        if (top < lastTop - 1) following = false;
        else if (top > lastTop + 1 && distance() <= 4) following = true;
        lastTop = top;
        updateButton();
      }, { passive: true });
      scroller.addEventListener('wheel', e => { if (e.deltaY < 0) pause(); }, { passive: true });
      scroller.addEventListener('touchstart', e => { touchY = e.touches[0]?.clientY ?? null; }, { passive: true });
      scroller.addEventListener('touchmove', e => {
        const y = e.touches[0]?.clientY;
        if (touchY !== null && y > touchY + 2) pause();
        if (y !== undefined) touchY = y;
      }, { passive: true });
      scroller.addEventListener('keydown', e => {
        if (['ArrowUp', 'PageUp', 'Home'].includes(e.key)) pause();
      });
      button.addEventListener('click', jump);
      return {
        jump, follow,
        afterRender(id, previousTop) {
          if (id !== conversationId) {
            conversationId = id;
            jump();
          } else if (following) {
            jump();
          } else {
            scroller.scrollTop = previousTop;
            lastTop = scroller.scrollTop;
            updateButton();
          }
        },
      };
    }
    const chatScrollController = createChatScrollController(chatScroll, document.getElementById('chat-jump-bottom'));
