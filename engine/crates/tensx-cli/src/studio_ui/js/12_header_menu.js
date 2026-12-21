    // The same action buttons remain in the DOM at every screen size.
    (() => {
      const toggle = document.getElementById('header-more-toggle');
      const menu = document.getElementById('header-more-items');
      if (!toggle || !menu) return;
      const header = document.getElementById('studio-header');
      let compact = false;
      const setOpen = (open) => {
        menu.classList.toggle('is-open', open && compact);
        toggle.setAttribute('aria-expanded', String(open && compact));
      };
      const fitHeader = () => {
        const next = header.clientWidth <= 950;
        if (next !== compact) {
          compact = next;
          header.classList.toggle('is-compact', compact);
          setOpen(false);
        }
      };
      toggle.addEventListener('click', () => setOpen(!menu.classList.contains('is-open')));
      menu.addEventListener('click', (event) => {
        if (event.target.closest('button')) setOpen(false);
      });
      document.addEventListener('click', (event) => {
        if (!toggle.contains(event.target) && !menu.contains(event.target)) setOpen(false);
      });
      document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && menu.classList.contains('is-open')) {
          setOpen(false);
          toggle.focus();
        }
      });
      fitHeader();
      if (window.ResizeObserver) new ResizeObserver(fitHeader).observe(header);
      else window.addEventListener('resize', fitHeader);
    })();

    // Keep the resource and telemetry sections compact on phones.
    (() => {
      const mobile = window.matchMedia('(max-width: 767px)');
      const sections = ['sidebar-station', 'sidebar-telemetry']
        .map(id => document.getElementById(id)).filter(Boolean);
      const preferenceKey = section => 'tensx-sidebar-' + section.id + (mobile.matches ? '-mobile' : '-desktop');
      const restore = () => {
        for (const section of sections) {
          let saved = null;
          try { saved = localStorage.getItem(preferenceKey(section)); } catch {}
          section.open = saved === null ? !mobile.matches : saved === 'open';
        }
      };
      for (const section of sections) {
        section.querySelector('summary').addEventListener('click', () => {
          try { localStorage.setItem(preferenceKey(section), section.open ? 'closed' : 'open'); } catch {}
        });
      }
      restore();
      mobile.addEventListener('change', restore);
    })();

    // Keep the original controls and their handlers inside one disclosure.
    (() => {
      const toggle = document.getElementById('composer-tools-toggle');
      const panel = document.getElementById('composer-tools-panel');
      if (!toggle || !panel) return;
      const setOpen = (open, restoreFocus = false) => {
        panel.hidden = !open;
        toggle.setAttribute('aria-expanded', String(open));
        if (open) panel.querySelector('button:not(:disabled)')?.focus({preventScroll:true});
        else if (restoreFocus) toggle.focus({preventScroll:true});
      };
      toggle.addEventListener('click', () => setOpen(panel.hidden));
      panel.addEventListener('click', event => {
        const button = event.target.closest('button');
        if (button && ['attach-btn', 'btn-attach-doc', 'composer-mention-btn',
          'composer-slash-btn', 'composer-skills-btn'].includes(button.id)) setOpen(false);
      });
      document.addEventListener('pointerdown', event => {
        if (!panel.hidden && !panel.contains(event.target) && !toggle.contains(event.target)) setOpen(false);
      });
      document.addEventListener('keydown', event => {
        if (event.key === 'Escape' && !panel.hidden) {
          event.preventDefault();
          setOpen(false, true);
        }
      });
      document.getElementById('composer-form')?.addEventListener('submit', () => setOpen(false));
      const suggestions = document.getElementById('welcome-suggestions');
      if (suggestions && window.matchMedia('(max-width: 639px)').matches) suggestions.open = false;
    })();
