/*
 * Small progressive enhancements on top of server-rendered pages and HTMX:
 *  - CSRF header on every HTMX request (token in <meta name="csrf-token">)
 *  - Variables sidebar: show/hide, float/dock (remembered per browser), drag when floating
 *  - predictor search filters chips client-side
 *  - copy buttons, file drop zone, dismissible workflow card
 *  - theme toggle, confirm dialogs, busy buttons, scroll reveal, loading skeletons (HTMX requests and page navigation)
 * Everything works without this file except the conveniences.
 */
(function () {
  'use strict';

  const store = {
    get(key) { try { return localStorage.getItem(key); } catch { return null; } },
    set(key, value) { try { localStorage.setItem(key, value); } catch { /* private mode */ } },
  };

  const session = {
    get(key) { try { return sessionStorage.getItem(key); } catch { return null; } },
    set(key, value) { try { sessionStorage.setItem(key, value); } catch { /* private mode */ } },
  };

  // ---------- each workspace tab remembers its own state (the URL holds the model, variables, search) ----------
  function currentTab() {
    const match = location.pathname.match(/^\/d\/([0-9a-f-]{36})\/(overview|pair|tests|regression|data)$/);
    return match ? { dataset: match[1], tab: match[2] } : null;
  }
  function rememberTab() {
    const here = currentTab();
    if (here) session.set(`amarnama.tab.${here.dataset}.${here.tab}`, location.pathname + location.search);
  }
  function restoreTabLinks() {
    const here = currentTab();
    if (!here) return;
    document.querySelectorAll('a.tab[href]').forEach((link) => {
      const match = link.pathname.match(/^\/d\/([0-9a-f-]{36})\/(\w+)$/);
      if (!match || link.getAttribute('aria-current') === 'page') return;
      let saved = session.get(`amarnama.tab.${match[1]}.${match[2]}`);
      if (!saved && (match[2] === 'tests' || match[2] === 'regression')) {
        // the variables chosen on Tests carry over to Regression and back
        const other = session.get(`amarnama.tab.${match[1]}.${match[2] === 'tests' ? 'regression' : 'tests'}`);
        const query = other && other.split('?')[1];
        if (query) {
          const kept = new URLSearchParams();
          new URLSearchParams(query).forEach((value, key) => { if (['y', 'x', 'entity', 'endog', 'inst'].includes(key)) kept.append(key, value); });
          if ([...kept].length) saved = `${link.pathname}?${kept}`;
        }
      }
      if (saved && saved.startsWith(link.pathname)) link.setAttribute('href', saved);
    });
  }
  document.addEventListener('htmx:pushedIntoHistory', rememberTab);
  document.addEventListener('htmx:replacedInHistory', rememberTab);
  window.addEventListener('pagehide', rememberTab);

  // ---------- HTMX ----------
  document.addEventListener('htmx:configRequest', (event) => {
    const token = document.querySelector('meta[name="csrf-token"]')?.content;
    if (token) event.detail.headers['X-CSRF-Token'] = token;
  });
  document.addEventListener('htmx:responseError', () => toast(document.body.dataset.errorText || 'Error'));

  // ---------- toast ----------
  function toast(text) {
    const el = document.createElement('div');
    el.className = 'toast';
    el.setAttribute('role', 'status');
    el.textContent = text;
    document.body.append(el);
    setTimeout(() => el.remove(), 2600);
  }

  // ---------- sidebar ----------
  const SIDEBAR_FLOAT = 'amarnama.sidebar.float';
  const SIDEBAR_POS = 'amarnama.sidebar.pos';

  function sidebar() { return document.getElementById('sidebar'); }

  const SIDEBAR_OPEN = 'amarnama.sidebar.open';

  function applySidebarMode() {
    const el = sidebar();
    if (!el) return;
    const savedOpen = store.get(SIDEBAR_OPEN);                       // the user's choice wins over the tab's default
    if (savedOpen !== null) {
      el.hidden = savedOpen === '0';
      document.querySelectorAll('[data-action="sidebar-toggle"]').forEach((b) => b.setAttribute('aria-pressed', String(!el.hidden)));
    }
    const floating = store.get(SIDEBAR_FLOAT) === '1';
    el.classList.toggle('is-floating', floating);
    document.querySelectorAll('[data-action="sidebar-float"]').forEach((b) => b.setAttribute('aria-pressed', String(floating)));
    if (floating) {
      const pos = JSON.parse(store.get(SIDEBAR_POS) || '{"x":24,"y":96}');
      el.style.left = Math.min(pos.x, window.innerWidth - 280) + 'px';
      el.style.top = Math.min(pos.y, window.innerHeight - 200) + 'px';
      el.style.right = 'auto';
    } else {
      el.style.left = el.style.top = el.style.right = '';
    }
  }

  function enableDrag() {
    let start = null;
    document.addEventListener('pointerdown', (event) => {
      const head = event.target.closest('#sidebar.is-floating .sidebar-head');
      if (!head || event.target.closest('button')) return;
      const el = sidebar();
      const rect = el.getBoundingClientRect();
      start = { dx: event.clientX - rect.left, dy: event.clientY - rect.top };
      head.setPointerCapture(event.pointerId);
    });
    document.addEventListener('pointermove', (event) => {
      if (!start) return;
      const el = sidebar();
      const x = Math.max(0, Math.min(window.innerWidth - 120, event.clientX - start.dx));
      const y = Math.max(64, Math.min(window.innerHeight - 60, event.clientY - start.dy));
      el.style.left = x + 'px';
      el.style.top = y + 'px';
    });
    document.addEventListener('pointerup', () => {
      if (!start) return;
      start = null;
      const rect = sidebar().getBoundingClientRect();
      store.set(SIDEBAR_POS, JSON.stringify({ x: Math.round(rect.left), y: Math.round(rect.top) }));
    });
  }

  // ---------- clicks ----------
  document.addEventListener('click', async (event) => {
    const target = event.target.closest('[data-action]');
    if (!target) return;
    const action = target.dataset.action;

    if (action === 'theme-toggle') {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = next;
      store.set('theme', next);
    } else if (action === 'sidebar-toggle') {
      const el = sidebar();
      if (!el) return;
      el.hidden = !el.hidden;
      store.set(SIDEBAR_OPEN, el.hidden ? '0' : '1');
      document.querySelectorAll('[data-action="sidebar-toggle"]').forEach((b) => b.setAttribute('aria-pressed', String(!el.hidden)));
    } else if (action === 'sidebar-float') {
      store.set(SIDEBAR_FLOAT, store.get(SIDEBAR_FLOAT) === '1' ? '0' : '1');
      applySidebarMode();
    } else if (action === 'copy') {
      const source = document.getElementById(target.dataset.target);
      const text = source ? (source.value ?? source.textContent) : '';
      try {
        await navigator.clipboard.writeText(text);
        toast(target.dataset.done || 'Copied');
      } catch {
        if (source && source.select) source.select();
        toast(target.dataset.failed || 'Select the text and copy it');
      }
    } else if (action === 'hide-workflow') {
      document.cookie = 'hide_workflow=1; path=/; max-age=31536000; samesite=lax';
      target.closest('[data-workflow]')?.remove();
    } else if (action === 'close-export') {
      const slot = target.closest('[data-export-slot]');
      if (slot) slot.innerHTML = '';
    } else if (action === 'clear-predictors') {
      target.closest('form')?.querySelectorAll('input[name="x"]:checked').forEach((box) => { box.checked = false; });
      target.closest('form')?.dispatchEvent(new Event('change', { bubbles: true }));
    } else if (action === 'select-all-predictors') {
      const form = target.closest('form');
      form?.querySelectorAll('.predictor-chip:not([hidden]) input[name="x"]').forEach((box) => { box.checked = true; });
      form?.dispatchEvent(new Event('change', { bubbles: true }));
    } else if (action === 'select-stars') {
      const form = target.closest('form');
      form?.querySelectorAll('input[name="x"][data-star]').forEach((box) => { box.checked = true; });
      form?.dispatchEvent(new Event('change', { bubbles: true }));
    }
  });

  // ---------- predictor search (client-side filter) ----------
  document.addEventListener('input', (event) => {
    const input = event.target.closest('[data-filter]');
    if (!input) return;
    const query = input.value.trim().toLowerCase();
    document.querySelectorAll(input.dataset.filter).forEach((item) => {
      const checked = item.querySelector('input')?.checked;
      item.hidden = Boolean(query) && !checked && !item.textContent.toLowerCase().includes(query);
    });
  });


  // ---------- Tests tab: search narrows the navigator and the test cards ----------
  document.addEventListener('input', (event) => {
    const input = event.target.closest('[data-test-search]');
    if (!input) return;
    const query = input.value.trim().toLowerCase();
    const matches = (el) => !query || (el.dataset.search || '').includes(query);
    document.querySelectorAll('.test-nav-link, .test-card').forEach((el) => { el.hidden = !matches(el); });
    let visible = 0;
    document.querySelectorAll('[data-test-group]').forEach((section) => {
      const any = [...section.querySelectorAll('.test-card')].some((card) => !card.hidden);
      section.hidden = !any;
    });
    document.querySelectorAll('[data-nav-group]').forEach((group) => {
      const any = [...group.querySelectorAll('.test-nav-link')].some((item) => !item.hidden);
      group.hidden = !any;
      if (any) visible += 1;
    });
    const empty = document.querySelector('[data-test-empty]');
    if (empty) empty.hidden = visible > 0;
  });
  // jumping to a test highlights it briefly
  document.addEventListener('click', (event) => {
    const link = event.target.closest('.test-nav-link a, a.test-nav-title');
    if (!link) return;
    const target = document.getElementById(link.getAttribute('href').slice(1));
    if (!target) return;
    event.preventDefault();
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    target.classList.add('is-target');
    setTimeout(() => target.classList.remove('is-target'), 1600);
  });

  // ---------- file drop zone ----------
  function bindDropzones(root) {
    root.querySelectorAll('[data-dropzone]').forEach((zone) => {
      if (zone.dataset.bound) return;
      zone.dataset.bound = '1';
      const input = zone.querySelector('input[type="file"]');
      const form = zone.closest('form');
      ['dragenter', 'dragover'].forEach((type) => zone.addEventListener(type, (e) => { e.preventDefault(); zone.classList.add('is-active'); }));
      ['dragleave', 'drop'].forEach((type) => zone.addEventListener(type, () => zone.classList.remove('is-active')));
      zone.addEventListener('drop', (e) => {
        e.preventDefault();
        if (!e.dataTransfer.files.length) return;
        input.files = e.dataTransfer.files;
        input.dispatchEvent(new Event('change', { bubbles: true }));
      });
      input.addEventListener('change', () => { if (input.files.length) form.requestSubmit(); });
    });
  }

  // ---------- keep the settings pane's scroll and search text when the regression area re-renders ----------
  let kept = null;
  document.addEventListener('htmx:beforeSwap', (event) => {
    const pane = event.detail.target.querySelector?.('.scroll-pane');
    const filter = event.detail.target.querySelector?.('[data-filter]');
    kept = pane ? { scroll: pane.scrollTop, filter: filter ? filter.value : '' } : null;
  });
  document.addEventListener('htmx:afterSettle', (event) => {
    if (!kept) return;
    const pane = event.detail.target.querySelector?.('.scroll-pane');
    if (pane) pane.scrollTop = kept.scroll;
    const filter = event.detail.target.querySelector?.('[data-filter]');
    if (filter && kept.filter) { filter.value = kept.filter; filter.dispatchEvent(new Event('input', { bubbles: true })); }
    kept = null;
  });


  // ---------- confirm + busy buttons ----------
  document.addEventListener('submit', (event) => {
    const form = event.target;
    if (form.matches?.('form[data-confirm]') && !window.confirm(form.dataset.confirm)) { event.preventDefault(); return; }
    if (form.matches?.('form[data-busy]')) {
      const button = form.querySelector('button[type="submit"]');
      button?.classList.add('is-busy');
    }
  }, true);

  // ---------- loading skeletons ----------
  // An element with data-skeleton="<name>" shows the <template id="sk-<name>"> while its HTMX request is slow
  // (after 160 ms, so quick responses never flash). data-skeleton-into names where it goes (default: the request
  // target, when that is the element itself); data-skeleton-delay="0" shows it at once.
  // The skeleton is added next to the existing children, which are only hidden: the element that started the
  // request must stay in the document or HTMX drops the response.
  function showSkeleton(dest, template) {
    const wrap = document.createElement('div');
    wrap.className = 'sk-wrap';
    wrap.append(template.content.cloneNode(true));
    [...dest.children].forEach((child) => child.setAttribute('data-sk-hidden', ''));
    dest.prepend(wrap);
    dest.setAttribute('aria-busy', 'true');
    return wrap;
  }
  function hideSkeleton(dest) {
    dest.querySelectorAll(':scope > .sk-wrap').forEach((wrap) => wrap.remove());
    dest.querySelectorAll(':scope > [data-sk-hidden]').forEach((child) => child.removeAttribute('data-sk-hidden'));
    dest.removeAttribute('aria-busy');
  }

  // Timers of skeletons that have not appeared yet. Events fired on an element that the swap removed never reach
  // `document`, so these are cancelled from beforeSwap (fired on the still-connected target) as well.
  const timers = new Set();
  const cancelTimers = () => { timers.forEach(clearTimeout); timers.clear(); };
  document.addEventListener('htmx:beforeSwap', cancelTimers);
  document.addEventListener('htmx:beforeRequest', (event) => {
    const { elt, target, requestConfig } = event.detail;
    if (requestConfig?.triggeringEvent?.type === 'load') return;       // polling keeps its own status line
    const holder = elt.closest('[data-skeleton]') || target?.closest?.('[data-skeleton]');
    if (!holder) return;
    const dest = holder.dataset.skeletonInto ? document.querySelector(holder.dataset.skeletonInto) : (target === holder ? holder : null);
    const template = document.getElementById('sk-' + holder.dataset.skeleton);
    if (!dest || !template) return;
    const show = () => showSkeleton(dest, template);
    const delay = Number(holder.dataset.skeletonDelay ?? 160);
    if (delay === 0) show();
    else { const id = setTimeout(() => { timers.delete(id); if (dest.isConnected) show(); }, delay); timers.add(id); }
    elt.__skeletonDest = dest;
  });
  function endSkeleton(event, failed) {
    const { elt, xhr } = event.detail;
    cancelTimers();
    const dest = elt.__skeletonDest;
    if (!dest) return;
    // when nothing replaced the skeleton (an error, or a response that swaps nothing) bring the old content back
    setTimeout(() => {
      if (!failed && xhr?.getResponseHeader?.('HX-Redirect')) return;   // the page is about to navigate away
      if (dest.isConnected) hideSkeleton(dest);
    }, 60);
  }
  // HTMX snapshots the page for the Back button: never snapshot a skeleton
  document.addEventListener('htmx:beforeHistorySave', () => {
    document.querySelectorAll('.sk-wrap').forEach((wrap) => wrap.parentElement && hideSkeleton(wrap.parentElement));
  });
  document.addEventListener('htmx:afterRequest', (event) => endSkeleton(event, false));
  document.addEventListener('htmx:responseError', (event) => endSkeleton(event, true));
  document.addEventListener('htmx:sendError', (event) => endSkeleton(event, true));

  // page navigation: show the destination's skeleton immediately while the next page loads
  document.addEventListener('click', (event) => {
    const link = event.target.closest('a[data-nav]');
    if (!link || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (link.classList.contains('tab')) rememberTab();
    if (link.getAttribute('aria-current') === 'page') return;
    const dest = document.getElementById('workspace-main') || document.querySelector('.start');
    if (!dest) return;
    showSkeleton(dest, document.getElementById('sk-' + link.pathname.split('/').pop()) || document.getElementById('sk-workspace'));
    if (link.classList.contains('tab')) {
      document.querySelectorAll('.tab').forEach((tab) => tab.removeAttribute('aria-current'));
      link.setAttribute('aria-current', 'page');
    }
  });
  window.addEventListener('pageshow', (event) => { if (event.persisted) location.reload(); });   // never come back to a skeleton

  // new content fades in after an HTMX swap
  document.addEventListener('htmx:afterSwap', (event) => {
    const el = event.detail.target;
    if (!el?.classList) return;
    el.removeAttribute('aria-busy');
    el.classList.remove('enter');
    void el.offsetWidth;
    el.classList.add('enter');
    el.addEventListener('animationend', () => el.classList.remove('enter'), { once: true });
  });

  // ---------- reveal sections on scroll (landing) ----------
  function bindReveal(root) {
    const items = root.querySelectorAll('[data-reveal]:not(.is-visible)');
    if (!items.length) return;
    if (!('IntersectionObserver' in window) || matchMedia('(prefers-reduced-motion: reduce)').matches) {
      items.forEach((el) => el.classList.add('is-visible'));
      return;
    }
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => { if (entry.isIntersecting) { entry.target.classList.add('is-visible'); observer.unobserve(entry.target); } });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    items.forEach((el) => observer.observe(el));
  }

  // ---------- boot ----------
  function boot(root) {
    applySidebarMode();
    bindDropzones(root);
    bindReveal(root);
    rememberTab();
    restoreTabLinks();
  }
  document.addEventListener('DOMContentLoaded', () => { boot(document); enableDrag(); });
  document.addEventListener('htmx:afterSwap', (event) => boot(event.target));
})();
