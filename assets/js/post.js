/* Posts section: tag filter + text search + hash-based view switching
   + admin login (GitHub token) + add/edit/delete cards via the GitHub API */
(function () {
  'use strict';

  // View switching: the posts panel replaces the homepage content when the
  // URL hash is #post-cards (driven by the masthead link, deep links and
  // browser back/forward)
  var POSTS_HASH = '#post-cards';
  var postsOn = false;
  var savedScrollY = 0;
  var pendingAnchor = null;

  function syncView() {
    var parsed = parsePostsHash();
    var on = parsed.on;
    if (on !== postsOn) {
      postsOn = on;
      if (on) {
        savedScrollY = window.pageYOffset || 0;
        document.body.classList.add('post-full');
        window.scrollTo(0, 0);
        typesetMath(document.getElementById('post-cards'));
      } else {
        document.body.classList.remove('post-full');
        if (pendingAnchor) {
          var target = document.getElementById(pendingAnchor);
          pendingAnchor = null;
          if (target && target.scrollIntoView) { target.scrollIntoView(); }
        } else {
          window.scrollTo(0, savedScrollY);
        }
      }
    }
    // Deep link (#post-cards/<dir>): expand the linked card and scroll to it
    if (postsOn && parsed.card) {
      focusCard(parsed.card);
    }
  }

  function parsePostsHash() {
    var h = window.location.hash;
    if (h === POSTS_HASH) { return { on: true, card: null }; }
    if (h.indexOf(POSTS_HASH + '/') === 0) {
      var slug = h.slice(POSTS_HASH.length + 1);
      try { slug = decodeURIComponent(slug); } catch (e) { /* keep raw */ }
      return { on: true, card: slug };
    }
    return { on: false, card: null };
  }

  // `cards` is assigned further below; hoisting keeps this safe during the
  // early syncView() call on page load
  function findCardBySlug(slug) {
    if (!cards || !slug) { return null; }
    for (var i = 0; i < cards.length; i++) {
      if ((cards[i].getAttribute('data-dir') || '') === slug) { return cards[i]; }
    }
    return null;
  }

  function focusCard(slug) {
    var card = findCardBySlug(slug);
    if (!card) { return; }
    var header = card.querySelector('.post-card__header');
    if (header && card.classList.contains('is-collapsed')) {
      toggleCard(card, header);
    }
    card.scrollIntoView();
  }

  // Keep the address bar in sync while browsing cards: an expanded card shows
  // its shareable #post-cards/<dir> URL; collapsing restores #post-cards.
  // replaceState avoids a hashchange round-trip and extra history entries.
  function reflectCardHash(card) {
    if (window.location.hash.indexOf(POSTS_HASH) !== 0) { return; }
    var base = window.location.pathname + window.location.search;
    var dir = card.getAttribute('data-dir');
    if (!card.classList.contains('is-collapsed') && dir) {
      history.replaceState(null, '', base + POSTS_HASH + '/' + encodeURIComponent(dir));
    } else if (window.location.hash.indexOf(POSTS_HASH + '/') === 0) {
      history.replaceState(null, '', base + POSTS_HASH);
    }
  }

  window.addEventListener('hashchange', syncView);
  syncView();

  // The theme's smoothScroll plugin (bound on all anchors) preventDefaults
  // in-page hash navigation, so the hash never changes and hashchange never
  // fires. Intercept nav clicks before the plugin sees them.
  // Returns true when the click was handled here.
  function handleNavAnchor(link) {
    var href = link.getAttribute('href') || '';
    if (/#post-cards$/.test(href)) {
      if (window.location.hash !== POSTS_HASH) {
        window.location.hash = 'post-cards';
      }
      return true;
    }
    if (postsOn && /^\/#/.test(href)) {
      pendingAnchor = href.slice(href.indexOf('#') + 1);
      window.location.hash = pendingAnchor;
      return true;
    }
    return false;
  }

  // Bound directly (and before main.min.js runs) so stopImmediatePropagation
  // keeps smoothScroll away from these links. Greedy-nav clones created later
  // are covered by the document-level fallback below.
  var navLinks = document.querySelectorAll('#site-nav a[href*="#"]');
  Array.prototype.forEach.call(navLinks, function (a) {
    a.addEventListener('click', function (e) {
      if (handleNavAnchor(a)) {
        e.preventDefault();
        e.stopImmediatePropagation();
      }
    });
  });

  document.addEventListener('click', function (e) {
    var node = e.target;
    while (node && node.tagName !== 'A' && node !== document.documentElement) {
      node = node.parentNode;
    }
    if (node && node.tagName === 'A' && handleNavAnchor(node)) {
      e.preventDefault();
    }
  });

  var root = document.getElementById('post-app');
  if (!root) { return; }

  var cardsEl = document.getElementById('post-cards-list');
  var allBtn = document.getElementById('post-filter-all');
  var searchInput = document.getElementById('post-search');
  var viewLabel = document.getElementById('post-view-label');
  var emptyMsg = document.getElementById('post-empty');

  var cards = Array.prototype.slice.call(root.querySelectorAll('.post-card'));
  var tagButtons = Array.prototype.slice.call(root.querySelectorAll('.post-tag'));

  var cardTags = cards.map(function (card) {
    var raw = card.getAttribute('data-tags') || '';
    return raw === '' ? [] : raw.split('||');
  });
  var cardText = cards.map(function (card) {
    return (card.textContent || '').toLowerCase();
  });

  // Cards render expanded in the HTML (readable without JS); collapse by default here
  cards.forEach(function (card) {
    card.classList.add('is-collapsed');
    var header = card.querySelector('.post-card__header');
    if (header) { header.setAttribute('aria-expanded', 'false'); }
  });

  // Render LaTeX math in the statically built card bodies
  fixMathTables(cardsEl);
  fixImageScale(cardsEl);
  layoutImages(cardsEl);
  typesetMath(cardsEl);

  // Deep link on initial load (#post-cards/<dir>): expand + scroll to the card
  syncView();

  // kramdown parses any block-opening line containing a pipe as a table, so a
  // paragraph whose math uses |x| (absolute value) arrives as a headerless
  // <table> with the text between pipes split into cells. Reassemble such
  // tables into paragraphs before KaTeX runs. (Real tables always have a
  // <thead>, so they are left alone.)
  function fixMathTables(container) {
    if (!container) { return; }
    Array.prototype.forEach.call(container.querySelectorAll('table'), function (tbl) {
      if (tbl.querySelector('thead')) { return; }
      if (tbl.textContent.indexOf('$') === -1) { return; }
      var rows = Array.prototype.map.call(tbl.querySelectorAll('tr'), function (tr) {
        return Array.prototype.map.call(tr.children, function (td) {
          return td.innerHTML;
        }).join('|');
      });
      var p = document.createElement('p');
      p.innerHTML = rows.join('\n');
      tbl.parentNode.replaceChild(p, tbl);
    });
  }

  // Image scale: ![alt](figures/x.png#0.7) renders the image at 0.7x the card
  // body width. The fragment is stripped from the src so it never reaches the
  // image request.
  function fixImageScale(container) {
    if (!container) { return; }
    Array.prototype.forEach.call(container.querySelectorAll('img'), function (img) {
      var src = img.getAttribute('src') || '';
      var hash = src.indexOf('#');
      if (hash === -1) { return; }
      var scale = parseFloat(src.slice(hash + 1));
      if (!(scale > 0) || !isFinite(scale)) { return; }
      img.style.width = (scale * 100) + '%';
      img.style.maxWidth = (scale * 100) + '%';
      img.setAttribute('src', src.slice(0, hash));
    });
  }

  // Figure layout: the alt text of ![caption](figures/x.png) becomes a caption
  // below the image (empty alt = no caption); consecutive images in the same
  // block are laid out side by side in a centered row, each taking its #scale
  // share of the row width (images without a scale share the row equally)
  function layoutImages(container) {
    if (!container) { return; }
    Array.prototype.forEach.call(container.querySelectorAll('img'), function (img) {
      if (!img.parentNode) { return; }
      var fig = document.createElement('span');
      fig.className = 'post-card__figure';
      var w = img.style.width || '';
      if (w) { fig.style.width = w; }
      img.style.width = w ? '100%' : '';
      img.style.maxWidth = '100%';
      img.parentNode.insertBefore(fig, img);
      fig.appendChild(img);
      var alt = (img.getAttribute('alt') || '').trim();
      if (alt) {
        var cap = document.createElement('span');
        cap.className = 'post-card__caption';
        cap.textContent = alt;
        fig.appendChild(cap);
      }
    });
    Array.prototype.forEach.call(container.querySelectorAll('.post-card__figure'), function (fig) {
      var parent = fig.parentNode;
      if (!parent || (parent.classList && parent.classList.contains('post-card__imagerow'))) { return; }
      var group = [fig];
      var node = fig.nextSibling;
      while (node && ((node.nodeType === 3 && !node.textContent.trim())
          || (node.nodeType === 1 && node.classList.contains('post-card__figure')))) {
        if (node.nodeType === 1) { group.push(node); }
        node = node.nextSibling;
      }
      if (group.length < 2) { return; }
      var row = document.createElement('span');
      row.className = 'post-card__imagerow';
      parent.insertBefore(row, fig);
      group.forEach(function (f) {
        f.style.flex = '0 1 ' + (f.style.width || '100%');
        f.style.width = '';
        row.appendChild(f);
      });
    });
  }

  // Copy the card's shareable #post-cards/<dir> URL to the clipboard, with a
  // short feedback on the menu item before the menu closes
  function copyCardLink(btn, card) {
    var dir = card.getAttribute('data-dir');
    var base = window.location.origin + window.location.pathname;
    var url = dir ? base + POSTS_HASH + '/' + encodeURIComponent(dir) : base + POSTS_HASH;
    copyText(url).then(function (ok) {
      btn.textContent = ok ? 'Copied!' : 'Copy failed';
      setTimeout(function () {
        btn.textContent = 'Copy link';
        closeAllMenus();
      }, 1200);
    });
  }

  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).then(
        function () { return true; },
        function () { return legacyCopy(text); }
      );
    }
    return Promise.resolve(legacyCopy(text));
  }

  function legacyCopy(text) {
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    var ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { /* ignore */ }
    document.body.removeChild(ta);
    return ok;
  }

  function toggleCard(card, header) {
    var collapsed = card.classList.toggle('is-collapsed');
    header.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    reflectCardHash(card);
  }

  var displays = {};
  tagButtons.forEach(function (b) {
    var nameEl = b.querySelector('.post-tag__name');
    displays[b.getAttribute('data-tag')] = nameEl ? nameEl.textContent : b.getAttribute('data-tag');
  });

  var currentTag = null;
  var query = '';

  function applyFilters() {
    var visible = 0;
    cards.forEach(function (card, i) {
      var tagOk = !currentTag || cardTags[i].indexOf(currentTag) !== -1;
      var queryOk = !query || cardText[i].indexOf(query) !== -1;
      var show = tagOk && queryOk;
      card.style.display = show ? '' : 'none';
      if (show) { visible += 1; }
    });
    tagButtons.forEach(function (b) {
      b.classList.toggle('is-active', (b.getAttribute('data-tag') || '') === (currentTag || ''));
    });
    if (allBtn) {
      allBtn.classList.toggle('is-active', !currentTag);
    }
    if (viewLabel) {
      viewLabel.textContent = currentTag ? '#' + (displays[currentTag] || currentTag) : 'All cards';
    }
    if (emptyMsg) {
      emptyMsg.hidden = visible !== 0;
    }
  }

  function bindTagButton(b) {
    b.addEventListener('click', function () {
      var enc = b.getAttribute('data-tag');
      currentTag = (currentTag === enc) ? null : enc;
      applyFilters();
    });
  }

  tagButtons.forEach(bindTagButton);

  if (allBtn) {
    allBtn.addEventListener('click', function () {
      currentTag = null;
      applyFilters();
    });
  }

  function closeAllMenus() {
    Array.prototype.forEach.call(root.querySelectorAll('.post-card__dropdown'), function (d) {
      d.hidden = true;
      var kb = d.parentNode ? d.parentNode.querySelector('.post-card__kebab') : null;
      if (kb) { kb.setAttribute('aria-expanded', 'false'); }
    });
  }

  document.addEventListener('click', function (e) {
    var node = e.target;
    while (node && node !== document.documentElement) {
      if (node.classList && node.classList.contains('post-card__menu')) { return; }
      node = node.parentNode;
    }
    closeAllMenus();
  });

  // Clicking a tag chip filters by that tag; clicking a card header toggles it;
  // the kebab menu opens card actions (edit, delete)
  if (cardsEl) {
    cardsEl.addEventListener('click', function (e) {
      var node = e.target;
      var chip = null;
      var header = null;
      var card = null;
      var kebab = null;
      var edit = null;
      var del = null;
      var copylink = null;
      while (node && node !== cardsEl) {
        if (node.classList) {
          if (!chip && node.classList.contains('post-chip')) { chip = node; }
          if (!edit && node.classList.contains('post-card__edit')) { edit = node; }
          if (!del && node.classList.contains('post-card__delete')) { del = node; }
          if (!copylink && node.classList.contains('post-card__copylink')) { copylink = node; }
          if (!kebab && node.classList.contains('post-card__kebab')) { kebab = node; }
          if (!header && node.classList.contains('post-card__header')) { header = node; }
          if (!card && node.classList.contains('post-card')) { card = node; }
        }
        node = node.parentNode;
      }
      if (edit) {
        handleEdit(edit, card);
        return;
      }
      if (del) {
        handleDelete(del, card);
        return;
      }
      if (copylink) {
        copyCardLink(copylink, card);
        return;
      }
      if (kebab) {
        var dd = kebab.parentNode.querySelector('.post-card__dropdown');
        var willOpen = dd && dd.hidden;
        closeAllMenus();
        if (dd) { dd.hidden = !willOpen; }
        kebab.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
        return;
      }
      if (chip) {
        var enc = chip.getAttribute('data-tag');
        currentTag = (currentTag === enc) ? null : enc;
        applyFilters();
        return;
      }
      if (header && card) {
        toggleCard(card, header);
      }
    });

    cardsEl.addEventListener('keydown', function (e) {
      if (e.key !== 'Enter' && e.key !== ' ') { return; }
      var node = e.target;
      while (node && node !== cardsEl) {
        if (node.classList && node.classList.contains('post-card__header')) {
          e.preventDefault();
          var card = node.parentNode;
          while (card && !card.classList.contains('post-card')) { card = card.parentNode; }
          if (card) { toggleCard(card, node); }
          return;
        }
        node = node.parentNode;
      }
    });
  }

  if (searchInput) {
    searchInput.addEventListener('input', function () {
      query = searchInput.value.trim().toLowerCase();
      applyFilters();
    });
    searchInput.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') {
        searchInput.value = '';
        query = '';
        applyFilters();
        searchInput.blur();
      }
    });
    document.addEventListener('keydown', function (e) {
      if ((e.metaKey || e.ctrlKey) && (e.key === 'k' || e.key === 'K')) {
        e.preventDefault();
        searchInput.focus();
      }
    });
  }

  /* ---------- Commit heatmap: darker cell = more commits that day ----------
     Commits are fetched live from the GitHub API (public repo data works
     without a token) and cached briefly to stay within rate limits */
  var heatmapEl = document.getElementById('post-heatmap');
  var heatMonthsEl = document.getElementById('post-heatmap-months');
  var HEAT_DAYS = 84;
  var COMMIT_CACHE_KEY = 'post-cards-commits';
  var COMMIT_CACHE_TTL = 10 * 60 * 1000;
  var commitCounts = {};

  function fmtDay(d) {
    return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate());
  }

  function renderHeatMonths() {
    if (!heatMonthsEl) { return; }
    var now = new Date();
    var html = '';
    for (var back = 2; back >= 0; back--) {
      var d = new Date(now.getFullYear(), now.getMonth() - back, 1);
      html += '<span>' + d.toLocaleString('en-US', { month: 'short' }) + '</span>';
    }
    heatMonthsEl.innerHTML = html;
  }

  function renderHeatmap(counts) {
    if (!heatmapEl) { return; }
    commitCounts = counts || {};
    heatmapEl.innerHTML = '';
    var today = new Date();
    var day = new Date(today.getFullYear(), today.getMonth(), today.getDate());
    for (var i = HEAT_DAYS - 1; i >= 0; i--) {
      var d = new Date(day);
      d.setDate(d.getDate() - i);
      var key = fmtDay(d);
      var c = commitCounts[key] || 0;
      var cell = document.createElement('span');
      cell.className = 'post-heatmap__cell post-heatmap__cell--l' + (c >= 4 ? 4 : c);
      cell.title = key + ' · ' + c + (c === 1 ? ' commit' : ' commits');
      heatmapEl.appendChild(cell);
    }
  }

  function fetchCommitCounts() {
    if (!repo) { return Promise.resolve({}); }
    var counts = {};
    function fetchPage(page) {
      return ghApi('GET', '/repos/' + repo + '/commits?per_page=100&page=' + page, getToken())
        .then(function (res) {
          if (!res.ok) { return []; }
          return res.json();
        })
        .then(function (commits) {
          commits.forEach(function (c) {
            var d = new Date(c.commit.committer.date);
            var key = fmtDay(d);
            counts[key] = (counts[key] || 0) + 1;
          });
          if (commits.length === 100 && page < 3) { return fetchPage(page + 1); }
        });
    }
    return fetchPage(1).then(function () {
      try {
        localStorage.setItem(COMMIT_CACHE_KEY, JSON.stringify({ ts: Date.now(), counts: counts }));
      } catch (e) { /* ignore */ }
      return counts;
    });
  }

  function loadHeatmap() {
    renderHeatMonths();
    var cached = null;
    try { cached = JSON.parse(localStorage.getItem(COMMIT_CACHE_KEY) || 'null'); } catch (e) { /* ignore */ }
    if (cached && cached.counts && (Date.now() - cached.ts) < COMMIT_CACHE_TTL) {
      renderHeatmap(cached.counts);
      return;
    }
    fetchCommitCounts()
      .then(renderHeatmap)
      .catch(function () { renderHeatmap({}); });
  }

  // Card/figure operations create commits; refresh so the heatmap stays live
  function refreshHeatmap() {
    fetchCommitCounts()
      .then(renderHeatmap)
      .catch(function () { /* keep the previous grid */ });
  }

  /* ---------- Admin login (GitHub token) + add/delete via GitHub API ---------- */

  // The token is entered once via Admin Login, verified against the GitHub
  // account (GET /user + repo permission check) and stored only in this
  // browser's localStorage. It never appears in the repo sources.
  var TOKEN_KEY = 'post-cards-gh-token';
  var USER_KEY = 'post-cards-gh-user';

  var fab = document.getElementById('post-fab');
  var loginModal = document.getElementById('post-login-modal');
  var editorModal = document.getElementById('post-editor-modal');
  var loginBtn = document.getElementById('post-login-btn');
  var loginTokenInput = document.getElementById('post-login-token');
  var loginSubmit = document.getElementById('post-login-submit');
  var loginError = document.getElementById('post-login-error');
  var repo = fab ? (fab.getAttribute('data-repo') || '') : '';

  function openModal(m) { if (m) { m.hidden = false; } }
  function closeModal(m) { if (m) { m.hidden = true; } }

  document.addEventListener('click', function (e) {
    var t = e.target;
    if (t && t.hasAttribute && t.hasAttribute('data-close')) {
      closeModal(loginModal);
      closeEditor();
    }
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') {
      closeModal(loginModal);
      closeEditor();
      closeAllMenus();
    }
  });

  function ghApi(method, url, token, bodyObj) {
    var headers = {
      'Accept': 'application/vnd.github+json',
      'Content-Type': 'application/json'
    };
    if (token) { headers['Authorization'] = 'Bearer ' + token; }
    return fetch('https://api.github.com' + url, {
      method: method,
      headers: headers,
      body: bodyObj ? JSON.stringify(bodyObj) : undefined
    });
  }

  function isAdmin() {
    return document.body.classList.contains('post-admin');
  }

  function setAdmin(user) {
    if (user) {
      document.body.classList.add('post-admin');
      if (loginBtn) {
        loginBtn.textContent = 'Logout';
        loginBtn.title = 'Signed in as @' + user.login;
      }
      try { localStorage.setItem(USER_KEY, JSON.stringify({ login: user.login })); } catch (e) { /* ignore */ }
    } else {
      document.body.classList.remove('post-admin');
      if (loginBtn) {
        loginBtn.textContent = 'Admin Login';
        loginBtn.title = '';
      }
      closeAllMenus();
      try {
        localStorage.removeItem(USER_KEY);
        localStorage.removeItem(TOKEN_KEY);
      } catch (e) { /* ignore */ }
    }
  }

  // Restore login state from this browser, then revalidate in the background
  (function restoreSession() {
    var user = null;
    try { user = JSON.parse(localStorage.getItem(USER_KEY) || 'null'); } catch (e) { /* ignore */ }
    var token = null;
    try { token = localStorage.getItem(TOKEN_KEY); } catch (e) { /* ignore */ }
    if (user && user.login) { setAdmin(user); }
    if (!token) { return; }
    ghApi('GET', '/user', token).then(function (res) {
      if (res.status === 401 || res.status === 403) {
        setAdmin(null);
        return null;
      }
      if (!res.ok) { return null; }
      return res.json();
    }).then(function (u) {
      if (u && u.login) { setAdmin({ login: u.login }); }
    }).catch(function () { /* offline: keep the cached session */ });
  })();

  if (loginBtn) {
    loginBtn.addEventListener('click', function () {
      if (isAdmin()) {
        setAdmin(null);
        return;
      }
      if (loginError) { loginError.hidden = true; }
      openModal(loginModal);
      if (loginTokenInput) { loginTokenInput.focus(); }
    });
  }

  function submitLogin() {
    var token = loginTokenInput.value.trim();
    if (!token) {
      loginError.textContent = 'Please paste a GitHub token.';
      loginError.hidden = false;
      return;
    }
    loginError.hidden = true;
    loginSubmit.disabled = true;
    loginSubmit.textContent = 'Signing in…';

    ghApi('GET', '/user', token)
      .then(function (res) {
        if (res.status === 401 || res.status === 403) { throw new Error('Invalid token.'); }
        if (!res.ok) { throw new Error('GitHub API error (' + res.status + ').'); }
        return res.json();
      })
      .then(function (user) {
        return ghApi('GET', '/repos/' + repo, token).then(function (res) {
          if (!res.ok) { throw new Error('Cannot access repo ' + repo + ' with this token.'); }
          return res.json().then(function (r) {
            if (!r.permissions || !r.permissions.push) {
              throw new Error('Token has no Contents write permission on ' + repo + '.');
            }
            return user;
          });
        });
      })
      .then(function (user) {
        try { localStorage.setItem(TOKEN_KEY, token); } catch (e) { /* ignore */ }
        setAdmin({ login: user.login });
        loginTokenInput.value = '';
        closeModal(loginModal);
      })
      .catch(function (e) {
        loginError.textContent = e.message || 'Network error — please retry.';
        loginError.hidden = false;
      })
      .then(function () {
        loginSubmit.disabled = false;
        loginSubmit.textContent = 'Sign in';
      });
  }

  if (loginSubmit) {
    loginSubmit.addEventListener('click', submitLogin);
    loginTokenInput.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { submitLogin(); }
    });
  }

  // The editor modal serves both "add" and "edit"; `editing` is null for add
  // and { card, path, sha } while an existing card is being edited
  var editing = null;
  var editorTitle = document.getElementById('post-editor-title');

  function clearEditorFields() {
    document.getElementById('post-new-title').value = '';
    document.getElementById('post-new-tags').value = '';
    document.getElementById('post-new-body').value = '';
  }

  function openEditor() {
    if (editing) { clearEditorFields(); }
    editing = null;
    tempDir = null;
    tempFigures = [];
    figureData = {};
    clearFiguresList();
    if (editorTitle) { editorTitle.textContent = 'New card'; }
    if (addBtn) { addBtn.textContent = 'Add card'; }
    var err = document.getElementById('post-editor-error');
    if (err) { err.hidden = true; }
    setPreviewOpen(false);
    openModal(editorModal);
    var t = document.getElementById('post-new-title');
    if (t) { t.focus(); }
  }

  function unquoteYaml(s) {
    s = s.trim();
    if (s.length >= 2 && s.charAt(0) === '"' && s.charAt(s.length - 1) === '"') {
      s = s.slice(1, -1).replace(/\\"/g, '"').replace(/\\\\/g, '\\');
    }
    return s;
  }

  function parseTagList(value) {
    var tags = [];
    value = value.trim();
    if (value.charAt(0) === '[' && value.charAt(value.length - 1) === ']') {
      value.slice(1, -1).split(',').forEach(function (t) {
        t = unquoteYaml(t);
        if (t && tags.indexOf(t) === -1) { tags.push(t); }
      });
    }
    return tags;
  }

  // Split a card source file into front-matter fields and the Markdown body
  function parseCardSource(text) {
    var parsed = { title: '', tags: [], body: text };
    var m = text.match(/^---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*\r?\n?/);
    if (!m) { return parsed; }
    parsed.body = text.slice(m[0].length).replace(/^[\r\n]+/, '').replace(/[\r\n]+$/, '');
    var inTags = false;
    m[1].split(/\r?\n/).forEach(function (line) {
      if (inTags && /^\s*-\s+/.test(line)) {
        var item = unquoteYaml(line.replace(/^\s*-\s+/, ''));
        if (item && parsed.tags.indexOf(item) === -1) { parsed.tags.push(item); }
        return;
      }
      inTags = false;
      var t = line.match(/^title\s*:\s*(.*)$/);
      if (t) { parsed.title = unquoteYaml(t[1]); return; }
      var g = line.match(/^tags\s*:\s*(.*)$/);
      if (g) {
        if (g[1].trim() === '') { inTags = true; }
        else { parsed.tags = parseTagList(g[1]); }
      }
    });
    return parsed;
  }

  function b64decode(s) {
    return decodeURIComponent(escape(atob(s.replace(/\s/g, ''))));
  }

  function getToken() {
    try { return localStorage.getItem(TOKEN_KEY); } catch (e) { return null; }
  }

  function openEditorForCard(card, path, sha, source) {
    var parsed = parseCardSource(source);
    editing = { card: card, path: path, sha: sha };
    if (editorTitle) { editorTitle.textContent = 'Edit card'; }
    if (addBtn) { addBtn.textContent = 'Save'; }
    document.getElementById('post-new-title').value = parsed.title;
    document.getElementById('post-new-tags').value = parsed.tags.join(', ');
    document.getElementById('post-new-body').value = parsed.body;
    var err = document.getElementById('post-editor-error');
    if (err) { err.hidden = true; }
    tempDir = null;
    tempFigures = [];
    figureData = {};
    clearFiguresList();
    setPreviewOpen(false);
    openModal(editorModal);
    document.getElementById('post-new-title').focus();
    loadFigures();
  }

  function handleEdit(editBtn, card) {
    var path = editBtn.getAttribute('data-path');
    if (!path || !card) { return; }
    closeAllMenus();
    var token = getToken();
    if (!token) {
      window.alert('Please sign in first (Admin Login on the left).');
      return;
    }
    editBtn.disabled = true;
    editBtn.textContent = 'Loading…';

    ghApi('GET', '/repos/' + repo + '/contents/' + encodeURI(path), token)
      .then(function (res) {
        if (res.status === 401 || res.status === 403) {
          setAdmin(null);
          throw new Error('GitHub rejected the saved token — please sign in again via Admin Login.');
        }
        if (!res.ok) { throw new Error('GitHub API error (' + res.status + ').'); }
        return res.json();
      })
      .then(function (data) {
        openEditorForCard(card, path, data.sha, b64decode(data.content));
      })
      .catch(function (e) {
        window.alert(e.message || 'Network error — please retry.');
      })
      .then(function () {
        editBtn.disabled = false;
        editBtn.textContent = 'Edit';
      });
  }

  /* Live preview: the toggle button in the Content label row switches a
     rendered pane on the right side of the editor (rendered by marked.js);
     the button turns dark while the preview is open */
  var bodyInput = document.getElementById('post-new-body');
  var previewToggle = document.getElementById('post-preview-toggle');
  var previewPane = document.getElementById('post-preview-pane');
  var previewEl = document.getElementById('post-editor-preview');
  var previewOpen = false;

  function renderPreview() {
    if (previewEl && bodyInput) {
      var v = bodyInput.value.trim();
      previewEl.innerHTML = v ? mdRender(v) : '<span class="post-editor__preview-empty">Nothing to preview</span>';
      fixImageScale(previewEl);
      layoutImages(previewEl);
      rewriteFigures(previewEl, editingDir());
      typesetMath(previewEl);
    }
  }

  function setPreviewOpen(open) {
    previewOpen = open;
    if (previewToggle) { previewToggle.setAttribute('aria-pressed', open ? 'true' : 'false'); }
    if (previewPane) { previewPane.hidden = !open; }
    if (open) { renderPreview(); }
  }

  if (previewToggle) {
    previewToggle.addEventListener('click', function () {
      setPreviewOpen(!previewOpen);
    });
  }
  if (bodyInput) {
    bodyInput.addEventListener('input', function () {
      if (previewOpen) { renderPreview(); }
    });
  }

  /* ---------- Figures: each card lives in _post/<dir>/ (card.md + figures/) ----------
     Images uploaded while creating a card go to a temporary directory
     (_post/tmp_figures_<dir>) because the card directory only gets its final
     name (time + title) when the card is saved. Saving moves the images into
     the real figures/ folder; cancelling the editor deletes the temp files */

  var figuresEl = document.getElementById('post-figures');
  var figInput = document.getElementById('post-fig-input');
  var figUploadBtn = document.getElementById('post-fig-upload');
  var figToggle = null;    // the "Show all figures" button, created on demand
  var tempDir = null;      // '_post/tmp_figures_<dir>' while a new card has unsaved uploads
  var tempFigures = [];    // [{ name, sha }] uploaded into tempDir this session
  var figureData = {};     // 'figures/x.png' -> dataURL, for previews before Pages rebuilds
  var MAX_IMG_BYTES = 5 * 1024 * 1024;

  function editingDir() {
    return editing ? editing.path.split('/')[1] : null;
  }

  // Point relative figure srcs at the published URL (or the just-uploaded
  // dataURL while the site rebuild is pending)
  function rewriteFigures(container, dir) {
    if (!container) { return; }
    var prefix = dir ? '/post/' + dir + '/' : null;
    Array.prototype.forEach.call(container.querySelectorAll('img'), function (img) {
      var src = img.getAttribute('src') || '';
      if (src.indexOf('figures/') === 0) {
        var mapped = figureData[src] || (prefix ? prefix + src : null);
        if (mapped) { img.setAttribute('src', mapped); }
      }
    });
  }

  function clearFiguresList() {
    if (figuresEl) {
      figuresEl.innerHTML = '';
      figuresEl.classList.remove('post-figures--collapsed');
    }
    figToggle = null;
  }

  // Only the first figure row is visible by default once a card has several;
  // a toggle at the bottom of the list expands/collapses the rest so the
  // editor modal keeps its height
  function updateFiguresCollapse() {
    if (!figuresEl) { return; }
    var n = figuresEl.querySelectorAll('.post-figure').length;
    if (n <= 1) {
      figuresEl.classList.remove('post-figures--collapsed');
      if (figToggle) {
        if (figToggle.parentNode) { figToggle.parentNode.removeChild(figToggle); }
        figToggle = null;
      }
      return;
    }
    if (!figToggle) {
      figuresEl.classList.add('post-figures--collapsed');
      figToggle = document.createElement('button');
      figToggle.type = 'button';
      figToggle.className = 'post-figures__toggle';
      figToggle.addEventListener('click', function () {
        figuresEl.classList.toggle('post-figures--collapsed');
        setFigToggleText();
      });
    }
    figuresEl.appendChild(figToggle);
    setFigToggleText();
  }

  function setFigToggleText() {
    var n = figuresEl.querySelectorAll('.post-figure').length;
    figToggle.textContent = figuresEl.classList.contains('post-figures--collapsed')
      ? 'Show all ' + n + ' figures'
      : 'Show first figure only';
  }

  var TRASH_SVG = '<svg viewBox="0 0 16 16" width="13" height="13" fill="currentColor" aria-hidden="true">'
    + '<path d="M11 1.75V3h2.25a.75.75 0 0 1 0 1.5H2.75a.75.75 0 0 1 0-1.5H5V1.75C5 .784 5.784 0 6.75 0h2.5C10.216 0 11 .784 11 1.75ZM4.496 6.675l.66 6.6a.25.25 0 0 0 .249.225h5.19a.25.25 0 0 0 .249-.225l.66-6.6a.75.75 0 0 1 1.492.149l-.66 6.6A1.748 1.748 0 0 1 10.595 15h-5.19a1.748 1.748 0 0 1-1.741-1.576l-.66-6.6a.75.75 0 1 1 1.492-.149ZM6.5 1.75V3h3V1.75a.25.25 0 0 0-.25-.25h-2.5a.25.25 0 0 0-.25.25Z"/>'
    + '</svg>';

  function addFigureRow(rel, fullPath) {
    if (!figuresEl) { return; }
    var row = document.createElement('div');
    row.className = 'post-figure';
    row.setAttribute('data-rel', rel);
    row.setAttribute('data-path', fullPath);
    var pathEl = document.createElement('span');
    pathEl.className = 'post-figure__path';
    pathEl.textContent = fullPath;
    pathEl.title = fullPath;
    var del = document.createElement('button');
    del.type = 'button';
    del.className = 'post-figure__delete';
    del.setAttribute('aria-label', 'Delete figure');
    del.title = 'Delete figure';
    del.innerHTML = TRASH_SVG;
    del.addEventListener('click', function () { deleteFigure(row, del); });
    row.appendChild(pathEl);
    row.appendChild(del);
    figuresEl.appendChild(row);
    updateFiguresCollapse();
  }

  function loadFigures() {
    var token = getToken();
    var dir = editingDir();
    if (!token || !repo || !dir) { return; }
    ghApi('GET', '/repos/' + repo + '/contents/_post/' + encodeURIComponent(dir) + '/figures', token)
      .then(function (res) {
        if (res.status === 404) { return []; }
        if (!res.ok) { throw new Error('GitHub API error (' + res.status + ').'); }
        return res.json();
      })
      .then(function (files) {
        files.forEach(function (f) {
          if (f.type === 'file') { addFigureRow('figures/' + f.name, f.path); }
        });
      })
      .catch(function () { /* figure listing is best-effort */ });
  }

  function insertAtCursor(ta, text) {
    if (!ta) { return; }
    var s = ta.selectionStart != null ? ta.selectionStart : ta.value.length;
    var e = ta.selectionEnd != null ? ta.selectionEnd : s;
    ta.value = ta.value.slice(0, s) + text + ta.value.slice(e);
    ta.selectionStart = ta.selectionEnd = s + text.length;
    ta.focus();
  }

  function setUploadBusy(busy) {
    if (figUploadBtn) {
      figUploadBtn.disabled = busy;
      figUploadBtn.textContent = busy ? 'Uploading…' : 'Upload';
    }
  }

  function uploadFigure(file) {
    var token = getToken();
    if (!token) {
      window.alert('Please sign in first (Admin Login on the left).');
      return;
    }
    if (!/^image\//.test(file.type)) {
      window.alert('Please choose an image file.');
      return;
    }
    if (file.size > MAX_IMG_BYTES) {
      window.alert('Image is too large (max 5 MB).');
      return;
    }
    var now = new Date();
    var stem = file.name.replace(/\.[a-z0-9]+$/i, '');
    var extM = file.name.match(/\.([a-z0-9]+)$/i);
    var ext = extM ? extM[1].toLowerCase() : 'png';
    var name = pad2(now.getHours()) + pad2(now.getMinutes()) + pad2(now.getSeconds()) + '-' + slugify(stem) + '.' + ext;
    var rel = 'figures/' + name;

    // Existing card: upload straight into its figures/ folder. New card: the
    // final directory name is only fixed at save time, so park the image in a
    // temporary directory until then
    var path;
    if (editing) {
      path = '_post/' + editingDir() + '/' + rel;
    } else {
      if (!tempDir) {
        var t = document.getElementById('post-new-title').value.trim();
        tempDir = '_post/tmp_figures_' + fmtDate(now) + '-' + pad2(now.getHours()) + '-' + pad2(now.getMinutes()) + '-' + slugify(t || 'card');
      }
      path = tempDir + '/' + name;
    }

    setUploadBusy(true);
    var reader = new FileReader();
    reader.onload = function () {
      var dataUrl = reader.result;
      ghApi('PUT', '/repos/' + repo + '/contents/' + encodeURI(path), token, {
        message: 'Add figure: ' + name,
        content: dataUrl.slice(dataUrl.indexOf(',') + 1)
      })
        .then(function (res) {
          checkResponse(res);
          return res.json();
        })
        .then(function (data) {
          var sha = data && data.content && data.content.sha;
          if (!editing && sha) { tempFigures.push({ name: name, sha: sha }); }
          figureData[rel] = dataUrl;
          addFigureRow(rel, path);
          insertAtCursor(bodyInput, '![](' + rel + ')');
          // Place the cursor inside the brackets so the caption (alt) can be
          // typed right away
          bodyInput.selectionStart = bodyInput.selectionEnd = bodyInput.selectionStart - rel.length - 3;
          if (previewOpen) { renderPreview(); }
          refreshHeatmap();
        })
        .catch(function (e) {
          window.alert(e.message || 'Upload failed — please retry.');
        })
        .then(function () { setUploadBusy(false); });
    };
    reader.onerror = function () {
      window.alert('Could not read the file.');
      setUploadBusy(false);
    };
    reader.readAsDataURL(file);
  }

  function deleteFigure(row, btn) {
    var rel = row.getAttribute('data-rel');
    var path = row.getAttribute('data-path');
    var token = getToken();
    if (!token) {
      window.alert('Please sign in first (Admin Login on the left).');
      return;
    }
    if (!window.confirm('Delete ' + path + '?\nThe image reference in the content is not removed automatically.')) {
      return;
    }
    btn.disabled = true;
    var apiPath = '/repos/' + repo + '/contents/' + encodeURI(path);
    ghApi('GET', apiPath, token)
      .then(function (res) {
        if (res.status === 404) { return null; }
        if (!res.ok) { throw new Error('GitHub API error (' + res.status + ').'); }
        return res.json();
      })
      .then(function (data) {
        if (!data) { return; }
        return ghApi('DELETE', apiPath, token, {
          message: 'Delete figure: ' + rel,
          sha: data.sha
        }).then(checkResponse);
      })
      .then(function () {
        delete figureData[rel];
        tempFigures = tempFigures.filter(function (f) { return ('figures/' + f.name) !== rel; });
        if (row.parentNode) { row.parentNode.removeChild(row); }
        updateFiguresCollapse();
        if (previewOpen) { renderPreview(); }
        refreshHeatmap();
      })
      .catch(function (e) {
        window.alert(e.message || 'Network error — please retry.');
        btn.disabled = false;
      });
  }

  // Move the session's temp uploads into the saved card's figures/ folder
  function moveTempFigures(dir, token) {
    if (!tempDir || !tempFigures.length) { return Promise.resolve(); }
    var fromDir = tempDir;
    var moves = tempFigures.map(function (f) {
      var cached = figureData['figures/' + f.name];
      var contentP = cached
        ? Promise.resolve(cached.slice(cached.indexOf(',') + 1))
        : ghApi('GET', '/repos/' + repo + '/contents/' + encodeURI(fromDir + '/' + f.name), token)
            .then(function (res) {
              if (!res.ok) { throw new Error('GitHub API error (' + res.status + ').'); }
              return res.json();
            })
            .then(function (data) { return data.content.replace(/\s/g, ''); });
      return contentP
        .then(function (b64) {
          return ghApi('PUT', '/repos/' + repo + '/contents/' + encodeURI('_post/' + dir + '/figures/' + f.name), token, {
            message: 'Add figure: ' + f.name,
            content: b64
          }).then(checkResponse);
        })
        .then(function () {
          return ghApi('DELETE', '/repos/' + repo + '/contents/' + encodeURI(fromDir + '/' + f.name), token, {
            message: 'Remove temp figure: ' + f.name,
            sha: f.sha
          }).then(checkResponse);
        })
        .then(function () {
          tempFigures = tempFigures.filter(function (x) { return x.name !== f.name; });
        });
    });
    return Promise.all(moves).then(function () {
      tempDir = null;
      tempFigures = [];
    });
  }

  // Move every figure of a card to a renamed directory
  function moveCardFigures(oldDir, newDir, token) {
    var apiBase = '/repos/' + repo + '/contents/';
    return ghApi('GET', apiBase + encodeURI('_post/' + oldDir + '/figures'), token)
      .then(function (res) {
        if (res.status === 404) { return []; }
        if (!res.ok) { throw new Error('GitHub API error (' + res.status + ').'); }
        return res.json();
      })
      .then(function (files) {
        var chain = Promise.resolve();
        files.forEach(function (f) {
          chain = chain.then(function () {
            return ghApi('GET', apiBase + encodeURI(f.path), token)
              .then(function (res) {
                if (!res.ok) { throw new Error('GitHub API error (' + res.status + ').'); }
                return res.json();
              })
              .then(function (data) {
                return ghApi('PUT', apiBase + encodeURI('_post/' + newDir + '/figures/' + f.name), token, {
                  message: 'Move figure: ' + f.name,
                  content: data.content.replace(/\s/g, '')
                }).then(checkResponse);
              })
              .then(function () {
                return ghApi('DELETE', apiBase + encodeURI(f.path), token, {
                  message: 'Remove old figure: ' + f.name,
                  sha: f.sha
                }).then(checkResponse);
              });
          });
        });
        return chain;
      });
  }

  // Best-effort cleanup when the editor is closed without saving
  function cleanupTempFigures() {
    if (!tempDir || !tempFigures.length) { return; }
    var token = getToken();
    var fromDir = tempDir;
    var files = tempFigures;
    tempDir = null;
    tempFigures = [];
    if (!token) { return; }
    files.forEach(function (f) {
      ghApi('DELETE', '/repos/' + repo + '/contents/' + encodeURI(fromDir + '/' + f.name), token, {
        message: 'Delete temp figure: ' + f.name,
        sha: f.sha
      }).then(function () { /* best effort */ }, function () { /* best effort */ });
    });
  }

  function closeEditor() {
    cleanupTempFigures();
    clearEditorFields();
    closeModal(editorModal);
  }

  if (figUploadBtn && figInput) {
    figUploadBtn.addEventListener('click', function () {
      if (!getToken()) {
        window.alert('Please sign in first (Admin Login on the left).');
        return;
      }
      figInput.click();
    });
    figInput.addEventListener('change', function () {
      var file = figInput.files && figInput.files[0];
      figInput.value = '';
      if (file) { uploadFigure(file); }
    });
  }

  if (fab) {
    fab.addEventListener('click', function () {
      if (!isAdmin()) {
        if (loginError) { loginError.hidden = true; }
        openModal(loginModal);
        if (loginTokenInput) { loginTokenInput.focus(); }
        return;
      }
      openEditor();
    });
  }

  function pad2(n) { return (n < 10 ? '0' : '') + n; }

  function fmtDate(d) {
    return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate());
  }

  function fmtUpdated(d) {
    var off = -d.getTimezoneOffset();
    var sign = off >= 0 ? '+' : '-';
    var abs = Math.abs(off);
    return fmtDate(d) + ' ' + pad2(d.getHours()) + ':' + pad2(d.getMinutes()) + ':' + pad2(d.getSeconds())
      + ' ' + sign + pad2(Math.floor(abs / 60)) + pad2(abs % 60);
  }

  function slugify(s) {
    var slug = s.toLowerCase().trim().replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '');
    if (slug.length > 50) { slug = slug.slice(0, 50).replace(/-+$/g, ''); }
    return slug || 'card';
  }

  function yamlQuote(s) {
    return '"' + s.replace(/\\/g, '\\\\').replace(/"/g, '\\"') + '"';
  }

  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function b64encode(str) {
    return btoa(unescape(encodeURIComponent(str)));
  }

  // Minimal markdown preview for cards inserted right after add/edit:
  // fenced code blocks and inline code are rendered, everything else stays
  // plain text. The full kramdown/rouge rendering replaces this once
  // GitHub Pages rebuilds the site.
  function renderBodyPreview(text) {
    var out = [];
    var buf = [];
    var inCode = false;
    function flushText() {
      if (!buf.length) { return; }
      out.push(escapeHtml(buf.join('\n'))
        .replace(/`([^`\n]+)`/g, '<code>$1</code>')
        .replace(/\n/g, '<br>'));
      buf = [];
    }
    function flushCode() {
      out.push('<pre class="post-preview-code"><code>' + escapeHtml(buf.join('\n')) + '</code></pre>');
      buf = [];
    }
    text.split('\n').forEach(function (line) {
      if (/^```/.test(line)) {
        if (inCode) { flushCode(); inCode = false; }
        else { flushText(); inCode = true; }
      } else {
        buf.push(line);
      }
    });
    if (inCode) { flushCode(); } else { flushText(); }
    return out.join('');
  }

  /* Keep $...$ math intact through the markdown parser (marked would
     otherwise treat characters like _ as emphasis and break the formula);
     KaTeX renders it afterwards. Only $...$ is supported — $$ and \[ \]
     are mangled by kramdown when the site is built */
  function protectMath(text) {
    var store = [];
    var out = text.replace(/\$[^$\n]+?\$/g, function (m) {
      store.push(m);
      return 'xMATHGUARDx' + (store.length - 1) + 'x';
    });
    return { text: out, store: store };
  }

  function restoreMath(html, store) {
    return html.replace(/xMATHGUARDx(\d+)x/g, function (m, i) {
      return escapeHtml(store[+i]);
    });
  }

  // KaTeX (vendored locally) renders math synchronously; the post area is
  // marked tex2jax_ignore so the site-wide MathJax leaves it to KaTeX
  function typesetMath(el) {
    if (el && window.renderMathInElement) {
      renderMathInElement(el, {
        delimiters: [{ left: '$', right: '$', display: false }],
        throwOnError: false
      });
    }
  }

  // Full markdown rendering (used by the editor live preview and the instant
  // card preview) when the bundled marked.js is available; the mini renderer
  // above is the offline fallback
  var mdRender = (typeof marked !== 'undefined' && marked.parse)
    ? function (text) {
        var p = protectMath(text);
        return restoreMath(marked.parse(p.text, { gfm: true, breaks: false }), p.store);
      }
    : renderBodyPreview;

  function parseTagsInput(raw) {
    var out = [];
    raw.split(',').forEach(function (t) {
      t = t.trim().replace(/^#/, '');
      if (t && out.indexOf(t) === -1) { out.push(t); }
    });
    return out;
  }

  // Tags come only from the Tags field of the editor modal
  function tagKeys(tags) {
    var keys = [];
    var disp = {};
    tags.forEach(function (t) {
      var k = t.toLowerCase();
      if (keys.indexOf(k) === -1) { keys.push(k); disp[k] = t; }
    });
    return { keys: keys, disp: disp };
  }

  // Sidebar stats / tag counts (updated live on add/delete; the persistent
  // state refreshes when GitHub Pages rebuilds)
  function refreshStats() {
    var nums = root.querySelectorAll('.post-stat__num');
    if (nums[0]) { nums[0].textContent = cards.length; }
    if (nums[1]) { nums[1].textContent = tagButtons.length; }
  }

  function addTagButton(key, display, count) {
    var b = document.createElement('button');
    b.type = 'button';
    b.className = 'post-tag';
    b.setAttribute('data-tag', key);
    b.innerHTML = '<span class="post-tag__hash">#</span><span class="post-tag__name"></span><span class="post-tag__count"></span>';
    b.querySelector('.post-tag__name').textContent = display;
    b.querySelector('.post-tag__count').textContent = count;
    bindTagButton(b);
    var list = document.getElementById('post-tag-list');
    var inserted = false;
    Array.prototype.forEach.call(list.children, function (other) {
      if (inserted) { return; }
      var nameEl = other.querySelector('.post-tag__name');
      if (nameEl && nameEl.textContent.toLowerCase() > display.toLowerCase()) {
        list.insertBefore(b, other);
        inserted = true;
      }
    });
    if (!inserted) { list.appendChild(b); }
    tagButtons.push(b);
    displays[key] = display;
  }

  function adjustTagCounts(keys, delta, disp) {
    keys.forEach(function (k) {
      var btn = null;
      tagButtons.forEach(function (b) {
        if (b.getAttribute('data-tag') === k) { btn = b; }
      });
      if (btn) {
        var countEl = btn.querySelector('.post-tag__count');
        var n = (parseInt(countEl.textContent, 10) || 0) + delta;
        if (n <= 0) {
          btn.parentNode.removeChild(btn);
          tagButtons.splice(tagButtons.indexOf(btn), 1);
          delete displays[k];
          if (currentTag === k) {
            currentTag = null;
            applyFilters();
          }
        } else {
          countEl.textContent = n;
        }
      } else if (delta > 0) {
        addTagButton(k, (disp && disp[k]) || k, delta);
      }
    });
    refreshStats();
  }

  // Prepend the new card to the feed right away (full markdown rendering
  // happens once GitHub Pages rebuilds)
  function prependCard(opts) {
    var tk = tagKeys(opts.tags);
    var keys = tk.keys;
    var disp = tk.disp;

    var chipsHtml = keys.map(function (k) {
      return '<button type="button" class="post-chip" data-tag="' + escapeHtml(k) + '">#' + escapeHtml(disp[k]) + '</button>';
    }).join('');

    var article = document.createElement('article');
    article.className = 'post-card is-collapsed';
    article.setAttribute('data-tags', keys.join('||'));
    article.setAttribute('data-dir', opts.dir || '');
    article.innerHTML =
      '<header class="post-card__header" role="button" tabindex="0" aria-expanded="false">'
      + '<svg class="post-card__chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M6 3.5 10.5 8 6 12.5"/></svg>'
      + '<div class="post-card__head-main">'
      + '<div class="post-card__titlerow">'
      + '<span class="post-card__title">' + escapeHtml(opts.title) + '</span>'
      + '<span class="post-card__time" title="Last updated">' + escapeHtml(opts.timeText) + '</span>'
      + '<span class="post-card__menu">'
      + '<button type="button" class="post-card__kebab" aria-label="Card actions" aria-haspopup="true" aria-expanded="false">'
      + '<svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true"><circle cx="8" cy="3" r="1.6"/><circle cx="8" cy="8" r="1.6"/><circle cx="8" cy="13" r="1.6"/></svg>'
      + '</button>'
      + '<span class="post-card__dropdown" hidden>'
      + '<button type="button" class="post-card__edit" data-path="' + escapeHtml(opts.path) + '">Edit</button>'
      + '<button type="button" class="post-card__copylink">Copy link</button>'
      + '<button type="button" class="post-card__delete" data-path="' + escapeHtml(opts.path) + '">Delete</button>'
      + '</span>'
      + '</span>'
      + '</div>'
      + (chipsHtml ? '<div class="post-card__tags">' + chipsHtml + '</div>' : '')
      + '</div></header>'
      + '<div class="post-card__body">' + mdRender(opts.body) + '</div>';

    cardsEl.insertBefore(article, cardsEl.firstChild);
    var newBodyEl = article.querySelector('.post-card__body');
    fixImageScale(newBodyEl);
    layoutImages(newBodyEl);
    rewriteFigures(newBodyEl, opts.dir);
    typesetMath(newBodyEl);
    cards.push(article);
    cardTags.push(keys);
    cardText.push((opts.title + ' ' + keys.join(' ') + ' ' + opts.body).toLowerCase());
    applyFilters();
    article.scrollIntoView();
    return { keys: keys, disp: disp };
  }

  function removeCard(card) {
    var i = cards.indexOf(card);
    var keys = [];
    if (i !== -1) {
      keys = cardTags[i];
      cards.splice(i, 1);
      cardTags.splice(i, 1);
      cardText.splice(i, 1);
    }
    if (card.parentNode) { card.parentNode.removeChild(card); }
    adjustTagCounts(keys, -1, null);
    applyFilters();
  }

  // Reflect an edited card in the feed right away (full markdown rendering
  // happens once GitHub Pages rebuilds); the card moves to the top because
  // the feed is sorted by updated time
  function updateCard(card, opts) {
    var tk = tagKeys(opts.tags);
    var keys = tk.keys;
    var i = cards.indexOf(card);
    var oldKeys = i !== -1 ? cardTags[i] : [];

    card.setAttribute('data-tags', keys.join('||'));
    if (opts.dir) {
      card.setAttribute('data-dir', opts.dir);
    }
    if (opts.path) {
      Array.prototype.forEach.call(card.querySelectorAll('[data-path]'), function (el) {
        el.setAttribute('data-path', opts.path);
      });
    }
    var titleEl = card.querySelector('.post-card__title');
    if (titleEl) { titleEl.textContent = opts.title; }
    var timeEl = card.querySelector('.post-card__time');
    if (timeEl) { timeEl.textContent = opts.timeText; }

    var chipsHtml = keys.map(function (k) {
      return '<button type="button" class="post-chip" data-tag="' + escapeHtml(k) + '">#' + escapeHtml(tk.disp[k]) + '</button>';
    }).join('');
    var tagsEl = card.querySelector('.post-card__tags');
    if (chipsHtml) {
      if (tagsEl) {
        tagsEl.innerHTML = chipsHtml;
      } else {
        var headMain = card.querySelector('.post-card__head-main');
        if (headMain) {
          tagsEl = document.createElement('div');
          tagsEl.className = 'post-card__tags';
          tagsEl.innerHTML = chipsHtml;
          headMain.appendChild(tagsEl);
        }
      }
    } else if (tagsEl) {
      tagsEl.parentNode.removeChild(tagsEl);
    }

    var bodyEl = card.querySelector('.post-card__body');
    if (bodyEl) {
      bodyEl.innerHTML = mdRender(opts.body);
      fixImageScale(bodyEl);
      layoutImages(bodyEl);
      rewriteFigures(bodyEl, opts.dir);
      typesetMath(bodyEl);
    }

    if (i !== -1) {
      cardTags[i] = keys;
      cardText[i] = (opts.title + ' ' + keys.join(' ') + ' ' + opts.body).toLowerCase();
    }
    adjustTagCounts(oldKeys, -1, null);
    adjustTagCounts(keys, 1, tk.disp);
    if (card.parentNode === cardsEl && cardsEl.firstChild !== card) {
      cardsEl.insertBefore(card, cardsEl.firstChild);
    }
    applyFilters();
    card.scrollIntoView();
  }

  function checkResponse(res) {
    if (res.status === 200 || res.status === 201) { return; }
    if (res.status === 401 || res.status === 403) {
      setAdmin(null);
      throw new Error('GitHub rejected the saved token — please sign in again via Admin Login.');
    }
    return res.json().then(function (d) {
      throw new Error('GitHub API error (' + res.status + '): ' + (d && d.message ? d.message : res.statusText));
    });
  }

  var addBtn = document.getElementById('post-add-submit');
  if (addBtn) {
    addBtn.addEventListener('click', function () {
      var title = document.getElementById('post-new-title').value.trim();
      var tagsInput = document.getElementById('post-new-tags').value;
      var body = document.getElementById('post-new-body').value.trim();
      var err = document.getElementById('post-editor-error');

      if (!title || !body) {
        err.textContent = 'Title and content are required.';
        err.hidden = false;
        return;
      }
      if (!repo) {
        err.textContent = 'Missing site.repository in _config.yml.';
        err.hidden = false;
        return;
      }
      var token = getToken();
      if (!token) {
        err.textContent = 'Please sign in first (Admin Login on the left).';
        err.hidden = false;
        return;
      }
      err.hidden = true;
      addBtn.disabled = true;
      addBtn.textContent = editing ? 'Saving…' : 'Adding…';

      var now = new Date();
      var fmTags = parseTagsInput(tagsInput);
      var lines = ['---', 'title: ' + yamlQuote(title)];
      if (fmTags.length) { lines.push('tags: [' + fmTags.map(yamlQuote).join(', ') + ']'); }
      lines.push('updated: ' + yamlQuote(fmtUpdated(now)));
      lines.push('---', '', body, '');
      var timeText = fmtDate(now) + ' ' + pad2(now.getHours()) + ':' + pad2(now.getMinutes());

      var req;
      // Saving a title change renames the card directory: the creation
      // timestamp prefix is kept, only the slug follows the new title
      var oldDir = editing ? editingDir() : null;
      var renamed = false;
      var dir;
      if (editing) {
        dir = oldDir;
        var slug = slugify(title);
        if (/^\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-/.test(oldDir) && oldDir.slice(17) !== slug) {
          dir = oldDir.slice(0, 17) + slug;
          renamed = true;
        }
      } else {
        dir = fmtDate(now) + '-' + pad2(now.getHours()) + '-' + pad2(now.getMinutes()) + '-' + slugify(title);
      }
      var cardPath = '_post/' + dir + '/card.md';
      var putBody = {
        message: (editing ? 'Update post card: ' : 'Add post card: ') + title,
        content: b64encode(lines.join('\n'))
      };
      if (editing && !renamed) { putBody.sha = editing.sha; }
      req = ghApi('PUT', '/repos/' + repo + '/contents/' + encodeURI(cardPath), token, putBody);

      req
        .then(checkResponse)
        .then(function () {
          if (!editing) { return moveTempFigures(dir, token); }
          if (renamed) {
            return moveCardFigures(oldDir, dir, token).then(function () {
              return ghApi('DELETE', '/repos/' + repo + '/contents/' + encodeURI(editing.path), token, {
                message: 'Remove old card: ' + title,
                sha: editing.sha
              }).then(checkResponse);
            });
          }
        })
        .then(function () {
          closeEditor();
          refreshHeatmap();
          if (editing) {
            updateCard(editing.card, { title: title, tags: fmTags, body: body, timeText: timeText, dir: dir, path: cardPath });
            editing = null;
          } else {
            var r = prependCard({
              title: title,
              tags: fmTags,
              body: body,
              path: cardPath,
              dir: dir,
              timeText: timeText
            });
            adjustTagCounts(r.keys, 1, r.disp);
            clearEditorFields();
          }
        })
        .catch(function (e) {
          err.textContent = e.message || 'Network error — please retry.';
          err.hidden = false;
        })
        .then(function () {
          addBtn.disabled = false;
          addBtn.textContent = editing ? 'Save' : 'Add card';
        });
    });
  }

  function handleDelete(delBtn, card) {
    var path = delBtn.getAttribute('data-path');
    if (!path || !card) { return; }
    var titleEl = card.querySelector('.post-card__title');
    var title = titleEl ? titleEl.textContent : path;
    var token = getToken();
    if (!token) {
      window.alert('Please sign in first (Admin Login on the left).');
      return;
    }
    var segs = path.split('/');
    var isDirCard = segs.length > 2;
    if (!window.confirm('Delete "' + title + '"?\nThis removes ' + (isDirCard ? 'the whole _post/' + segs[1] + ' directory (card + figures)' : path) + ' from the repo; the site rebuilds in about a minute.')) {
      return;
    }
    delBtn.disabled = true;
    delBtn.textContent = 'Deleting…';

    var apiBase = '/repos/' + repo + '/contents/';

    // Directory cards: delete every figure first (the listing already carries
    // each file's sha); the directory disappears once it is empty
    var deleteFigures = isDirCard
      ? ghApi('GET', apiBase + encodeURI('_post/' + segs[1] + '/figures'), token)
          .then(function (res) {
            if (res.status === 404) { return []; }
            if (!res.ok) { throw new Error('GitHub API error (' + res.status + ').'); }
            return res.json();
          })
          .then(function (files) {
            return Promise.all(files.map(function (f) {
              return ghApi('DELETE', apiBase + encodeURI(f.path), token, {
                message: 'Delete figure: ' + f.name,
                sha: f.sha
              }).then(checkResponse);
            }));
          })
      : Promise.resolve();

    deleteFigures
      .then(function () {
        return ghApi('GET', apiBase + encodeURI(path), token);
      })
      .then(function (res) {
        if (res.status === 404) { return null; }
        if (!res.ok) { throw new Error('GitHub API error (' + res.status + ').'); }
        return res.json();
      })
      .then(function (data) {
        if (!data) { return; } // already gone remotely; just remove locally
        return ghApi('DELETE', apiBase + encodeURI(path), token, {
          message: 'Delete post card: ' + title,
          sha: data.sha
        }).then(checkResponse);
      })
      .then(function () {
        removeCard(card);
        refreshHeatmap();
      })
      .catch(function (e) {
        window.alert(e.message || 'Network error — please retry.');
        delBtn.disabled = false;
        delBtn.textContent = 'Delete';
      });
  }

  loadHeatmap();
})();
