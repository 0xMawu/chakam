/*
 * Light/dark theme toggle. The saved choice is applied before first paint by
 * the tiny inline script in each page's <head>; this file only wires up the
 * toggle button(s) ([data-theme-toggle]) and remembers the choice.
 */
(function () {
  var root = document.documentElement;
  var buttons = document.querySelectorAll('[data-theme-toggle]');

  function sync() {
    var dark = root.classList.contains('dark');
    buttons.forEach(function (btn) {
      btn.setAttribute('aria-pressed', dark ? 'true' : 'false');
      btn.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
    });
  }

  buttons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var next = !root.classList.contains('dark');
      root.classList.toggle('dark', next);
      try { localStorage.setItem('chakam-theme', next ? 'dark' : 'light'); } catch (e) { /* ignore */ }
      sync();
    });
  });

  sync();
})();
