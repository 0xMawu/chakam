// Loads the photos on the results pages a few at a time, as they come into
// view. Asking for all of them at once can overload the server. A photo that
// fails is tried again, then offers "Tap to try again".
var photoLoader = (function () {
  var AT_ONCE = 4;
  var WAITS = [1500, 4000];  // pauses before the second and third tries
  var waiting = [], loading = 0;

  function withTry(src, n) {
    return n ? src + (src.indexOf('?') < 0 ? '?' : '&') + 'try=' + Date.now() : src;
  }

  function next() {
    while (loading < AT_ONCE && waiting.length) load(waiting.shift());
  }

  function load(job) {
    loading++;
    function finished() {
      loading--;
      job.img.onload = job.img.onerror = null;
      next();
    }
    job.img.onload = finished;
    job.img.onerror = function () {
      finished();
      job.img.removeAttribute('src');
      if (job.tries < WAITS.length) {
        setTimeout(function () { waiting.push(job); next(); }, WAITS[job.tries++]);
      } else {
        job.tries = 0;
        failed(job);
      }
    };
    job.img.src = withTry(job.src, job.tries || job.again);
  }

  function failed(job) {
    var note = document.createElement('span');
    note.className = 'photo-retry';
    note.textContent = "Couldn't load. Tap to try again.";
    note.addEventListener('click', function (e) {
      e.preventDefault();
      e.stopPropagation();
      note.remove();
      job.again = true;
      waiting.push(job);
      next();
    });
    job.tile.appendChild(note);
  }

  var watcher = 'IntersectionObserver' in window && new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (!entry.isIntersecting) return;
      watcher.unobserve(entry.target);
      waiting.push(entry.target._photoJob);
    });
    next();
  }, { rootMargin: '400px' });

  // A photo in the grid. tile is the button or link around it.
  function add(img, src, tile) {
    var job = { img: img, src: src, tile: tile, tries: 0 };
    tile.classList.add('photo-tile');
    if (watcher) { tile._photoJob = job; watcher.observe(tile); }
    else { waiting.push(job); next(); }
  }

  // The opened photo, which doesn't wait behind the grid.
  function show(img, src) {
    var tries = 0;
    img._showing = src;
    img.onerror = function () {
      if (img._showing !== src || tries >= WAITS.length) return;
      setTimeout(function () { if (img._showing === src) img.src = withTry(src, 1); }, WAITS[tries++]);
    };
    img.src = src;
  }

  return { add: add, show: show };
})();
