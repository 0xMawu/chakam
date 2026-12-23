// Saving photos on iPhone and iPad. Safari puts every download in the Files
// app, so there the buttons open Apple's share menu instead, whose "Save
// Image" puts the photo in Photos. Other devices get ordinary photo files.
var photoSaver = (function () {
  var BATCH = 10;  // photos handed to the share menu at once
  var isApple = /iPhone|iPad|iPod/.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  var canShare = isApple && (function () {
    try {
      return navigator.canShare({ files: [new File(['x'], 'x.jpg', { type: 'image/jpeg' })] });
    } catch (e) { return false; }
  })();
  var HOLD = 'Open the photo, press and hold it, then choose \u201cSave to Photos\u201d.';

  var toast, hideTimer;
  function say(message, stay) {
    if (!toast) {
      toast = document.createElement('div');
      toast.className = 'toast';
      toast.setAttribute('role', 'status');
      document.body.appendChild(toast);
    }
    clearTimeout(hideTimer);
    toast.textContent = message;
    toast.hidden = !message;
    if (message && !stay) hideTimer = setTimeout(function () { toast.hidden = true; }, 6000);
  }

  // Tries again twice, because a busy server can turn a photo away.
  function getPhoto(link, triesLeft) {
    if (triesLeft === undefined) triesLeft = 2;
    return fetch(link.href).then(function (res) {
      if (!res.ok) throw new Error('not available');
      return res.blob();
    }).then(function (blob) {
      return new File([blob], link.name, { type: 'image/jpeg' });
    }).catch(function (e) {
      if (!triesLeft) throw e;
      return new Promise(function (done) { setTimeout(done, 1500); }).then(function () {
        return getPhoto(link, triesLeft - 1);
      });
    });
  }

  // Calls onRefused(reason) if the menu didn't open or was closed. Nothing
  // waits for it to finish, because some iOS versions never say so. Only the
  // files are passed: any text would hide "Save Image".
  function share(files, onRefused) {
    try {
      navigator.share({ files: files }).catch(function (e) { onRefused(e.name); });
    } catch (e) { onRefused(e.name); }
  }

  // The last photo fetched, for when iOS wants a second tap because
  // fetching it took too long.
  var ready = null;
  var busy = false;

  // For a click on a download link. The link's own address and name are used.
  function saveOne(event, link) {
    if (!isApple) return;
    event.preventDefault();
    if (!canShare) { say(HOLD); return; }
    if (busy) return;
    var href = link.href;

    function open(file) {
      say('Choose \u201cSave Image\u201d to put it in Photos.');
      share([file], function (reason) {
        if (reason === 'AbortError') { say(''); return; }
        if (reason === 'NotAllowedError') { say('The photo is ready. Tap again to save it.', true); return; }
        say(HOLD);
      });
    }
    if (ready && ready.href === href) { open(ready.file); return; }
    busy = true;
    say('Getting the photo\u2026', true);
    getPhoto({ href: href, name: link.download || 'photo.jpg' }).then(function (file) {
      ready = { href: href, file: file };
      busy = false;
      open(file);
    }).catch(function () {
      busy = false;
      say("Couldn't get the photo. Check your connection and try again.");
    });
  }

  function saveFile(file) {
    var a = document.createElement('a');
    a.href = URL.createObjectURL(file);
    a.download = file.name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 60000);
  }

  // Computers and Android: each photo is saved as its own file, one by one.
  function saveSeparately(links, button) {
    var saved = 0, missing = 0;
    button._saving = true;
    links.reduce(function (before, link, i) {
      return before.then(function () {
        say('Saving photo ' + (i + 1) + ' of ' + links.length + '\u2026 If your browser asks, allow several downloads.', true);
        return getPhoto(link).then(function (file) { saveFile(file); saved++; }, function () { missing++; });
      });
    }, Promise.resolve()).then(function () {
      button._saving = false;
      if (!saved) say("Couldn't get your photos. Check your connection and try again.");
      else if (missing) say(missing + ' of ' + links.length + " photos couldn't be saved. Try again in a moment.");
      else say(saved === 1 ? 'Your photo is in your downloads.' : 'Your ' + saved + ' photos are in your downloads.');
    });
  }

  // For "Download all". links: [{href, name}]. Returns false where the ZIP
  // should be sent instead.
  function saveAll(links, button) {
    if (button._saving) return true;
    if (!isApple) { saveSeparately(links, button); return true; }
    if (!canShare) return false;
    var state = button._photos || (button._photos = { next: 0, files: null, label: button.innerHTML });
    var end = Math.min(state.next + BATCH, links.length);

    function label(text) { button.textContent = text; }
    function restart() { button.innerHTML = state.label; button._photos = null; }

    function open() {
      var files = state.files, from = state.next;
      say('Choose \u201cSave ' + (files.length === 1 ? 'Image' : files.length + ' Images') + '\u201d to put them in Photos.');
      state.files = null;
      state.next = end;
      if (end < links.length) label('Save photos ' + (end + 1) + ' to ' + Math.min(end + BATCH, links.length) + ' of ' + links.length);
      else restart();
      share(files, function (reason) {
        // Not saved, so the button goes back to these photos.
        state.files = files;
        state.next = from;
        button._photos = state;
        label(links.length > BATCH ? 'Save photos ' + (from + 1) + ' to ' + end + ' of ' + links.length : 'Save to Photos');
        if (reason === 'AbortError') say('');
        else if (reason === 'NotAllowedError') say('Your photos are ready. Tap the button again to save them.', true);
        else say(HOLD);
      });
    }
    if (state.files) { open(); return true; }

    button._saving = true;
    var waiting = links.slice(state.next, end), total = waiting.length, got = [], missing = 0;
    function progress() { say('Getting photo ' + Math.min(got.length + missing + 1, total) + ' of ' + total + '\u2026', true); }
    progress();
    // One at a time, which is gentler on a phone's memory and connection.
    waiting.reduce(function (before, link) {
      return before.then(function () {
        return getPhoto(link).then(function (file) { got.push(file); }, function () { missing++; }).then(progress);
      });
    }, Promise.resolve()).then(function () {
      button._saving = false;
      if (!got.length) { say("Couldn't get your photos. Check your connection and try again."); return; }
      state.files = got;
      open();
    });
    return true;
  }

  // Say what the buttons do on this device.
  if (canShare) {
    document.querySelectorAll('[data-save-label]').forEach(function (el) { el.textContent = el.dataset.saveLabel; });
  }
  return { saveOne: saveOne, saveAll: saveAll, toPhotos: canShare };
})();
