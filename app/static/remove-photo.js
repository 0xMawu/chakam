// "Remove this photo" on the results pages. thumbUrl is /find/photo/{token}.
function askToRemovePhoto(thumbUrl, button, onDone) {
  if (!window.confirm("Hide this photo from everyone? The organiser will be asked to remove it for good.")) return;
  var label = button.textContent;
  button.disabled = true;
  button.textContent = 'Removing\u2026';
  fetch(thumbUrl + '/remove', { method: 'POST' })
    .then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok) throw new Error(data.error || "That didn't work. Please try again.");
        onDone();
      });
    })
    .catch(function (err) {
      window.alert(err instanceof TypeError ? "Couldn't reach the server. Check your connection and try again." : err.message);
    })
    .finally(function () {
      button.disabled = false;
      button.textContent = label;
    });
}
