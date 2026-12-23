// Fills each form's region list from its country. The list of places is only
// downloaded when it's needed.
(function () {
  var places = null;
  function load() {
    places = places || fetch('/static/places.json').then(function (r) { return r.json(); });
    return places;
  }

  document.querySelectorAll('[data-country]').forEach(function (country) {
    var form = country.form;
    var region = form.querySelector('[data-region]');
    var field = form.querySelector('[data-region-field]');

    function fill(selected) {
      load().then(function (all) {
        var names = (all[country.value] || { regions: [] }).regions;
        region.textContent = '';
        region.add(new Option(region.dataset.first, ''));
        names.forEach(function (name) { region.add(new Option(name, name, false, name === selected)); });
        field.hidden = names.length === 0;
      }).catch(function () { places = null; });
    }

    country.addEventListener('change', function () { fill(''); });
    // The edit forms start with only the saved region in their list.
    if (region.dataset.value !== undefined) fill(region.dataset.value);
  });
})();
