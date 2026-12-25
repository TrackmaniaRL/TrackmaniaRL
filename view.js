// Only explicit choices change the URL. Playback and scrolling leave shared links intact.
const viewState = (() => {
  function read(key, values, fallback = values[0]) {
    const raw = new URLSearchParams(location.search).get(key);
    return values.find(v => String(v) === raw) ?? fallback;
  }
  function save(hash, values) {
    const url = new URL(location.href);
    for (const [key, value] of Object.entries(values)) {
      if (value == null) url.searchParams.delete(key);
      else url.searchParams.set(key, value);
    }
    url.hash = hash;
    if (url.href !== location.href) history.replaceState(history.state, '', url);
  }
  function restoreRange(key, input) {
    const value = new URLSearchParams(location.search).get(key);
    if (value && Number(value) >= +input.min && Number(value) <= +input.max) input.value = value;
  }
  return {read, save, restoreRange};
})();
