const STEP = 1 << 20;
let stop = null;

async function copy({ url, file, total, cache }) {
  stop = new AbortController();
  let dir, handle;
  try {
    dir = await navigator.storage.getDirectory();
    handle = await (await dir.getFileHandle(file, { create: true })).createSyncAccessHandle();
  } catch {
    postMessage({ failed: 'nodisk' });
    return;
  }
  try {
    handle.truncate(0);
    const kept = await (await globalThis.caches?.open(cache))?.match(url).catch(() => null);
    const response = kept ?? await fetch(url, { signal: stop.signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const reader = response.body.getReader();
    let at = 0;
    let told = 0;
    for (;;) {
      if (stop.signal.aborted) throw new DOMException('stopped', 'AbortError');
      const { done, value } = await reader.read();
      if (done) break;
      handle.write(value, { at });
      at += value.length;
      if (at - told >= STEP) { told = at; postMessage({ at }); }
    }
    if (at !== total) throw new Error('short');
    handle.flush();
    handle.close();
    if (kept) await (await caches.open(cache)).delete(url);
    postMessage({ done: true });
  } catch (error) {
    try { handle.close(); } catch {}
    await dir.removeEntry(file).catch(() => {});
    postMessage({ failed: error.name === 'AbortError' ? 'abort' : error.message });
  }
}

onmessage = ({ data }) => {
  if (data.stop) stop?.abort();
  else copy(data);
};
