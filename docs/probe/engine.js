import * as bonsai from '../bonsai/bonsai.js?v=6b88f52d6a';

onmessage = async ({ data }) => {
  const begun = performance.now();
  const say = what => postMessage(`${Math.round(performance.now() - begun)} ms ${what}`);
  try {
    say('opening the file');
    const dir = await navigator.storage.getDirectory();
    const file = await (await dir.getFileHandle(data.file)).getFile();
    const head = new Uint8Array(16 << 20);
    for (let n = 0; n < head.length; n += 1 << 20) head.set(new Uint8Array(await file.slice(n, n + (1 << 20)).arrayBuffer()), n);
    say('starting the engine');
    let calls = 0;
    const id = () => (calls += 1);
    const nothing = () => {};
    await bonsai.init(await (await fetch(data.wasm)).arrayBuffer(), { js: { gpu_shader: id, gpu_buffer: id, gpu_numbers: id, gpu_bind: id, gpu_set: nothing, gpu_load: nothing, gpu_run: nothing, gpu_submit: nothing, gpu_free: nothing } });
    say('table of contents');
    bonsai.words(head);
    say(`word list and engine (${bonsai.memoryBytes() >> 20} MB)`);
    bonsai.open();
    say(`done (${calls} GPU calls, ${bonsai.memoryBytes() >> 20} MB)`);
  } catch (error) {
    say(`failed: ${error.message}`);
  }
};
