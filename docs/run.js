import { openGpu } from './bonsai/gpu.js';
import * as bonsai from './bonsai/bonsai.js?v=edb4348bd3';
import { reader, starting, started } from './models.js';
import { t } from './lang.js';

const HEAD = 16 << 20;
let gpu = null;

export { bonsai };

export async function boot(name, progress, lost) {
  starting(name);
  try {
    return await open(name, progress, lost);
  } catch (error) {
    started(null);
    throw error;
  }
}

async function open(name, progress, lost) {
  gpu?.device.destroy();
  gpu = await openGpu();
  if (!gpu) throw new Error('nogpu');
  gpu.device.lost.then(info => { if (info.reason !== 'destroyed') lost(); });
  const read = await reader(name);
  progress(t('moving'), 0);
  const module = await (await fetch(new URL('./bonsai/bonsai.wasm?v=edb4348bd3', import.meta.url))).arrayBuffer();
  await bonsai.init(module, { js: gpu.js });
  const head = await read(0, HEAD);
  const [from, size] = bonsai.words(head);
  gpu.use({ at: 0, bytes: head }, { at: from, bytes: await read(from, size) });
  const layers = bonsai.open();
  for (let n = 0; n <= layers; n++) {
    const [at, length] = bonsai.span(n);
    gpu.use({ at, bytes: await read(at, length) });
    bonsai.load(n);
    progress(t('moving'), n / layers);
    await gpu.device.queue.onSubmittedWorkDone();
  }
  gpu.use();
  progress(null);
  const scores = bonsai.logits();
  const bytes = bonsai.logits_size();
  let first = true;
  return {
    name,
    async read() {
      const out = await gpu.read(scores, bytes);
      if (first) { first = false; started(name); }
      return out;
    },
  };
}
