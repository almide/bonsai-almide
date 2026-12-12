import { openGpu } from './bonsai/gpu.js?v=691ae70b62';
import * as bonsai from './bonsai/bonsai.js?v=691ae70b62';
import { reader, starting, started, step, limits } from './models.js?v=691ae70b62';
import { t } from './lang.js?v=691ae70b62';

const HEAD = 16 << 20;
const MODULE = new URL('./bonsai/bonsai.wasm?v=691ae70b62', import.meta.url);
let gpu = null;

export { bonsai };

export async function boot(name, progress, lost) {
  starting(name, MODULE.searchParams.get('v'));
  try {
    return await open(name, progress, lost);
  } catch (error) {
    started(null);
    throw error;
  }
}

async function open(name, progress, lost) {
  step('gpu');
  gpu?.device.destroy();
  gpu = await openGpu();
  if (!gpu) throw new Error('nogpu');
  const mb = x => Math.round(x / 2 ** 20);
  limits(`${mb(gpu.adapter.maxBufferSize)} / ${mb(gpu.adapter.maxStorageBufferBindingSize)} → ${mb(gpu.device.limits.maxBufferSize)} / ${mb(gpu.device.limits.maxStorageBufferBindingSize)} MB`);
  step('module');
  gpu.device.lost.then(info => { if (info.reason !== 'destroyed') lost(); });
  const read = await reader(name);
  progress(t('moving'), 0);
  const module = await (await fetch(MODULE)).arrayBuffer();
  await bonsai.init(module, { js: gpu.js });
  step('shaders');
  const head = await read(0, HEAD);
  bonsai.words(head);
  gpu.use({ at: 0, bytes: head });
  const layers = bonsai.open();
  const parts = bonsai.word_parts();
  for (let n = 0; n < parts; n++) {
    step('words');
    const [at, size] = bonsai.word_span(n);
    gpu.use({ at: 0, bytes: head }, { at, bytes: await read(at, size) });
    bonsai.load_words(n);
    await gpu.device.queue.onSubmittedWorkDone();
  }
  for (let n = 0; n <= layers; n++) {
    step('layer', n, layers);
    const [at, length] = bonsai.span(n);
    gpu.use({ at, bytes: await read(at, length) });
    bonsai.load(n);
    progress(t('moving'), n / layers);
    await gpu.device.queue.onSubmittedWorkDone();
  }
  gpu.use();
  progress(null);
  step('first');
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
