import { openGpu } from './bonsai/gpu.js?v=41c9b435a3';
import * as bonsai from './bonsai/bonsai.js?v=41c9b435a3';
import { reader, starting, started, step, limits } from './models.js?v=41c9b435a3';
import { t } from './lang.js?v=41c9b435a3';

const HEAD = 16 << 20;
const SHADERS = 16;
const MODULE = new URL('./bonsai/bonsai.wasm?v=41c9b435a3', import.meta.url);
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
  let made = 0;
  let count = 0;
  let total = 0;
  let moving = false;
  const js = {
    ...gpu.js,
    gpu_shader: code => { made += 1; step('shader', made, SHADERS); return gpu.js.gpu_shader(code); },
    gpu_buffer: size => {
      if (made >= SHADERS && !moving) { count += 1; total += size; step('buffer', count, mb(size), mb(total)); }
      return gpu.js.gpu_buffer(size);
    },
    gpu_bind: (shader, buffers) => { if (!moving) step('bind', count); return gpu.js.gpu_bind(shader, buffers); },
    gpu_load: (id, at, size, from) => { if (!moving) step('copy', count, mb(size)); return gpu.js.gpu_load(id, at, size, from); },
  };
  await bonsai.init(module, { js });
  step('head');
  const head = await read(0, HEAD);
  bonsai.words(head);
  gpu.use({ at: 0, bytes: head });
  step('lexicon');
  const layers = bonsai.open();
  moving = true;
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
