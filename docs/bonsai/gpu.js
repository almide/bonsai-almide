export async function openGpu() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return null;
  const most = 512 << 20;
  const maxBufferSize = Math.min(adapter.limits.maxBufferSize, most);
  const maxStorageBufferBindingSize = Math.min(adapter.limits.maxStorageBufferBindingSize, maxBufferSize);
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
  const things = [];
  const put = thing => things.push(thing) - 1;
  const { STORAGE, UNIFORM, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
  let held = [];
  let encoder = null;
  let pass = null;
  let reader = null;
  return {
    device,
    adapter: { maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize },
    use(...parts) { held = parts; },
    js: {
      gpu_shader: code => put(device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }) } })),
      gpu_buffer: size => put(device.createBuffer({ size, usage: STORAGE | COPY_DST | COPY_SRC })),
      gpu_numbers: (a, b, c) => { const id = put(device.createBuffer({ size: 16, usage: UNIFORM | COPY_DST })); device.queue.writeBuffer(things[id], 0, new Uint32Array([a, b, c, 0])); return id; },
      gpu_set: (id, a, b) => device.queue.writeBuffer(things[id], 0, new Uint32Array([a, b])),
      gpu_load: (id, at, size, from) => {
        const part = held.find(p => from >= p.at && from + size <= p.at + p.bytes.length);
        if (!part) throw new Error('The model file ends too early.');
        device.queue.writeBuffer(things[id], at, part.bytes.subarray(from - part.at, from - part.at + size));
      },
      gpu_bind: (shader, buffers) => put(device.createBindGroup({ layout: things[shader].getBindGroupLayout(0), entries: buffers.split(' ').map((id, binding) => ({ binding, resource: { buffer: things[id] } })) })),
      gpu_run: (shader, bind, groups) => {
        encoder ??= device.createCommandEncoder();
        pass ??= encoder.beginComputePass();
        pass.setPipeline(things[shader]);
        pass.setBindGroup(0, things[bind]);
        pass.dispatchWorkgroups(groups);
      },
      gpu_submit: () => { pass?.end(); if (encoder) device.queue.submit([encoder.finish()]); encoder = pass = null; },
      gpu_free: id => things[id].destroy(),
    },
    async read(id, size) {
      reader ??= device.createBuffer({ size, usage: MAP_READ | COPY_DST });
      const copy = device.createCommandEncoder();
      copy.copyBufferToBuffer(things[id], 0, reader, 0, size);
      device.queue.submit([copy.finish()]);
      await reader.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(reader.getMappedRange()).slice();
      reader.unmap();
      return bytes;
    },
  };
}
