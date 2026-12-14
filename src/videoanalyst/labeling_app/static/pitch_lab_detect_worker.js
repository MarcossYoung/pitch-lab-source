// Pitch Lab detector worker: onnxruntime-web and the player model, both loaded from the folder this file sits in.
// WebGPU when the browser has an adapter, otherwise WebAssembly on the processor. One frame per message.
'use strict';
let session = null, provider = null;

async function load(model) {
  const base = new URL('./', self.location.href).href;
  let gpu = false;
  try { gpu = !!(self.navigator.gpu && await self.navigator.gpu.requestAdapter()); } catch (e) { gpu = false; }
  importScripts(base + (gpu ? 'ort.webgpu.min.js' : 'ort.wasm.min.js'));
  ort.env.wasm.wasmPaths = base;
  ort.env.wasm.numThreads = 1;   // the page is not cross-origin isolated, so there are no threads to use
  const response = await fetch(base + model);
  if (!response.ok) throw new Error(model + ': ' + response.status);
  const total = Number(response.headers.get('content-length')) || 0, reader = response.body.getReader(), parts = [];
  for (let got = 0; ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    self.postMessage({ type: 'progress', got, total });
  }
  const bytes = new Uint8Array(await new Blob(parts).arrayBuffer());
  for (const ep of gpu ? ['webgpu', 'wasm'] : ['wasm']) {
    try { session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] }); provider = ep; return; }
    catch (e) { if (ep === 'wasm') throw e; }
  }
}

self.onmessage = async ev => {
  const { id, model, rgba, width, height } = ev.data;
  try {
    if (!session) await load(model);
    const n = width * height, x = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { x[i] = rgba[4 * i] / 255; x[n + i] = rgba[4 * i + 1] / 255; x[2 * n + i] = rgba[4 * i + 2] / 255; }
    const start = performance.now();
    const result = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, height, width]) });
    const out = result[session.outputNames[0]], data = new Float32Array(await out.getData());
    self.postMessage({ type: 'result', id, data, anchors: out.dims[2], provider, seconds: (performance.now() - start) / 1000 }, [data.buffer]);
  } catch (e) {
    self.postMessage({ type: 'error', id, message: String((e && e.message) || e) });
  }
};
