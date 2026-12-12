// Runs the model on the phone, off the main thread.
importScripts("ort/ort.wasm.min.js", "pipeline.js");
ort.env.wasm.wasmPaths = new URL("ort/", self.location.href).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const sessions = {};
async function load(model) {
  if (!sessions[model]) {
    const base = new URL(`models/${model}/`, self.location.href).href;
    const r1 = await fetch(base + "model_info.json");
    if (!r1.ok) throw new Error(`model_info.json not found (HTTP ${r1.status}) at ${base}`);
    const info = await r1.json();
    const r2 = await fetch(base + "model.onnx");
    if (!r2.ok) throw new Error(`model.onnx not found (HTTP ${r2.status}) at ${base}`);
    const bytes = new Uint8Array(await r2.arrayBuffer());
    const sess = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    sessions[model] = { info, sess };
  }
  return sessions[model];
}

self.onmessage = async (e) => {
  const { cmd, model, rgb, width, height } = e.data;
  try {
    if (cmd === "warmup") { await load(model); self.postMessage({ type: "ready", model }); return; }
    const { info, sess } = await load(model);
    const inName = sess.inputNames[0], outName = sess.outputNames[0];
    const [h, w] = info.inputSize;
    const run = async (x, n) => (await sess.run({ [inName]: new ort.Tensor("float32", x, [n, 3, h, w]) }))[outName].data;
    const img = { data: new Uint8Array(rgb), width, height };
    const r = await MalariaPipeline.classify(img, info, run,
      (frac, text) => self.postMessage({ type: "progress", frac, text }));
    r.model_title = info.title;
    self.postMessage({ type: "result", result: r });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err && err.message || err) });
  }
};
