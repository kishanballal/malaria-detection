// Runs the model on the phone, off the main thread.
importScripts("ort/ort.wasm.min.js", "pipeline.js");
ort.env.wasm.wasmPaths = new URL("ort/", self.location.href).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const sessions = {};
async function load(model) {
  if (!sessions[model]) {
    const base = new URL(`models/${model}/`, self.location.href).href;
    const info = await (await fetch(base + "model_info.json")).json();
    const sess = await ort.InferenceSession.create(base + "model.onnx", { executionProviders: ["wasm"] });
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
