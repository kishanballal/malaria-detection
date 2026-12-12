// Malaria Smear Check, offline version: everything runs on the phone.
const $ = (id) => document.getElementById(id);
let photo = null, lastImage = null, lastResult = null, ready = {};
const worker = new Worker("worker.js");

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
function netState() {
  $("net").textContent = navigator.onLine ? "online" : "offline";
  $("net").className = "pill " + (navigator.onLine ? "on" : "off");
}
addEventListener("online", netState); addEventListener("offline", netState); netState();

function warmup() {
  const m = $("model").value;
  $("go").disabled = true;
  if (ready[m]) { modelReady(m); return; }
  $("modelState").textContent = "Loading model (first time: about 16 MB download, then kept on the phone)…";
  worker.postMessage({ cmd: "warmup", model: m });
}
function modelReady(m) {
  ready[m] = true;
  $("modelState").textContent = (m === "v2"
    ? "Version 2 also learned what is NOT a parasite, so it is the better choice for whole photos."
    : "Version 1 finds parasites but also marks many white blood cells as parasites on whole photos.") + " Model ready.";
  $("go").disabled = !photo;
}

worker.onmessage = (e) => {
  const d = e.data;
  if (d.type === "ready") { if (d.model === $("model").value) modelReady(d.model); else ready[d.model] = true; }
  else if (d.type === "progress") { $("barFill").style.width = (100 * d.frac).toFixed(0) + "%"; $("busyText").textContent = d.text; }
  else if (d.type === "result") showResult(d.result);
  else if (d.type === "error") { done(); showErr("Problem: " + d.message); $("modelState").textContent = "Model not loaded."; }
};

function pick(e) {
  const f = e.target.files[0];
  if (!f) return;
  photo = f;
  $("fname").textContent = `${f.name || "camera photo"} (${(f.size / 1e6).toFixed(1)} MB)`;
  $("preview").src = URL.createObjectURL(f);
  $("preview").hidden = false;
  $("go").disabled = !ready[$("model").value];
  $("result").hidden = true; $("err").hidden = true;
}

async function decode(file) {
  // Remove the EXIF rotation flag first: the model was trained on unrotated photos.
  let buf = await file.arrayBuffer();
  if (/jpe?g$/i.test(file.type) || /\.jpe?g$/i.test(file.name || "")) buf = MalariaStrip(buf);
  const bmp = await createImageBitmap(new Blob([buf], { type: file.type || "image/jpeg" }),
    { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = document.createElement("canvas");
  c.width = bmp.width; c.height = bmp.height;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const rgba = ctx.getImageData(0, 0, c.width, c.height).data;
  const rgb = new Uint8Array(c.width * c.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; }
  return { bmp, rgb, width: c.width, height: c.height };
}

async function analyse() {
  if (!photo) return;
  $("go").disabled = true; $("busy").hidden = false; $("result").hidden = true; $("err").hidden = true;
  $("barFill").style.width = "0%"; $("busyText").textContent = "Reading photo…";
  try {
    const im = await decode(photo);
    lastImage = im.bmp;
    worker.postMessage({ cmd: "run", model: $("model").value, rgb: im.rgb.buffer, width: im.width, height: im.height }, [im.rgb.buffer]);
  } catch (e) { done(); showErr("Could not read this photo: " + e.message); }
}

function done() { $("busy").hidden = true; $("go").disabled = false; }

function showResult(r) {
  done();
  lastResult = r;
  const d = $("diag");
  const tooSmall = Math.max(r.width, r.height) < 3000;   // training photos are 4032 x 3024
  d.textContent = tooSmall ? "PHOTO TOO SMALL" : r.diagnosis;
  d.className = "diag " + (tooSmall ? "unk" : r.diagnosis === "UNINFECTED" ? "neg" : "pos");
  $("nF").textContent = r.falciparum_spots; $("nV").textContent = r.vivax_spots; $("nC").textContent = r.candidates;
  $("mT").textContent = r.model_title; $("sec").textContent = r.seconds.toFixed(1) + " s";
  const warn = [];
  if (tooSmall) warn.push(`This photo was shrunk to ${r.width} x ${r.height}. The model needs the full-size photo (4032 x 3024): when shrunk, white blood cells look like parasites and the answer is meaningless (model guess: ${r.diagnosis}). Use the original camera file; on WhatsApp send it as a Document, not as a photo.`);
  else if (r.width !== 4032 || r.height !== 3024) warn.push(`This photo is ${r.width} x ${r.height}, not 4032 x 3024 like the training photos, so the result is less reliable.`);
  if (r.candidates === 0) warn.push("No stained spots were found. Is this a thick blood smear photo taken through the microscope?");
  $("warn").innerHTML = warn.map((w) => `<li>${w}</li>`).join("");
  draw();
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth" });
}

function draw() {
  if (!lastImage || !lastResult) return;
  const c = $("marked"), s = Math.min(1, 1400 / Math.max(lastImage.width, lastImage.height));
  c.width = Math.round(lastImage.width * s); c.height = Math.round(lastImage.height * s);
  const ctx = c.getContext("2d");
  ctx.drawImage(lastImage, 0, 0, c.width, c.height);
  if (!$("showMarks").checked) return;
  const rad = Math.max(6, 45 * s);
  ctx.lineWidth = 2.5;
  for (const m of lastResult.marks) {
    const x = (m.x - 1) * s, y = (m.y - 1) * s;
    ctx.beginPath();
    if (m.k === "F") { ctx.strokeStyle = "#ff2828"; ctx.arc(x, y, rad, 0, 2 * Math.PI); }
    else { ctx.strokeStyle = "#ffdc00"; ctx.rect(x - rad, y - rad, 2 * rad, 2 * rad); }
    ctx.stroke();
  }
}

function showErr(msg) { $("err").textContent = msg; $("err").hidden = false; }

// small copy of MalariaPipeline.stripJpegOrientation for the main thread
function MalariaStrip(buf) {
  const b = new Uint8Array(buf.slice(0));
  if (b[0] !== 0xff || b[1] !== 0xd8) return b.buffer;
  let p = 2;
  while (p + 4 < b.length && b[p] === 0xff) {
    const marker = b[p + 1], len = (b[p + 2] << 8) | b[p + 3];
    if (marker === 0xe1 && b[p + 4] === 0x45 && b[p + 5] === 0x78 && b[p + 6] === 0x69 && b[p + 7] === 0x66) {
      const t = p + 10, le = b[t] === 0x49;
      const u16 = (o) => (le ? b[o] | (b[o + 1] << 8) : (b[o] << 8) | b[o + 1]);
      const u32 = (o) => (le ? (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16)) + b[o + 3] * 16777216 : b[o] * 16777216 + ((b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]));
      const ifd = t + u32(t + 4), cnt = u16(ifd);
      for (let i = 0; i < cnt; i++) {
        const e = ifd + 2 + 12 * i;
        if (u16(e) === 0x0112) { if (le) { b[e + 8] = 1; b[e + 9] = 0; } else { b[e + 8] = 0; b[e + 9] = 1; } }
      }
      break;
    }
    if (marker === 0xda) break;
    p += 2 + len;
  }
  return b.buffer;
}

$("camera").addEventListener("change", pick);
$("file").addEventListener("change", pick);
$("model").addEventListener("change", warmup);
$("go").addEventListener("click", analyse);
$("showMarks").addEventListener("change", draw);
warmup();
