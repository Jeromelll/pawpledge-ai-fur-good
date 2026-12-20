// Browser-side inference for the public demo: ONNX Runtime Web runs the frozen
// EfficientNet-B0 photo backbone locally; the other models are tiny JS ports in
// models_core.js. No photo leaves the visitor's browser for scoring.
import {
  predictAdoption, recommendAsk, generateStory, impactForAmount, rnd, clamp,
  safeInt, sanitizeText, IMPACT_TIERS,
} from "./models_core.js";

const FLAGS = [
  "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
  "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
];
const FLAG_LABELS = {
  "Subject Focus": "Subject in focus", "Eyes": "Eyes visible", "Face": "Face in frame",
  "Near": "Close to camera", "Action": "Action shot", "Accessory": "Wearing an accessory",
  "Group": "Group / littermates", "Collage": "Collage", "Human": "Human in photo",
  "Occlusion": "Partially occluded", "Info": "Text / info overlay", "Blur": "Blur / motion blur",
};

let cache = null;

async function loadJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to load ${url} (${res.status})`);
  return res.json();
}

export async function initEngine() {
  if (cache) return cache;
  const [meta, paw, adopt, donor] = await Promise.all([
    loadJSON("/models/meta.json"),
    loadJSON("/models/paw_params.json"),
    loadJSON("/models/adoption_model.json"),
    loadJSON("/models/donor_model.json"),
  ]);
  cache = { meta, paw, adopt, donor, session: null, sessionPromise: null };
  return cache;
}

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to load ${url} (${res.status})`);
  const total = Number(res.headers.get("Content-Length") || 0);
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (onProgress) onProgress(Math.min(received / total, 1));
  }
  const out = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

async function getSession() {
  const c = await initEngine();
  if (c.session) return c.session;
  if (!c.sessionPromise) {
    if (!window.ort) throw new Error("ONNX Runtime Web failed to load");
    window.ort.env.wasm.wasmPaths = "/vendor/ort/";
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.proxy = false;
    const modelBytes = await fetchWithProgress("/models/effnetb0.onnx", (frac) => {
      c.loadProgress = frac;
      for (const cb of c.progressCallbacks || []) { try { cb(frac); } catch (e) {} }
    });
    c.sessionPromise = window.ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    }).then((s) => {
      c.session = s;
      c.loadProgress = 1;
      for (const cb of c.progressCallbacks || []) { try { cb(1); } catch (e) {} }
      return s;
    });
  }
  return c.sessionPromise;
}

export async function preload(onProgress) {
  const c = await initEngine();
  if (onProgress) {
    c.progressCallbacks = c.progressCallbacks || [];
    c.progressCallbacks.push(onProgress);
    if (c.session) onProgress(1);
    else if (c.loadProgress != null) onProgress(c.loadProgress);
  }
  return getSession();
}

function loadImageFromDataURL(dataUrl) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode photo"));
    img.src = dataUrl;
  });
}

function parseFlag(value) {
  if (typeof value === "boolean") return value ? 1 : 0;
  if (typeof value === "number") return value !== 0 ? 1 : 0;
  const s = String(value == null ? "" : value).trim().toLowerCase();
  return ["1", "true", "yes", "on"].includes(s) ? 1 : 0;
}

function imageQualityFromRGBA(data, w, h) {
  const n = w * h;
  const gray = new Float32Array(n);
  let sumSat = 0;
  for (let i = 0; i < n; i++) {
    const r = data[i * 4] / 255, g = data[i * 4 + 1] / 255, b = data[i * 4 + 2] / 255;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    sumSat += mx > 1e-6 ? (mx - mn) / Math.max(mx, 1e-6) : 0;
  }
  let mean = 0;
  for (let i = 0; i < n; i++) mean += gray[i];
  mean /= n;
  let varG = 0;
  for (let i = 0; i < n; i++) { const d = gray[i] - mean; varG += d * d; }
  varG /= n;
  // Laplacian over interior
  const iw = w - 2, ih = h - 2;
  let lapSum = 0, lapSq = 0, lapN = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const lap = 4 * gray[i] - gray[i - w] - gray[i + w] - gray[i - 1] - gray[i + 1];
      lapSum += lap; lapSq += lap * lap; lapN++;
    }
  }
  const lapMean = lapSum / lapN;
  const lapVar = Math.max(lapSq / lapN - lapMean * lapMean, 0);
  let dxSum = 0, dySum = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w - 1; x++) dxSum += Math.abs(gray[y * w + x + 1] - gray[y * w + x]);
  for (let y = 0; y < h - 1; y++) for (let x = 0; x < w; x++) dySum += Math.abs(gray[(y + 1) * w + x] - gray[y * w + x]);
  const edgeDensity = ((dxSum / (h * (w - 1))) + (dySum / ((h - 1) * w))) / 2;
  const h4 = Math.floor(h / 4), w4 = Math.floor(w / 4);
  let centerSum = 0, centerSq = 0, centerN = 0, totalSum = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = gray[y * w + x]; totalSum += v;
      if (y >= h4 && y < h - h4 && x >= w4 && x < w - w4) { centerSum += v; centerSq += v * v; centerN++; }
    }
  }
  const centerMean = centerSum / centerN;
  const centerVar = Math.max(centerSq / centerN - centerMean * centerMean, 0);
  const borderMean = (totalSum - centerSum) / (n - centerN);
  return {
    brightness: mean,
    contrast: Math.sqrt(varG),
    saturation: sumSat / n,
    sharpness: lapVar * 150000.0,
    center_contrast: centerMean - borderMean,
    edge_density: edgeDensity,
  };
}

async function scoreAppealFromDataURL(dataUrl, flags) {
  const c = await initEngine();
  const img = await loadImageFromDataURL(dataUrl);
  if (img.width < 32 || img.height < 32) throw new Error("Photo too small");
  const scale = 256 / Math.min(img.width, img.height);
  const nw = Math.max(256, Math.round(img.width * scale));
  const nh = Math.max(256, Math.round(img.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = nw; canvas.height = nh;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, nw, nh);
  const cropX = Math.round((nw - 224) / 2);
  const cropY = Math.round((nh - 224) / 2);
  const crop = document.createElement("canvas");
  crop.width = 224; crop.height = 224;
  const cctx = crop.getContext("2d", { willReadFrequently: true });
  cctx.drawImage(canvas, cropX, cropY, 224, 224, 0, 0, 224, 224);
  const imgData = cctx.getImageData(0, 0, 224, 224);
  const quality = imageQualityFromRGBA(imgData.data, 224, 224);

  // Build NCHW normalized tensor
  const tensorData = new Float32Array(3 * 224 * 224);
  const meanV = [0.485, 0.456, 0.406], stdV = [0.229, 0.224, 0.225];
  for (let i = 0; i < 224 * 224; i++) {
    const r = imgData.data[i * 4] / 255, g = imgData.data[i * 4 + 1] / 255, b = imgData.data[i * 4 + 2] / 255;
    tensorData[i] = (r - meanV[0]) / stdV[0];
    tensorData[224 * 224 + i] = (g - meanV[1]) / stdV[1];
    tensorData[2 * 224 * 224 + i] = (b - meanV[2]) / stdV[2];
  }
  const session = await getSession();
  const tensor = new window.ort.Tensor("float32", tensorData, [1, 3, 224, 224]);
  const feeds = {};
  feeds[session.inputNames[0]] = tensor;
  const out = await session.run(feeds);
  const emb = out[session.outputNames[0]].data;

  const paw = c.paw;
  let z = paw.intercept;
  for (let i = 0; i < emb.length; i++) {
    z += ((emb[i] - paw.mean[i]) / paw.scale[i]) * paw.coef[i];
  }
  const score = clamp(z, 1, 100);
  // percentile: fraction of the 9,912 starter scores <= predicted score (bisect_right)
  const ys = paw.y_sorted;
  let lo = 0, hi = ys.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ys[mid] <= score) lo = mid + 1; else hi = mid;
  }
  const percentile = lo / Math.max(ys.length, 1);
  const residual = Number(paw.residual_std || 18.3);
  const band = [rnd(Math.max(1, score - residual), 1), rnd(Math.min(100, score + residual), 1)];

  const tips = photoTips(paw, flags || {}, quality);
  return {
    available: true,
    score: rnd(score, 1),
    percentile: rnd(percentile, 3),
    band,
    typical_error_pts: rnd(residual, 1),
    quality: {
      brightness: rnd(quality.brightness, 3), contrast: rnd(quality.contrast, 3),
      saturation: rnd(quality.saturation, 3), sharpness: rnd(quality.sharpness, 3),
      center_contrast: rnd(quality.center_contrast, 3), edge_density: rnd(quality.edge_density, 3),
    },
    photo_tips: tips,
    model: "EfficientNet-B0 (frozen ImageNet) + Ridge",
  };
}

function photoTips(paw, flags, quality) {
  const tips = [];
  const stats = paw.flag_stats || {};
  for (const f of FLAGS) {
    const st = stats[f];
    if (!st || st.delta == null) continue;
    const on = parseFlag(flags[f]);
    const delta = Number(st.delta);
    if (on === 0 && delta >= 1.5 && st.n1 >= 250) {
      tips.push({
        kind: "flag", flag: f, direction: "add",
        text: `${FLAG_LABELS[f]} was associated with ${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pts in the starter data (${Number(st.mean_y1).toFixed(1)} vs ${Number(st.mean_y0).toFixed(1)}).`,
        strength: rnd(delta, 1),
      });
    } else if (on === 1 && delta <= -1.5 && st.n1 >= 250) {
      tips.push({
        kind: "flag", flag: f, direction: "avoid",
        text: `${FLAG_LABELS[f]} was associated with ${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pts in the starter data; a cleaner shot may help.`,
        strength: rnd(delta, 1),
      });
    }
  }
  tips.sort((a, b) => Math.abs(b.strength) - Math.abs(a.strength));
  const out = tips.slice(0, 3);
  const hs = paw.handcrafted_stats || {};
  const brightMed = (hs.brightness && hs.brightness.median) || 0.45;
  const sharpQ25 = (hs.sharpness && hs.sharpness.q25) || 0.84;
  if (quality.brightness < Math.max(0.32, brightMed - 0.12)) {
    out.push({
      kind: "quality", direction: "brightness",
      text: `Photo is dark (brightness ${quality.brightness.toFixed(2)} vs starter median ${brightMed.toFixed(2)}). Shoot near a window or brighten slightly.`,
      strength: 1.0,
    });
  }
  if (quality.sharpness < sharpQ25) {
    out.push({
      kind: "quality", direction: "sharpness",
      text: "Low detail/sharpness — hold steady, tap to focus on the face, and avoid motion blur.",
      strength: 1.0,
    });
  }
  if (quality.center_contrast < -0.08) {
    out.push({
      kind: "quality", direction: "subject",
      text: "The pet is darker than the background — get closer or fill more of the frame.",
      strength: 1.0,
    });
  }
  if (!out.length) {
    out.push({
      kind: "quality", direction: "ok",
      text: "Photo looks clear and well lit. Try a close-up with both eyes visible for maximum charm.",
      strength: 0.0,
    });
  }
  return out.slice(0, 5);
}

export async function score(payload) {
  const c = await initEngine();
  let appeal;
  if (payload.photo_base64) {
    appeal = await scoreAppealFromDataURL(payload.photo_base64, payload.photo_flags || {});
  } else {
    appeal = {
      available: false, score: null, percentile: 0.5, band: null, photo_tips: [],
      note: "Upload a photo to compute the Appeal Score.",
    };
  }
  const wait = predictAdoption(c.adopt, payload);
  const appealPct = appeal.available ? Number(appeal.percentile) : 0.5;
  const ask = recommendAsk(c.donor, {
    appealPct, urgency: wait.long_stay_prob, returning: 0, channel: "social", match: 1,
  });
  const story = generateStory(payload, appeal.available ? appeal : null);
  return {
    appeal, wait, ask, story,
    impact_tiers: Object.entries(IMPACT_TIERS).map(([a, t]) => ({ amount: Number(a), impact: t })),
    simulated: true,
  };
}

function slugify(name) {
  const base = String(name || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 24) || "pet";
  const rndHex = Math.floor(Math.random() * 0xffff).toString(16).padStart(4, "0");
  return `${base}-${rndHex}`;
}

export async function createCampaign(payload, scored) {
  if (!scored) scored = await score(payload);
  const name = sanitizeText(payload.name, 40);
  if (!name) throw new Error("name is required");
  const goal = Number(payload.goal_rm);
  if (!(goal >= 50 && goal <= 20000)) throw new Error("goal_rm must be between 50 and 20,000");
  const age = clamp(safeInt(payload.age_months, 6), 0, 300);
  const species = String(payload.species || "dog").toLowerCase() === "cat" ? "cat" : "dog";
  const flagsIn = payload.photo_flags || {};
  const flags = {};
  for (const f of FLAGS) flags[f] = parseFlag(flagsIn[f]);
  const appeal = scored.appeal || { available: false, percentile: 0.5, photo_tips: [] };
  const wait = scored.wait;
  const ask = scored.ask;
  const appealPct = appeal.available ? Number(appeal.percentile) : 0.5;
  const description = sanitizeText(payload.description, 600);
  const story = sanitizeText(payload.story, 900) || sanitizeText(scored.story, 900) ||
    generateStory({ ...payload, name, species, description, goal_rm: goal }, appeal.available ? appeal : null);
  const id = slugify(name);
  const record = {
    id, name, species,
    breed: sanitizeText(payload.breed || (species === "dog" ? "Mixed Breed" : "Domestic Short Hair"), 60),
    age_months: age,
    gender_id: safeInt(payload.gender_id, 1),
    health_id: safeInt(payload.health_id, 1),
    vaccinated: safeInt(payload.vaccinated, 3),
    sterilized: safeInt(payload.sterilized, 3),
    fee_rm: safeInt(payload.fee_rm, 0),
    description, story,
    goal_rm: rnd(goal, 2),
    shelter_name: sanitizeText(payload.shelter_name || "Independent rescuer", 80),
    photo_url: payload.photo_base64 || null,
    photo_flags: flags,
    appeal_score: appeal.available ? appeal.score : null,
    appeal_percentile: appealPct,
    appeal_band: appeal.available ? appeal.band : null,
    appeal_quality: appeal.available ? appeal.quality : null,
    photo_tips: appeal.available ? (appeal.photo_tips || []) : [],
    wait_speed: wait.predicted_speed,
    wait_label: wait.predicted_label,
    long_stay_prob: wait.long_stay_prob,
    wait_tier: wait.long_stay_tier,
    expected_wait_days: wait.expected_wait_days,
    wait_probs: wait.probabilities,
    suggested_ask: ask.recommended_ask,
    expected_rev_per_1000: ask.expected_rm_per_1000_impressions,
    expected_conversion: ask.expected_conversion,
    raised_rm: 0, donor_gifts_rm: 0, match_rm: 0,
    is_demo: 0,
    created_at: new Date().toISOString(),
  };
  const res = await fetch("/api/campaigns", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ campaign: record }),
  });
  let data = null;
  try { data = await res.json(); } catch (e) { data = null; }
  if (!res.ok) {
    const err = new Error((data && (data.message || data.error)) || `Request failed (${res.status})`);
    err.status = res.status; err.data = data || {};
    throw err;
  }
  return data;
}

export { impactForAmount };
