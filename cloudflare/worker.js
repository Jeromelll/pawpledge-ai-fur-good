// PawPledge Cloudflare Worker API + static asset server.
// State lives in Workers KV (single JSON document). Model inference for photos
// runs in the visitor's browser (ONNX Runtime Web); tiny tabular models run here
// or in the browser using the shared models_core.js.
import seed from "./public/models/seed_state.json";
import meta from "./public/models/meta.json";
import donorModel from "./public/models/donor_model.json";
import botModel from "./public/models/bot_model.json";
import {
  recommendAsk, assessRisk, costEstimate, campaignPriority, impactForAmount,
  sanitizeText, safeInt, safeFloat, rnd,
} from "./public/models_core.js";

let memState = null;
const rateMap = new Map();

function nowIso() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, "+00:00");
}
function json(obj, status = 200, extra = {}) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      ...extra,
    },
  });
}
function err(status, message, code = "error", extra = {}) {
  return json({ error: message, code, ...extra }, status);
}

async function loadState(env) {
  if (memState) return memState;
  const raw = await env.STATE.get("state");
  if (!raw) {
    memState = structuredClone(seed);
    await env.STATE.put("state", JSON.stringify(memState));
    return memState;
  }
  memState = JSON.parse(raw);
  return memState;
}
async function saveState(env) {
  await env.STATE.put("state", JSON.stringify(memState));
}

function parseMaybeJson(v, fallback) {
  if (v == null) return fallback;
  if (typeof v === "string") {
    try { return JSON.parse(v); } catch (e) { return fallback; }
  }
  return v;
}

function activePool(state) {
  const pools = (state.sponsor_pools || []).slice().sort((a, b) => a.id - b.id);
  return pools.find((p) => Number(p.pool_remaining_rm) > 0.009) || null;
}

function serializeCampaign(state, camp, includeDonations = false) {
  const d = { ...camp };
  d.photo_flags = parseMaybeJson(d.photo_flags, {});
  d.appeal_band = parseMaybeJson(d.appeal_band, null);
  d.appeal_quality = parseMaybeJson(d.appeal_quality, null);
  d.photo_tips = parseMaybeJson(d.photo_tips, []);
  d.wait_probs = parseMaybeJson(d.wait_probs, []);
  const pool = activePool(state);
  const raised = Number(d.raised_rm || 0), goal = Number(d.goal_rm || 0);
  d.has_match = pool !== null && raised < goal;
  d.match_sponsor = pool ? pool.sponsor_name : null;
  d.match_remaining_pool_rm = pool ? rnd(pool.pool_remaining_rm, 2) : 0;
  d.goal_met = raised >= goal;
  d.progress_pct = goal ? rnd(Math.min(raised / goal * 100, 100), 1) : 0;
  d.remaining_rm = rnd(Math.max(goal - raised, 0), 2);
  d.impact_tiers = [10, 25, 50, 100].map((a) => ({
    amount: a,
    impact: { 10: "2 days of meals", 25: "1 week of food", 50: "Vaccination set", 100: "Sterilisation + vet check" }[a],
  }));
  d.impact_tiers.push({ amount: 250, impact: "Full vet course + 1 month care" });
  d.donor_count = (state.donations || []).filter((x) => x.campaign_id === d.id).length;
  d.simulated = true;
  if (includeDonations) {
    d.donations = (state.donations || [])
      .filter((x) => x.campaign_id === d.id)
      .sort((a, b) => b.id - a.id)
      .slice(0, 12)
      .map((x) => ({
        id: x.id, amount_rm: x.amount_rm, match_applied_rm: x.match_applied_rm,
        donor_name: x.donor_name, message: x.message, created_at: x.created_at,
      }));
  }
  return d;
}

function listCampaigns(state, sort = "smart") {
  const pool = activePool(state);
  const out = (state.campaigns || []).map((camp) => {
    const d = serializeCampaign(state, camp);
    if (d.goal_met) {
      d.smart_score = 0.0;
      d.smart_components = { reason: "goal_met" };
    } else {
      const prio = campaignPriority(donorModel, {
        appeal_pct: Number(d.appeal_percentile == null ? 0.5 : d.appeal_percentile),
        long_stay_prob: Number(d.long_stay_prob == null ? 0.5 : d.long_stay_prob),
        goal_rm: Number(d.goal_rm), raised_rm: Number(d.raised_rm), has_match: pool !== null,
      });
      d.smart_score = prio.expected_rm_per_1000_impressions;
      d.smart_components = {
        expected_rev_per_1000_impressions: prio.expected_rm_per_1000_impressions,
        suggested_ask: prio.suggested_ask,
        expected_conversion: prio.expected_conversion,
        appeal_percentile: d.appeal_percentile,
        long_stay_prob: d.long_stay_prob,
        remaining_rm: prio.remaining_rm,
      };
      d.suggested_ask = prio.suggested_ask;
      d.expected_rev_per_1000 = prio.expected_rm_per_1000_impressions;
      d.expected_conversion = prio.expected_conversion;
    }
    return d;
  });
  if (sort === "smart") out.sort((a, b) => (b.smart_score - a.smart_score) || (b.long_stay_prob - a.long_stay_prob));
  else if (sort === "new") out.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
  else if (sort === "urgent") out.sort((a, b) => b.long_stay_prob - a.long_stay_prob);
  return out;
}

function getSponsors(state) {
  const pools = (state.sponsor_pools || []).slice().sort((a, b) => a.id - b.id).map((p) => ({
    ...p,
    matched_pct: p.pool_total_rm ? rnd(p.matched_rm / p.pool_total_rm * 100, 1) : 0,
    is_mock: true,
  }));
  const totalPool = pools.reduce((s, p) => s + Number(p.pool_total_rm || 0), 0);
  const totalMatched = pools.reduce((s, p) => s + Number(p.matched_rm || 0), 0);
  return {
    pools,
    summary: {
      total_pool_rm: rnd(totalPool, 2),
      total_matched_rm: rnd(totalMatched, 2),
      total_remaining_rm: rnd(totalPool - totalMatched, 2),
      mock_sponsors: true,
    },
    note: "All sponsors and match pools are invented mock brands for the demo; no real brand logos or money are involved.",
  };
}

function getDashboard(state) {
  const campaigns = (state.campaigns || []).map((c) => serializeCampaign(state, c));
  const totalRaised = campaigns.reduce((s, c) => s + Number(c.raised_rm || 0), 0);
  const donorGifts = campaigns.reduce((s, c) => s + Number(c.donor_gifts_rm || 0), 0);
  const matched = campaigns.reduce((s, c) => s + Number(c.match_rm || 0), 0);
  const donations = state.donations || [];
  const donCount = donations.length;
  const events = state.events || [];
  const countType = (t) => events.filter((e) => e.type === t).length;
  const impressions = countType("impression");
  const clicks = countType("click");
  const guesses = countType("guess");
  const shares = countType("share");
  const avgGift = donCount ? donorGifts / donCount : 0;
  const conversion = impressions ? donCount / impressions : 0;
  const riskLogs = (state.audit_log || []).filter((a) => a.kind === "donation_risk_check");
  const blocked = riskLogs.filter((a) => a.detail && a.detail.decision === "block").length;
  const review = riskLogs.filter((a) => a.detail && a.detail.decision === "review").length;
  const recentAudit = (state.audit_log || []).slice(-12).reverse().map((a) => ({
    kind: a.kind, detail: a.detail, created_at: a.created_at,
  }));
  const sponsors = getSponsors(state);
  return {
    funds: {
      total_raised_rm: rnd(totalRaised, 2), donor_gifts_rm: rnd(donorGifts, 2),
      sponsor_match_rm: rnd(matched, 2), donations: donCount, avg_gift_rm: rnd(avgGift, 2),
    },
    funnel: {
      impressions, clicks, guesses, shares, donations: donCount,
      conversion_rate: rnd(conversion, 4),
    },
    campaigns: {
      active: campaigns.filter((c) => !c.goal_met).length,
      goal_met: campaigns.filter((c) => c.goal_met).length,
      total: campaigns.length,
    },
    guard: { blocked_attempts: blocked, review_attempts: review, recent_audit: recentAudit },
    sponsors: sponsors.summary,
    cost: costEstimate(meta, { mau: 1000 }),
    simulated: true,
    notice: "Demo ledger: payments are simulated and sponsors are invented mock brands.",
  };
}

function simulateGuard() {
  const scenarios = [
    ["Normal donor", { requests_per_min: 1.5, donations_last_10min: 0, session_age_sec: 90, honeypot_filled: false, ua_is_bot: false, dwell_sec: 30, click_entropy: 0.75, failed_pay_rate: 0.03, amount_vs_typical: 1.0, amount_rm: 25 }],
    ["Fast human (10 req/min)", { requests_per_min: 10, donations_last_10min: 1, session_age_sec: 20, honeypot_filled: false, ua_is_bot: false, dwell_sec: 8, click_entropy: 0.6, failed_pay_rate: 0.05, amount_vs_typical: 1.0, amount_rm: 25 }],
    ["Scripted bot", { requests_per_min: 30, donations_last_10min: 4, session_age_sec: 5, honeypot_filled: false, ua_is_bot: true, dwell_sec: 2, click_entropy: 0.15, failed_pay_rate: 0.4, amount_vs_typical: 3.0, amount_rm: 75 }],
    ["Honeypot filled", { requests_per_min: 2, donations_last_10min: 0, session_age_sec: 60, honeypot_filled: true, ua_is_bot: false, dwell_sec: 20, click_entropy: 0.7, failed_pay_rate: 0.02, amount_vs_typical: 1.0, amount_rm: 25 }],
    ["Shared-IP power donor", { requests_per_min: 8, donations_last_10min: 2, session_age_sec: 60, honeypot_filled: false, ua_is_bot: false, dwell_sec: 25, click_entropy: 0.7, failed_pay_rate: 0.08, amount_vs_typical: 1.5, amount_rm: 50 }],
    ["Oversized donation (RM 800)", { requests_per_min: 2, donations_last_10min: 0, session_age_sec: 60, honeypot_filled: false, ua_is_bot: false, dwell_sec: 25, click_entropy: 0.7, failed_pay_rate: 0.02, amount_vs_typical: 25.0, amount_rm: 800 }],
  ];
  return scenarios.map(([name, feats]) => ({ scenario: name, ...assessRisk(botModel, meta.models.bot, feats) }));
}

function hitRate(ip, bucket, limit) {
  const now = Date.now();
  const key = `${ip}|${bucket}`;
  let arr = rateMap.get(key) || [];
  arr = arr.filter((t) => now - t < 60000);
  arr.push(now);
  rateMap.set(key, arr);
  return { ok: arr.length <= limit, count: arr.length, limit };
}
function rateCount(ip, bucket) {
  const now = Date.now();
  const key = `${ip}|${bucket}`;
  const arr = (rateMap.get(key) || []).filter((t) => now - t < 60000);
  rateMap.set(key, arr);
  return arr.length;
}
function guardRate(ip, bucket) {
  const limits = { default: 240, donate: 20, score: 60 };
  const r = hitRate(ip, bucket, limits[bucket] || 240);
  if (!r.ok) {
    return err(429, `Too many requests (${r.count}/${r.limit} per minute). Please slow down.`, "rate_limited", { retry_after_sec: 30 });
  }
  return null;
}

async function hashIp(ip) {
  const data = new TextEncoder().encode(ip || "unknown");
  const digest = await crypto.subtle.digest("SHA-256", data);
  return [...new Uint8Array(digest)].slice(0, 8).map((b) => b.toString(16).padStart(2, "0")).join("");
}

function receiptFromDonation(state, donation) {
  const camp = (state.campaigns || []).find((c) => c.id === donation.campaign_id);
  return {
    donation_id: donation.id,
    campaign_id: donation.campaign_id,
    amount_rm: rnd(donation.amount_rm, 2),
    processing_fee_rm: rnd(donation.fee_rm, 2),
    match_applied_rm: rnd(donation.match_applied_rm, 2),
    net_to_shelter_rm: rnd(donation.net_rm, 2),
    total_to_campaign_rm: rnd(donation.amount_rm + donation.match_applied_rm, 2),
    impact: impactForAmount(donation.amount_rm),
    donor_name: donation.donor_name,
    simulated: true,
    created_at: donation.created_at,
    campaign: camp ? {
      id: camp.id, name: camp.name, raised_rm: rnd(camp.raised_rm, 2),
      goal_rm: rnd(camp.goal_rm, 2), goal_met: camp.raised_rm >= camp.goal_rm,
    } : null,
    notice: "Simulated demo payment — no real money moved and no card details stored.",
  };
}

async function handleDonate(request, env, state, cid, body, ip) {
  const camp = (state.campaigns || []).find((c) => c.id === cid);
  if (!camp) return err(400, "campaign not found", "validation_error");
  if (Number(camp.raised_rm) >= Number(camp.goal_rm)) return err(400, "this campaign has reached its goal", "validation_error");
  const amount = rnd(Number(body.amount_rm), 2);
  if (!Number.isFinite(amount)) return err(400, "amount_rm must be a number", "validation_error");
  if (amount < 5) return err(400, "minimum simulated donation is RM 5", "validation_error");
  if (amount > 500) return err(400, "single donation cap is RM 500 in this demo", "validation_error");
  const idem = sanitizeText(body.idempotency_key || "", 80) || null;
  if (idem) {
    const existing = (state.donations || []).find((d) => d.idempotency_key === idem);
    if (existing) return json({ duplicate: true, receipt: receiptFromDonation(state, existing) });
  }
  const ipHash = await hashIp(ip);
  const cutoff = new Date(Date.now() - 10 * 60 * 1000).toISOString().replace(/\.\d{3}Z$/, "+00:00");
  const recentDon = (state.donations || []).filter((d) => d.ip_hash === ipHash && d.created_at >= cutoff).length;
  const ua = request.headers.get("User-Agent") || "";
  const features = {
    requests_per_min: Math.max(rateCount(ip, "default"), 1),
    donations_last_10min: recentDon,
    session_age_sec: body.session_age_sec == null ? 60 : body.session_age_sec,
    honeypot_filled: Boolean(body.honeypot_filled || body.website),
    ua_is_bot: /bot|crawl|spider|scrapy|curl\/|python-requests|wget|headless|playwright|selenium/i.test(ua),
    dwell_sec: body.dwell_sec == null ? 25 : body.dwell_sec,
    click_entropy: body.click_entropy == null ? 0.7 : body.click_entropy,
    failed_pay_rate: body.failed_pay_rate == null ? 0.03 : body.failed_pay_rate,
    amount_vs_typical: amount / 35.0,
    amount_rm: amount,
    step_up_verified: Boolean(body.step_up_verified),
  };
  const risk = assessRisk(botModel, meta.models.bot, features);
  state.audit_log = state.audit_log || [];
  state.audit_log.push({
    kind: "donation_risk_check", created_at: nowIso(),
    detail: { campaign_id: cid, amount_rm: amount, risk_score: risk.risk_score, decision: risk.decision, reasons: risk.reasons },
  });
  if (risk.decision === "block") {
    await saveState(env);
    return json({
      error: "blocked", code: "blocked", risk,
      message: "This request was blocked by the trust & safety guard.",
    }, 403);
  }
  if (risk.decision === "review" && !body.step_up_verified) {
    await saveState(env);
    return json({
      error: "verification_required", code: "verification_required", risk,
      message: "Extra verification required for this request.",
    }, 403);
  }
  const fee = rnd(Math.min(amount * 0.029 + 1.0, amount), 2);
  const remainingGoal = Math.max(Number(camp.goal_rm) - Number(camp.raised_rm), 0);
  const pool = activePool(state);
  let matchApplied = 0.0;
  let sponsorName = null;
  if (pool && remainingGoal > 0) {
    matchApplied = rnd(Math.min(Number(pool.pool_remaining_rm), amount, Math.max(remainingGoal - amount, 0)), 2);
    if (matchApplied > 0) {
      sponsorName = pool.sponsor_name;
      pool.pool_remaining_rm = rnd(Number(pool.pool_remaining_rm) - matchApplied, 2);
      pool.matched_rm = rnd(Number(pool.matched_rm || 0) + matchApplied, 2);
    }
  }
  const net = rnd(amount - fee + matchApplied, 2);
  const donorName = sanitizeText(body.donor_name || "Anonymous", 40);
  const message = sanitizeText(body.message || "", 160);
  const channel = sanitizeText(body.channel || "social", 20);
  const returning = body.returning ? 1 : 0;
  const donation = {
    id: state.next_donation_id || ((Math.max(0, ...(state.donations || []).map((d) => d.id)) + 1)),
    campaign_id: cid, amount_rm: amount, match_applied_rm: matchApplied, fee_rm: fee,
    net_rm: net, donor_name: donorName, message, channel, is_returning: returning,
    risk_score: risk.risk_score, risk_decision: risk.decision, simulated: 1, is_demo: 0,
    idempotency_key: idem, ip_hash: ipHash, created_at: nowIso(),
  };
  state.next_donation_id = donation.id + 1;
  state.donations = state.donations || [];
  state.donations.push(donation);
  camp.raised_rm = rnd(Number(camp.raised_rm || 0) + amount + matchApplied, 2);
  camp.donor_gifts_rm = rnd(Number(camp.donor_gifts_rm || 0) + amount, 2);
  camp.match_rm = rnd(Number(camp.match_rm || 0) + matchApplied, 2);
  state.events = state.events || [];
  state.events.push({
    type: "donate", campaign_id: cid, meta: { amount_rm: amount, matched: matchApplied, simulated: true },
    is_demo: 0, created_at: nowIso(),
  });
  state.audit_log.push({
    kind: "donation_simulated_success", created_at: nowIso(),
    detail: { campaign_id: cid, donation_id: donation.id, amount_rm: amount, match_applied_rm: matchApplied, fee_rm: fee, net_rm: net, risk_score: risk.risk_score, sponsor: sponsorName },
  });
  await saveState(env);
  const receipt = receiptFromDonation(state, donation);
  receipt.sponsor_name = sponsorName;
  receipt.duplicate = false;
  return json(receipt);
}

async function readJsonBody(request) {
  const len = Number(request.headers.get("Content-Length") || 0);
  if (len > 5 * 1024 * 1024) throw new Error("request body too large");
  const text = await request.text();
  if (!text) return {};
  const data = JSON.parse(text);
  if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("JSON body must be an object");
  return data;
}

async function handleApi(request, env, url) {
  const state = await loadState(env);
  const path = url.pathname;
  const method = request.method.toUpperCase();
  const ip = request.headers.get("CF-Connecting-IP") || request.headers.get("X-Forwarded-For") || "unknown";

  if (method === "GET") {
    if (path === "/api/health") {
      return json({
        status: "ok", service: "PawPledge", started_at: nowIso(), time: nowIso(),
        models: ["pawpularity_onnx_ridge", "adoption_hgb", "donor_logreg", "bot_logreg"],
        simulated_payments: true, mock_sponsors: true, runtime: "cloudflare-worker",
      });
    }
    if (path === "/api/meta") {
      return json({ ...meta, cost_default: costEstimate(meta, { mau: 1000 }) });
    }
    if (path === "/api/campaigns") {
      const sort = url.searchParams.get("sort") || "smart";
      const camps = listCampaigns(state, sort);
      return json({ campaigns: camps, count: camps.length });
    }
    if (path === "/api/queue") {
      const camps = listCampaigns(state, "smart");
      return json({
        queue: camps.map((c, i) => ({
          rank: i + 1, id: c.id, name: c.name, species: c.species, photo_url: c.photo_url,
          appeal_score: c.appeal_score, appeal_percentile: c.appeal_percentile,
          long_stay_prob: c.long_stay_prob, wait_label: c.wait_label, wait_tier: c.wait_tier,
          goal_rm: c.goal_rm, raised_rm: c.raised_rm, remaining_rm: c.remaining_rm,
          suggested_ask: c.suggested_ask, expected_rev_per_1000: c.expected_rev_per_1000,
          expected_conversion: c.expected_conversion, smart_score: c.smart_score,
          smart_components: c.smart_components, has_match: c.has_match, goal_met: c.goal_met,
        })),
        count: camps.length,
      });
    }
    if (path.startsWith("/api/campaigns/") && path.endsWith("/ask")) {
      const cid = path.split("/")[3] || "";
      const camp = (state.campaigns || []).find((c) => c.id === cid);
      if (!camp) return err(404, "campaign not found", "not_found");
      const returning = ["1", "true"].includes(url.searchParams.get("returning") || "0") ? 1 : 0;
      const channel = url.searchParams.get("channel") || "social";
      const c = serializeCampaign(state, camp);
      const ask = recommendAsk(donorModel, {
        appealPct: Number(c.appeal_percentile == null ? 0.5 : c.appeal_percentile),
        urgency: Number(c.long_stay_prob == null ? 0.5 : c.long_stay_prob),
        returning, channel, match: c.has_match ? 1 : 0,
      });
      return json({ ask, campaign_id: cid });
    }
    if (path.startsWith("/api/campaigns/")) {
      const cid = path.split("/")[3] || "";
      const camp = (state.campaigns || []).find((c) => c.id === cid);
      if (!camp) return err(404, "campaign not found", "not_found");
      return json({ campaign: serializeCampaign(state, camp, true) });
    }
    if (path === "/api/sponsors") return json(getSponsors(state));
    if (path === "/api/dashboard") return json(getDashboard(state));
    if (path === "/api/guard/simulate") {
      return json({ scenarios: simulateGuard(), note: "Scenarios are synthetic; model is calibrated on synthetic logs." });
    }
    if (path === "/api/cost") return json(costEstimate(meta, { mau: 1000 }));
    return err(404, "unknown API endpoint", "not_found");
  }

  if (method === "POST") {
    let body;
    try { body = await readJsonBody(request); }
    catch (e) { return err(400, String(e.message || "invalid JSON body"), "bad_request"); }

    if (path === "/api/campaigns") {
      const rl = guardRate(ip, "default"); if (rl) return rl;
      const rec = body.campaign && typeof body.campaign === "object" ? body.campaign : body;
      const name = sanitizeText(rec.name, 40);
      if (!name) return err(400, "name is required", "validation_error");
      const goal = Number(rec.goal_rm);
      if (!(goal >= 50 && goal <= 20000)) return err(400, "goal_rm must be between 50 and 20,000", "validation_error");
      const photoUrl = rec.photo_url || null;
      if (photoUrl && String(photoUrl).length > 1500000) return err(400, "photo too large", "invalid_photo");
      let id = sanitizeText(rec.id, 40) || "pet";
      if (!/^[a-z0-9-]+$/i.test(id)) id = "pet-" + Math.random().toString(16).slice(2, 6);
      let baseId = id, n = 1;
      while ((state.campaigns || []).some((c) => c.id === id)) { n += 1; id = `${baseId}-${n}`; }
      const record = {
        id, name,
        species: String(rec.species || "dog").toLowerCase() === "cat" ? "cat" : "dog",
        breed: sanitizeText(rec.breed || "Mixed Breed", 60),
        age_months: Math.max(0, Math.min(safeInt(rec.age_months, 6), 300)),
        gender_id: safeInt(rec.gender_id, 1), health_id: safeInt(rec.health_id, 1),
        vaccinated: safeInt(rec.vaccinated, 3), sterilized: safeInt(rec.sterilized, 3),
        fee_rm: safeInt(rec.fee_rm, 0), description: sanitizeText(rec.description, 600),
        story: sanitizeText(rec.story, 900),
        goal_rm: rnd(goal, 2), shelter_name: sanitizeText(rec.shelter_name || "Independent rescuer", 80),
        photo_url: photoUrl, photo_flags: rec.photo_flags || {},
        appeal_score: rec.appeal_score == null ? null : Number(rec.appeal_score),
        appeal_percentile: rec.appeal_percentile == null ? 0.5 : Number(rec.appeal_percentile),
        appeal_band: rec.appeal_band || null, appeal_quality: rec.appeal_quality || null,
        photo_tips: rec.photo_tips || [],
        wait_speed: safeInt(rec.wait_speed, 2), wait_label: sanitizeText(rec.wait_label || "8-30 days", 20),
        long_stay_prob: Number(rec.long_stay_prob == null ? 0.5 : rec.long_stay_prob),
        wait_tier: rec.wait_tier || "medium",
        expected_wait_days: Number(rec.expected_wait_days == null ? 30 : rec.expected_wait_days),
        wait_probs: rec.wait_probs || [],
        suggested_ask: safeInt(rec.suggested_ask, 25),
        expected_rev_per_1000: Number(rec.expected_rev_per_1000 || 0),
        expected_conversion: Number(rec.expected_conversion || 0),
        raised_rm: 0, donor_gifts_rm: 0, match_rm: 0, is_demo: 0, created_at: nowIso(),
      };
      state.campaigns = state.campaigns || [];
      state.campaigns.push(record);
      await saveState(env);
      return json({ campaign: serializeCampaign(state, record, true) }, 201);
    }

    if (path.startsWith("/api/campaigns/") && path.endsWith("/guess")) {
      const cid = path.split("/")[3] || "";
      const camp = (state.campaigns || []).find((c) => c.id === cid);
      if (!camp) return err(404, "campaign not found", "not_found");
      const guess = Number(body.guess_speed);
      if (!Number.isInteger(guess) || guess < 0 || guess > 4) return err(400, "guess_speed must be 0-4", "validation_error");
      const c = serializeCampaign(state, camp);
      const predicted = safeInt(c.wait_speed, 0);
      state.guesses = state.guesses || [];
      state.guesses.push({ campaign_id: cid, guess_label: String(guess), guess_correct: guess === predicted ? 1 : 0, created_at: nowIso() });
      state.events = state.events || [];
      state.events.push({ type: "guess", campaign_id: cid, meta: { guess }, is_demo: 0, created_at: nowIso() });
      const ask = recommendAsk(donorModel, {
        appealPct: Number(c.appeal_percentile == null ? 0.5 : c.appeal_percentile),
        urgency: Number(c.long_stay_prob == null ? 0.5 : c.long_stay_prob),
        returning: body.returning ? 1 : 0, channel: sanitizeText(body.channel || "social", 20),
        match: c.has_match ? 1 : 0,
      });
      await saveState(env);
      return json({
        campaign_id: cid, guess_speed: guess, predicted_speed: predicted,
        predicted_label: c.wait_label, long_stay_prob: c.long_stay_prob,
        probabilities: c.wait_probs, guess_matched_model: guess === predicted,
        message: guess === predicted ? "Nice read — you matched the model's most likely bucket." : "Interesting guess! Here is what the model sees for a pet like this.",
        ask,
        note: "Demo pets are synthetic profiles; reveal shows the model prediction, not a real adoption outcome.",
      });
    }

    if (path.startsWith("/api/campaigns/") && path.endsWith("/ask")) {
      const cid = path.split("/")[3] || "";
      const camp = (state.campaigns || []).find((c) => c.id === cid);
      if (!camp) return err(404, "campaign not found", "not_found");
      const c = serializeCampaign(state, camp);
      const ask = recommendAsk(donorModel, {
        appealPct: Number(c.appeal_percentile == null ? 0.5 : c.appeal_percentile),
        urgency: Number(c.long_stay_prob == null ? 0.5 : c.long_stay_prob),
        returning: body.returning ? 1 : 0, channel: sanitizeText(body.channel || "social", 20),
        match: c.has_match ? 1 : 0,
      });
      return json({ ask, campaign_id: cid });
    }

    if (path.startsWith("/api/campaigns/") && path.endsWith("/donate")) {
      const rl = guardRate(ip, "donate"); if (rl) return rl;
      const cid = path.split("/")[3] || "";
      return await handleDonate(request, env, state, cid, body, ip);
    }

    if (path === "/api/events") {
      const rl = guardRate(ip, "default"); if (rl) return rl;
      const allowed = new Set(["impression", "click", "guess", "share", "checkout_open"]);
      if (!allowed.has(body.type)) return err(400, "unknown event type", "validation_error");
      state.events = state.events || [];
      state.events.push({
        type: body.type, campaign_id: body.campaign_id || null,
        meta: body.meta && typeof body.meta === "object" ? body.meta : {},
        is_demo: 0, created_at: nowIso(),
      });
      await saveState(env);
      return json({ ok: true });
    }

    if (path === "/api/sponsors/pools") {
      const rl = guardRate(ip, "default"); if (rl) return rl;
      const name = sanitizeText(body.sponsor_name, 60);
      if (!name) return err(400, "sponsor_name is required", "validation_error");
      const amount = rnd(Number(body.pool_total_rm), 2);
      if (!(amount >= 50 && amount <= 20000)) return err(400, "pool_total_rm must be between 50 and 20,000", "validation_error");
      const blurb = sanitizeText(body.blurb || "Mock sponsor match pool", 160);
      const color = ["amber", "green", "blue", "rose"].includes(body.color) ? body.color : "amber";
      state.sponsor_pools = state.sponsor_pools || [];
      const id = state.next_pool_id || ((Math.max(0, ...state.sponsor_pools.map((p) => p.id)) + 1));
      state.next_pool_id = id + 1;
      state.sponsor_pools.push({
        id, sponsor_name: name, blurb, pool_total_rm: amount, pool_remaining_rm: amount,
        matched_rm: 0, is_mock: 1, color, created_at: nowIso(),
      });
      state.audit_log = state.audit_log || [];
      state.audit_log.push({ kind: "mock_sponsor_pool_created", created_at: nowIso(), detail: { id, sponsor_name: name, amount } });
      await saveState(env);
      return json(getSponsors(state), 201);
    }

    if (path === "/api/guard/check") {
      return json(assessRisk(botModel, meta.models.bot, body));
    }
    if (path === "/api/cost/estimate") {
      return json(costEstimate(meta, body));
    }
    return err(404, "unknown API endpoint", "not_found");
  }
  return err(405, "method not allowed", "method_not_allowed");
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    try {
      if (url.pathname.startsWith("/api/")) {
        return await handleApi(request, env, url);
      }
      return await env.ASSETS.fetch(request);
    } catch (e) {
      return err(500, "server error: " + (e && e.message ? e.message : String(e)), "internal_error");
    }
  },
};
