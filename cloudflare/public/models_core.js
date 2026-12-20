// Shared pure-JS model logic used by both the Cloudflare Worker and the browser demo.
// Mirrors petfinder/app/engine.py + features.py + service.py; validated against Python outputs.

export const ASK_GRID = [10, 25, 50, 100];
export const DONOR_CHANNELS = ["social", "direct", "email"];
export const IMPACT_TIERS = {
  10: "2 days of meals",
  25: "1 week of food",
  50: "Vaccination set",
  100: "Sterilisation + vet check",
};
export const ADOPTION_CAT_COLS = [
  "type", "breed1", "gender", "color1", "maturity", "fur",
  "vaccinated", "dewormed", "sterilized", "health", "state",
];
export const ADOPTION_NUM_COLS = [
  "has_breed2", "age_log", "age_zero", "fee_log", "fee_zero", "photo",
  "video", "qty", "desc_len", "desc_words", "excl", "upper_ratio",
  "pos_words", "neg_words", "no_desc",
];
export const ADOPTION_CLASS_LABELS = ["Same day", "1-7 days", "8-30 days", "31-90 days", "90+ days"];
export const ADOPTION_CLASS_MIDPOINTS = [0.5, 4.0, 19.0, 60.0, 135.0];
const POS_WORDS = [
  "love", "cute", "playful", "friendly", "sweet", "gentle", "healthy",
  "happy", "affectionate", "loyal", "calm", "good", "adorable", "active",
  "clever", "social", "trained", "vaccinated",
];
const NEG_WORDS = [
  "shy", "scared", "aggressive", "sick", "injury", "urgent", "abandoned",
  "malnourished", "skin", "tick", "flea", "disabled", "wound", "ill",
];

export function sigmoid(z) {
  if (z >= 0) { const e = Math.exp(-z); return 1 / (1 + e); }
  const e = Math.exp(z);
  return e / (1 + e);
}
export function rnd(v, d = 2) {
  const f = 10 ** d;
  return Math.round((Number(v) + Number.EPSILON) * f) / f;
}
export function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
export function safeInt(v, d = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? Math.trunc(n) : d;
}
export function safeFloat(v, d = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : d;
}
export function sanitizeText(value, maxLen = 600) {
  const text = String(value == null ? "" : value).replace(/\s+/g, " ").trim();
  return text.slice(0, maxLen);
}
export function impactForAmount(amount) {
  if (amount <= 10) return "2 days of meals";
  if (amount <= 25) return "1 week of food";
  if (amount <= 50) return "Vaccination set";
  return "Sterilisation + vet check";
}

// ---------------------------------------------------------------- donor model
export function donorFeatures(ctx) {
  const appeal = clamp(safeFloat(ctx.appeal, 0.5), 0, 1);
  const urgency = clamp(safeFloat(ctx.urgency, 0.5), 0, 1);
  const ask = clamp(safeFloat(ctx.ask, 25), 1, 500);
  const returning = clamp(safeFloat(ctx.returning, 0), 0, 1);
  const match = clamp(safeFloat(ctx.match, 0), 0, 1);
  const channel = String(ctx.channel || "social");
  return [
    appeal, urgency, returning, match, ask,
    (ask / 25.0 - 1.0) * (appeal - 0.5),
    (ask / 25.0 - 1.0) ** 2,
    channel === "direct" ? 1 : 0,
    channel === "email" ? 1 : 0,
    channel === "social" ? 1 : 0,
  ];
}
export function donorProb(model, ctx) {
  const x = donorFeatures(ctx);
  let z = model.intercept;
  for (let i = 0; i < x.length; i++) z += ((x[i] - model.mean[i]) / model.scale[i]) * model.coef[i];
  return sigmoid(z);
}
export function recommendAsk(model, opts = {}) {
  const appealPct = clamp(safeFloat(opts.appealPct, 0.5), 0, 1);
  const urgency = clamp(safeFloat(opts.urgency, 0.5), 0, 1);
  const returning = safeInt(opts.returning, 0) ? 1 : 0;
  const match = safeInt(opts.match, 0) ? 1 : 0;
  const channel = DONOR_CHANNELS.includes(opts.channel) ? opts.channel : "social";
  const completion = 0.92;
  const tiers = ASK_GRID.map((a) => {
    const p = donorProb(model, { appeal: appealPct, urgency, returning, match, channel, ask: a });
    return {
      ask: a,
      impact: IMPACT_TIERS[a],
      conversion_prob: rnd(p, 4),
      expected_rm_per_1000_impressions: rnd(p * a * completion * 1000, 1),
    };
  });
  let best = tiers[0];
  for (const t of tiers) if (t.expected_rm_per_1000_impressions > best.expected_rm_per_1000_impressions) best = t;
  return {
    recommended_ask: best.ask,
    recommended_impact: best.impact,
    expected_conversion: best.conversion_prob,
    expected_rm_per_1000_impressions: best.expected_rm_per_1000_impressions,
    tiers,
    context: {
      appeal_pct: rnd(appealPct, 3), urgency: rnd(urgency, 3),
      returning, channel, match,
    },
    model: "Donor propensity (logistic, synthetic-log calibrated)",
  };
}

// ------------------------------------------------------------------ bot model
export function botFeatures(features) {
  const req = Math.max(safeFloat(features.requests_per_min, 1.5), 0);
  const don = Math.max(safeFloat(features.donations_last_10min, 0), 0);
  const age = Math.max(safeFloat(features.session_age_sec, 60), 0);
  const honey = features.honeypot_filled ? 1 : 0;
  const ua = features.ua_is_bot ? 1 : 0;
  const dwell = Math.max(safeFloat(features.dwell_sec, 25), 0);
  const entropy = clamp(safeFloat(features.click_entropy, 0.7), 0, 1);
  const fail = clamp(safeFloat(features.failed_pay_rate, 0.03), 0, 1);
  const amt = Math.max(safeFloat(features.amount_vs_typical, 1.0), 0.05);
  return [
    Math.log1p(req), Math.log1p(don), Math.log1p(age), honey, ua,
    Math.log1p(dwell), entropy, fail, Math.log(amt),
  ];
}
export function botScore(model, features) {
  const x = botFeatures(features);
  let z = model.intercept;
  for (let i = 0; i < x.length; i++) z += ((x[i] - model.mean[i]) / model.scale[i]) * model.coef[i];
  return sigmoid(z);
}
export function assessRisk(model, modelMeta, features) {
  const score = botScore(model, features);
  const th = (modelMeta.decision_thresholds) || { review: 0.60, block: 0.85 };
  const reasons = [];
  let decision = "allow";
  if (features.honeypot_filled) { decision = "block"; reasons.push("honeypot_filled"); }
  if (safeFloat(features.requests_per_min, 0) > 120) { decision = "block"; reasons.push("rate_limit_120_per_min"); }
  if (safeFloat(features.donations_last_10min, 0) > 8) { decision = "block"; reasons.push("donation_velocity_8_per_10min"); }
  if (safeFloat(features.amount_rm, 0) > 500) { decision = "block"; reasons.push("single_donation_cap_rm500"); }
  if (features.ua_is_bot && safeFloat(features.requests_per_min, 0) > 30) { decision = "block"; reasons.push("bot_user_agent_with_traffic"); }
  if (score >= th.block) { decision = "block"; reasons.push("model_score_block"); }
  else if (score >= th.review) {
    if (decision === "allow") decision = "review";
    reasons.push("model_score_review");
  }
  if (features.step_up_verified && decision === "review") { decision = "allow"; reasons.push("step_up_passed"); }
  return {
    risk_score: rnd(score, 3),
    decision,
    reasons: reasons.length ? reasons : ["within_normal_limits"],
    model: "Bot/abuse risk (logistic, synthetic-log calibrated)",
  };
}

// --------------------------------------------------------------------- cost
export function costEstimate(meta, params = {}) {
  const p = params || {};
  const mau = Math.max(safeInt(p.mau, 1000), 1);
  const cards = Math.max(safeFloat(p.cards_per_user, 2.5), 0);
  const matchRatio = clamp(safeFloat(p.match_ratio, 0.30), 0, 1);
  const hosting = Math.max(safeFloat(p.hosting_usd, 6.0), 0);
  const infer = Math.max(safeFloat(p.inference_buffer_usd, 0.25), 0);
  const llm = Math.max(safeFloat(p.llm_usd, 0.0), 0);
  const fx = Math.max(safeFloat(p.fx_usd_myr, 4.5), 0.1);
  const policy = meta && meta.donor_policy ? meta.donor_policy : {};
  const defaultExp = policy.expected_rm_per_1000_impressions ? policy.expected_rm_per_1000_impressions.smart_ask : 372.7;
  const expPer1000 = safeFloat(p.expected_rm_per_1000_impressions, defaultExp) || defaultExp;
  const avgGift = safeFloat(p.avg_gift_rm, 35.0);
  const impressions = mau * cards;
  const gifts = impressions / 1000.0 * expPer1000;
  const match = gifts * matchRatio;
  const total = gifts + match;
  const costUsd = hosting + infer + llm;
  const costRm = costUsd * fx;
  const estDonations = avgGift > 0 ? gifts / avgGift : 0;
  const paymentFees = Math.max(estDonations, 0) * (avgGift * 0.029 + 1.0);
  return {
    inputs: {
      mau, cards_per_user: cards, match_ratio: matchRatio,
      hosting_usd: hosting, inference_buffer_usd: infer, llm_usd: llm,
      fx_usd_myr: fx, expected_rm_per_1000_impressions: rnd(expPer1000, 1),
      avg_gift_rm: avgGift,
    },
    cost: {
      hosting_usd: rnd(hosting, 2), inference_buffer_usd: rnd(infer, 2),
      llm_usd: rnd(llm, 2), total_usd_per_month: rnd(costUsd, 2),
      total_rm_per_month: rnd(costRm, 2), per_active_user_usd: rnd(costUsd / mau, 5),
      per_1000_active_users_usd: rnd(costUsd / mau * 1000, 2),
    },
    funds: {
      impressions: rnd(impressions, 0), donor_gifts_rm: rnd(gifts, 1),
      sponsor_match_rm: rnd(match, 1), total_funds_rm: rnd(total, 1),
      total_funds_usd: rnd(total / fx, 1), estimated_donations: rnd(estDonations, 1),
      payment_fees_passthrough_rm: rnd(paymentFees, 1),
    },
    ratios: {
      cost_as_pct_of_funds: rnd(total > 0 ? costRm / total * 100 : 0, 2),
      funds_per_usd_of_cost: rnd(costUsd > 0 ? (total / fx) / costUsd : 0, 1),
    },
    assumptions: [
      "Hosting = US$5/mo small VPS + US$1/mo domain amortised; Cloudflare free tier can lower this.",
      "Inference = classical models on CPU; budget US$0.25/mo covers ~1M requests of a few ms each.",
      "LLM cost = US$0 by default: campaign copy uses deterministic templates, no per-request LLM calls.",
      "Expected revenue per 1,000 impressions comes from the donor-propensity model on synthetic logs (~1.3% conversion, RM10-100 gifts); treat as a planning assumption, not a forecast.",
      "Payment processing (2.9% + RM1 per gift) is a pass-through fee deducted from donations, shown separately.",
      "FX assumption: US$1 = RM4.50.",
    ],
    model_basis: meta && meta.models ? {
      pawpularity: meta.models.pawpularity.chosen,
      adoption: meta.models.adoption.chosen,
      donor: meta.models.donor.metrics,
      bot: meta.models.bot.metrics,
    } : {},
  };
}

// ---------------------------------------------------------- adoption features
export function buildAdoptionFeatures(payload) {
  const p = payload || {};
  const species = String(p.species || "dog").toLowerCase();
  const typeId = p.type_id != null ? safeInt(p.type_id, species === "cat" ? 2 : 1) : (species === "cat" ? 2 : 1);
  const pickInt = (keys, d) => {
    for (const k of keys) {
      if (p[k] !== undefined && p[k] !== null && p[k] !== "") {
        const n = Number(p[k]);
        if (Number.isFinite(n)) return Math.trunc(n);
      }
    }
    return d;
  };
  const type = typeId;
  const breed1 = pickInt(["breed_id"], type === 2 ? 266 : 307);
  const breed2 = pickInt(["breed2_id"], 0);
  const gender = pickInt(["gender_id"], 1);
  const color1 = pickInt(["color_id"], 1);
  const maturity = pickInt(["maturity_id"], 2);
  const fur = pickInt(["fur_id"], 2);
  const vaccinated = pickInt(["vaccinated"], 3);
  const dewormed = pickInt(["dewormed"], 3);
  const sterilized = pickInt(["sterilized"], 3);
  const health = pickInt(["health"], 1);
  const quantity = pickInt(["quantity"], 1);
  const fee = pickInt(["fee_rm", "fee"], 0);
  const state = pickInt(["state_id"], 41326);
  const videoAmt = pickInt(["video_count", "video_amt"], 0);
  const photoAmt = pickInt(["photo_count", "photo_amt"], 3);
  const age = clamp(pickInt(["age_months", "age"], 6), 0, 255);
  const feeC = clamp(fee, 0, 3000);
  const photoC = clamp(photoAmt, 0, 60);
  const videoC = clamp(videoAmt, 0, 30);
  const qty = clamp(quantity, 0, 30);
  const desc = sanitizeText(p.description || p.story || "", 1200);
  const low = desc.toLowerCase();
  const posWords = POS_WORDS.reduce((acc, w) => acc + (low.includes(w) ? 1 : 0), 0);
  const negWords = NEG_WORDS.reduce((acc, w) => acc + (low.includes(w) ? 1 : 0), 0);
  const excl = (desc.match(/!/g) || []).length;
  const upper = [...desc].filter((c) => c >= "A" && c <= "Z").length;
  const words = desc.length ? desc.split(/\s+/).filter(Boolean).length : 0;
  const cats = [
    String(type), String(breed1), String(gender), String(color1), String(maturity),
    String(fur), String(vaccinated), String(dewormed), String(sterilized), String(health), String(state),
  ];
  const nums = [
    breed2 > 0 ? 1 : 0,
    Math.log1p(clamp(age, 0, 120)),
    age === 0 ? 1 : 0,
    Math.log1p(clamp(feeC, 0, 500)),
    feeC === 0 ? 1 : 0,
    Math.log1p(photoC),
    videoC > 0 ? 1 : 0,
    clamp(qty, 0, 10),
    Math.log1p(desc.length),
    Math.log1p(words),
    excl,
    upper / Math.max(desc.length, 1),
    posWords,
    negWords,
    desc.length === 0 ? 1 : 0,
  ];
  return { cats, nums };
}

export function predictAdoption(model, payload) {
  const { cats, nums } = buildAdoptionFeatures(payload);
  const x = new Array(26);
  for (let j = 0; j < model.cat_cols.length; j++) {
    const catsList = model.categories[j];
    const idx = catsList.indexOf(cats[j]);
    x[j] = idx >= 0 ? idx : -1;
  }
  for (let j = 0; j < model.num_cols.length; j++) x[model.cat_cols.length + j] = nums[j];
  const raw = model.baseline.slice();
  for (let it = 0; it < model.trees.length; it++) {
    const iterTrees = model.trees[it];
    for (let k = 0; k < iterTrees.length; k++) {
      const tree = iterTrees[k];
      let node = 0;
      let guard = 0;
      while (!tree.leaf[node] && guard++ < 100) {
        const f = tree.f[node];
        node = x[f] <= tree.t[node] ? tree.l[node] : tree.r[node];
      }
      raw[k] += tree.v[node];
    }
  }
  let mx = Math.max(...raw);
  const exps = raw.map((v) => Math.exp(v - mx));
  const sum = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((v) => v / sum);
  const longStay = probs[3] + probs[4];
  const expectedDays = probs.reduce((acc, p, i) => acc + p * model.class_midpoints_days[i], 0);
  let predSpeed = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[predSpeed]) predSpeed = i;
  const tier = longStay < 0.35 ? "low" : longStay < 0.6 ? "medium" : "high";
  return {
    available: true,
    predicted_speed: predSpeed,
    predicted_label: model.class_labels[predSpeed],
    long_stay_prob: rnd(longStay, 3),
    long_stay_tier: tier,
    expected_wait_days: rnd(expectedDays, 1),
    probabilities: probs.map((p, i) => ({ speed: i, label: model.class_labels[i], prob: rnd(p, 4) })),
    model: model.model || "HistGradientBoostingClassifier (ordinal-encoded categoricals)",
    caveat: model.caveat || "Associational estimate from 2019 PetFinder.my listings; use as a conversation starter, not a verdict.",
  };
}

// ------------------------------------------------------------------ story
export function generateStory(payload, appeal) {
  const p = payload || {};
  const name = sanitizeText(p.name || "This rescue", 40);
  const species = String(p.species || "dog").toLowerCase() === "cat" ? "cat" : "dog";
  const breed = sanitizeText(p.breed || ("mixed-breed " + species), 60);
  const ageN = safeInt(p.age_months, 6);
  const ageTxt = ageN < 24 ? `${ageN} month${ageN !== 1 ? "s" : ""}` : `${Math.floor(ageN / 12)} year${Math.floor(ageN / 12) !== 1 ? "s" : ""}`;
  const shelter = sanitizeText(p.shelter_name || "our rescue", 80);
  const desc = sanitizeText(p.description || "", 400);
  let goalN = safeInt(p.goal_rm, 400);
  if (!Number.isFinite(goalN) || goalN <= 0) goalN = 400;
  let waitLine = "";
  if (appeal && appeal.available) {
    const pct = Math.round((appeal.percentile || 0.5) * 100);
    waitLine = ` ${name} scores ${Number(appeal.score).toFixed(0)}/100 on our photo-appeal model (top ${Math.max(100 - pct, 1)}% of 9,912 starter pets).`;
  }
  let base = `${name} is a ${ageTxt} ${breed} in the care of ${shelter}.`;
  if (desc) base += " " + desc.replace(/\.+$/, "") + ".";
  else base += ` Every day of care costs food, litter or vet checks, and ${name} needs a little help while waiting for a forever home.`;
  return base + waitLine + ` Your gift goes straight to ${name}'s care; our sponsor match doubles the first part of the goal until RM${goalN} is reached.`;
}

export function campaignPriority(donorModel, opts) {
  const remaining = Math.max(Number(opts.goal_rm || 0) - Number(opts.raised_rm || 0), 0);
  if (remaining <= 0) {
    return { expected_rm_per_1000_impressions: 0.0, suggested_ask: 25, expected_conversion: 0.0, remaining_rm: 0.0, reason: "goal_met" };
  }
  const ask = recommendAsk(donorModel, {
    appealPct: opts.appeal_pct, urgency: opts.long_stay_prob, returning: 0,
    channel: "social", match: opts.has_match ? 1 : 0,
  });
  return {
    expected_rm_per_1000_impressions: ask.expected_rm_per_1000_impressions,
    suggested_ask: ask.recommended_ask,
    expected_conversion: ask.expected_conversion,
    remaining_rm: rnd(remaining, 1),
    reason: "goal_open",
  };
}
