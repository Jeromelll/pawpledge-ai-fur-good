import * as PawEngine from "./pawengine.js";
/* PawPledge frontend — vanilla JS SPA, no build step, no external CDN. */
(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const view = $("#view");
  const header = $("#site-header");
  const footer = $("#site-footer");
  const modalRoot = $("#modal-root");
  const toastRoot = $("#toast-root");

  const state = {
    meta: null,
    renderToken: 0,
    returning: localStorage.getItem("pp_returning") === "1",
    currentCampaign: null,
    currentAsk: null,
    selectedGuess: null,
    checkout: null,
    stepUp: false,
    studioPhoto: null,
    studioScore: null,
    studioBusy: false,
    clickEntropy: 0.7,
    pageEnteredAt: Date.now(),
  };

  const CHANNEL = (new URLSearchParams(location.search).get("channel") || "social").toLowerCase();
  const GUESS_LABELS = ["Same day", "1–7 days", "8–30 days", "31–90 days", "90+ days"];
  const BREEDS = {
    dog: [[307, "Mixed Breed"], [141, "Labrador Retriever"], [109, "Golden Retriever"], [205, "Shih Tzu"], [179, "Poodle"]],
    cat: [[266, "Domestic Short Hair"], [265, "Domestic Medium Hair"], [264, "Domestic Long Hair"], [299, "Tabby"], [285, "Persian"], [292, "Siamese"], [276, "Maine Coon"]],
  };

  // ------------------------------------------------------------ utilities
  function esc(v) {
    return String(v == null ? "" : v)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function fmtRM(v, digits) {
    const n = Number(v || 0);
    const d = digits == null ? (Math.abs(n % 1) > 0.001 ? 2 : 0) : digits;
    return "RM " + n.toLocaleString("en-MY", { minimumFractionDigits: d, maximumFractionDigits: d });
  }
  function fmtNum(v, d = 2) { return Number(v || 0).toFixed(d); }
  function pct(v, d = 0) { return (Number(v || 0) * 100).toFixed(d) + "%"; }
  function timeAgo(iso) {
    if (!iso) return "";
    const diff = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
    if (diff < 60) return "just now";
    if (diff < 3600) return Math.floor(diff / 60) + "m ago";
    if (diff < 86400) return Math.floor(diff / 3600) + "h ago";
    return Math.floor(diff / 86400) + "d ago";
  }
  function idemKey() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    return "pp-" + Date.now() + "-" + Math.random().toString(36).slice(2, 10);
  }
  function toast(msg) {
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    toastRoot.appendChild(el);
    setTimeout(() => el.remove(), 3200);
  }
  async function api(path, opts = {}) {
    const init = { method: opts.method || "GET", headers: { ...(opts.headers || {}) } };
    if (opts.body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(opts.body);
    }
    const res = await fetch(path, init);
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      const msg = (data && (data.message || data.error)) || ("Request failed (" + res.status + ")");
      const err = new Error(msg);
      err.status = res.status;
      err.data = data || {};
      throw err;
    }
    return data;
  }
  function logEvent(type, campaignId, meta) {
    api("/api/events", { method: "POST", body: { type, campaign_id: campaignId || null, meta: meta || {} } }).catch(() => {});
  }
  function loadingHTML(text) {
    return `<div class="loading"><span class="spinner"></span><span>${esc(text || "Loading…")}</span></div>`;
  }
  function notFoundHTML(title, msg) {
    return `<div class="empty-state card fade-in"><h2>${esc(title)}</h2><p>${esc(msg)}</p>
      <a class="btn btn-primary mt-2" href="#/pets">Browse pets</a></div>`;
  }

  // Track simple pointer-interval entropy for the bot-risk model.
  (function trackEntropy() {
    const gaps = [];
    let last = 0;
    window.addEventListener("mousemove", () => {
      const now = performance.now();
      if (last && gaps.length < 30) gaps.push(Math.min(now - last, 2000));
      last = now;
      if (gaps.length >= 8) {
        const bins = {};
        gaps.forEach(g => { const b = Math.floor(g / 80); bins[b] = (bins[b] || 0) + 1; });
        let h = 0;
        Object.values(bins).forEach(c => { const p = c / gaps.length; if (p > 0) h -= p * Math.log2(p); });
        const maxH = Math.log2(Math.max(Object.keys(bins).length, 2));
        state.clickEntropy = Math.max(0.05, Math.min(1, h / maxH));
      }
    }, { passive: true });
  })();

  // ---------------------------------------------------------- header/footer
  const NAV = [
    ["#/pets", "Pets", "pets"],
    ["#/studio", "Shelter Studio", "studio"],
    ["#/sponsors", "Sponsors", "sponsors"],
    ["#/ops", "Trust & Cost", "ops"],
    ["#/impact", "How it works", "impact"],
  ];
  function renderHeader() {
    const hash = location.hash || "#/";
    header.innerHTML = `<div class="header-inner">
      <a class="brand" href="#/">
        <span class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 64 64" fill="#FBF7F1"><ellipse cx="32" cy="40" rx="13" ry="10"/><ellipse cx="17" cy="27" rx="5" ry="6.5"/><ellipse cx="27" cy="19" rx="5" ry="6.5"/><ellipse cx="38" cy="19" rx="5" ry="6.5"/><ellipse cx="48" cy="27" rx="5" ry="6.5"/></svg>
        </span>
        <span>PawPledge<small>AI Fur Good · 2026-27</small></span>
      </a>
      <nav class="nav" aria-label="Main navigation">
        ${NAV.map(([href, label, key]) => {
          const active = (key === "pets" && (hash.startsWith("#/pet/") || hash.startsWith("#/pets"))) ||
                         (key !== "pets" && hash.startsWith(href));
          return `<a href="${href}" class="${active ? "active" : ""}">${label}</a>`;
        }).join("")}
      </nav>
      <span class="demo-pill" title="No real payments are processed and all sponsors are invented mock brands."><span class="demo-dot"></span>Demo · simulated payments</span>
    </div>`;
  }
  function renderFooter() {
    footer.innerHTML = `<div class="footer-inner">
      <div><strong>PawPledge</strong> — a working AI fundraising demo for PetFinder.my, shelters and rescuers.<br>
      Simulated payments · mock sponsor brands · no PetFinder.my scraping.</div>
      <div class="small">Models: EfficientNet-B0 + Ridge (appeal) · HistGradientBoosting (adoption speed) · Logistic (donor ask, bot risk)<br>
      Data: PetFinder.my Pawpularity (9,912) & Adoption Prediction (14,993) starter datasets. Public demo photos: CC-licensed Wikimedia Commons (<a href="/PHOTO_CREDITS.md" target="_blank" rel="noopener">credits</a>). <a href="https://github.com/Jeromelll/pawpledge-ai-fur-good" target="_blank" rel="noopener">GitHub</a> · <a href="https://pawpledge.jiamu970214.workers.dev">Live demo</a></div>
    </div>`;
  }

  // --------------------------------------------------------------- modal
  function openModal(html) {
    modalRoot.innerHTML = `<div class="modal-backdrop" role="dialog" aria-modal="true"><div class="modal">${html}</div></div>`;
    const backdrop = $(".modal-backdrop", modalRoot);
    backdrop.addEventListener("click", (e) => { if (e.target === backdrop) closeModal(); });
    document.addEventListener("keydown", escClose);
  }
  function escClose(e) { if (e.key === "Escape") closeModal(); }
  function closeModal() {
    modalRoot.innerHTML = "";
    document.removeEventListener("keydown", escClose);
  }
  modalRoot.addEventListener("click", (e) => {
    if (e.target.closest(".js-close-modal")) closeModal();
  });

  // ------------------------------------------------------------ components
  function waitBadge(tier, prob) {
    const label = tier === "high" ? "Long-stay risk: high" : tier === "medium" ? "Long-stay risk: medium" : "Long-stay risk: low";
    const cls = tier === "high" ? "badge-orange" : tier === "medium" ? "badge-amber" : "badge-green";
    return `<span class="badge ${cls}">${esc(label)} · ${pct(prob)}</span>`;
  }
  function charmBadge(score) {
    if (score == null) return `<span class="badge badge-gray">Charm not scored</span>`;
    return `<span class="badge badge-green">Charm ${fmtNum(score, 0)}/100</span>`;
  }
  function progressHTML(c) {
    return `<div class="progress ${c.goal_met ? "" : "orange"}"><span style="width:${Math.min(c.progress_pct, 100)}%"></span></div>
      <div class="progress-row"><span><strong>${fmtRM(c.raised_rm)}</strong> raised of ${fmtRM(c.goal_rm)}</span><span>${c.goal_met ? "Goal reached 🎉" : fmtRM(c.remaining_rm) + " to go"}</span></div>`;
  }
  function petCardHTML(c) {
    const risk = c.wait_tier === "high" ? "badge-orange" : c.wait_tier === "medium" ? "badge-amber" : "badge-green";
    return `<article class="pet-card fade-in">
      <a class="photo-wrap" href="#/pet/${encodeURIComponent(c.id)}" aria-label="Meet ${esc(c.name)}">
        ${c.photo_url ? `<img src="${esc(c.photo_url)}" alt="${esc(c.name)}" loading="lazy" />` : `<div style="display:grid;place-items:center;height:100%;color:var(--muted)">No photo</div>`}
        <div class="photo-top">${charmBadge(c.appeal_score)}<span class="badge ${risk}">${c.wait_tier === "high" ? "Urgent" : c.wait_tier === "medium" ? "Medium wait" : "Quick adoption"}</span></div>
        ${c.has_match ? `<div class="photo-bottom"><span class="badge badge-amber">2× match active</span></div>` : ""}
      </a>
      <div class="pet-card-body">
        <div class="pet-card-head"><h3>${esc(c.name)}</h3><span class="badge badge-gray">${c.species === "cat" ? "Cat" : "Dog"}</span></div>
        <div class="pet-meta">${esc(c.breed)} · ${c.age_months} mo · ${esc(c.shelter_name)}</div>
        <p class="pet-story">${esc(c.story)}</p>
        ${progressHTML(c)}
        <div class="pet-card-foot">
          <span class="small muted">Smart ask <strong>${fmtRM(c.suggested_ask)}</strong></span>
          <a class="btn btn-primary btn-sm" href="#/pet/${encodeURIComponent(c.id)}">Meet ${esc(c.name)}</a>
        </div>
      </div>
    </article>`;
  }
  function probBarsHTML(probs, predictedSpeed) {
    return `<div class="prob-bars">${(probs || []).map(p => {
      const width = Math.max(2, Math.round((p.prob || 0) * 100));
      const cls = p.speed === predictedSpeed ? "prob-track pred" : "prob-track";
      return `<div class="prob-row"><span>${esc(p.label)}</span><span class="${cls}"><span style="width:${width}%"></span></span><span class="mono">${pct(p.prob)}</span></div>`;
    }).join("")}</div>`;
  }
  function tipsHTML(tips) {
    if (!tips || !tips.length) return `<p class="small muted">No photo tips yet — add a photo and tick what is visible.</p>`;
    return `<ul class="tip-list">${tips.map(t => `<li><span class="tip-icon ${t.kind === "flag" && t.direction === "avoid" ? "warn" : ""}">${t.kind === "flag" && t.direction === "avoid" ? "!" : "✓"}</span><span>${esc(t.text)}</span></li>`).join("")}</ul>`;
  }
  function askTiersHTML(ask, campaignId, compact) {
    if (!ask) return "";
    return `<div class="ask-amount-row">
      ${ask.tiers.map(t => {
        const rec = t.ask === ask.recommended_ask;
        return `<button type="button" class="ask-btn js-give-btn ${rec ? "recommended" : ""}" data-amount="${t.ask}" data-campaign="${esc(campaignId)}">
          ${rec ? `<span class="rec-tag">SUGGESTED</span>` : ""}
          RM ${t.ask}<small>${esc(t.impact)}</small>
        </button>`;
      }).join("")}
    </div>
    ${compact ? "" : `<p class="ask-note">Suggested amount comes from the donor-propensity model (context: ${esc(ask.context.channel)} channel, ${ask.context.returning ? "returning" : "new"} donor, ${ask.context.match ? "match active" : "no match"}). Expected conversion ${pct(ask.expected_conversion, 1)}; expected ${fmtRM(ask.expected_rm_per_1000_impressions, 0)} per 1,000 card views.</p>`}
    <p class="ask-note"><a href="#" class="js-custom-give" data-campaign="${esc(campaignId)}">Or enter a custom amount</a></p>`;
  }

  // --------------------------------------------------------------- checkout
  function openCheckout(campaign, amount) {
    if (!campaign) return;
    if (campaign.goal_met) { toast("This campaign has already reached its goal."); return; }
    state.checkout = { campaign, amount: amount || campaign.suggested_ask || 25 };
    state.stepUp = false;
    logEvent("click", campaign.id, { amount: state.checkout.amount });
    renderCheckoutModal();
  }
  function renderCheckoutModal() {
    const { campaign, amount } = state.checkout;
    const amt = Number(amount);
    const fee = Math.min(amt * 0.029 + 1, amt);
    const match = campaign.has_match ? Math.min(amt, campaign.remaining_rm, campaign.match_remaining_pool_rm || amt) : 0;
    openModal(`
      <button class="close-x js-close-modal" aria-label="Close">✕</button>
      <h2>Give to ${esc(campaign.name)}</h2>
      <p class="small muted">Demo checkout — no real charge, no card details are collected or stored.</p>
      <div class="checkout-summary">
        <div class="checkout-line"><span>Your gift (simulated)</span><strong>${fmtRM(amt)}</strong></div>
        <div class="checkout-line"><span>Payment processing fee (2.9% + RM1, pass-through)</span><span>−${fmtRM(fee)}</span></div>
        ${match > 0 ? `<div class="checkout-line"><span>Sponsor match (${esc(campaign.match_sponsor || "match pool")})</span><strong>+${fmtRM(match)}</strong></div>` : ""}
        <div class="checkout-line total"><span>Estimated to reach ${esc(campaign.name)}</span><strong>${fmtRM(amt - fee + match)}</strong></div>
        <div class="checkout-line small muted"><span>Impact</span><span>${esc(impactLabel(amt))}</span></div>
      </div>
      <form id="checkout-form" novalidate>
        <div class="field mb-2">
          <label for="co-amount">Gift amount (RM)</label>
          <select id="co-amount" name="amount">
            ${[10, 25, 50, 100, 250].map(v => `<option value="${v}" ${v === amt ? "selected" : ""}>RM ${v} — ${esc(impactLabel(v))}</option>`).join("")}
            ${![10, 25, 50, 100, 250].includes(amt) ? `<option value="${amt}" selected>RM ${amt} — custom</option>` : ""}
          </select>
        </div>
        <div class="field mb-2">
          <label for="co-name">Your name (optional)</label>
          <input id="co-name" name="donor_name" type="text" maxlength="40" placeholder="Anonymous" autocomplete="given-name" />
        </div>
        <div class="field mb-2">
          <label for="co-msg">Short message (optional)</label>
          <input id="co-msg" name="message" type="text" maxlength="160" placeholder="Get well soon, ${esc(campaign.name)}!" />
        </div>
        <div class="honeypot" aria-hidden="true">
          <label for="co-website">Website</label>
          <input id="co-website" name="website" type="text" tabindex="-1" autocomplete="off" />
        </div>
        <div class="notice mb-2 small">Simulated payment: clicking below records a demo donation in the local ledger. No money moves.</div>
        <div class="modal-actions">
          <button type="button" class="btn btn-secondary js-close-modal">Cancel</button>
          <button type="submit" class="btn btn-orange" id="co-submit">Pay ${fmtRM(amt)} (simulated)</button>
        </div>
      </form>
    `);
    const form = $("#checkout-form");
    const amtSel = $("#co-amount");
    amtSel.addEventListener("change", () => {
      state.checkout.amount = Number(amtSel.value);
      renderCheckoutModal();
    });
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      submitDonation({
        amount_rm: Number(amtSel.value),
        donor_name: $("#co-name").value.trim(),
        message: $("#co-msg").value.trim(),
        honeypot_filled: $("#co-website").value.trim().length > 0,
        dwell_sec: Math.round((Date.now() - state.pageEnteredAt) / 1000),
        session_age_sec: Math.round(performance.now() / 1000),
        click_entropy: state.clickEntropy,
        channel: CHANNEL,
        returning: state.returning,
        step_up_verified: state.stepUp,
        idempotency_key: idemKey(),
      });
    });
  }
  function impactLabel(amount) {
    if (amount <= 10) return "2 days of meals";
    if (amount <= 25) return "1 week of food";
    if (amount <= 50) return "Vaccination set";
    if (amount <= 100) return "Sterilisation + vet check";
    return "Full vet course + 1 month care";
  }
  async function submitDonation(payload) {
    const btn = $("#co-submit");
    if (btn) { btn.disabled = true; btn.textContent = "Processing simulated payment…"; }
    const campaign = state.checkout.campaign;
    try {
      const receipt = await api(`/api/campaigns/${encodeURIComponent(campaign.id)}/donate`, { method: "POST", body: payload });
      state.returning = true;
      localStorage.setItem("pp_returning", "1");
      showReceipt(receipt, campaign);
    } catch (err) {
      if (err.status === 403 && err.data && err.data.code === "verification_required") {
        renderStepUpModal(err.data);
      } else if (err.status === 403 && err.data && err.data.code === "blocked") {
        openModal(`<button class="close-x js-close-modal" aria-label="Close">✕</button>
          <h2>Blocked by trust &amp; safety</h2>
          <p class="small muted">This simulated checkout was blocked to protect the platform from bots or abuse.</p>
          <div class="notice red small">Reasons: ${esc((err.data.risk && err.data.risk.reasons || ["risk_model"]).join(", "))} · risk score ${esc(err.data.risk && err.data.risk.risk_score)}</div>
          <div class="modal-actions"><button type="button" class="btn btn-secondary js-close-modal">Close</button></div>`);
      } else {
        toast(err.message || "Could not process donation");
        if (btn) { btn.disabled = false; btn.textContent = "Try again"; }
      }
    }
  }
  function renderStepUpModal(data) {
    openModal(`<button class="close-x js-close-modal" aria-label="Close">✕</button>
      <h2>One quick check</h2>
      <p class="small muted">Our abuse guard flagged this request for extra verification (risk score ${esc(data.risk && data.risk.risk_score)}). In production this would be a 3-D Secure / OTP step; in this demo, confirm below.</p>
      <div class="notice blue small mb-2">Reasons: ${esc((data.risk && data.risk.reasons || []).join(", "))}</div>
      <div class="modal-actions">
        <button type="button" class="btn btn-secondary js-close-modal">Cancel</button>
        <button type="button" class="btn btn-primary" id="step-up-btn">I'm human — continue</button>
      </div>`);
    $("#step-up-btn").addEventListener("click", () => {
      state.stepUp = true;
      renderCheckoutModal();
      const form = $("#checkout-form");
      if (form) {
        // resubmit with same idempotency semantics (new key is fine because previous was blocked)
        form.dispatchEvent(new Event("submit", { cancelable: true }));
      }
    });
  }
  function showReceipt(receipt, campaign) {
    const shareUrl = location.origin + "/#/pet/" + encodeURIComponent(campaign.id);
    openModal(`<div class="receipt">
      <button class="close-x js-close-modal" aria-label="Close">✕</button>
      <div class="receipt-badge">✓</div>
      <h2>Thank you, ${esc(receipt.donor_name || "friend")}!</h2>
      <p class="small muted">Simulated payment recorded — no real money moved.</p>
      <div class="checkout-summary">
        <div class="checkout-line"><span>Your gift</span><strong>${fmtRM(receipt.amount_rm)}</strong></div>
        <div class="checkout-line"><span>Processing fee (pass-through)</span><span>−${fmtRM(receipt.processing_fee_rm)}</span></div>
        <div class="checkout-line"><span>Sponsor match${receipt.sponsor_name ? " (" + esc(receipt.sponsor_name) + ")" : ""}</span><strong>+${fmtRM(receipt.match_applied_rm)}</strong></div>
        <div class="checkout-line total"><span>Total to ${esc(campaign.name)}</span><strong>${fmtRM(receipt.total_to_campaign_rm)}</strong></div>
        <div class="checkout-line"><span>Estimated impact</span><strong>${esc(receipt.impact)}</strong></div>
        ${receipt.campaign ? `<div class="checkout-line"><span>${esc(campaign.name)}'s progress</span><strong>${fmtRM(receipt.campaign.raised_rm)} / ${fmtRM(receipt.campaign.goal_rm)}</strong></div>` : ""}
      </div>
      <p class="small">Receipt #${receipt.donation_id} · ${esc(timeAgo(receipt.created_at))}</p>
      <div class="share-link">
        <input id="share-url" readonly value="${esc(shareUrl)}" aria-label="Share link" />
        <button class="btn btn-secondary btn-sm" id="copy-share" type="button">Copy link</button>
      </div>
      <div class="modal-actions">
        <button type="button" class="btn btn-secondary js-close-modal" id="receipt-done">Back to ${esc(campaign.name)}</button>
        <a class="btn btn-primary" href="#/pets" onclick="return true" id="receipt-more">Help another pet</a>
      </div>
    </div>`);
    const copyBtn = $("#copy-share");
    if (copyBtn) copyBtn.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(shareUrl); toast("Link copied"); } catch (e) { toast("Copy failed — select the link instead"); }
      logEvent("share", campaign.id, {});
    });
    const done = $("#receipt-done");
    if (done) done.addEventListener("click", () => { closeModal(); renderRoute(); });
    const more = $("#receipt-more");
    if (more) more.addEventListener("click", () => closeModal());
  }

  // Global delegation for give buttons (tiers on pet page and reveal)
  document.addEventListener("click", (e) => {
    const give = e.target.closest(".js-give-btn");
    if (give) {
      e.preventDefault();
      const cid = give.dataset.campaign;
      if (state.currentCampaign && state.currentCampaign.id === cid) openCheckout(state.currentCampaign, Number(give.dataset.amount));
      else if (cid) openCheckout(state.currentCampaign || { id: cid, name: "this pet", has_match: false, goal_met: false, remaining_rm: 0, suggested_ask: 25 }, Number(give.dataset.amount));
      return;
    }
    const custom = e.target.closest(".js-custom-give");
    if (custom) {
      e.preventDefault();
      const cid = custom.dataset.campaign;
      if (state.currentCampaign && state.currentCampaign.id === cid) {
        state.checkout = { campaign: state.currentCampaign, amount: 35 };
        state.stepUp = false;
        renderCheckoutModal();
      }
    }
  });

  // ------------------------------------------------------------------ home
  async function renderHome(token) {
    view.innerHTML = loadingHTML("Loading PawPledge…");
    const [campsRes, meta] = await Promise.all([api("/api/campaigns?sort=smart"), getMeta()]);
    if (token !== state.renderToken) return;
    state.meta = meta;
    const camps = campsRes.campaigns || [];
    const featured = camps.filter(c => !c.goal_met).slice(0, 3);
    const cost = meta.cost_default;
    const nPhotos = meta.models.pawpularity.n_train;
    const nAdopt = meta.models.adoption.n_train;
    view.innerHTML = `
      <section class="hero fade-in">
        <div>
          <span class="kicker">PetFinder.my · AI Fur Good</span>
          <h1>Turn every <em>“aww”</em> into meals, meds and a second chance.</h1>
          <p class="lede">PawPledge is a working digital fundraising system for PetFinder.my, shelters and individual rescuers. A vision model scores each pet's photo appeal, an adoption model flags long-stay risk, and a donor model picks the ask that raises the most — all with local models and no per-request LLM bills.</p>
          <div class="hero-actions">
            <a class="btn btn-primary btn-lg" href="#/pets">Meet the pets</a>
            <a class="btn btn-secondary btn-lg" href="#/studio">Open Shelter Studio</a>
          </div>
          <div class="pill-row mt-3">
            <span class="badge badge-green">${nPhotos.toLocaleString()} pet photos</span>
            <span class="badge badge-green">${nAdopt.toLocaleString()} adoption profiles</span>
            <span class="badge badge-amber">Simulated checkout · mock sponsors</span>
          </div>
        </div>
        <div class="hero-art">
          <div class="hero-photo-grid">
            <figure><img src="/photos/luna.jpg" alt="Luna, a rescue puppy" /><figcaption>Luna · charm ${fmtNum((camps.find(c => c.id === "luna") || {}).appeal_score, 0)}/100</figcaption></figure>
            <figure><img src="/photos/milo.jpg" alt="Milo, a rescue puppy" /><figcaption>Milo · charm ${fmtNum((camps.find(c => c.id === "milo") || {}).appeal_score, 0)}/100</figcaption></figure>
            <figure><img src="/photos/coco.jpg" alt="Coco, a rescue puppy" /><figcaption>Coco · charm ${fmtNum((camps.find(c => c.id === "coco") || {}).appeal_score, 0)}/100</figcaption></figure>
            <figure><img src="/photos/mochi.jpg" alt="Mochi, a rescue cat" /><figcaption>Mochi · charm ${fmtNum((camps.find(c => c.id === "mochi") || {}).appeal_score, 0)}/100</figcaption></figure>
          </div>
          <div class="hero-art-note">Guess how long a pet like this waits, then give — the model recommends the ask that raises the most per view. Demo pet profiles are synthetic; public demo photos are CC-licensed / public-domain images from Wikimedia Commons (see PHOTO_CREDITS.md).</div>
        </div>
      </section>

      <section class="grid-4 mt-3">
        <div class="stat"><div class="label">Trained on</div><div class="value">${(nPhotos + nAdopt).toLocaleString()}</div><div class="sub">official starter pet records</div></div>
        <div class="stat"><div class="label">Photo appeal</div><div class="value">${fmtNum(meta.models.pawpularity.chosen.rmse, 1)} RMSE</div><div class="sub">vs ${fmtNum(meta.models.pawpularity.baseline_mean.rmse, 1)} mean baseline</div></div>
        <div class="stat"><div class="label">Long-stay AUC</div><div class="value">${fmtNum(meta.models.adoption.chosen.long_stay_auc, 2)}</div><div class="sub">adoption-speed model, 5-fold CV</div></div>
        <div class="stat"><div class="label">Cost / 1,000 users</div><div class="value">US$${fmtNum(cost.cost.per_1000_active_users_usd, 2)}</div><div class="sub">per month vs ${fmtRM(cost.funds.total_funds_rm, 0)} expected funds</div></div>
      </section>

      <div class="section-head">
        <div><h2>How PawPledge works</h2><p>Three steps, four small models, zero paid API calls.</p></div>
      </div>
      <section class="steps">
        <div class="step"><div class="step-num">1</div><h3>Rescuer posts a pet</h3><p>The vision model reads the photo and predicts a 1–100 Charm score; the adoption model estimates long-stay risk; the photo coach suggests a better shot.</p></div>
        <div class="step"><div class="step-num">2</div><h3>Donor plays Guess &amp; Give</h3><p>A 10-second guess about waiting time unlocks the pet's story and a smart ask, chosen by the donor-propensity model for the visitor's context.</p></div>
        <div class="step"><div class="step-num">3</div><h3>Sponsors double the first gifts</h3><p>Local mock sponsors fund match pools; the guard checks every simulated checkout for bots, caps and velocity. Money flows to verified shelters.</p></div>
      </section>

      <div class="section-head">
        <div><h2>Pets raising now</h2><p>Ranked by the smart-priority engine: predicted gift value per 1,000 views.</p></div>
        <a class="btn btn-secondary btn-sm" href="#/pets">See all pets →</a>
      </div>
      <section class="pet-grid">${featured.map(petCardHTML).join("") || `<div class="empty-state">No campaigns yet.</div>`}</section>

      <div class="section-head"><div><h2>Built for the rubric</h2><p>What judges can verify in the app and the notebook.</p></div></div>
      <section class="grid-3">
        <div class="card card-accent"><h3>Data science that does real work</h3><p class="small muted">Photo appeal drives ranking and photo coaching; adoption speed drives urgency; donor propensity drives the ask; bot risk guards checkout. Every model has CV metrics vs a baseline and honest error analysis.</p><a class="small" href="#/ops">Model cards &amp; guard →</a></div>
        <div class="card card-accent"><h3>Viable fundraising &amp; safeguards</h3><p class="small muted">Donor micro-gifts + sponsor match pools + optional Rescue Pro (RM29/mo, digital-only). Caps, rate limits, honeypot, idempotency, risk scoring and an audit log protect the flow.</p><a class="small" href="#/impact">Money flow &amp; impact →</a></div>
        <div class="card card-accent"><h3>Cheap to run</h3><p class="small muted">One 20 MB vision backbone, three scikit-learn models, SQLite, template copy. No per-request LLM. US$${fmtNum(cost.cost.per_1000_active_users_usd, 2)}/month per 1,000 active users vs ${fmtRM(cost.funds.total_funds_rm, 0)} expected monthly funds.</p><a class="small" href="#/ops">Cost calculator →</a></div>
      </section>
    `;
  }

  // ------------------------------------------------------------------ pets
  async function renderPets(token) {
    view.innerHTML = loadingHTML("Fetching pets…");
    const res = await api("/api/campaigns?sort=smart");
    if (token !== state.renderToken) return;
    const all = res.campaigns || [];
    const filter = new URLSearchParams((location.hash.split("?")[1] || "")).get("species") || "all";
    const sort = new URLSearchParams((location.hash.split("?")[1] || "")).get("sort") || "smart";
    let camps = all.filter(c => filter === "all" || c.species === filter);
    if (sort === "urgent") camps = camps.slice().sort((a, b) => b.long_stay_prob - a.long_stay_prob);
    else if (sort === "new") camps = camps.slice().sort((a, b) => (b.created_at || "").localeCompare(a.created_at || ""));
    else camps = camps.slice().sort((a, b) => b.smart_score - a.smart_score);
    view.innerHTML = `
      <div class="section-head" style="margin-top:0">
        <div><h1 style="font-size:clamp(1.8rem,3.5vw,2.5rem)">Pets waiting for a little help</h1>
        <p>Every card shows a model-estimated charm score and wait risk. All payments are simulated.</p></div>
        <a class="btn btn-secondary" href="#/studio">+ Create a campaign</a>
      </div>
      <div class="filters" role="group" aria-label="Filter pets">
        <a class="chip ${filter === "all" ? "active" : ""}" href="#/pets?species=all&sort=${sort}">All pets</a>
        <a class="chip ${filter === "dog" ? "active" : ""}" href="#/pets?species=dog&sort=${sort}">Dogs</a>
        <a class="chip ${filter === "cat" ? "active" : ""}" href="#/pets?species=cat&sort=${sort}">Cats</a>
        <span style="flex:1"></span>
        <label class="small muted" for="sort-select">Sort</label>
        <select id="sort-select" class="chip" aria-label="Sort pets">
          <option value="smart" ${sort === "smart" ? "selected" : ""}>Smart priority</option>
          <option value="urgent" ${sort === "urgent" ? "selected" : ""}>Most urgent</option>
          <option value="new" ${sort === "new" ? "selected" : ""}>Newest</option>
        </select>
      </div>
      <section class="pet-grid">${camps.map(petCardHTML).join("") || `<div class="empty-state">No pets match this filter.</div>`}</section>
      <p class="small muted mt-3">Smart priority = expected donation revenue per 1,000 card views from the donor-propensity model, using each pet's charm percentile and long-stay risk. It is a prioritisation aid, not a promise of funds.</p>
    `;
    const sel = $("#sort-select");
    if (sel) sel.addEventListener("change", () => { location.hash = `#/pets?species=${filter}&sort=${sel.value}`; });
  }

  // ------------------------------------------------------------ pet detail
  async function renderPet(id, token) {
    view.innerHTML = loadingHTML("Loading pet…");
    let c;
    try {
      const res = await api(`/api/campaigns/${encodeURIComponent(id)}`);
      c = res.campaign;
    } catch (err) {
      if (token !== state.renderToken) return;
      view.innerHTML = notFoundHTML("Pet not found", "That campaign does not exist or was removed.");
      return;
    }
    if (token !== state.renderToken) return;
    state.currentCampaign = c;
    state.selectedGuess = null;
    state.pageEnteredAt = Date.now();
    if (!sessionStorage.getItem("pp_imp_" + c.id)) {
      sessionStorage.setItem("pp_imp_" + c.id, "1");
      logEvent("impression", c.id, {});
    }
    let ask = null;
    try {
      const r = await api(`/api/campaigns/${encodeURIComponent(c.id)}/ask?returning=${state.returning ? 1 : 0}&channel=${encodeURIComponent(CHANNEL)}`);
      ask = r.ask;
    } catch (e) { ask = null; }
    if (token !== state.renderToken) return;
    state.currentAsk = ask;
    const riskCls = c.wait_tier === "high" ? "badge-orange" : c.wait_tier === "medium" ? "badge-amber" : "badge-green";
    const askBox = ask ? askTiersHTML(ask, c.id) : "";
    view.innerHTML = `
      <div class="small mb-2"><a href="#/pets">← All pets</a></div>
      <div class="pet-hero">
        <div class="pet-photo-card fade-in">
          <div class="photo-main">
            ${c.photo_url ? `<img src="${esc(c.photo_url)}" alt="${esc(c.name)}" />` : `<div style="display:grid;place-items:center;height:100%;color:var(--muted)">No photo</div>`}
            <div class="photo-top">${charmBadge(c.appeal_score)}<span class="badge ${riskCls}">${c.wait_tier === "high" ? "High long-stay risk" : c.wait_tier === "medium" ? "Medium long-stay risk" : "Low long-stay risk"}</span>${c.is_demo ? `<span class="badge badge-gray">Demo profile</span>` : ""}</div>
          </div>
          <div class="pet-info">
            <h1>${esc(c.name)}</h1>
            <div class="pet-meta">${c.species === "cat" ? "Cat" : "Dog"} · ${esc(c.breed)} · ${c.age_months} months · ${esc(c.shelter_name)}</div>
            <div class="tag-row">
              ${c.has_match ? `<span class="badge badge-amber">2× match active</span>` : `<span class="badge badge-gray">No match pool left</span>`}
              <span class="badge badge-blue">Smart ask ${fmtRM(c.suggested_ask)}</span>
              ${c.goal_met ? `<span class="badge badge-green">Goal reached</span>` : ""}
            </div>
            <p class="story">${esc(c.story)}</p>
            <div class="goal-box">
              ${progressHTML(c)}
              <div class="small muted mt-1">${c.donor_count} donor${c.donor_count === 1 ? "" : "s"} so far · donor gifts ${fmtRM(c.donor_gifts_rm)} · sponsor match ${fmtRM(c.match_rm)} · net estimate after pass-through fees</div>
            </div>
            ${c.has_match ? `<div class="match-banner"><span>✦</span><div><strong>${esc(c.match_sponsor || "A mock sponsor")}</strong> is matching gifts right now — ${fmtRM(c.match_remaining_pool_rm)} left in the pool. Your gift is doubled until the pool or goal runs out.</div></div>` : ""}
            <div class="mt-3">
              <div class="ask-title">${c.goal_met ? "This pet reached the goal" : "Give directly"}</div>
              ${c.goal_met ? `<p class="small muted">Thank you! This campaign is fully funded. Meet another pet who still needs help.</p><a class="btn btn-secondary btn-sm" href="#/pets">See pets still raising</a>` : askBox}
            </div>
            <details class="model-details">
              <summary>Why these numbers? (model card)</summary>
              <div class="detail-body">
                <p><strong>Appeal score:</strong> ${c.appeal_score == null ? "not scored (no photo uploaded)." : `${fmtNum(c.appeal_score, 1)}/100, top ${Math.max(1, Math.round((1 - c.appeal_percentile) * 100))}% of ${state.meta ? state.meta.models.pawpularity.n_train.toLocaleString() : "9,912"} starter pets. Typical error band ±${fmtNum(state.meta ? state.meta.models.pawpularity.chosen.rmse : 18.3, 1)} points (5-fold CV RMSE); treat it as a relative signal, not a promise.`}</p>
                <p><strong>Long-stay risk:</strong> ${pct(c.long_stay_prob)} probability of waiting more than 30 days; model's most likely bucket is <strong>${esc(c.wait_label)}</strong>, expected wait ${fmtNum(c.expected_wait_days, 0)} days. Based on 2019 PetFinder.my listings; associational only.</p>
                ${probBarsHTML(c.wait_probs, c.wait_speed)}
                ${c.photo_tips && c.photo_tips.length ? `<p class="mt-2"><strong>Photo coach:</strong></p>${tipsHTML(c.photo_tips)}` : ""}
                <p class="tiny mt-2">Model: ${esc(state.meta ? state.meta.models.pawpularity.model : "EfficientNet-B0 + Ridge")}; ${esc(state.meta ? state.meta.models.adoption.model : "HistGradientBoosting")}. Demo pet profiles are synthetic; payments are simulated.</p>
              </div>
            </details>
          </div>
        </div>

        <aside class="guess-card fade-in" aria-label="Guess and give">
          <span class="badge badge-orange mb-2">Guess &amp; Give</span>
          <h2>How long will a pet like ${esc(c.name)} wait for a home?</h2>
          <p class="small muted">Pick your guess. You'll see what the adoption model predicts — then choose a gift that fits.</p>
          <div class="guess-options" role="group" aria-label="Guess the wait">
            ${GUESS_LABELS.map((label, i) => `<button type="button" class="guess-option" data-guess="${i}">
              <span>${esc(label)}</span><span class="guess-hint">${["Adopted same day","Within a week","Within a month","1–3 months","3+ months"][i]}</span>
            </button>`).join("")}
          </div>
          <button type="button" class="btn btn-primary btn-block" id="guess-btn" disabled>Lock in my guess</button>
          <p class="tiny muted mt-1">No account needed. Demo reveal shows the model prediction, not a real adoption outcome.</p>
          <div id="guess-reveal" class="guess-reveal" hidden></div>
        </aside>
      </div>
    `;
    $$(".guess-option").forEach(btn => {
      btn.addEventListener("click", () => {
        $$(".guess-option").forEach(b => b.classList.remove("selected"));
        btn.classList.add("selected");
        state.selectedGuess = Number(btn.dataset.guess);
        $("#guess-btn").disabled = false;
      });
    });
    const guessBtn = $("#guess-btn");
    guessBtn.addEventListener("click", async () => {
      if (state.selectedGuess === null) return;
      guessBtn.disabled = true;
      guessBtn.textContent = "Reading the model…";
      try {
        const r = await api(`/api/campaigns/${encodeURIComponent(c.id)}/guess`, {
          method: "POST",
          body: { guess_speed: state.selectedGuess, returning: state.returning, channel: CHANNEL },
        });
        renderGuessReveal(c, r);
      } catch (err) {
        toast(err.message || "Could not reveal the model prediction");
        guessBtn.disabled = false;
        guessBtn.textContent = "Lock in my guess";
      }
    });
    if (c.goal_met) {
      const gb = $("#guess-btn");
      if (gb) { gb.disabled = true; gb.textContent = "Goal reached"; }
    }
  }
  function renderGuessReveal(c, r) {
    const box = $("#guess-reveal");
    box.hidden = false;
    const matched = r.guess_matched_model;
    box.innerHTML = `
      <div class="reveal-box">
        <strong>${matched ? "You matched the model!" : "Here's what the model sees"}</strong>
        <p class="small" style="margin:6px 0 8px">${esc(r.message)} The model's top bucket is <strong>${esc(r.predicted_label)}</strong> (long-stay risk ${pct(r.long_stay_prob)}).</p>
        ${probBarsHTML(r.probabilities, r.predicted_speed)}
        <p class="tiny muted mt-2">${esc(r.note)}</p>
      </div>
      <div class="ask-box">
        <div class="ask-title">${c.goal_met ? "This pet is fully funded" : "Turn your guess into a gift"}</div>
        ${c.goal_met ? `<p class="small muted mt-1">Goal reached — thank you! <a href="#/pets">Help another pet →</a></p>` : askTiersHTML(r.ask, c.id, true)}
      </div>
    `;
    const gb = $("#guess-btn");
    if (gb) { gb.textContent = "Guess locked ✓"; gb.disabled = true; }
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // ---------------------------------------------------------------- studio
  function studioDefault() {
    return {
      name: "Pippa", species: "dog", breed_id: 307, age_months: 5, gender_id: 2,
      health_id: 1, vaccinated: 2, dewormed: 2, sterilized: 2, fee_rm: 0,
      photo_count: 3, goal_rm: 450, shelter_name: "Sunshine Paws Rescue",
      description: "Pippa was found behind a mamak stall and now follows her foster family everywhere. She needs vaccinations, food and a patient first home.",
      flags: { Eyes: 1, Face: 1, Near: 1, SubjectFocus: 1 },
    };
  }
  async function renderStudio(token) {
    const meta = await getMeta();
    if (token !== state.renderToken) return;
    state.meta = meta;
    state.studioPhoto = null;
    state.studioScore = null;
    view.innerHTML = `
      <div class="section-head" style="margin-top:0">
        <div><h1 style="font-size:clamp(1.8rem,3.5vw,2.5rem)">Shelter Studio</h1>
        <p>Post a pet in under a minute. The models score the photo, estimate long-stay risk, and draft a campaign.</p></div>
        <button class="btn btn-secondary" type="button" id="load-example">Load example</button>
      </div>
      <div class="split-wide">
        <form class="card" id="studio-form" novalidate>
          <h3>Pet profile</h3>
          <div class="form-grid">
            <div class="field"><label for="st-name">Pet name *</label><input id="st-name" name="name" type="text" maxlength="40" required placeholder="e.g. Luna" /></div>
            <div class="field"><label for="st-species">Species</label><select id="st-species" name="species"><option value="dog">Dog</option><option value="cat">Cat</option></select></div>
            <div class="field"><label for="st-breed">Breed</label><select id="st-breed" name="breed_id"></select></div>
            <div class="field"><label for="st-age">Age (months)</label><input id="st-age" name="age_months" type="number" min="0" max="300" value="5" /></div>
            <div class="field"><label for="st-gender">Gender</label><select id="st-gender" name="gender_id"><option value="2">Female</option><option value="1">Male</option></select></div>
            <div class="field"><label for="st-health">Health</label><select id="st-health" name="health_id"><option value="1">Healthy</option><option value="2">Minor injury / skin issue</option><option value="3">Serious injury / illness</option></select></div>
            <div class="field"><label for="st-vax">Vaccinated</label><select id="st-vax" name="vaccinated"><option value="1">Yes</option><option value="2">No</option><option value="3" selected>Not sure</option></select></div>
            <div class="field"><label for="st-ster">Sterilised</label><select id="st-ster" name="sterilized"><option value="1">Yes</option><option value="2">No</option><option value="3" selected>Not sure</option></select></div>
            <div class="field"><label for="st-fee">Adoption fee (RM)</label><input id="st-fee" name="fee_rm" type="number" min="0" max="3000" value="0" /></div>
            <div class="field"><label for="st-goal">Fundraising goal (RM) *</label><input id="st-goal" name="goal_rm" type="number" min="50" max="20000" value="450" required /></div>
            <div class="field"><label for="st-shelter">Shelter / rescuer</label><input id="st-shelter" name="shelter_name" type="text" maxlength="80" value="Independent rescuer" /></div>
            <div class="field"><label for="st-photos">Photos available</label><input id="st-photos" name="photo_count" type="number" min="0" max="30" value="3" /></div>
            <div class="field full"><label for="st-desc">Short story (optional — used in the generated story)</label><textarea id="st-desc" name="description" maxlength="600" placeholder="Where was this pet found? What do they need?"></textarea></div>
            <div class="field full">
              <label for="st-photo">Pet photo (used for the Charm score)</label>
              <input id="st-photo" type="file" accept="image/*" />
              <div class="photo-preview mt-1" id="st-photo-preview"><div class="empty">No photo yet</div><div class="small muted">JPG/PNG · resized in your browser to ≤640px · public demo scores photos locally in your browser (ONNX Runtime Web).</div></div>
            </div>
            <div class="field full">
              <label>Photo flags (optional — tick what's visible)</label>
              <div class="flags-grid" id="flags-grid">
                ${meta.flags.map(f => `<label class="flag-toggle"><input type="checkbox" name="flag" value="${esc(f.key)}" /><span>${esc(f.label)}</span></label>`).join("")}
              </div>
              <div class="hint">Flags feed the photo coach. The Charm score itself is computed from the photo pixels by the vision model.</div>
            </div>
          </div>
          <div class="pill-row mt-3">
            <button type="submit" class="btn btn-primary" id="st-score-btn">Score my pet</button>
            <button type="button" class="btn btn-orange" id="st-publish-btn">Publish campaign</button>
          </div>
          <div id="st-error" class="notice red small mt-2" hidden></div>
        </form>
        <aside class="card score-panel" id="st-panel" aria-live="polite">
          <h3>Model preview</h3>
          <p class="small muted">Fill in the form and hit <strong>Score my pet</strong>. Nothing is published until you click Publish.</p>
          <div class="notice blue small">The public demo runs EfficientNet-B0 + Ridge in your browser via ONNX Runtime Web (trained on 9,912 Pawpularity photos); the wait-risk model uses HistGradientBoosting trained on 14,993 adoption profiles.</div>
          <p class="tiny muted mt-2" id="st-model-status">Vision model not loaded yet.</p>
        </aside>
      </div>
    `;
    setupStudioForm(meta);
    // Warm the vision model (16 MB, cached by the browser after first load) and show progress.
    const statusEl = document.querySelector("#st-model-status");
    const setStatus = (text) => { if (statusEl) statusEl.textContent = text; };
    PawEngine.preload((frac) => {
      if (frac >= 1) setStatus("Vision model ready — photos are scored locally in your browser.");
      else setStatus(`Loading vision model… ${Math.round(frac * 100)}% (one-time download, cached afterwards)`);
    }).then(() => setStatus("Vision model ready — photos are scored locally in your browser."))
      .catch((e) => setStatus("Vision model failed to load: " + (e.message || e)));
  }
  function breedOptions(species, selectedId) {
    return BREEDS[species].map(([id, name]) => `<option value="${id}" ${Number(selectedId) === id ? "selected" : ""}>${esc(name)}</option>`).join("");
  }
  function setupStudioForm(meta) {
    const form = $("#studio-form");
    const speciesSel = $("#st-species");
    const breedSel = $("#st-breed");
    const syncBreeds = (selected) => { breedSel.innerHTML = breedOptions(speciesSel.value, selected || BREEDS[speciesSel.value][0][0]); };
    syncBreeds();
    speciesSel.addEventListener("change", () => syncBreeds());
    $("#st-photo").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleStudioPhoto(file);
    });
    $("#load-example").addEventListener("click", async () => {
      const d = studioDefault();
      $("#st-name").value = d.name;
      speciesSel.value = d.species;
      syncBreeds(d.breed_id);
      $("#st-age").value = d.age_months;
      $("#st-gender").value = d.gender_id;
      $("#st-health").value = d.health_id;
      $("#st-vax").value = d.vaccinated;
      $("#st-ster").value = d.sterilized;
      $("#st-fee").value = d.fee_rm;
      $("#st-goal").value = d.goal_rm;
      $("#st-shelter").value = d.shelter_name;
      $("#st-photos").value = d.photo_count;
      $("#st-desc").value = d.description;
      $$("#flags-grid input").forEach(cb => { cb.checked = Boolean(d.flags[cb.value] || d.flags[cb.value.replace(" ", "")]); });
      try {
        const blob = await (await fetch("/photos/luna.jpg")).blob();
        await handleStudioPhoto(new File([blob], "luna.jpg", { type: "image/jpeg" }));
      } catch (e) { toast("Could not load the example photo"); }
      toast("Example loaded — hit Score my pet");
    });
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      await doStudioScore();
    });
    $("#st-publish-btn").addEventListener("click", async () => {
      await doStudioPublish();
    });
  }
  function resizeImage(file, maxDim = 640, quality = 0.82) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const w = Math.max(1, Math.round(img.width * scale));
        const h = Math.max(1, Math.round(img.height * scale));
        const canvas = document.createElement("canvas");
        canvas.width = w; canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        resolve(canvas.toDataURL("image/jpeg", quality));
      };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("Could not read image")); };
      img.src = url;
    });
  }
  async function handleStudioPhoto(file) {
    try {
      if (!file.type.startsWith("image/")) { toast("Please choose an image file"); return; }
      state.studioPhoto = await resizeImage(file);
      state.studioScore = null;
      const prev = $("#st-photo-preview");
      if (prev) prev.innerHTML = `<img src="${state.studioPhoto}" alt="Uploaded pet preview" /><div class="small muted">Photo ready — it will be resized to ≤640px before scoring.</div>`;
    } catch (e) { toast(e.message || "Could not read the image"); }
  }
  function collectStudioPayload() {
    const form = $("#studio-form");
    if (!form) return null;
    const name = $("#st-name").value.trim();
    if (!name) throw new Error("Pet name is required");
    const goal = Number($("#st-goal").value);
    if (!(goal >= 50 && goal <= 20000)) throw new Error("Fundraising goal must be between RM 50 and RM 20,000");
    const flags = {};
    $$("#flags-grid input").forEach(cb => { flags[cb.value] = cb.checked ? 1 : 0; });
    const breedSel = $("#st-breed");
    const breedName = breedSel.options[breedSel.selectedIndex] ? breedSel.options[breedSel.selectedIndex].textContent : "Mixed Breed";
    const payload = {
      name, species: $("#st-species").value, breed_id: Number(breedSel.value), breed: breedName,
      age_months: Number($("#st-age").value || 0), gender_id: Number($("#st-gender").value),
      health_id: Number($("#st-health").value), vaccinated: Number($("#st-vax").value),
      sterilized: Number($("#st-ster").value), dewormed: Number($("#st-vax").value),
      fee_rm: Number($("#st-fee").value || 0), photo_count: Number($("#st-photos").value || 3),
      goal_rm: goal, shelter_name: $("#st-shelter").value.trim() || "Independent rescuer",
      description: $("#st-desc").value.trim(), photo_flags: flags,
    };
    if (state.studioPhoto) payload.photo_base64 = state.studioPhoto;
    const storyEl = $("#studio-story");
    if (storyEl) payload.story = storyEl.value.trim();
    return payload;
  }
  function showStudioError(msg) {
    const el = $("#st-error");
    if (!el) return;
    el.hidden = !msg;
    el.textContent = msg || "";
  }
  async function doStudioScore() {
    showStudioError("");
    let payload;
    try { payload = collectStudioPayload(); } catch (e) { showStudioError(e.message); return; }
    const btn = $("#st-score-btn");
    btn.disabled = true; btn.textContent = "Scoring…";
    try {
      const data = await PawEngine.score(payload);
      state.studioScore = data;
      renderStudioScore(payload, data);
    } catch (err) {
      showStudioError(err.message || "Could not score this pet");
    } finally {
      btn.disabled = false; btn.textContent = "Score my pet";
    }
  }
  function renderStudioScore(payload, data) {
    const a = data.appeal;
    const w = data.wait;
    const ask = data.ask;
    const panel = $("#st-panel");
    panel.innerHTML = `
      <h3>Model preview</h3>
      <div class="score-hero">
        <div class="score-ring" style="--pct:${a.available ? Math.round(a.score) : 0}">
          <span>${a.available ? fmtNum(a.score, 0) : "—"}<small>CHARM</small></span>
        </div>
        <div class="score-meta">
          ${a.available
            ? `<strong>Top ${Math.max(1, Math.round((1 - a.percentile) * 100))}%</strong> of 9,912 starter pets.<br>Typical error ±${fmtNum(a.typical_error_pts, 1)} pts (5-fold CV RMSE).<br><span class="tiny">Appeal band ${fmtNum(a.band[0], 0)}–${fmtNum(a.band[1], 0)}.</span>`
            : `<strong>Photo needed for Charm score.</strong><br>${esc(a.note || "")}`}
        </div>
      </div>
      <div class="mt-2">
        <div class="ask-title">Photo coach</div>
        ${tipsHTML(a.photo_tips)}
        <p class="tiny muted mt-1">Associations from the 9,912-photo starter dataset; not causal.</p>
      </div>
      <div class="mt-3">
        <div class="ask-title">Long-stay risk</div>
        <div class="pill-row mt-1">${waitBadge(w.long_stay_tier, w.long_stay_prob)}<span class="badge badge-gray">Most likely: ${esc(w.predicted_label)}</span></div>
        <p class="small muted mt-1">${pct(w.long_stay_prob)} chance of waiting &gt;30 days; expected wait ${fmtNum(w.expected_wait_days, 0)} days. ${esc(w.caveat)}</p>
        ${probBarsHTML(w.probabilities, w.predicted_speed)}
      </div>
      <div class="mt-3">
        <div class="ask-title">Smart ask</div>
        <p class="small" style="margin:6px 0 0">Suggested gift <strong>${fmtRM(ask.recommended_ask)}</strong> — ${esc(ask.recommended_impact)}. Expected ${pct(ask.expected_conversion, 1)} conversion · ${fmtRM(ask.expected_rm_per_1000_impressions, 0)} per 1,000 views.</p>
      </div>
      <div class="mt-3">
        <div class="field"><label for="studio-story">Campaign story (editable, template-generated at zero LLM cost)</label>
        <textarea id="studio-story" rows="5">${esc(data.story)}</textarea></div>
      </div>
      <div class="pill-row mt-3">
        <button type="button" class="btn btn-orange btn-block" id="st-publish-panel">Publish ${esc(payload.name)}'s campaign</button>
      </div>
      <p class="tiny muted mt-1">Publishing stores the campaign in the local demo database and returns a shareable page. Payments remain simulated.</p>
    `;
    const pub = $("#st-publish-panel");
    if (pub) pub.addEventListener("click", doStudioPublish);
    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  async function doStudioPublish() {
    showStudioError("");
    let payload;
    try { payload = collectStudioPayload(); } catch (e) { showStudioError(e.message); return; }
    const btn = $("#st-publish-btn");
    const panelBtn = $("#st-publish-panel");
    [btn, panelBtn].forEach(b => { if (b) b.disabled = true; });
    if (btn) btn.textContent = "Publishing…";
    try {
      if (!state.studioScore) {
        const scored = await PawEngine.score(payload);
        state.studioScore = scored;
        renderStudioScore(payload, scored);
        const storyEl = $("#studio-story");
        if (storyEl && !payload.story) payload.story = storyEl.value.trim();
      }
      const res = await PawEngine.createCampaign(payload, state.studioScore);
      toast("Campaign published!");
      location.hash = "#/pet/" + encodeURIComponent(res.campaign.id);
    } catch (err) {
      showStudioError(err.message || "Could not publish this campaign");
      [btn, panelBtn].forEach(b => { if (b) b.disabled = false; });
      if (btn) btn.textContent = "Publish campaign";
    }
  }

  // -------------------------------------------------------------- sponsors
  async function renderSponsors(token) {
    view.innerHTML = loadingHTML("Loading sponsor pools…");
    const [sp, dash] = await Promise.all([api("/api/sponsors"), api("/api/dashboard")]);
    if (token !== state.renderToken) return;
    const pools = sp.pools || [];
    view.innerHTML = `
      <div class="section-head" style="margin-top:0">
        <div><h1 style="font-size:clamp(1.8rem,3.5vw,2.5rem)">Sponsor match pools</h1>
        <p>Local businesses put up a match pool; every donor gift is doubled until the pool runs out.</p></div>
        <span class="badge badge-amber">Mock sponsors · invented brands</span>
      </div>
      <div class="notice mb-3">${esc(sp.note)}</div>
      <section class="grid-4 mb-3">
        <div class="stat"><div class="label">Total pools</div><div class="value">${fmtRM(sp.summary.total_pool_rm)}</div><div class="sub">${pools.length} mock sponsors</div></div>
        <div class="stat"><div class="label">Matched so far</div><div class="value">${fmtRM(sp.summary.total_matched_rm)}</div><div class="sub">${fmtNum(sp.summary.total_matched_rm / Math.max(sp.summary.total_pool_rm, 1) * 100, 0)}% of pool used</div></div>
        <div class="stat"><div class="label">Donations</div><div class="value">${dash.funds.donations}</div><div class="sub">avg gift ${fmtRM(dash.funds.avg_gift_rm)}</div></div>
        <div class="stat"><div class="label">Funds raised</div><div class="value">${fmtRM(dash.funds.total_raised_rm)}</div><div class="sub">gifts ${fmtRM(dash.funds.donor_gifts_rm)} + match ${fmtRM(dash.funds.sponsor_match_rm)}</div></div>
      </section>
      <div class="split-wide">
        <div>
          <div class="grid-2" id="pool-cards">
            ${pools.map(p => `<div class="sponsor-card ${esc(p.color || "amber")}">
              <div class="pet-card-head"><h3>${esc(p.sponsor_name)}</h3><span class="badge badge-amber">Mock</span></div>
              <p class="small muted">${esc(p.blurb)}</p>
              <div class="progress"><span style="width:${Math.min(p.matched_pct, 100)}%"></span></div>
              <div class="progress-row"><span>${fmtRM(p.matched_rm)} matched</span><span>${fmtRM(p.pool_remaining_rm)} left of ${fmtRM(p.pool_total_rm)}</span></div>
            </div>`).join("") || `<div class="empty-state">No pools yet.</div>`}
          </div>
          <div class="card mt-3">
            <h3>How sponsors pay (and why it works)</h3>
            <p class="small muted">A sponsor buys a match pool (100% of the pool goes to pet care as gifts are matched) plus an optional featured-placement fee (e.g. 10% of pool) for their logo/name on the pet page and dashboard. In production this is invoiced by PetFinder.my; in this demo, pools are created by anyone and labelled mock.</p>
            <div class="grid-3 mt-2">
              <div class="stat"><div class="label">Sponsor hook 1</div><div class="value" style="font-size:1rem">Match pool</div><div class="sub">Doubles donor gifts; measurable cost per RM raised.</div></div>
              <div class="stat"><div class="label">Sponsor hook 2</div><div class="value" style="font-size:1rem">Featured placement</div><div class="sub">Name on pet page + sponsor dashboard reach stats.</div></div>
              <div class="stat"><div class="label">Premium (rescuers)</div><div class="value" style="font-size:1rem">Rescue Pro RM29/mo</div><div class="sub">Custom page, donor export, batch photo coach — digital only.</div></div>
            </div>
          </div>
        </div>
        <aside class="card">
          <h3>Create a mock match pool</h3>
          <p class="small muted">Try the sponsor flow: add an invented sponsor and watch it match the next gifts.</p>
          <form id="pool-form">
            <div class="field mb-2"><label for="pool-name">Sponsor name</label><input id="pool-name" type="text" maxlength="60" placeholder="e.g. Kedai Kopi Meow" required /></div>
            <div class="field mb-2"><label for="pool-amount">Pool size (RM)</label><input id="pool-amount" type="number" min="50" max="20000" value="250" required /></div>
            <div class="field mb-2"><label for="pool-blurb">Blurb</label><input id="pool-blurb" type="text" maxlength="160" placeholder="Matches food and vet gifts this month." /></div>
            <div class="field mb-2"><label for="pool-color">Accent</label><select id="pool-color"><option value="amber">Amber</option><option value="green">Green</option><option value="blue">Blue</option><option value="rose">Rose</option></select></div>
            <button type="submit" class="btn btn-primary btn-block">Add mock pool</button>
          </form>
          <p class="tiny muted mt-2">Mock only — no real sponsor, invoice or logo. Pools are matched in creation order.</p>
        </aside>
      </div>
    `;
    $("#pool-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await api("/api/sponsors/pools", {
          method: "POST",
          body: {
            sponsor_name: $("#pool-name").value.trim(),
            pool_total_rm: Number($("#pool-amount").value),
            blurb: $("#pool-blurb").value.trim(),
            color: $("#pool-color").value,
          },
        });
        toast("Mock match pool added");
        renderRoute();
      } catch (err) { toast(err.message || "Could not add pool"); }
    });
  }

  // -------------------------------------------------------------------- ops
  async function renderOps(token) {
    view.innerHTML = loadingHTML("Loading model cards & guard…");
    const [meta, dash, guard] = await Promise.all([getMeta(), api("/api/dashboard"), api("/api/guard/simulate")]);
    if (token !== state.renderToken) return;
    state.meta = meta;
    const m = meta.models;
    const cost = meta.cost_default;
    const decisionBadge = (d) => d === "allow" ? `<span class="badge badge-green">allow</span>` : d === "review" ? `<span class="badge badge-amber">review</span>` : `<span class="badge badge-red">block</span>`;
    view.innerHTML = `
      <div class="section-head" style="margin-top:0">
        <div><h1 style="font-size:clamp(1.8rem,3.5vw,2.5rem)">Trust, model cards &amp; cost</h1>
        <p>Everything a judge needs to verify the data science, safeguards and unit economics.</p></div>
        <a class="btn btn-secondary btn-sm" href="#/impact">Impact &amp; money flow →</a>
      </div>

      <div class="section-head"><div><h2>Model cards</h2><p>Metrics are 5-fold cross-validation on the official starter datasets (donor &amp; bot are synthetic-log models, clearly labelled).</p></div></div>
      <section class="grid-2">
        <div class="card card-accent">
          <div class="pet-card-head"><h3>1 · Photo appeal (Pawpularity)</h3><span class="badge badge-green">Real data</span></div>
          <p class="small muted">${esc(m.pawpularity.model)} · ${m.pawpularity.n_train.toLocaleString()} photos · target 1–100.</p>
          <div class="kv mt-2">
            <dt>RMSE (CV)</dt><dd>${fmtNum(m.pawpularity.chosen.rmse, 2)} <span class="muted">vs ${fmtNum(m.pawpularity.baseline_mean.rmse, 2)} mean baseline</span></dd>
            <dt>MAE (CV)</dt><dd>${fmtNum(m.pawpularity.chosen.mae, 2)}</dd>
            <dt>R² (CV)</dt><dd>${fmtNum(m.pawpularity.chosen.r2, 3)}</dd>
            <dt>Spearman ρ</dt><dd>${fmtNum(m.pawpularity.chosen.spearman, 3)}</dd>
            <dt>Flags-only R²</dt><dd>${fmtNum(m.pawpularity.flags_only.r2, 3)} <span class="muted">(honest baseline)</span></dd>
          </div>
          <p class="tiny muted mt-2">${esc((m.pawpularity.caveats || []).join(" "))}</p>
        </div>
        <div class="card card-accent">
          <div class="pet-card-head"><h3>2 · Adoption speed / long-stay risk</h3><span class="badge badge-green">Real data</span></div>
          <p class="small muted">${esc(m.adoption.model)} · ${m.adoption.n_train.toLocaleString()} profiles · 5 classes.</p>
          <div class="kv mt-2">
            <dt>Accuracy (CV)</dt><dd>${fmtNum(m.adoption.chosen.accuracy, 3)} <span class="muted">vs ${fmtNum(m.adoption.majority.accuracy, 3)} majority</span></dd>
            <dt>Macro-F1</dt><dd>${fmtNum(m.adoption.chosen.macro_f1, 3)}</dd>
            <dt>Quadratic weighted κ</dt><dd>${fmtNum(m.adoption.chosen.qwk, 3)}</dd>
            <dt>Long-stay AUC</dt><dd>${fmtNum(m.adoption.chosen.long_stay_auc, 3)}</dd>
            <dt>Log loss</dt><dd>${fmtNum(m.adoption.chosen.log_loss, 3)}</dd>
            <dt>Per-class recall</dt><dd>${(m.adoption.per_class_recall || []).map(v => fmtNum(v, 2)).join(" / ")}</dd>
          </div>
          <p class="tiny muted mt-2">${esc((m.adoption.caveats || []).join(" "))}</p>
        </div>
        <div class="card card-accent">
          <div class="pet-card-head"><h3>3 · Donor propensity / smart ask</h3><span class="badge badge-amber">Synthetic logs</span></div>
          <p class="small muted">${esc(m.donor.model)} · ${Number(m.donor.n_simulated).toLocaleString()} simulated impressions.</p>
          <div class="kv mt-2">
            <dt>AUC</dt><dd>${fmtNum(m.donor.metrics.auc, 3)}</dd>
            <dt>Brier</dt><dd>${fmtNum(m.donor.metrics.brier, 4)}</dd>
            <dt>Expected RM / 1,000 views</dt><dd>${fmtRM(m.donor.policy.expected_rm_per_1000_impressions.fixed_25, 0)} → ${fmtRM(m.donor.policy.expected_rm_per_1000_impressions.smart_ask, 0)}</dd>
            <dt>Smart-ask uplift</dt><dd>+${fmtNum(m.donor.policy.uplift_vs_fixed25_pct, 1)}% vs flat RM25</dd>
            <dt>Ask choice</dt><dd>${Object.entries(m.donor.policy.chosen_ask_distribution).map(([k, v]) => `RM${k}: ${Math.round(v * 100)}%`).join(" · ")}</dd>
          </div>
          <p class="tiny muted mt-2">${esc(m.donor.generator.note)}</p>
        </div>
        <div class="card card-accent">
          <div class="pet-card-head"><h3>4 · Bot / abuse risk</h3><span class="badge badge-amber">Synthetic logs</span></div>
          <p class="small muted">${esc(m.bot.model)} · ${Number(m.bot.n_simulated).toLocaleString()} simulated sessions.</p>
          <div class="kv mt-2">
            <dt>AUC</dt><dd>${fmtNum(m.bot.metrics.auc, 3)}</dd>
            <dt>Brier</dt><dd>${fmtNum(m.bot.metrics.brier, 4)}</dd>
            <dt>FPR @ 0.60</dt><dd>${pct(m.bot.thresholds["0.6"].false_positive_rate, 2)}</dd>
            <dt>Recall @ 0.60</dt><dd>${pct(m.bot.thresholds["0.6"].recall, 1)}</dd>
            <dt>Decision thresholds</dt><dd>review ≥ ${m.bot.decision_thresholds.review} · block ≥ ${m.bot.decision_thresholds.block}</dd>
          </div>
          <p class="tiny muted mt-2">${esc(m.bot.generator.note)}</p>
        </div>
      </section>

      <div class="section-head"><div><h2>Trust &amp; safety guard</h2><p>Hard rules + model score decide allow / review / block before a simulated payment is written.</p></div>
        <button class="btn btn-secondary btn-sm" type="button" id="guard-rerun">Re-run scenarios</button></div>
      <div class="split-wide">
        <div class="table-wrap">
          <table>
            <thead><tr><th>Scenario</th><th class="num">Risk score</th><th>Decision</th><th>Reasons</th></tr></thead>
            <tbody id="guard-body">
              ${guard.scenarios.map(s => `<tr><td><strong>${esc(s.scenario)}</strong></td><td class="num">${fmtNum(s.risk_score, 3)}</td><td>${decisionBadge(s.decision)}</td><td class="small muted">${esc((s.reasons || []).join(", "))}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
        <aside class="card">
          <h3>Hard rules (always on)</h3>
          <ul class="small muted" style="padding-left:18px;margin:0">
            <li>Honeypot field filled → block</li>
            <li>Rate limits: 240 req/min general · 20 donations/min · 60 scores/min</li>
            <li>Single donation cap RM 500; min RM 5</li>
            <li>&gt; 8 donations / 10 min per IP hash → block</li>
            <li>Bot user-agent with traffic → block</li>
            <li>Risk ≥ 0.60 → step-up verification; ≥ 0.85 → block</li>
            <li>Idempotency keys prevent duplicate charges</li>
            <li>Every decision written to an audit log</li>
          </ul>
          <div class="notice blue small mt-2">Blocked so far: <strong>${dash.guard.blocked_attempts}</strong> · review requests: <strong>${dash.guard.review_attempts}</strong> (this demo session).</div>
        </aside>
      </div>

      <div class="section-head"><div><h2>Cost calculator</h2><p>Hosting + inference per 1,000 active users vs expected funds raised.</p></div></div>
      <div class="split-wide">
        <div class="card">
          <div class="cost-inputs">
            <div class="field"><label for="cost-mau">Active users / month</label><input id="cost-mau" type="number" min="10" value="1000" /></div>
            <div class="field"><label for="cost-cards">Pet cards viewed / user</label><input id="cost-cards" type="number" min="0" step="0.1" value="2.5" /></div>
            <div class="field"><label for="cost-match">Sponsor match ratio</label><input id="cost-match" type="number" min="0" max="1" step="0.05" value="0.30" /></div>
            <div class="field"><label for="cost-hosting">Hosting (US$/month)</label><input id="cost-hosting" type="number" min="0" step="1" value="6" /></div>
            <div class="field"><label for="cost-infer">Inference budget (US$/month)</label><input id="cost-infer" type="number" min="0" step="0.05" value="0.25" /></div>
            <div class="field"><label for="cost-fx">FX (RM per US$)</label><input id="cost-fx" type="number" min="0.1" step="0.1" value="4.5" /></div>
          </div>
          <button class="btn btn-primary mt-2" type="button" id="cost-calc-btn">Calculate</button>
          <p class="tiny muted mt-2">LLM cost is US$0 by default — campaign copy uses deterministic templates, and all four models run locally on CPU.</p>
        </div>
        <div id="cost-result">${costResultHTML(cost)}</div>
      </div>

      <div class="section-head"><div><h2>Recent audit log</h2><p>Every simulated donation and guard decision is recorded.</p></div></div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>When</th><th>Event</th><th>Detail</th></tr></thead>
          <tbody>
            ${(dash.guard.recent_audit || []).map(a => `<tr><td class="small muted">${esc(timeAgo(a.created_at))}</td><td><span class="badge badge-gray">${esc(a.kind)}</span></td><td class="small">${esc(JSON.stringify(a.detail))}</td></tr>`).join("") || `<tr><td colspan="3" class="muted">No events yet.</td></tr>`}
          </tbody>
        </table>
      </div>
    `;
    $("#guard-rerun").addEventListener("click", async () => {
      try {
        const g = await api("/api/guard/simulate");
        $("#guard-body").innerHTML = g.scenarios.map(s => `<tr><td><strong>${esc(s.scenario)}</strong></td><td class="num">${fmtNum(s.risk_score, 3)}</td><td>${decisionBadge(s.decision)}</td><td class="small muted">${esc((s.reasons || []).join(", "))}</td></tr>`).join("");
        toast("Scenarios re-run");
      } catch (e) { toast("Could not re-run scenarios"); }
    });
    $("#cost-calc-btn").addEventListener("click", async () => {
      try {
        const r = await api("/api/cost/estimate", {
          method: "POST",
          body: {
            mau: Number($("#cost-mau").value), cards_per_user: Number($("#cost-cards").value),
            match_ratio: Number($("#cost-match").value), hosting_usd: Number($("#cost-hosting").value),
            inference_buffer_usd: Number($("#cost-infer").value), fx_usd_myr: Number($("#cost-fx").value),
          },
        });
        $("#cost-result").innerHTML = costResultHTML(r);
      } catch (e) { toast("Could not calculate"); }
    });
  }
  function costResultHTML(r) {
    return `<div class="card">
      <div class="pet-card-head"><h3>Monthly estimate</h3><span class="badge badge-green">${fmtNum(r.ratios.cost_as_pct_of_funds, 2)}% of funds</span></div>
      <div class="kv mt-2">
        <dt>Hosting + inference + LLM</dt><dd>US$${fmtNum(r.cost.total_usd_per_month, 2)} · ${fmtRM(r.cost.total_rm_per_month, 2)}</dd>
        <dt>Cost per active user</dt><dd>US$${fmtNum(r.cost.per_active_user_usd, 4)}</dd>
        <dt>Cost per 1,000 active users</dt><dd><strong>US$${fmtNum(r.cost.per_1000_active_users_usd, 2)}</strong></dd>
        <dt>Expected donor gifts</dt><dd>${fmtRM(r.funds.donor_gifts_rm, 0)} <span class="muted">(${fmtNum(r.funds.impressions, 0)} views)</span></dd>
        <dt>Expected sponsor match</dt><dd>${fmtRM(r.funds.sponsor_match_rm, 0)}</dd>
        <dt>Total expected funds</dt><dd>${fmtRM(r.funds.total_funds_rm, 0)} <span class="muted">(≈US$${fmtNum(r.funds.total_funds_usd, 0)})</span></dd>
        <dt>Funds per US$ of cost</dt><dd>${fmtNum(r.ratios.funds_per_usd_of_cost, 0)}×</dd>
        <dt>Payment fees (pass-through)</dt><dd>${fmtRM(r.funds.payment_fees_passthrough_rm, 0)}</dd>
      </div>
      <details class="model-details"><summary>Assumptions</summary><div class="detail-body"><ul style="padding-left:18px;margin:0">${r.assumptions.map(a => `<li>${esc(a)}</li>`).join("")}</ul></div></details>
    </div>`;
  }

  // ----------------------------------------------------------------- impact
  async function renderImpact(token) {
    const meta = await getMeta();
    if (token !== state.renderToken) return;
    state.meta = meta;
    const m = meta.models;
    const cost = meta.cost_default;
    view.innerHTML = `
      <div class="section-head" style="margin-top:0">
        <div><h1 style="font-size:clamp(1.8rem,3.5vw,2.5rem)">How PawPledge raises money — and why it is safe and cheap</h1>
        <p>Built for PetFinder.my, 28,000 rescuers and shelters, and the animals waiting for a home.</p></div>
      </div>
      <section class="split">
        <div class="card">
          <h3>The problem</h3>
          <p class="small muted">A lonely “Donate Now” button rarely sparks giving, and most rescuers are individuals paying for food and vet bills out of pocket. Generic AI tools cost more to run than they raise. PawPledge turns a 10-second pet-lover moment into a targeted micro-gift — using small local models that cost pennies to run.</p>
          <h3 class="mt-3">The loop</h3>
          <div class="flow mt-2">
            <div class="flow-step"><div class="flow-num">Step 1</div><h4>Rescuer posts</h4><p>Photo + short story in Shelter Studio. Vision model scores Charm; adoption model flags long-stay risk; photo coach gives tips.</p></div>
            <div class="flow-step"><div class="flow-num">Step 2</div><h4>Donor plays</h4><p>Guess &amp; Give reveals the model's wait prediction, then offers a smart ask sized for the visitor and pet.</p></div>
            <div class="flow-step"><div class="flow-num">Step 3</div><h4>Sponsor doubles</h4><p>Mock sponsor match pools double gifts until exhausted; sponsors get measurable reach and cost per RM raised.</p></div>
            <div class="flow-step"><div class="flow-num">Step 4</div><h4>Payout</h4><p>Simulated gateway → ledger → weekly payout to verified shelters/rescuers (production: Stripe/FPX, 0% platform fee on gifts).</p></div>
          </div>
        </div>
        <div class="card">
          <h3>Who pays, and how money reaches pets</h3>
          <ul class="small muted" style="padding-left:18px">
            <li><strong>Donors</strong> give RM 10–100 micro-gifts (simulated checkout in demo). Production payment hook: Stripe test mode now; Stripe Malaysia cards/FPX later. Processing fee 2.9% + RM1 is passed through and shown before payment.</li>
            <li><strong>Sponsors</strong> buy match pools (100% of the pool goes to pet care as gifts are matched) and can add featured placement (e.g. 10% of pool). All sponsor names here are invented mock brands.</li>
            <li><strong>Rescuers / shelters</strong> can subscribe to <strong>Rescue Pro RM29/month</strong> (purely digital: custom page, donor export, batch photo coach). Optional, never required to fundraise.</li>
            <li><strong>PetFinder.my</strong> verifies shelters/rescuers and disburses weekly payouts; 0% platform fee on donor gifts at launch.</li>
          </ul>
          <div class="notice blue small mt-2">In this demo, payment processing, payouts, sponsors and premium subscriptions are simulated or mock. No real money moves and no card details are collected.</div>
        </div>
      </section>

      <div class="section-head"><div><h2>Validation at a glance</h2><p>Real starter datasets for the two core models; synthetic logs for the two simulation-calibrated models.</p></div></div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Model</th><th>Data</th><th>Validation</th><th>Baseline</th><th>Honest limit</th></tr></thead>
          <tbody>
            <tr><td><strong>Photo appeal</strong></td><td>9,912 Pawpularity photos (official)</td><td>RMSE ${fmtNum(m.pawpularity.chosen.rmse, 2)} · R² ${fmtNum(m.pawpularity.chosen.r2, 2)} · ρ ${fmtNum(m.pawpularity.chosen.spearman, 2)}</td><td>Mean RMSE ${fmtNum(m.pawpularity.baseline_mean.rmse, 2)}; 12 flags alone R² ${fmtNum(m.pawpularity.flags_only.r2, 2)}</td><td>Noisy, partly subjective target; use as relative signal</td></tr>
            <tr><td><strong>Adoption speed</strong></td><td>14,993 Adoption Prediction profiles (official)</td><td>Acc ${fmtNum(m.adoption.chosen.accuracy, 3)} · macro-F1 ${fmtNum(m.adoption.chosen.macro_f1, 2)} · QWK ${fmtNum(m.adoption.chosen.qwk, 2)} · long-stay AUC ${fmtNum(m.adoption.chosen.long_stay_auc, 2)}</td><td>Majority acc ${fmtNum(m.adoption.majority.accuracy, 3)}</td><td>2019 data; same-day class poorly recalled; associational</td></tr>
            <tr><td><strong>Donor ask</strong></td><td>80,000 synthetic impressions</td><td>AUC ${fmtNum(m.donor.metrics.auc, 2)} · Brier ${fmtNum(m.donor.metrics.brier, 3)} · smart ask +${fmtNum(m.donor.policy.uplift_vs_fixed25_pct, 1)}% vs flat RM25</td><td>Flat RM25 expected ${fmtRM(m.donor.policy.expected_rm_per_1000_impressions.fixed_25, 0)}/1k views</td><td>Synthetic calibration; re-fit on live logs</td></tr>
            <tr><td><strong>Bot risk</strong></td><td>40,000 synthetic sessions</td><td>AUC ${fmtNum(m.bot.metrics.auc, 2)} · FPR ${pct(m.bot.thresholds["0.6"].false_positive_rate, 2)} at review threshold</td><td>Hard rules always on</td><td>Synthetic; replace with live abuse logs</td></tr>
          </tbody>
        </table>
      </div>

      <div class="section-head"><div><h2>Unit economics per 1,000 active users</h2><p>Transparent assumptions; adjust them in the cost calculator under Trust &amp; Cost.</p></div></div>
      <section class="grid-3">
        <div class="stat"><div class="label">Hosting + inference</div><div class="value">US$${fmtNum(cost.cost.total_usd_per_month, 2)}/mo</div><div class="sub">≈ ${fmtRM(cost.cost.total_rm_per_month, 2)} · no per-request LLM</div></div>
        <div class="stat"><div class="label">Expected funds / month</div><div class="value">${fmtRM(cost.funds.total_funds_rm, 0)}</div><div class="sub">${fmtRM(cost.funds.donor_gifts_rm, 0)} gifts + ${fmtRM(cost.funds.sponsor_match_rm, 0)} match</div></div>
        <div class="stat"><div class="label">Cost as % of funds</div><div class="value">${fmtNum(cost.ratios.cost_as_pct_of_funds, 2)}%</div><div class="sub">${fmtNum(cost.ratios.funds_per_usd_of_cost, 0)}× funds per US$ spent</div></div>
      </section>

      <div class="section-head"><div><h2>Safeguards &amp; limitations</h2><p>What is real today and what is deliberately simulated.</p></div></div>
      <section class="grid-2">
        <div class="card">
          <h3>Safeguards against bots and abuse</h3>
          <ul class="small muted" style="padding-left:18px;margin:0">
            <li>In-memory per-IP rate limits (240 req/min general, 20 donations/min, 60 scores/min).</li>
            <li>Donation caps (RM 5 min, RM 500 max), velocity checks (8 gifts / 10 min per IP hash), honeypot field.</li>
            <li>Bot-risk model (AUC ${fmtNum(m.bot.metrics.auc, 2)} on synthetic logs) with review/step-up and block thresholds, plus deterministic hard rules.</li>
            <li>Idempotency keys prevent duplicate simulated charges; every decision is logged to an audit table.</li>
            <li>Model inputs validated and capped; photo uploads resized and stored locally; no credentials or API keys in the app.</li>
          </ul>
        </div>
        <div class="card">
          <h3>Honest limitations</h3>
          <ul class="small muted" style="padding-left:18px;margin:0">
            <li>Payments, payouts, sponsors and Rescue Pro are simulated/mock; no real money moves.</li>
            <li>Donor propensity and bot-risk models are trained on synthetic logs, not real donor or abuse data.</li>
            <li>Photo appeal explains ~${Math.round(m.pawpularity.chosen.r2 * 100)}% of Pawpularity variance; it is a prioritisation signal, not a verdict on a pet's worth.</li>
            <li>Adoption model uses 2019 PetFinder.my listings; class 0 (same-day adoption) recall is ${fmtNum((m.adoption.per_class_recall || [0])[0], 2)}.</li>
            <li>Demo pet profiles are synthetic; public demo photos are CC-licensed / public-domain images from Wikimedia Commons (credits in PHOTO_CREDITS.md). Models were trained on the official starter datasets; no raw starter rows or photos are redistributed here, and no live PetFinder.my data was scraped.</li>
            <li>No paid APIs or paid data; all inference runs on CPU with local model artifacts.</li>
          </ul>
        </div>
      </section>
      <div class="notice mt-3">Data &amp; licensing: official PetFinder.my starter datasets are used for non-commercial competition research only (per Rules B.4). Trained weights and code are released under MIT (code) / CC BY 4.0 (docs) if selected; no raw starter rows are redistributed beyond the demo judging context.</div>
    `;
  }

  // ---------------------------------------------------------------- router
  async function getMeta() {
    if (state.meta) return state.meta;
    state.meta = await api("/api/meta");
    return state.meta;
  }
  async function renderRoute() {
    const token = ++state.renderToken;
    renderHeader();
    const raw = (location.hash || "#/").replace(/^#\/?/, "");
    const [pathPart] = raw.split("?");
    const parts = pathPart.split("/").filter(Boolean);
    state.currentCampaign = null;
    state.currentAsk = null;
    try {
      if (parts.length === 0) await renderHome(token);
      else if (parts[0] === "pets") await renderPets(token);
      else if (parts[0] === "pet" && parts[1]) await renderPet(decodeURIComponent(parts[1]), token);
      else if (parts[0] === "studio") await renderStudio(token);
      else if (parts[0] === "sponsors") await renderSponsors(token);
      else if (parts[0] === "ops") await renderOps(token);
      else if (parts[0] === "impact") await renderImpact(token);
      else view.innerHTML = notFoundHTML("Page not found", "Try the Pets page or Shelter Studio.");
    } catch (err) {
      if (token !== state.renderToken) return;
      console.error(err);
      view.innerHTML = `<div class="card"><h2>Something went wrong</h2><p class="muted">${esc(err.message || "Unknown error")}</p><button class="btn btn-primary mt-2" type="button" onclick="location.reload()">Reload</button></div>`;
    }
  }

  window.addEventListener("hashchange", () => { closeModal(); window.scrollTo({ top: 0, behavior: "instant" }); renderRoute(); });
  window.addEventListener("DOMContentLoaded", () => { renderFooter(); renderRoute(); });
  if (document.readyState !== "loading") { renderFooter(); renderRoute(); }
})();
