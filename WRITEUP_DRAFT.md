# PawPledge: turning every “aww” into meals, meds and a second chance

**Submitted on Kaggle (2026-12-20): https://www.kaggle.com/competitions/petfinder-ai-fur-good/writeups/pawpledge-ai-micro-fundraising-for-petfinder-my**

**Links**
- Live demo: https://pawpledge.jiamu970214.workers.dev · GitHub: https://github.com/Jeromelll/pawpledge-ai-fur-good
- Public Kaggle Notebook: https://www.kaggle.com/code/jeromeleto/pawpledge-data-science-modeling · Video (2:47): https://youtu.be/aOGHEeF9Maw

## The problem

PetFinder.my has listed more than 230,000 animals and supported 89,000 adoptions, with 28,000 rescuers and shelters relying on it. Finding homes is only half of rescue: every animal waiting needs food, vaccinations, sterilisation and vet care, and most rescuers pay out of pocket. A lonely “Donate Now” button rarely sparks giving, donor fatigue is real, and generic AI tools often cost more to run than they raise. Our brief was to build a working digital fundraising system where data science or machine learning does real work under the hood and running costs stay low.

## What PawPledge does

PawPledge is a web system with two sides that share one model layer.

**Shelter Studio (rescuers and shelters).** A rescuer enters a pet’s basics, uploads a photo and optionally ticks 12 photo-composition flags. In about a minute they get: (1) a 1–100 **Charm score** with a percentile against 9,912 starter pets; (2) **long-stay risk** — the probability the pet will wait more than 30 days, the most likely wait bucket and expected wait days; (3) a **Photo Coach** with concrete suggestions; and (4) a template-generated campaign story with suggested gift tiers. They publish and get a shareable page.

**Guess & Give (donors).** A visitor sees a pet and answers a 10-second question: “How long will a pet like Luna wait for a home?” After guessing, the page reveals the adoption model’s prediction and probability bars, then offers a **smart ask**. Every gift is matched by a sponsor pool while it lasts; the receipt shows the gift, the 2.9% + RM1 pass-through processing fee, the match and the net amount to the pet.

**Smart priority and sponsor dashboard.** The rescuer dashboard ranks active campaigns by expected donation revenue per 1,000 card views. Sponsors see pool utilisation and matched amounts, and can add a mock match pool. A Trust & Cost page exposes model cards, a live bot-guard simulator, audit logs and a cost calculator.

## Who pays, and how money reaches pets

Three revenue paths, all digital:

1. **Donors** give RM 10–100 micro-gifts. In production, checkout runs through a payment gateway (Stripe Malaysia cards/FPX); donors see the processing fee (2.9% + RM1) before paying. PawPledge takes **0% platform fee** on gifts at launch. PetFinder.my verifies shelters/rescuers and disburses funds weekly to their registered accounts.
2. **Sponsors** buy match pools. 100% of the pool goes to pet care as gifts are matched, and sponsors can add featured placement (for example, 10% of the pool). This gives local businesses a measurable “cost per RM raised” and visible community impact.
3. **Rescuers** can subscribe to **Rescue Pro at RM29/month** — purely digital features such as a custom campaign page, donor export and batch photo coaching. It is optional and never required to fundraise.

**What is simulated in this demo:** payment processing, payouts, sponsor invoices and subscriptions. Checkout is a clearly labelled simulated payment that writes to a local ledger with idempotency keys; no card details are collected and no real money moves. All sponsor brands are invented mock names, and people can add a mock pool from the sponsor page. The writeup and UI state this explicitly.

## Data and models

We used only the two official PetFinder.my starter datasets (plus documented synthetic logs), with no scraping of the live PetFinder.my site. Every model was validated against a simple baseline in the attached Notebook.

| Model | Product job | Data | Validation (5-fold CV unless noted) |
|---|---|---|---|
| **Photo appeal** | Charm score, Photo Coach, priority | Official Pawpularity: 9,912 photos | EfficientNet-B0 (frozen ImageNet) embeddings + Ridge, alpha=8000: **RMSE 18.33 vs 20.59 mean baseline**, MAE 13.53, R² 0.21, Spearman 0.40. The 12 flags alone have R²≈0 (shown explicitly). |
| **Adoption speed** | Long-stay risk, urgency, expected wait | Official Adoption Prediction: 14,993 profiles | HistGradientBoosting: **accuracy 0.413 vs 0.280 majority**, macro-F1 0.325, QWK 0.350, log-loss 1.331, long-stay AUC 0.708. Per-class recall: 0.03 / 0.33 / 0.41 / 0.22 / 0.66. |
| **Donor propensity** | Smart ask amount (RM10/25/50/100) | Synthetic logs: 80,000 impressions | LogisticRegression: AUC 0.751, Brier 0.0125, calibration 0.0128 predicted vs 0.0128 actual. Smart ask yields RM 372.7 expected per 1,000 views vs RM 352.5 for flat RM25 (**+5.7%**). |
| **Bot / abuse risk** | Allow / review / block before payment | Synthetic sessions: 40,000 | LogisticRegression: AUC 0.899, Brier 0.051; at 0.60 review threshold, FPR 0.77% and recall 61.9%, plus deterministic rules. |

**Honest error analysis.** Pawpularity is noisy and partly subjective: R² 0.21 means the model only supports relative prioritisation and coaching, not a verdict on a pet’s worth; error is roughly ±18 points (we show the band in the UI). The adoption model is strong at separating 90+ day stays (recall 0.66) but nearly blind to same-day adoptions (0.03); it uses 2019 listings and its outputs are associational. Donor propensity and bot risk use synthetic logs that we documented and labelled; they validate the pipeline and unit-economics assumptions, not real-world lift. We will re-fit both on live logs after launch. The Notebook includes residual slices, worst errors, confusion matrices, calibration tables and limitations.

## Safeguards against bots and abuse

- Per-IP rate limits: 240 requests/min, 20 donations/min, 60 photo scores/min.
- Gift limits: RM 5 minimum, RM 500 maximum, more than 8 gifts per 10 minutes per IP hash blocks.
- Honeypot field and bot user-agent checks; the risk model triggers step-up verification at ≥0.60 and blocks at ≥0.85.
- Idempotency keys prevent duplicate simulated charges; campaigns stop accepting gifts once the goal is reached.
- Every risk decision and simulated donation is written to an audit log; inputs are validated and output is escaped.

## Operating cost and margin

The system runs four small local models: a 20 MB EfficientNet-B0 backbone plus three scikit-learn models, served by one Python process with SQLite. Campaign stories use deterministic templates, so there is **no per-request LLM cost**. The main cost is a small always-on host.

Base case per **1,000 active users per month**: 2.5 pet-card views per user → 2,500 impressions. At the smart-ask model’s RM 372.7 per 1,000 views, expected donor gifts are RM 932; a 30% sponsor match adds RM 280 → **RM 1,211 (~US$269) expected monthly funds**. Costs are US$6.00 hosting (US$5 VPS + US$1 domain amortised) + US$0.25 CPU inference budget + US$0 LLM = **US$6.25/month (~RM 28)**, i.e. **2.3% of expected funds** and about **43× funds per US$ of cost**. Payment fees (about RM 52/month in this scenario) are pass-through and shown separately. Sensitivity: conservative assumptions (1 card/user, 15% match) give RM 429 funds and 6.6% cost; optimistic (4 cards/user, 50% match) give RM 2,236 funds and 1.3% cost. These are planning assumptions from a synthetic donor model, not a revenue forecast.

## Reproducibility and limits

The Kaggle Notebook is self-contained, runs end to end, and reproduces every metric above; the repository contains the training script, model artifacts and the live app. The app runs locally with `python3 server.py` and works on fresh photos and form inputs.

Remaining limits are explicit: payments and sponsors are simulated; donor and bot models await real logs; the browser demo runs a frozen EfficientNet-B0 exported to ONNX (first load downloads about 16 MB and is cached); and the visual model could be improved with a larger backbone or fine-tuning. What is already built is a complete, honest loop from a rescuer’s photo to a safe, matched micro-gift — powered by small models that cost pennies, not dollars, per user.
