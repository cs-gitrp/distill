# Distill: Design

**Status:** planned · 24 Dec 2026 · Follows `chandan-design` (top 1%, own identity, both themes designed, alive, every
state designed). Every screen is designed before it's built; nothing ships default-looking.

## 1. The idea

**Distill is a still house.** Raw traffic goes in; the stillman makes the *cut*; the heart of it is condensed into
something small and strong; nothing leaves until it has been **proofed**. In old distilleries the spirit ran through a
locked glass *spirit safe*: the stillman could see and test it but only the officer held the key. That is Distill's
promotion gate: the Engineer can see and test everything; only a human holds the key.

The words fit the product exactly, so they become its vocabulary: **cuts** (slices), **proof** (both the evidence and
the strength), **proof sheet** (evidence card), **spirit safe** (approval), **valve** (route), **logbook** (ledger).

**Identity test (hide the logo):** copper pipework carrying live traffic, glass vials whose fill is a probability, brass
gauges for money, a paper proof sheet with a stamped pre-registration, a key that turns. No other product looks like
this. It is a craft workshop with measuring instruments, not a bar: no bottles, no alcohol imagery.

**What it must never become:** a heading over four stat cards; a grid of identical rounded boxes; purple-blue gradients
or glows; a generic "AI observability dashboard".

## 2. Visual language

| | Light ("day shift") | Dark ("night shift") |
|---|---|---|
| Ground | warm paper `#F6F1E7` | deep warm charcoal `#16130F` |
| Surfaces | paper `#FFFDF8` with soft real shadows | lifted `#211C17`, raised `#2B241D`, each with a 1px warm edge `#3A3128` |
| Ink | `#1C1A17` | `#EFE7DA` |
| Copper (the original model, primary accent) | `#B5652B` | `#D98A4E` |
| Verdigris (the distilled model, pass) | `#2F6F62` | `#5FA897` |
| Oxide (fail, rollback) | `#A23B2A` | `#E0765F` |
| Brass (money, highlights) | `#9C7A16` | `#D4B24A` |
| Glass | translucent paper tint, a single highlight stroke | translucent ink tint, a single highlight stroke |

Text contrast ≥ 4.5:1 in both themes (checked with the dataviz validator before build). Colour is never the only
signal: pass/fail also carry a word and a mark.

**Type (all open licence):**
- Headlines: **Fraunces** (OFL), big and tight; one word per headline set apart in its book italic ("Make your agent
  *lighter*").
- Body and UI: **Instrument Sans** (OFL).
- Numbers, code, tokens: **JetBrains Mono** (OFL), tabular figures; money always in mono.

**Depth:** paper on a workbench. Proof sheets and logbook pages are paper with real shadows; instruments (gauges, vials,
valves) sit on top as objects. Corners: 10px for paper, 999px only for vials and pills that are actually round; siblings
always share corner radii.

**Motion:** one library (Motion for React). Springs with a small overshoot for physical things (needles, keys, valves);
expo ease-out for paper. Transform and opacity only; canvas for flowing particles and liquid, which lowers its own
resolution on slow GPUs (target 60 fps on the GT 730). Every motion explains something (money moving, a decision being
made). `prefers-reduced-motion`: still, complete versions (values shown, steps listed).

## 3. Signature screens

### 3.1 The still room (home, U1 + U5)

- **Top: two brass gauges** side by side: "would have cost" and "did cost", today and this month. Needles move on a
  spring as requests are metered. Between them, a glass fills with the difference: **savings**, in ₹ (and $ toggle),
  labelled "at list price" for free-tier tenants.
- **Below: the column.** All the agent's traffic enters as one copper pipe on the left and splits into **cuts** (slices),
  each pipe's width its share of calls. Each cut's outlet shows where it goes now: copper = original model, verdigris =
  distilled, brass = cache. Tiny particles flow at a rate tied to live requests (capped, canvas). Hover or focus a cut:
  its name, share, cost per task, status.
- A distilled cut's pipe changes colour **only** when its route changes, so the picture is always the truth.

### 3.2 Cuts (the opportunity board, M2/M3)

- Each cut is a **sample vial**. Fill = probability a small model can take it over; the meniscus is a band showing the
  interval. **"Can't tell yet"** is a cloudy vial with "about N more runs" written on its label.
- The label reads like a hand-written tag: plain name ("rewrite a follow-up question"), share of traffic, savings if it
  works (₹/month, estimate), status (assessed, laddering, in shadow, canary 5%, live).
- Order tells something: by expected savings × probability, live cuts first.
- Hundreds of cuts: the rack becomes a dense list of mini vials with the same order; search and filters.

### 3.3 A run (trace explorer, U2)

- A logbook page. Each step is a line item: message, tool call (a brass tag with the tool name and arguments), tool
  result (indented, collapsible), the model that served it, and its cost in the right margin like a ledger column.
- PII shows as **redaction strips** with the tag inside (`PERSON_1`); hovering never reveals the original.
- The outcome is stamped at the bottom (succeeded, failed, thumbs down) with its source.
- Keyboard: j/k moves between steps, e expands a result, r opens a replay of this run.

### 3.4 Replay (side by side, U3)

- Two lanes: **copper** (original) and **verdigris** (distilled). The same task plays in both, step by step; matching
  steps are aligned across the gutter, differences marked with a short plain note ("different search words; same
  result").
- Each lane has its own small meter (₹ and seconds). The distilled lane usually finishes first; its meter stops lower.
  Nothing is staged: the replay is a real run (or a recorded shadow pair, labelled which).
- A physical scrubber at the bottom (draggable, flings, snaps to steps) to move through both lanes together.
- Phone: lanes become a swipe between two cards with the diff markers kept in a strip on top.

### 3.5 The proof sheet and the spirit safe (the promotion moment, U4)

The most important screen. Order of reveal tells the story of honesty:

1. The sheet slides up like paper. First line printed: **the pre-registration**: hypothesis, δ, the decision rule, the
   golden set size, with a dated stamp ("Pre-registered 3 Jan 2027, 10:42").
2. Then the result draws in: a horizontal interval for (distilled − original) against the **−δ line**, which was drawn
   first. The bar settles on a spring. Words beside it: "Not worse by more than 3 points (lower bound −1.2)", or "Can't
   tell: needs about 400 more runs", or "Worse: lower bound −4.8".
3. Must-pass checklist ticks one by one (each links to its case). Cost per task and latency, both sides.
4. "Read 20 failures" opens the failures in the replay view. The sheet is not complete until they are opened (the
   approve control stays locked until the approver has opened them: a small, honest friction).
5. **The spirit safe:** a brass key. The approver (signed in) turns it with a drag (or Enter); it resists slightly, then
   turns with a click-like spring. The sheet is countersigned with name and time.
6. The stage track plays: **shadow → 1% → 5% → 25% → 50% → live**, each a valve that opens as its analysis passes, in
   real time over the following hours (the screen can be left; it updates live).

### 3.6 Sabotage (S8)

A lever on the demo cut's panel, guarded by a cover that flips up. Pull: a broken adapter goes in at 5%. The valve turns
oxide red as the online checks breach; it swings back on its own; the gauges dip and recover; a logbook line is stamped
"Rolled back in N s (rule: schema failures > 0.5%)", with N and the rule filled from the real run. The Slack
message appears in a small toast that mirrors the real one.

### 3.7 The Engineer's logbook (U6)

A ledger book: each entry a typed line with a stamp: **PRE-REGISTERED**, **RESULT**, **DENIED**, **LESSON**,
**APPROVED**, **ROLLED BACK**. Live entries type in as the Engineer acts (AG-UI). Each entry links to its artefacts. The
hash chain is shown as a thin line in the margin linking entries; "verify" checks it in place and lights the line.

### 3.8 The public proof page (U7)

Editorial and long: the method in plain words, the tau2 results with intervals, the human-played comparison, DocuMind's
headline in its three labelled views, every failure. Every number is a link to its results file. Same identity, quieter
instruments.

## 4. Every state

| State | Design |
|---|---|
| No traffic yet | An empty column with the one-line connect snippet (Python, TS, curl tabs); the first real trace drips through the pipe and lands on a logbook page |
| Loading | Instruments rest at zero with a slow breathing highlight on the glass (still in reduced motion) |
| Error / offline | The affected instrument greys its needle and says what still works ("Traffic is flowing to your original models; Distill is catching up") |
| Fail-open active | A quiet brass banner: "Distill is bypassed; your agent is unaffected" |
| No permission | The key is shown in its slot, with "Only approvers can turn this" and who the approvers are |
| Very long names / many cuts / one cut | Long labels wrap on tags, never cut; one cut shows a single wide pipe; hundreds switch to the dense rack |
| Planned features | Not hidden or greyed: when someone reaches for one, a small note says "Planned" and what works today. Never on the home page |

## 5. Phones

Laid out, not shrunk: gauges stack; the column becomes a vertical pipe with cuts branching right; the replay is a swipe;
the proof sheet is a single column with the key at the bottom; touch targets ≥ 44 px; hover content also appears on tap.

## 6. Checks before any screen is called done

- [ ] Dark and light at 360, 390, 820, 1440, 1920 px: nothing cut off, overlapping or scrolling sideways
- [ ] Real data: long names, one item, many items, none
- [ ] Hover, focus, pressed, dragged, and frames in the middle of each animation
- [ ] Keyboard only, screen reader (gauges expose values; vials expose probability and interval), reduced motion, axe
- [ ] 60 fps on the GT 730 while particles and needles move
- [ ] No console errors
- [ ] Would it stand out among the best-designed products, and does every piece look like it belongs? If not, again
