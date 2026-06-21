# Planning — TakeMeter Network Engineering Post Classifier

Working notes for the design of a four-class domain classifier over Network
Engineering Stack Exchange posts. This document captures the decisions made
before and during data collection; the polished results live in `README.md`.

---

## 1. Community

**Choice:** Network Engineering Stack Exchange (`networkengineering.stackexchange.com`).

**Why this community.** It is a focused technical Q&A site where every post is a
real design or troubleshooting question written by practitioners. Crucially, the
questions sort naturally into distinct network sub-domains (wireless, switching,
routing, WAN/transport), which gives me clean, defensible class boundaries to
build a taxonomy around.

**Why it makes a good classification task.** The discourse is varied in a way
that is specifically hard for a classifier: the *same* surface vocabulary —
"Cisco," "interface," "port," "configure," "VLAN" — recurs across every
sub-domain, because almost everything is configured through similar gear. So a
model cannot succeed by keyword spotting; it has to learn which underlying
*domain* a question is about. That built-in vocabulary overlap is what makes the
task interesting rather than trivial, and it is where I expect the model to
struggle. The content is also CC BY-SA licensed and bulk-retrievable, so data
collection is principled and reproducible.

---

## 2. Labels

Four single-label classes; each post gets the one **primary** domain it concerns.

**`rf_access`** — The post is primarily about wireless / radio access: Wi-Fi,
IEEE 802.11, access points, wireless LAN controllers, SSIDs, channels and
frequencies, signal/interference, roaming, or wireless security.
- "WLC — how do I disable 2.4 GHz and leave only the 5 GHz channel enabled per WLAN (SSID)?"
- "Why are 802.11n data rates for 5 GHz not faster than for 2.4 GHz?"

**`switching`** — The post is primarily about Layer-2 behavior inside a local
network: VLANs, trunking, spanning tree, MAC tables, EtherChannel, stacking, and
access/trunk ports.
- "What is the difference between a standard VLAN and an extended VLAN?"
- "What's the difference between tag-based and port-based VLANs?"

**`routing`** — The post is primarily about Layer-3 path selection: routing
protocols (BGP, OSPF, EIGRP, RIP), static routes, the routing table,
redistribution, default gateway/route, NAT, or first-hop redundancy.
- "What are the differences between VRRP and HSRP?"
- "What is the difference between a routing table and a forwarding table?"

**`transport`** — The post is primarily about the WAN or overlay link that
carries traffic between sites: VPNs, IPsec, GRE/tunnels, MPLS, SD-WAN, DMVPN,
leased lines, or serial/WAN links.
- "How can I temporarily disable a Cisco AnyConnect VPN user from ASDM?"
- "What is the use of a tunnel interface on a Cisco router?"

**Taxonomy decisions made during planning.** I started wider, with `core`, `cpe`,
and `config` as well. I cut `core` and `cpe` because the community yielded too
few examples to train or test on. I cut `config` because it is an *activity*
(configuring a device), not a *domain*, and therefore overlapped every other
class — it was a persistent source of ambiguous annotations. Removing it left
four classes that are mutually exclusive by domain.

---

## 3. Hard edge cases

These are the boundaries I expected to be genuinely ambiguous, with the rule I
committed to applying consistently during annotation.

- **Routing protocol over a VPN/tunnel — `routing` vs `transport`.** Rule: label
  by the primary subject. If the question is about the tunnel/VPN/WAN link
  itself, it is `transport`; if it is about the routing protocol or
  path-selection logic, it is `routing`, even when a tunnel appears as context.
- **SSID-to-VLAN mapping — `rf_access` vs `switching`.** Rule: if the core of
  the question is the wireless side (SSID, WLC, radio), it is `rf_access`; if it
  is the VLAN/trunk plumbing on the switch, it is `switching`.
- **NAT on a WAN-edge router — `routing` vs `transport`.** Rule: NAT is a
  Layer-3 forwarding behavior, so it is `routing`, despite living on the WAN
  edge.
- **"How do I configure X" phrasing — everything vs the dropped `config`.** Rule
  (the reason `config` was removed): never assign a class based on the presence
  of configuration language; assign the underlying domain. A "how to configure
  OSPF" question is `routing`.

**Handling during annotation:** when a post sits on a boundary, apply the rule
above; if a post still resists clean assignment after the rule, it is a signal
the definition needs tightening, not that the post needs forcing — flag it and
revisit the definition before continuing.

---

## 4. Data collection plan

**Source.** Network Engineering Stack Exchange, queried through the Stack
Exchange Data Explorer (SQL over the public dataset), filtered to question posts
with positive score across the relevant tag families (wireless/802.11;
vpn/ipsec/mpls; bgp/ospf/routing; vlan/switch/spanning-tree; plus general
troubleshooting). The `text` field is title + body with HTML stripped.

**Target volume.** Roughly **110–120 labeled examples per class**, for a balanced
set of ~450–480, split 70/15/15 into train/validation/test.

**If a label is underrepresented after the first ~200 examples** (I expected
`rf_access` and `transport` to lag, since the site skews toward switching and
routing): (1) re-run the SEDE query with the tag filter narrowed to the
under-filled class to pull more *real* posts — preferred, because real data is
strictly better; (2) if real volume is exhausted, lightly down-sample the
majority classes toward the minority rather than padding; (3) only as a last
resort, add a small number of hand-verified synthetic posts for the rare class,
tracked separately so their effect can be measured and disclosed.

---

## 5. Evaluation metrics

**Why accuracy alone is not enough.** This is a four-way task where I care
specifically about the *hard, overlapping boundaries* (rf_access vs switching,
routing vs transport). Overall accuracy can hide a class that is failing — a
model that is excellent on switching and routing but poor on wireless can still
post a respectable accuracy number. The metric has to expose per-class behavior.

**Metrics I will use:**
- **Macro-F1** as the headline, because it weights every class equally regardless
  of support, so a collapsing minority class drags the score down instead of
  being masked.
- **Per-class precision, recall, and F1**, to see *which* class fails and in
  which direction (e.g. low recall = the class is being missed; low precision =
  the class is a magnet that absorbs others).
- **Confusion matrix**, to identify the specific label *pair* responsible for the
  errors — a directional pattern points straight at the boundary the model
  hasn't learned.
- **Baseline comparison:** the same metrics for a zero-shot LLM, so I can tell
  whether fine-tuning a small model actually buys anything over prompting a
  strong general model on this task.

---

## 6. Definition of success

The intended deployment is a triage/auto-tagging aid for the community: suggest
a domain tag for each new question so it routes to the right responders, with a
human able to override.

**Specific, checkable success criteria:**
- **Useful:** macro-F1 ≥ **0.80**, AND no single class with recall below
  **0.70** (so no domain is being silently dropped).
- **Good enough for deployment as a suggestion tool:** correctly tag ≥ **80%** of
  posts, so a human reviewer only corrects a minority — at that rate, suggested
  tags save more effort than they create.
- **Worth fine-tuning at all:** the fine-tuned model must at least **match** the
  zero-shot baseline's macro-F1. If a zero-shot LLM beats it, the honest
  conclusion is that fine-tuning a small encoder is the wrong tool at this data
  scale, and that finding is itself a valid project outcome.

**Evaluation-plan review.** These criteria are objective: each is a number I can
read directly off the per-class report and the baseline comparison at the end,
so I can determine pass/fail without judgment calls.

---

## AI Tool Plan

**Annotation assistance (disclosed).** I will use an **AI-assisted heuristic to
pre-label** each post from its Stack Exchange tags and keywords, then review and
correct every pre-label by hand. Pre-labeled rows are tracked with a
`needs_review` flag so my correction effort concentrates on the low-confidence
cases, and the use of pre-labeling is disclosed in the README's AI Usage
section. No label ships without human review.

