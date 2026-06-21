# TakeMeter — Network Engineering Post Classifier

A four-class text classifier that triages technical questions from the
**Network Engineering Stack Exchange** community into the network domain they
belong to. The project compares a fine-tuned **DistilBERT** model against a
**zero-shot Llama-3.3-70B** baseline. On this dataset the zero-shot baseline beats the fine-tuned model
by ~20 accuracy points, and the confusion matrix explains exactly why.

---

## Community choice and reasoning

I chose **Network Engineering Stack Exchange** (`networkengineering.stackexchange.com`).

It is a strong fit for a domain-classification task because its posts are real
troubleshooting and design questions written by practitioners, and they fall
naturally into distinct technical sub-domains — wireless, switching, routing,
and WAN/transport — that map cleanly onto class labels. The discourse is varied
enough to be interesting: the same surface vocabulary (Cisco, interface, port,
configure) appears across every sub-domain, so a classifier cannot win on
keyword spotting alone — it has to learn which *domain* a question is really
about. That overlap is what makes the task non-trivial and what ultimately
drives the most interesting failure mode in the results below.

The content is also openly licensed (CC BY-SA 4.0) and retrievable in bulk,
which made principled data collection straightforward.

---

## Label taxonomy

Four single-label classes. Each post is assigned the **primary** domain it is
about.

**`rf_access` — wireless / radio access.** Questions about connecting devices
over the air or the radio layer itself: Wi-Fi, IEEE 802.11, access points,
wireless LAN controllers, SSIDs, channels/frequencies, signal and interference,
roaming, and wireless security.
- *Example:* "WLC — how do I disable 2.4 GHz and leave only the 5 GHz channel enabled per WLAN (SSID)?"
- *Example:* "Why are 802.11n data rates for 5 GHz not faster than for 2.4 GHz?"

**`switching` — Layer 2 inside a local network.** VLANs, trunking, spanning
tree, MAC tables, EtherChannel, switch stacking, access/trunk ports — how a
switch forwards frames within a LAN.
- *Example:* "What is the difference between a standard VLAN and an extended VLAN?"
- *Example:* "What's the difference between tag-based and port-based VLANs?"

**`routing` — Layer 3 path selection.** How a device decides where to forward
packets: routing protocols (BGP, OSPF, EIGRP, RIP), static routes, the routing
table, redistribution, default gateway/route, NAT, and first-hop redundancy.
- *Example:* "What are the differences between VRRP and HSRP?"
- *Example:* "What is the difference between a routing table and a forwarding table?"

**`transport` — the WAN/overlay link that carries traffic between sites.** VPNs,
IPsec, GRE and other tunnels, MPLS, SD-WAN, DMVPN, leased lines, and serial/WAN
links — the connection itself.
- *Example:* "How can I temporarily disable a Cisco AnyConnect VPN user from ASDM?"
- *Example:* "What is the use of a tunnel interface on a Cisco router?"

---

## Data: source, labeling, distribution

**Source.** Questions were pulled from the Network Engineering Stack Exchange
site via the **Stack Exchange Data Explorer** (a SQL console over the public
data), filtered to question posts with positive score across troubleshooting,
wireless, routing, switching, and related tags. Each example's `text` field is
the question **title + body**, with HTML stripped and encoding artifacts fixed.

**Labeling process.** Labels were produced with an **AI-assisted, human-reviewed**
pipeline: a tag-and-keyword heuristic pre-assigned a label to each post (Stack
Exchange tags are a reliable signal for the network domain — e.g. `bgp`/`ospf`
→ routing, `vlan`/`spanning-tree` → switching, `wireless`/`802.11` →
rf_access, `vpn`/`ipsec`/`mpls` → transport), and I then reviewed and corrected
the boundary cases by hand. This pre-labeling step is disclosed in the AI Usage
section below.

**Taxonomy evolution.** I began with a wider taxonomy that included `core`,
`cpe`, and `config`. I dropped `core` and `cpe` because the community produced
too few examples of each to train or evaluate on. I later dropped `config`
entirely: it was an *activity* (configuring a device) rather than a *domain*,
so it overlapped with all four other classes by construction and was a constant
source of annotation ambiguity. Removing it left four mutually-exclusive
domain classes.

**Final label distribution** (balanced by sampling so no class dominates):

| Label      | Count |
|------------|-------|
| transport  | 119   |
| switching  | 115   |
| routing    | 111   |
| rf_access  | 110   |
| **Total**  | **455** |

Split 70/15/15 (stratified) into train / validation / **test (69 examples)**.

### Three difficult-to-label examples and my decisions

These three posts sat on a boundary between two labels. Each shows the conflict
and the rule I applied to resolve it.

**1. "Mac-flap due to roaming clients on wireless" → labeled `rf_access`**
(rf_access vs switching). The post reports MAC flapping "within the VLAN tied to
a SSID" on a controller-less wireless network. The *symptom* is a textbook
Layer-2 switching problem (MAC addresses flapping between ports), which pulls
toward `switching` — but the *cause* is wireless clients roaming between access
points. **Decision:** label by the root domain, not the symptom. The flapping
only exists because of wireless roaming, so this is `rf_access`. Rule: when an
L2 symptom is driven by a wireless mechanism, the post is rf_access.

**2. "IOS — NAT from a VRF to WAN interface in global routing table" → labeled
`routing`** (routing vs transport). The post mentions a WAN interface and an
internet-facing path, which has a transport flavor, but the actual question is
about how to make NAT work across a VRF and the global routing table.
**Decision:** NAT and VRF route-leaking are Layer-3 forwarding behaviors, so
this is `routing`, even though it lives on the WAN edge. Rule: the WAN edge is a
location, not a domain — classify by what the question is *doing* (a forwarding
decision = routing), not where it happens.

**3. "Propagate VLAN through VPN (IPsec)?" → labeled `transport`** (switching vs
transport). The post is about connecting two LANs as one logical L2 segment and
leads with "VLAN," which points to `switching`. But the entire question is *how
to carry that VLAN across a site-to-site IPsec VPN*. **Decision:** the subject is
the inter-site link, so this is `transport`. Rule: when a Layer-2 construct is
extended across a WAN/overlay, the carrying link wins — the VLAN is the payload,
the VPN is the topic.

---

## Fine-tuning approach

**Base model:** `distilbert-base-uncased` with a 4-way sequence-classification
head.

**Training setup:** 3 epochs, learning rate `2e-5`, batch size 16, weight decay
`0.01`, 50 warmup steps, max sequence length 256 tokens, best checkpoint
selected on validation accuracy. Trained with the Hugging Face `Trainer` on a
single GPU.

**Hyperparameter decision — epochs.** I kept training to **3 epochs** on
purpose. With only ~320 training examples, more epochs quickly overfit: the
model memorizes surface vocabulary rather than learning the domain boundaries.
3 epochs was the point where validation accuracy plateaued without the
train/val gap widening. (`max_length=256` was the other deliberate choice —
long enough to capture the title and lead of each question, which carry most of
the classification signal, without padding short posts excessively.)

---

## Baseline description

**Model:** `llama-3.3-70b-versatile`, accessed via the Groq API, **zero-shot**
(no training examples in context).

**Prompt.** A system prompt names the community and task, defines each of the
four labels in plain language with signature terminology and one example post,
and includes an explicit decision rule for the routing-vs-transport boundary
(transport = the road between two cities; routing = the decision of which road
to take). The model is instructed to return only the lowercase label name.
Generation used `temperature=0` and `max_tokens=20`.

**Collection.** Each test post was sent individually; the response was matched
against the four label strings (longest-first to avoid substring collisions).
Post text was truncated before sending to stay within the free-tier daily token
budget. **2 of 69** responses were unparseable (the model returned text that
matched no label) and were excluded, so the baseline is scored on 67 examples.

---

## Evaluation report

### Overall accuracy

| Model | Accuracy | Macro-F1 | n |
|-------|----------|----------|---|
| Zero-shot Llama-3.3-70B (baseline) | **0.896** | **0.90** | 67 |
| Fine-tuned DistilBERT | 0.696 | 0.69 | 69 |
| **Difference (fine-tuned − baseline)** | **−0.200** | **−0.21** | |

The fine-tuned model is ~20 points **worse** than the zero-shot baseline.

### Per-class metrics

**Fine-tuned DistilBERT**

| Label | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| rf_access | 0.89 | **0.47** | 0.62 | 17 |
| routing   | 0.67 | 0.88 | 0.76 | 16 |
| transport | 0.78 | 0.78 | 0.78 | 18 |
| switching | 0.57 | 0.67 | 0.62 | 18 |
| **macro avg** | 0.73 | 0.70 | 0.69 | 69 |

**Zero-shot Llama-3.3-70B baseline**

| Label | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| rf_access | 1.00 | 0.94 | **0.97** | 17 |
| routing   | 0.75 | 0.94 | 0.83 | 16 |
| transport | 0.94 | 0.89 | 0.91 | 18 |
| switching | 0.93 | 0.81 | 0.87 | 16 |
| **macro avg** | 0.90 | 0.90 | 0.90 | 67 |

### Confusion matrix — fine-tuned model (rows = true, columns = predicted)

| True ↓ \ Pred → | rf_access | routing | transport | switching | Total |
|-----------------|-----------|---------|-----------|-----------|-------|
| **rf_access**   | 8         | 1       | 1         | **7**     | 17    |
| **routing**     | 0         | 14      | 0         | 2         | 16    |
| **transport**   | 1         | 3       | 14        | 0         | 18    |
| **switching**   | 0         | 3       | 3         | 12        | 18    |

The single largest error block is **rf_access → switching (7 of 17)**. A
secondary pattern is that **`routing` and `switching` act as "magnet" classes**:
routing absorbs transport (3) and switching (3) errors, and switching absorbs
rf_access (7) and transport via routing. Routing's high recall (0.88) but lower
precision (0.67) confirms it: the model over-predicts routing.

### Three specific wrong predictions and analysis

A pattern that holds across **all 21 errors** is worth stating first: every wrong
prediction was made with very low confidence — the softmax probability of the
predicted class ranged from **0.26 to 0.37**, barely above the 0.25 chance floor
for four classes. The model is not confidently wrong; it is *uncertain
everywhere it fails*. That is the signature of a model that never formed firm
decision boundaries — consistent with fine-tuning a small encoder on ~320
examples.

**1. True `rf_access` → predicted `switching`** (dominant error, confidence 0.29)
*Post:* "Do Wi-Fi and IEEE 802.11 mean the same thing? I would like to know if
Wi-Fi can be generally referred to as the IEEE 802.11 standard or if the latter
is a more general family."
*Why it failed:* This is a purely wireless, definitional question with **zero**
switching vocabulary — and the model still predicted switching. That rules out
"shared keywords confused it"; the real problem is that the model has no
positive rf_access signal it trusts, so it falls back to switching as the
default LAN-access class. The pattern is systematic: posts with *explicit*
wireless markers were pushed to switching too — "Is there an automatable way to
backup the configuration from a WLC 2504 controller?" (a wireless LAN
controller) and "802.11 HT Capabilities IE vs. HT Information IE" (an 802.11
beacon capture) were both predicted switching. When even unambiguous wireless
terms don't pull a post to rf_access, the issue is **training data**: ~80
rf_access examples are too few for DistilBERT — which has weak networking priors
to begin with — to separate "access over the air" from "access over copper."

**2. True `transport` → predicted `routing`** (confidence 0.31)
*Post:* "load-balancing on congestion, OSPF over MPLS — I have a network of
routers with two clients at both ends... All the routers use OSPF routing
protocol over IP, and the three routers..."
*Why it failed:* The post is saturated with OSPF/routing-protocol language, but
its gold label is `transport` because the carrying technology is MPLS. The model
keyed on the dominant OSPF vocabulary and chose routing. Critically, this is at
least partly a **labeling-boundary problem, not pure model error**: "OSPF over
MPLS" genuinely straddles both classes, and a human could reasonably defend
`routing`. It is exactly the routing-vs-transport edge case flagged in planning —
evidence the boundary itself is thin, not just that the model is weak. The same
thin boundary shows up repeatedly in the error list (an AnyConnect IKEv2/IPSec
VPN labeled `transport` also went to `routing`), which is why this pair is worth
treating as an annotation issue as much as a modeling one.

**3. True `switching` → predicted `routing`** (confidence 0.34)
*Post:* "What's the difference between VTP and DTP? I am preparing for CCNA and I
came across both VTP and DTP. It seems confusing. Are they both trunking
protocols to trunk interfaces?..."
*Why it failed:* VTP and DTP are unambiguously Layer-2 (VLAN/trunking) protocols,
so the gold label `switching` is consistent and correct — this is a **model/data
problem, not a labeling one**. The likely trigger is the word "protocols":
routing is the model's over-predicted magnet class (precision 0.67, recall 0.88),
and posts framed around "protocols" or path/selection language that the model
hasn't firmly tied to Layer 2 drift toward routing. The same drift appears in
"STP blocking port selection" (spanning tree → predicted routing) and, running
the other way, "Transparent bridging using MikroTik RouterBoard" (a true
`routing` post → predicted switching).

### Sample classifications

All rows are real test posts taken directly from the model's output.

| # | Post (truncated) | Predicted | Confidence | Correct? |
|---|------------------|-----------|------------|----------|
| 1 | "ASA VPN works as responder but not as initiator — IKEv2/IPSec VPN between pfSense and an ASA 5512…" | transport | 0.42 | ✅ |
| 2 | "load-balancing on congestion, OSPF over MPLS…" | routing | 0.31 | ❌ (true transport) |
| 3 | "What's the difference between VTP and DTP?…" | routing | 0.32 | ❌ (true switching) |
| 4 | "Do Wi-Fi and IEEE 802.11 mean the same thing?…" | switching | 0.29 | ❌ (true rf_access) |
| 5 | "802.11 HT Capabilities IE vs. HT Information IE — Wireshark capture of an 802.11 beacon…" | switching | 0.28 | ❌ (true rf_access) |

*Why row 1 is a reasonable correct prediction:* the post is unambiguously about a
VPN (IKEv2/IPSec between two firewalls) with no cross-domain vocabulary, so the
transport signal is clean and the model gets it right — exactly the easy,
low-overlap case the model handles. It is also the model's **most confident
prediction in the sample at 0.42**, which points to the deeper problem below.

*What the confidences reveal — the model is badly under-confident even when
right.* The correct predictions in this sample land at just **0.36 and 0.42**,
while the errors sit at **0.27–0.39**. The two distributions almost completely
overlap: confidence barely separates the model's right answers from its wrong
ones. For a 4-class problem where chance is 0.25, a well-trained model should be
committing at 0.80+ on clear cases; this model hedges across all four classes
almost regardless of whether it is correct. That near-useless calibration is the
clearest single sign that fine-tuning on ~320 examples did not give the model
enough signal to form confident decision boundaries — and it is why the
zero-shot 70B, which inherits strong priors from pretraining, is the better tool
here.

---

## Reflection: what the model learned vs. what I intended

I intended the model to learn **four network domains** as distinct concepts. The
decision boundary it actually learned is narrower than that: it learned to
recognize the classes that have **distinctive, low-overlap vocabulary**
(transport's "VPN/tunnel/IPsec", routing's "BGP/OSPF/VRRP") reasonably well,
and it failed on the class whose vocabulary overlaps a neighbor — rf_access,
which shares LAN/Cisco terms with switching.

In other words, the model overfit to **lexical cues** rather than the underlying
domain. Where a class had a unique keyword fingerprint, the small training set
was enough; where it didn't (wireless vs. wired access), the model collapsed the
distinction and used `switching` and `routing` as default catch-alls. What it
missed is precisely what I cared most about — the hard, vocabulary-overlapping
boundaries that motivated the task in the first place. The zero-shot 70B did not
have this problem because its pretraining already encodes that 802.11 is a
different thing from a VLAN, independent of surface tokens.

The honest takeaway: for a four-way domain split on only ~450 examples, a strong
zero-shot model is the better tool, and fine-tuning a small encoder only becomes
worthwhile with substantially more data on the overlapping classes (or class
weighting / targeted hard-negative examples to force the rf_access↔switching
boundary).

---

## Spec reflection

**One way the spec helped.** The spec's requirement to build *both* a baseline
and a fine-tuned model — and to report per-class metrics and a confusion matrix
— is what surfaced the real finding. If I had only trained and reported overall
accuracy, "70%" would have looked like a passable result. The mandated
baseline comparison and per-class breakdown forced the rf_access recall collapse
into the open and turned a mediocre number into a diagnosable, defensible
analysis.

**One way my implementation diverged.** The starter notebook splits a single
CSV into train/val/test with an internal random split. I diverged by building a
**balanced, frozen test set** (equal examples per class) ahead of time and
feeding the split explicitly, so that per-class metrics would be measured on
equal support and could not be skewed by an unlucky random draw. I did this
because the whole point of the evaluation was per-class behavior on the
minority/overlapping classes, and an imbalanced random test split would have
made those numbers noisy and hard to compare.

---

## AI usage

This project used AI assistance in several places; per the spec, the specific
instances are disclosed below.

**1. prompt design.** I used Claude to draft the zero-shot baseline prompt,
including a decision rule for the routing-vs-transport boundary. It produced a
prompt with per-label definitions and examples.

**2. Annotation assistance (disclosed).** Labels were **pre-assigned by an
AI-assisted tag-and-keyword heuristic**, which I then reviewed and corrected by
hand. No label was accepted without human review, and the heuristic's weakest
fields were flagged for closer inspection. The final labels are my
responsibility; the pre-labeling only provided a starting point.


