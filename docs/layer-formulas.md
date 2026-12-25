# Formulas for each layer

Taken from the code on 25 December 2026. Each section names its functions. The contextual layer is described as V6, with V2, the
app's default, at the end. A worked V6 claim is in contextual-v6.md.

NewsProof has three independent dimensions and an audit trail:

| Layer | Question it answers | Output |
|---|---|---|
| 1 Provenance | Did a known publisher issue exactly this content? | $`P, S, H, M, I`$ |
| 2 Contextual verification | Does the evidence support or contradict each claim? | $`(S^+, S^-)`$ and one of four labels |
| 3 Community feedback | Do readers agree with the claim's assessment? | Count and percentage |
| 4 Audit trail | Has the record of steps been changed? | Hash chain |

**There is no combined score.** For new reports, no formula adds the layers together, and no layer changes another's result.

$`[\cdot]`$ is 1 when the condition holds and 0 otherwise.

## Input

A submission becomes a text $`x`$ and a digest $`h`$ (`report.py`).

| Input | $`x`$ | $`h`$ |
|---|---|---|
| Text | The text | SHA-256 of the text |
| URL | Title and article text read from the page | SHA-256 of the page as received |
| Image | Caption and the text read in the image (OCR) | SHA-256 of the file |
| Audio, video | Caption, transcript and, for video, text in sampled frames | SHA-256 of the file |

For an image, only the caption and any words in it reach layer 2. What the picture shows is not assessed.

## Layer 1: provenance

`provenance.findings`, `provenance.lookup`. Let $`r`$ be the stored record with digest $`h_r`$, title $`m_r`$ and signature $`\sigma`$.
$`pk`$ is the publisher's active Ed25519 key. $`T = 1`$ if an operator has pinned this exact record as trusted.

```math
V = \mathrm{Ed25519Verify}(pk, \sigma, h) \in \{0, 1\}
```

```math
S = \begin{cases} \text{Unavailable} & \text{no key or no signature} \\ \text{Valid} & V = 1 \\ \text{Invalid} & V = 0 \end{cases}
\qquad
P = \begin{cases} \text{Established} & V = 1,\ T = 1,\ h = h_r \\ \text{Unknown} & \text{otherwise} \end{cases}
```

These three are given only when $`T = 1`$. Otherwise $`H`$ and $`I`$ are Unavailable and $`M`$ is Unknown.

```math
H = \begin{cases} \text{Match} & h = h_r \\ \text{Mismatch} & \text{otherwise} \end{cases}
\qquad
M = \begin{cases} \text{Consistent} & m = m_r \\ \text{Inconsistent} & m \neq m_r \end{cases}
\qquad
I = \begin{cases} \text{Consistent} & h = h_r,\ V = 1 \\ \text{Inconsistent} & \text{otherwise} \end{cases}
```

$`M`$ stays Unknown if either title is missing. $`I`$ stays Unavailable if $`S`$ is Unavailable. Provenance says nothing about truth.

### Manifest strength

The separate manifest check gives a 0 to 100 strength (`crypto/verifier._build_factor_scores`, `crypto/confidence.compute_crypto_confidence`).
It is not part of a claim's report.

```math
C = 100\,\rho\,(0.35\,s + 0.20\,i + 0.15\,\tau + 0.15\,g + 0.10\,\nu + 0.05\,\mu)
```

| Symbol | Values |
|---|---|
| $`s`$ signature | 1 valid, 0.6 present but not verified, 0.2 none, 0 invalid |
| $`i`$ issuer | 1 publisher, 0.7 other known issuer, 0.6 platform, 0.3 unknown, 0 revoked |
| $`\tau`$ timestamp | 1 valid from an RFC 3161 authority, 0.7 valid from another source, 0.3 invalid, 0 none |
| $`g`$ hash | 1 the rebuilt record and its hash match, else 0 |
| $`\nu`$ version chain | 1 valid and complete, 0.5 valid only, else 0 |
| $`\mu`$ metadata | Share of 10 required fields present |
| $`\rho`$ penalty | 0 invalid signature or hash mismatch, 0.3 revoked issuer, 0.6 invalid timestamp, else 1 |

Bands: 90 and over strong, 70 good, 40 partial, above 0 weak, 0 failed.

## Layer 2: contextual verification (V6)

`context_v6.py`, `researcher.py`, `grounding.py`.

**2.1 Parts.** Claim $`x`$, made at time $`t`$, is split into necessary parts $`\mathcal{P} = \{1, \dots, n\}`$ with $`n \le 3`$.

**2.2 Choosing paragraphs** (`researcher.best`). On a page with $`N`$ paragraphs, for wanted words $`W`$ and wanted figures $`F`$:

```math
\mathrm{score}(p) = \sum_{w \in W \cap p} \ln\left(1 + \frac{N}{\mathrm{df}(w)}\right) + 2\,\lvert F \cap \mathrm{figures}(p) \rvert
```

$`\mathrm{df}(w)`$ is the number of paragraphs on the page containing $`w`$. The model sees the 10 best and keeps at most 4 per page.
Limits are 8 searches and 12 pages per claim.

**2.3 Late pages** (`late`). A page is marked late, not removed, when

```math
\mathrm{published}(s) > t + 30\ \text{days}
```

**2.4 Findings.** The model returns findings $`f = (c, d, b, Q)`$: part $`c`$, direction $`d \in \{-1, 0, 1\}`$, basis $`b`$ and quotes $`Q`$.
Code keeps $`Q^* \subseteq Q`$, the quotes whose wording is found in the page (`ground`, `grounding.locate`). Case, spacing and
quotation-mark style are ignored.

```math
\mathrm{admit}(f) = [d \neq 0]\,[b \neq \text{silence}]\,[Q^* \neq \varnothing]\,\bigl(1 - [b = \text{fabricated}]\,[d = 1]\bigr)
```

```math
\mathrm{settle}(f) = \mathrm{admit}(f)\,[b \in \{\text{stated}, \text{combined}, \text{fabricated}\}]\,[\text{a quote in } Q^* \text{ is from an opened page}]
```

*Fabricated* means a page says outright that the story began as satire, a hoax or an invention. Search excerpts, rumour and
unreliable pages never settle a part.

**2.5 Second check** (`Session.second`). A second model call sees the statements and quotes, but not the proposed answers. It gives
$`r(f) \in \{-1, 0, 1\}`$ for each settling finding and $`w \in \{-1, 0, 1\}`$ for the whole claim.

```math
\mathrm{confirm}(f) = \mathrm{settle}(f)\,[r(f) = d(f)]
```

```math
\mathcal{H} = \{c : \exists f,\ \mathrm{confirm}(f) = 1,\ d(f) = 1\} \qquad
\mathcal{X} = \{c : \exists f,\ \mathrm{confirm}(f) = 1,\ d(f) = -1\}
```

**2.6 Decision** (`rules`, option "both"). $`m \in \{-1, 0, 1\}`$ is the first call's verdict as a sign. $`K = 1`$ when two confirmed findings
oppose each other on one part, from different pages with different text.

```math
v = \begin{cases}
\text{Conflicting Evidence} & K = 1 \\
\text{Contradicted} & K = 0,\ \mathcal{X} \neq \varnothing,\ m = w = -1 \\
\text{Supported} & K = 0,\ \mathcal{X} = \varnothing,\ \mathcal{H} = \mathcal{P},\ m = w = 1 \\
\text{Insufficient Evidence} & \text{otherwise}
\end{cases}
```

One disproved part is enough to contradict a claim. Every part must hold to support it.

**2.7 Search for the opposite** (`Session.compare`). If $`v_1`$ is Supported or Contradicted, up to 2 more searches and 3 more pages look for
evidence against it. $`v_2`$ is the verdict with the new passages added. With no new passages, $`v = v_1`$. Otherwise:

```math
v = \begin{cases} \text{Insufficient Evidence} & \{v_1, v_2\} = \{\text{Supported}, \text{Contradicted}\} \\ v_2 & \text{otherwise} \end{cases}
```

**2.8 Levels shown.** A finding is accepted if it was admitted and the second check did not reject it.

```math
S^+ = \begin{cases} 2 & v \in \{\text{Supported}, \text{Conflicting}\} \\ 1 & \text{else, some accepted } f \text{ has } d = 1 \\ 0 & \text{otherwise} \end{cases}
\qquad
S^- = \begin{cases} 2 & v \in \{\text{Contradicted}, \text{Conflicting}\} \\ 1 & \text{else, some accepted } f \text{ has } d = -1 \\ 0 & \text{otherwise} \end{cases}
```

If the opposite search ends in opposing verdicts, both levels are capped at 1. A provider failure gives Unable to Assess, not a label.

### V2, the app's default

`contextual.verify`, `decision.py`. Each search passage $`e`$ gets a direction and four ratings from 0 to 2: relevance $`R`$, authority $`A`$, contextual
match $`T`$ and directness $`D`$.

```math
Q(e) = \min(R, A, T, D)
```

$`E(e)`$ is the set of parts a passage establishes in its direction, $`X(e)`$ the set it disproves.

```math
S^+ = \begin{cases} 2 & \bigcup_{e:\,d=1,\,Q=2} E(e) = \mathcal{P} \\ 1 & \text{else, some } e \text{ has } d = 1,\ Q \ge 1,\ E(e) \neq \varnothing \\ 0 & \text{otherwise} \end{cases}
```

```math
S^- = \begin{cases} 2 & \text{some } e \text{ has } d = -1,\ Q = 2,\ X(e) \neq \varnothing \\ 1 & \text{else, some } e \text{ has } d = -1,\ Q \ge 1,\ E(e) \cup X(e) \neq \varnothing \\ 0 & \text{otherwise} \end{cases}
```

```math
v = \begin{cases} \text{Conflicting Evidence} & S^+ = S^- = 2 \\ \text{Supported} & S^+ = 2,\ S^- < 2 \\ \text{Contradicted} & S^- = 2,\ S^+ < 2 \\ \text{Insufficient Evidence} & \text{otherwise} \end{cases}
```

## Layer 3: community feedback

`decision.community`, `routers/claims.feedback`. For one claim, participants give votes $`u_1, \dots, u_k \in \{0, 1\}`$:

```math
A = \frac{100}{k} \sum_{j=1}^{k} u_j \qquad (k \ge 1)
```

With no votes, agreement is not shown. Each participant code votes once per claim. All votes weigh the same. $`k`$ and $`A`$ are
shown beside the verdict and never change it.

## Layer 4: audit trail

`audit.append_audit_entry`, `utils.make_audit_hash`. For step $`j`$ of a job, with type $`a_j`$ and details $`z_j`$:

```math
h_j = \mathrm{SHA256}(h_{j-1} \,\Vert\, \text{":"} \,\Vert\, a_j \,\Vert\, \text{":"} \,\Vert\, z_j), \qquad h_0 = \text{empty}
```

Changing an entry changes its hash and breaks the link to every later one. The first hash is not published anywhere, so someone who
can rewrite the whole database could rebuild the chain.

## The older weighted score

`scoring.py` still holds a formula from the previous design:
$`100 \cdot (0.30\,\text{crypto} + 0.45\,\text{NLP} + 0.25\,\text{community}) \cdot \text{evidence} \cdot \text{penalty}`$.
New reports do not use it. **It should not appear in the paper as NewsProof's method**, because it merges the three dimensions.

## Evaluation

The measures and intervals are defined in contextual-v6.md. The whole-dataset projection is in experiments/projection/PROJECTION.md.
