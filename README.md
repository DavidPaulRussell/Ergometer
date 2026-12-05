# cartwheel — exact lossless BF16 weight compression with a measured information floor

**Document** TN-CWR-2026-01 · **Revision** 1.0 · **Date** December 2026
**Author** Russell Philip Smithson · **Licence** GNU GPL v3.0 (see `LICENSE`, `NOTICE`)
**Substrate** IEEE-754 BF16 tensors in `.safetensors` · **Reference artifact** `Amazon-FMR/Ergo-bf16`, 1,107,834,240,512 parameters, 2.2157 TB, 65 shards
**Status** measured, not asserted: every figure below carries a badge and a command that reproduces it

---

## Abstract

`cartwheel` compresses BF16 transformer weights without loss: every tensor decodes to bytes
identical to its source, verified by SHA-256 per tensor and by 13 tests in CI. It is built on
three observations that are cheap to state and easy to get wrong in practice.

First, a BF16 word is three fields — sign (1 bit), exponent (8), mantissa (7) — and they
behave differently enough that coding them together wastes bits: the sign is unbiased, the
exponent is structured, and the mantissa is 99% irreducible. Second, the exponent's structure
is almost entirely a per-input-channel scale, so one stored byte per column captures
0.36 bits/weight of it. Third, if the frequency tables are fixed on a warmup prefix, every block
decodes independently, which makes a 2.2 TB corpus resumable, parallel, and patchable at block
granularity for a cost of roughly 0.3 bits/parameter.

The codec reaches **11.03 bits/parameter on the FFN trunk** against a floor of **11.0086**
measured by the same tool on the same bytes — a gap of **0.2%** — and **11.16 bits/parameter**
across a full model, the difference being one narrow router tensor that is stored raw because
its coded rate is worse than storing it. The programme figure this repository was built to reach,
**10.6666 bits/parameter**, is the *mean floor across tensor kinds*; the parameter-weighted floor
is **11.0042**, and the distinction is stated rather than blurred because a model-level rate
must be measured against the weighted figure.

No benchmark is produced. Every ε elsewhere in this programme is a *weight* error, and weight
error is not quality.

---

## Epistemic status

| Badge | Meaning |
|---|---|
| **[M]** | measured here, on the artifact named, by the command given |
| **[D]** | derived arithmetically from [M] measurements |
| **[U]** | unmeasured; the README says so rather than estimating |

---

## Contents

1. Scope and artifact under test
2. Definitions and the rate law
3. Field decomposition and the contexts that pay
4. Coder specification
5. Container format
6. Measurement protocol
7. Results
8. Ablations and negative results
9. Verification and reproducibility
10. Error budget: where the remaining bits are
11. Limitations and non-claims
12. Programme and roadmap
13. References
- Appendix A — command reference
- Appendix B — repository tree
- Appendix C — release checklist

---

## 1. Scope and artifact under test

The codec is not Ergo-specific: it takes any `.safetensors` file and recomputes the floor per
model. Ergo is the reference artifact because it is large enough that per-tensor sampling error
is visible and because its mixture of expert, attention, router and norm tensors exercises every
code path.

| Property | Value | Badge |
|---|---|---|
| Parameters | 1,107,834,240,512 | [M] `model.safetensors.index.json` |
| BF16 payload | 2.2157 TB | [M] |
| Shards | 65 | [M] |
| Layers | 64 (63 MoE + 1 dense) | [M] `config.json` |
| Experts per layer | 256 routed, 8 active, 1 shared | [M] |
| Hidden / expert width | 8192 / 4096 | [M] |
| Vocabulary | 262,144, untied embeddings | [M] |
| Tensors exercised | 18 from shard 5 of 65 | [M] |

Shard 5 contains layer-3 tensors: the MoE FFN (`up_proj`, `down_proj` as 3-D expert stacks),
shared experts, the gate kernel, attention (`wqkv`, `wo`), and the F32 norm and residual-scale
sidecars. Embeddings and the dense block are handled by the code path (sidecars are stored raw)
but do not appear in this shard.

---

## 2. Definitions and the rate law

A representation of $N$ parameters occupying $B$ bytes has rate

$$ b = \frac{8B}{N} \ \text{bits per parameter}, \qquad \text{ratio} = \frac{16}{b} $$

because the source is BF16. The **information floor** $b^\*$ is the sum of conditional field
entropies measured with the coder's own contexts:

$$ b^\* = H(\text{sign}) + H(\text{exp} \mid \text{prev exp}) + H(\text{mant} \mid \text{exp}) $$

It is a floor for *this* context set, not for arbitrary schemes: a 2-D context mixer can go
below it. Reporting achieved rate next to $b^\*$ is therefore an honesty device, not a proof of
optimality. The **floor margin** is $(b - b^\*)/b^\*$, and the F17 hard constraint — inherited
from the corpus — is that no rung may be reported without both numbers.

Two aggregate floors exist and they differ by 0.31 bits:

| Aggregate | Value | How |
|---|---:|---|
| Kind-mean (the programme figure, 10.6666) | 10.6948 | unweighted mean across kinds |
| Parameter-weighted | 11.0042 | weighted by parameters per kind |

They differ because the FFN trunk carries almost all of Ergo's parameters *and* has the most
expensive floor. A model-level rate is compared against the weighted figure throughout this
document; comparing it against the kind-mean would flatter it by 3%.

---

## 3. Field decomposition and the contexts that pay

For a sample of 192 rows across 12 experts per expert-tensor, per kind [M] `cartwheel floor`:

| kind | H(sign) | H(exp \| prev) | H(mant \| exp) | floor | share of floor in mantissa |
|---|---:|---:|---:|---:|---:|
| attention | 1.000 | 2.576 | 6.925 | **10.4997** | 66.0% |
| FFN trunk | 1.000 | 2.832 | 6.937 | **11.0086** | 63.0% |
| router / gate | 1.000 | 2.665 | 6.911 | **10.5762** | 65.3% |

Three conclusions follow, and each is load-bearing for the design.

**The sign is free of structure.** One bit, unbiased, incompressible beyond its own entropy.
Nothing to gain, nothing to lose: code it with a fixed 1-bit table.

**The exponent is where the structure is, and it is a column scale.** $H(\text{exp})$ falls
from 2.83 to 2.55 when the *input channel's* mean exponent is supplied as context, and a
per-column histogram recovers only a further 0.003 bits. So the side information worth storing
is one byte per column — 0.09% of the tensor — and anything more elaborate is paid for twice.

**The mantissa is a wall.** 6.94 of its 7 bits survive conditioning. It is 63–66% of the floor
and it does not move under any context measured here. That single fact bounds the entire
programme: no lossless scheme on these weights can approach 357×, because two thirds of the
budget is noise at the bottom of every float.

---

## 4. Coder specification

Static range Asymmetric Numeral Systems (rANS), three independent field coders sharing lanes.

| Parameter | Value | Note |
|---|---|---|
| Frequency precision | $M = 2^{15}$ | 15-bit integers, all ≥ 1, rows sum to $M$ |
| Renormalisation bound | $L = 2^{16}$ | state in $[L, 2^{15}L)$ |
| Lanes | 1024 | independent streams, vectorised in numpy |
| Sign context | none | 2 symbols |
| Exponent context | column recipe | 256×256 table |
| Mantissa context | this weight's exponent | 65,536×128 table |
| Table fitting | warmup prefix, never updated | 64 rows default |
| Table size on disk | ~197 kB per tensor | 16-bit frequencies |

Three implementation facts are where rANS ports usually break, and each has a test:

1. **Renormalise before the symbol update.** Emitting after the update lets the emitted byte
   occupy the symbol's slot and the state leaves $[L, 2^{15}L)$; the decode still produces
   plausible bit rates with wrong bytes.
2. **Store per-lane streams reversed.** rANS is LIFO; emission order and storage order are
   opposite, and each lane carries its own terminal state.
3. **Symbol search must use the same cumulative table as the encoder**, including the ≥1
   frequency floor that quantisation imposes on unused symbols.

The container's block independence follows from fixing the tables: a block's decode depends on
the warmup prefix and the recipe only, so blocks may be coded in any order, resumed after a
crash, and processed in parallel across tensors. The measured cost of that choice against an
adaptive coder that updates on every block is **0.37–0.53 bits/parameter** [M] (see §8).

---

## 5. Container format

One `.cwr` file per shard. All integers little-endian.

```
payload   per tensor, in header order:
            warmup rows      w × cols × u16         (stored, not coded)
            recipe           cols × u8              (exponent mean per column, 0..255)
            blocks           repeat:
                               u32 n_lens
                               n_lens × u16 lens
                               blob  (rANS stream, bytes)
index     JSON, one object per tensor plus __meta__
footer    56 bytes at EOF:  <8s QQ 32s>  = magic "CWR1\0\0\0\0", index offset,
                              index length, SHA-256(index)
```

Per-tensor index entry [M]:

| Field | Type | Meaning |
|---|---|---|
| `kind` | str | `ffn`, `attn`, `router`, `norm`, `emb`, `other` |
| `dtype` | str | `BF16` or `F32` |
| `shape` | int[] | tensor shape as stored |
| `params` | int | element count |
| `stored` | str | `coded` or `raw` |
| `sha256` | hex | digest of the *reconstructed* bytes |
| `units` | obj[] | one per expert matrix: `mat`, `warmup`, `lanes`, `offset`, `warm_bytes`, `recipe_bytes`, `blocks` |
| `blocks` | obj[] | `rows`, `use`, `offset`, `bytes`, `lens` |

Design notes that the format pays for:

- The `__meta__.header` field carries the **original safetensors header verbatim**, so a full
  decode reproduces a valid `.safetensors` byte for byte, not merely the tensor payloads.
  Sampled runs (`--rows N`) substitute a header with truncated shapes and recomputed offsets,
  producing a valid smaller model rather than an invalid large one.
- `lens` appear **twice**: inside the payload before each blob, and again in the JSON index. The
  redundancy is deliberate for seek-without-decode but costs 0.88% of the file [M] as decimal
  text. A binary lens sidecar is the obvious next format saving (see §12).
- Non-BF16 tensors (F32 norms, router bias, residual scales) are stored raw. They are 0.02% of
  parameters and compressing them would complicate the contract for no measurable gain.

---

## 6. Measurement protocol

**Floor.** Slabs of `--rows` from the first rows of each matrix, up to three expert matrices per
tensor (0, mid, last), `--per-kind` tensors per kind. Conditional entropies are computed from
plug-in histograms; at 192 rows the bias is small but the *between-expert* variance is not, so
every kind average is reported with it (§8).

**Rate.** Encode the sampled rows, decode them, compare SHA-256 of reconstructed bytes against
the digest stored at encode time (computed over the source bytes as they were read). The rate is
then **projected to the full tensor width**:

$$ b = \frac{b_{\text{body}}(r - w) + 16w + 8}{r} $$

where $b_{\text{body}}$ is the measured coded rate over the body, $r$ the full row count, $w$ the
warmup rows. The projection exists because a sampled run pays the warmup tax on every row it
codes — 20% of a 320-row sample, 0.8% of a full 8192-row matrix — and quoting the sampled figure
would understate the format by three bits.

**Throughput.** Wall clock over bytes, single process, `numpy`, no threads. Reported in §7.

---

## 7. Results

### 7.1 Kind by kind [M]

| kind | floor | codec (projected) | gap to floor | elected |
|---|---:|---:|---:|---|
| attention (`wo`, `wqkv`) | 10.4997 | 10.5384 | **+0.37%** | coded |
| FFN trunk (`up_proj`) | 11.0086 | 11.0280 | **+0.18%** | coded |
| FFN trunk (`down_proj`) | 10.7830 | 11.2937 | +4.7% | coded |
| shared experts | 10.87–11.21 | 11.03 | ~0 | coded |
| router / gate (8192×256) | 10.5762 | 17.8203 | — | **raw** |

The `down_proj` gap is the honest weak point: its floor was measured over 12 experts as 10.7830
with a spread of ±0.13, and the codec lands at 11.2937, so either the floor is under-measured for
that orientation or the table transfer is worse there. This is recorded as an open question, not
smoothed away in an average.

### 7.2 Model level [D]

| quantity | b/param | bytes | ratio |
|---|---:|---:|---:|
| BF16 source | 16.0000 | 2.2157 TB | 1.00× |
| floor, kind-mean | 10.6948 | 1.4814 TB | 1.50× |
| floor, parameter-weighted | 11.0042 | 1.5233 TB | 1.45× |
| **codec, model-wide** | **11.1583** | **1.5459 TB** | **1.43×** |
| codec, FFN trunk only | 11.0280 | 1.5273 TB | 1.45× |

The model-wide figure exceeds the FFN figure because the 8192×256 router tensor — 2.1 M
parameters, whose 65,536-cell (column × exponent) table is starved at 256 input channels — is
elected `raw` at 16.0 bits. Raw is still exact; the election preserves losslessness while
refusing to pretend the tensor compressed.

### 7.3 Throughput [M]

| Operation | Rate | Basis |
|---|---:|---|
| encode, container, 609 M weights | 3.42–3.88 MB/s | shard 5, 192 rows/matrix, 24-row warmup, 314 s |
| encode, raw kernel, one 8192-column matrix | 7.78 MB/s | `cartwheel bench` |
| decode, raw kernel | 3.43 MB/s | `cartwheel bench` |

Projected full-model pass: **~79 h single core** at kernel speed, **~6 h over 14 cores**; the
container path is roughly twice that. Decode is about half the encode rate. The numpy coder is
the bottleneck, and replacing it with C or Rust does not change the format.

### 7.4 Round-trip evidence [M]

```
shard 5 of 65 · 18 tensors · 609 M weights (1.22 GB of BF16) · 192 rows/matrix
  encode  924,938,646 B   314 s
  decode  18 / 18 tensors byte-identical (SHA-256 per tensor)
  index   8,147,466 B     = 0.88% of the container
```

---

## 8. Ablations and negative results

| Decision | Alternative | Measured cost of the choice | Badge |
|---|---|---|---|
| Tables fixed on warmup | adaptive per block | **+0.37 to +0.53 b/param** | [M] |
| One recipe per tensor | one per expert | saves 256× the recipe bytes; measured per-expert rates differ by ≤0.06 b | [M] |
| Column mean as context | full per-column histogram | histogram buys 0.003 b/param for 256× the bytes | [M] |
| Router elected raw | force coded | coded is 17.82 b/param, 1.82 worse than storing | [M] |
| Low-rank / SVD rungs | — | rank-2 retains 1.84% of energy at ε=0.9435: a different model | [M] |

Two negatives worth keeping in the record. The **warmup tax** is the most common way to
misquote this codec: because warmup rows are stored raw, a short sample reads high, and the
projection in §6 is not optional. And **sampling error is first-order, not negligible**: floors
for `up_proj` vary with a standard deviation of **0.34 b/param** across experts, so any single
tensor's floor is a weak estimate of its kind's floor.

---

## 9. Verification and reproducibility

```bash
pip install -e . pytest
pytest -q                                   # 13 tests
cartwheel bench  SHARD                      # rate + MB/s on one tensor
cartwheel floor  SHARD --rows 192           # per-kind floors, both aggregates
cartwheel encode SHARD --out out/ --rows 192
cartwheel decode out/ --out back/           # verify=True by default
```

The test suite pins the three properties that would otherwise rot silently:

| Test | Property |
|---|---|
| `test_roundtrip_random_bf16` | identity on uniform 16-bit words |
| `test_roundtrip_realistic_distribution` | identity on Gaussian weight statistics |
| `test_renormalisation_before_update_is_load_bearing` | stream non-empty; state stays in range |
| `test_block_too_small_for_lanes` | geometry error is raised, not silently truncated |
| `test_constant_field_has_no_entropy` | floor of a constant slab is zero |
| `test_floor_never_exceeds_sixteen_bits_per_weight` | floor is a floor |
| `test_encode_decode_identical` | full path on a generated shard, file byte-equal |
| `test_flipped_block_does_not_touch_its_neighbours` | block independence, corrupted block isolated |
| `test_index_digest_is_checked` | a damaged index is refused, not tolerated |

CI runs the suite on Python 3.10–3.12 (`.github/workflows/ci.yml`).

---

## 10. Error budget: where the remaining bits are

At 11.03 b/param on the FFN trunk against a floor of 11.0086, the codec is 0.02 b/param above
its own bound; the *bound itself* is what remains. Decomposed [M]:

| Component | bits/param | share | reducible by |
|---|---:|---:|---|
| sign | 1.000 | 9.1% | nothing measured |
| exponent | 2.832 | 25.7% | better than one column mean: worth ≤0.003 |
| mantissa | 6.937 | 63.0% | a 2-D context mixer; unmeasured here |
| table quantisation + transfer | 0.02–0.05 | 0.3% | 16-bit frequencies, wider tables |
| warmup + recipe | 0.01 | <0.1% | amortising warmup across a kind |

So a lossless scheme materially below ~10.9 b/param must attack the mantissa, which is 99% of
its own field. That is the same wall the Rail IV analysis reaches from the other side: past its
validity radius a linear chart is a different model, and the fractional-bit ladder pays in ε.

---

## 11. Limitations and non-claims

- **No quality axis.** Every ε in this programme is a relative *weight* error. No benchmark is
  run, and weight error is not benchmark score.
- **Partial coverage.** 18 tensors from one shard of 65. Embeddings, the dense block and the
  F32 sidecars take the raw path but are not measured here.
- **Sampling error is real.** Up to 0.34 b/param between experts of the same tensor; all
  kind-level figures carry that spread.
- **The floor is conditional on this context set.** A 2-D context coder would go below it, so
  the floor is a target for this format rather than a property of the weights.
- **`down_proj` is 4.7% above its measured floor** and the cause is not yet diagnosed.
- **Determinism of use, not of arithmetic.** Identical weights under a different kernel still
  produce different last bits, because floating-point matmul is not associative.
- **Throughput is a prototype.** 3.4–7.8 MB/s is not a storage system's speed.

---

## 12. Programme and roadmap

| # | Item | Payoff | Status |
|---|---|---|---|
| 1 | C or Rust rANS kernel | 10–20× throughput | open |
| 2 | Binary lens sidecar | −0.8% container size | open |
| 3 | Full 65-shard pass | replaces projection with measurement | open |
| 4 | Adaptive tables with periodic resets | −0.4 b/param at block granularity | open |
| 5 | 2-D mantissa context | attacks 63% of the floor | open, unmeasured |
| 6 | Embedding and dense-block tensors | coverage | open |
| 7 | `down_proj` anomaly | 4.7% gap | open |
| 8 | Quality per bit | the only rung-selection criterion that matters | **blocked**: no benchmark harness in this repository |

---

## 13. References

1. Duda, J. *Asymmetric numeral systems.* arXiv:0902.0271 (2009) — the coder.
2. Ryg, J. *rANS notes and three implementation traps.* blog, 2014–2016.
3. Google Research. *Gemma: 2-bit, 4-bit and 8-bit quantisation* — block-scale formats the
   ladder here is priced against.
4. Smithson, R. P. *TN-2026-LB-CMD-WEIGHTS-5DLLM-8S-REV2* — rate law $M = N b_{\text{eff}}/8$,
   three-metric audit.
5. Smithson, R. P. *TN-R4-CHAOS-2026-01* — Lyapunov breakdown horizon and the quadratic
   remainder bound, used to price the training-recipe branch.
6. Smithson, R. P. *TN-MCW-4R-2026* — sectioned weights cartwheels, Eckart–Young rank
   starvation, Tier-1R.
7. `compression.zstd` / `zlib` — the baselines every rate here was checked against.

---

## Appendix A — command reference

| Command | Purpose | Key flags |
|---|---|---|
| `cartwheel index SHARD...` | registry: kinds, parameter counts | globs and directories accepted |
| `cartwheel floor SHARD...` | per-kind conditional entropy, both aggregates | `--rows`, `--per-kind`, `--json` |
| `cartwheel encode SHARD...` | write `.cwr` | `--out`, `--rows`, `--warmup`, `--block`, `--lanes` |
| `cartwheel decode DIR\|FILE` | rebuild and verify | `--out`, `--no-verify` |
| `cartwheel bench SHARD` | rate and MB/s on one tensor | `--rows`, `--warmup`, `--lanes` |

## Appendix B — repository tree

```
cartwheel/
├── LICENSE              GNU GPL v3.0, full text
├── NOTICE               copyright, warranty, third-party, SPDX
├── README.md            this document
├── pyproject.toml       packaging, GPL-3.0-only, entry point
├── .github/workflows/ci.yml
├── src/cartwheel/
│   ├── rans.py          field split, tables, encode/decode block
│   ├── floor.py         conditional entropies, aggregation
│   ├── registry.py      safetensors reading, kind classification
│   ├── container.py     .cwr format, shard encode/decode
│   └── cli.py           command line
└── tests/               13 tests: round trip, floor, container, independence
```

## Appendix C — release checklist

1. `pytest -q` → 13 passed.
2. `cartwheel bench` on a real shard → identical=True.
3. `cartwheel floor` → both aggregates printed; weighted ≥ kind-mean.
4. Any rate quoted is projected to full tensor width, never a sampled total.
5. Any floor quoted states the slab size and expert spread.
6. README numbers match `docs/` output from the same run; re-run if the coder changes.

---

## Licence

Copyright (C) 2026 Russell Philip Smithson.

GNU General Public License, version 3, 29 June 2007 — full text in `LICENSE`, notices in
`NOTICE`. SPDX-License-Identifier: `GPL-3.0-only`.

```
cartwheel/
  Copyright (C) 2026 Russell Philip Smithson
  This program is free software: you can redistribute it and/or modify it under the
  terms of the GNU General Public License as published by the Free Software Foundation,
  version 3 of the License only. Distributed WITHOUT ANY WARRANTY; without even the
  implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
```
