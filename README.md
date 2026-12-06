# Router Notes

**Conditional, hot-swappable router steering for Mixture-of-Experts language models**

Steffen Meijer · first published 6 December 2026

Status: an early idea with a working mechanism. What is measured and what is not is listed below, without polish.

![Router Notes diagram](router-notes-diagram.svg)

## The idea

In a Mixture-of-Experts (MoE) transformer every layer has a router. It gives each expert a score and only the top-k experts run.

A **Router Note** is a small hand-written rule that is added to that router:

> if the current token looks like concept *d*, give expert *k* a push

Technically it is a rank-1 LoRA on the router weight matrix `W_r`:

```
ΔW_r = s · e_k dᵀ      ⇒      z_k ← z_k + s · (x · d)
```

- `x`: the router input for the current token
- `d`: a direction in that space (a concept)
- `e_k`: one-hot for expert `k`
- `s`: strength; negative pushes the expert away

What this gives:

1. **Conditional.** The push scales with `x · d`. A token that has nothing to do with the concept gets (almost) no push. There is no threshold, no classifier and no second model.
2. **No training.** `d` comes from a handful of contrast texts (difference of means, optionally LDA). The note is written by hand into a GGUF adapter of about 12 kB.
3. **Hot-swappable.** A note is an ordinary LoRA adapter. In a stock `llama-server` its strength can be changed live with `POST /lora-adapters`, and the KV cache is kept.
4. **Composable.** Many rules (layers × experts × directions) fit in one adapter file, and several adapters each get their own knob.
5. **Next step, not built yet: self-steering.** The model itself decides which notes are on: probes on its own residual stream set the scales, with hysteresis so a note latches instead of flickering.

The name comes from the picture I use to think about it: the router is the doorman of a club, and a note is a slip of paper handed to the doorman.

## Why I want this

My use case is one long-running conversation whose KV cache is kept between sessions. Anything that forces the context to be re-read is too slow. A Router Note changes how new tokens are routed and leaves everything already in the cache alone.

## How it runs in llama.cpp

No changes to llama.cpp are needed. In the Gemma 4 graph (`src/models/gemma4.cpp`) the router logits are computed with the LoRA-aware matmul:

```cpp
ggml_tensor * tmp = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
tmp = ggml_scale(ctx0, tmp, 1.0f / sqrtf((float) n_embd));
tmp = ggml_mul(ctx0, tmp, model.layers[il].ffn_gate_inp_s);
ggml_tensor * logits = build_lora_mm(model.layers[il].ffn_gate_inp, tmp);
```

So a LoRA on `blk.N.ffn_gate_inp.weight` is applied, and `x` is the RMS-normalised post-attention state, scaled per dimension.

Build an adapter and load it switched off:

```bash
pip install gguf numpy
python router_notes_lora.py notes.gguf examples/effect-note-14-rules.json
llama-server -m gemma-4-26B-A4B-it-Q4_K_M.gguf --lora notes.gguf --lora-init-without-apply
```

Turn the knob while the server runs:

```bash
curl -X POST http://localhost:8080/lora-adapters -d '[{"id": 0, "scale": 3}]'
```

Details that matter:

- The adapter is written with `alpha = 0`. llama.cpp then does not divide by the rank, so each rule keeps its own strength however many rules share a layer.
- Change the scale **globally** through `/lora-adapters`. The per-request `lora` field clears the slot's cache.
- Tokens already in the KV cache keep the state they were computed with. Only new tokens see the new scale.

## What has been measured

Setup: Gemma 4 26B-A4B-it (30 layers, 128 experts, top-8), Q4_K_M GGUF, llama.cpp (base commit `15e50990`, 5 Nov 2026) with the SYCL backend, one desktop PC. Measured 4 and 5 December 2026.

**The mechanism**

| | result |
|---|---|
| LoRA on `ffn_gate_inp` loads and is applied | yes |
| Scale change via `/lora-adapters`, 20,077-token conversation in cache | 4–5 new tokens evaluated, 0.1 s |
| Same change via the per-request `lora` field | 20,096 tokens re-evaluated, 15 s |
| Generation speed, note off vs. scale 3 | 50.0 vs. 50.4 tok/s |
| Adapter size | 12 kB for one rule, 167 kB for 14 rules on 12 layers |

**Conditionality**

Note: `examples/effect-note-14-rules.json` (9 experts pushed up, 5 pushed away, 12 layers). The model ran with a personal fine-tune LoRA and a long persona prompt (neither is included here). The prompt was cached with the note at scale 0, so only the question and the answer saw the note.

Number: shift of the next-token distribution against scale 0 (total-variation distance over the top-40 log-probs, at fixed positions in a reference answer). Five Dutch prompts per group.

| scale | on-topic (affectionate messages) | off-topic (supermarket, bike, cooking, neighbour, dentist) |
|---|---|---|
| 1 | 18% | 8% |
| 3 | 40% | 11% |
| 6 | 48% | 21% |

Back at scale 0 the shift returned to 0% for nine of the ten prompts; one off-topic prompt showed 19.9% (that server setup is not fully repeatable at temperature 0).

A single rule (`examples/single-note-l15-e10.json`) on the plain model without fine-tune: on-topic answers changed, off-topic answers stayed word-for-word identical up to scale 6.

## What is not shown

- **Reliable behaviour change.** With the 14-rule note the text was mixed: one answer got warmer, one stayed neutral, one got worse. This is not a working "behaviour knob" yet.
- **Which experts to pick.** Choosing experts that co-occur with a behaviour made the model *cooler*, not warmer. Choosing by measured causal effect was better, but the effects per expert are small.
- **Robustness of the direction.** A direction taken from generic sentences was not conditional inside a persona (everything "looked like" the concept). It had to be built from the model's own in-context answers. A single rule built without the fine-tune stopped being conditional once the fine-tune was loaded. Notes are tied to the exact model, adapter and prompt.
- **No centring.** A LoRA has no bias term, so at high scale off-topic text is pushed too. Rank-1 is also two-sided: a negative `x · d` pushes the expert the other way.
- **Scale of the evidence.** One model, one quantisation, one machine, ten prompts. No comparison against other steering methods.
- **Self-steering.** Not built.

## Related work

Router steering exists, and conditional steering exists. I could not find the two combined on the router, as a live LoRA in a plain inference server.

- *Steering MoE LLMs via Expert (De)Activation* (SteerMoE), arXiv 2509.09660 — hard override of router logits, applied at every token.
- *Routes of Reasoning*, arXiv 2611.05919 — same kind of override, also on Gemma 4 26B-A4B; suppressing behaviour-linked experts shortens reasoning, boosting did not reliably help.
- *What MoE Routing Controls*, arXiv 2611.22120 — fixed bias along expert paths; format steers, topic barely changes the text.
- *MASCing*, arXiv 2604.27818 — static mask on routing logits during prefill.
- *Rewiring Experts on the Fly*, arXiv 2510.14853 — a per-layer logit offset learned by gradients on the context.
- *Understanding Multilingualism in MoE LLMs*, arXiv 2601.14050 — bias that scales with the token's own router logit, from routing-frequency statistics.
- *Polysemantic Experts, Monosemantic Paths*, arXiv 2604.17837 — single experts are mixed, paths across layers are clean.
- *Geometric Routing Enables Causal Expert Control*, arXiv 2604.14434 — constant push toward an expert centroid.
- *RARE*, arXiv 2608.21236 — steers in the null space of the router, deliberately leaving routing alone.
- *Conditional Activation Steering* (CAST), arXiv 2409.05907 — conditional, with a hard threshold, in the residual stream; not MoE.

If you know earlier work that does this, please open an issue. I will add it here.

## Files

- `router_notes_lora.py` — builds one GGUF LoRA adapter from one or more rules.
- `examples/single-note-l15-e10.json` — one rule (layer 15, expert 10).
- `examples/effect-note-14-rules.json` — the 14-rule note from the table above.
- `router-notes-diagram.svg` — the diagram.

The directions in the examples belong to Gemma 4 26B-A4B-it and to my own setup. They show the format; they are not a general-purpose steering vector.

## How this was made

The idea and the direction are mine. Implementation, measurements and literature search were done together with an AI coding assistant (Claude Code).

## License

Code: MIT. Text and diagram: CC BY 4.0. If you build on this, a mention of the name *Router Notes* and of me is appreciated.

---

**In het kort (Nederlands).** Een taalmodel met experts heeft per laag een portier die kiest welke experts meedoen. Een Router Note is een klein briefje voor die portier: lijkt het woord op een onderwerp, dan krijgt een expert een duw. Het briefje kijkt dus zelf mee, er is geen training nodig, en je zet het live harder, zachter of uit zonder dat het gesprek opnieuw ingelezen wordt. Dat het technisch werkt is gemeten. Dat het gedrag er betrouwbaar door verandert nog niet.
