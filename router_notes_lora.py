#!/usr/bin/env python3
"""Router Notes -> one GGUF LoRA adapter for llama.cpp.

A Router Note is a hand-written rank-1 rule on the router of an MoE layer:

    router_logit[expert] += scale * s * (x . d)

x is the router input of the current token, d a direction in that space,
s the strength of the rule (negative = push the expert away).

Every rule becomes one rank in  blk.<layer>.ffn_gate_inp.weight :
    lora_a = the directions of that layer, stacked      (k x n_embd)
    lora_b = s_i in row expert_i, column i              (n_expert x k)
Rules on the same layer, even on the same expert, simply add up.

alpha is written as 0: llama.cpp then does not divide by the rank, so every
rule keeps its own strength no matter how many rules share a layer. The
adapter scale (--lora-scaled, or POST /lora-adapters) is one knob for all
rules in the file.

A rule file is one JSON object, or a list of them:
    {"layer": 15, "expert": 10, "s": 0.32, "d": [ ...n_embd floats... ], "topic": "flirt"}

Usage:
    pip install gguf numpy
    python router_notes_lora.py out.gguf rule1.json [rule2.json ...]
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import gguf

ap = argparse.ArgumentParser(description='Build a GGUF LoRA adapter from Router Notes.')
ap.add_argument('out')
ap.add_argument('rules', nargs='+', help='JSON files: one rule, or a list of rules')
ap.add_argument('--arch', default='gemma4', help='general.architecture of the base model')
ap.add_argument('--experts', type=int, default=128, help='number of experts per layer')
args = ap.parse_args()

rules = []
for path in args.rules:
    j = json.load(open(path))
    rules += j if isinstance(j, list) else [j]

n_embd = len(rules[0]['d'])
per_layer = defaultdict(list)
for r in rules:
    assert len(r['d']) == n_embd, 'all directions must have the same length'
    assert 0 <= r['expert'] < args.experts, 'expert out of range'
    per_layer[int(r['layer'])].append(r)

w = gguf.GGUFWriter(args.out, args.arch)
w.add_type('adapter')
w.add_string('adapter.type', 'lora')
w.add_float32('adapter.lora.alpha', 0.0)
w.add_string('general.name', 'router notes: ' + ', '.join(
    f"l{r['layer']}e{r['expert']} {r.get('topic', '')}".strip() for r in rules))
for layer in sorted(per_layer):
    rs = per_layer[layer]
    A = np.stack([np.asarray(r['d'], dtype=np.float32) for r in rs])   # (k, n_embd)
    B = np.zeros((args.experts, len(rs)), dtype=np.float32)            # (n_expert, k)
    for i, r in enumerate(rs):
        B[r['expert'], i] = r['s']
    w.add_tensor(f'blk.{layer}.ffn_gate_inp.weight.lora_a', A)
    w.add_tensor(f'blk.{layer}.ffn_gate_inp.weight.lora_b', B)
    print(f'layer {layer}: {len(rs)} rule(s) -> experts {[r["expert"] for r in rs]}')
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print('written', args.out)
