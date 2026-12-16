#!/usr/bin/env python3
"""LLM serving budget calculator -- floors under a given representation.

Prints KV bytes/token, KV pool and request capacity, capacity ratio,
decode bytes/step and KV share, and -- only when you pass MEASURED
bandwidth / compute -- decode and prefill floors, P/D split and two rough
throughput bounds: serial (P+D) and fully overlapped max(P,D).

Everything is a FLOOR for the representation you pass in. Change the
representation (KV format, weight format, sparsity) -> re-run. Old bounds
do not carry over to a new representation.

Required: model shape (or --preset) and --mem-gb.
Optional but needed for time floors: --hbm-gbps and --tflops, both MEASURED
(large-copy probe / large dense GEMM on the target card). No defaults on
purpose: nominal or remembered numbers are the most common source of
wrong rankings.

Examples:
  # capacity only
  python budget.py --preset minicpm5-2b --mem-gb 32 --prompt 16384 --output 1024 --concurrency 64

  # full floors, compressed KV
  python budget.py --preset minicpm5-2b --mem-gb 32 --prompt 16384 --output 1024 \
      --concurrency 64 --num-prompts 256 --kv-format k8v4 \
      --hbm-gbps <measured> --tflops <measured>

  # your own model
  python budget.py --layers 32 --q-heads 32 --kv-heads 8 --head-dim 128 --params-b 8 --mem-gb 80 ...

KV formats (k, v bytes per element; scale bytes added to both K and V;
typical layouts -- override with --k-bytes/--v-bytes/--kv-scale-bytes):
  bf16 2/2/0   fp8 1/1/0   int8 1/1/0.016   k8v4 1/0.5/0.04   k4v2 0.5/0.25/0.06
Weight formats: bf16 2, w8 1, w4 0.5 bytes per parameter.
Sparse prefill: --prefill-keep 0.5 keeps ~50% of prefill FLOPs (rough).
"""

import argparse
import sys

MODEL_PRESETS = {
    'minicpm5-2b': dict(layers=42, q_heads=16, kv_heads=2, head_dim=128, params_b=2.33),
}
KV_FORMATS = {
    'bf16': (2.0, 2.0, 0.0),
    'fp8': (1.0, 1.0, 0.0),
    'int8': (1.0, 1.0, 0.016),
    'k8v4': (1.0, 0.5, 0.04),
    'k4v2': (0.5, 0.25, 0.06),
}
WEIGHT_FORMATS = {'bf16': 2.0, 'w8': 1.0, 'w4': 0.5}
MODEL_FIELDS = ('layers', 'q_heads', 'kv_heads', 'head_dim', 'params_b')


def parse_args():
    p = argparse.ArgumentParser(description='KV/decode/prefill budget calculator')
    p.add_argument('--preset', choices=sorted(MODEL_PRESETS), help='model shape preset')
    p.add_argument('--layers', type=int)
    p.add_argument('--q-heads', type=int)
    p.add_argument('--kv-heads', type=int)
    p.add_argument('--head-dim', type=int)
    p.add_argument('--params-b', type=float, help='billions of parameters')
    p.add_argument('--kv-format', choices=sorted(KV_FORMATS), default='bf16')
    p.add_argument('--weight-format', choices=sorted(WEIGHT_FORMATS), default='bf16')
    p.add_argument('--k-bytes', type=float, help='override K bytes/element')
    p.add_argument('--v-bytes', type=float, help='override V bytes/element')
    p.add_argument('--kv-scale-bytes', type=float, help='override scale bytes/element')
    p.add_argument('--weight-bytes', type=float, help='override bytes/parameter')
    p.add_argument('--mem-gb', type=float, required=True, help='device memory')
    p.add_argument('--gib', action='store_true', help='treat --mem-gb as GiB (2**30)')
    p.add_argument('--util', type=float, default=0.9, help='memory utilization setting')
    p.add_argument('--overhead-gb', type=float, default=2.0,
                   help='activations, graphs, fragmentation')
    p.add_argument('--prompt', type=int, default=4096)
    p.add_argument('--output', type=int, default=1024)
    p.add_argument('--concurrency', type=int, default=64)
    p.add_argument('--num-prompts', type=int, default=256)
    p.add_argument('--slack-tokens', type=int, default=0, help='extra KV tokens per request')
    p.add_argument('--prefill-keep', type=float, default=1.0,
                   help='fraction of prefill FLOPs kept (sparsity / pruning)')
    p.add_argument('--hbm-gbps', type=float, help='MEASURED effective bandwidth, GB/s')
    p.add_argument('--tflops', type=float, help='MEASURED effective dense TFLOPS')
    p.add_argument('--measured-step-ms', type=float)
    p.add_argument('--measured-tok-s', type=float)
    return p.parse_args()


def main():
    a = parse_args()
    if a.preset:
        for k, v in MODEL_PRESETS[a.preset].items():
            if getattr(a, k) is None:
                setattr(a, k, v)
    missing = ['--' + k.replace('_', '-') for k in MODEL_FIELDS if getattr(a, k) is None]
    if missing:
        sys.exit('missing model parameters: ' + ' '.join(missing)
                 + '  (or use --preset ' + '/'.join(sorted(MODEL_PRESETS)) + ')')

    kb, vb, sb = KV_FORMATS[a.kv_format]
    k_bytes = kb if a.k_bytes is None else a.k_bytes
    v_bytes = vb if a.v_bytes is None else a.v_bytes
    s_bytes = sb if a.kv_scale_bytes is None else a.kv_scale_bytes
    w_per_param = WEIGHT_FORMATS[a.weight_format] if a.weight_bytes is None else a.weight_bytes

    gb = 1e9
    mem_bytes = a.mem_gb * (2 ** 30 if a.gib else gb)
    elem_bytes = k_bytes + v_bytes + 2 * s_bytes
    kv_tok = a.layers * a.kv_heads * a.head_dim * elem_bytes
    w_bytes = a.params_b * gb * w_per_param
    pool = mem_bytes * a.util - w_bytes - a.overhead_gb * gb
    pool_tokens = max(0.0, pool / kv_tok)
    peak_ctx = a.prompt + a.output + a.slack_tokens
    if pool_tokens < peak_ctx:
        print('Weights + overhead leave no room for a single request. Compress weights first.')
        return
    cap_req = pool_tokens / peak_ctx
    cap_ratio = a.concurrency / cap_req

    eff = min(a.concurrency, cap_req, a.num_prompts)
    avg_ctx = a.prompt + a.output / 2
    kv_step = eff * avg_ctx * kv_tok
    step_bytes = kv_step + w_bytes
    kv_share = kv_step / step_bytes
    steps = a.num_prompts * a.output / eff

    lin = 2 * a.params_b * gb * a.prompt
    attn = 2 * a.layers * a.q_heads * a.head_dim * a.prompt ** 2
    attn_share = attn / (lin + attn)

    unit = 'GiB' if a.gib else 'GB'
    print('=== Inputs ===')
    print(f'model                 : L={a.layers} QH={a.q_heads} KVH={a.kv_heads} D={a.head_dim} P={a.params_b:g}B'
          + (f'  (preset {a.preset})' if a.preset else ''))
    print(f'memory                : {a.mem_gb:g} {unit} x util {a.util:g}, overhead {a.overhead_gb:g} GB')
    print(f'KV format             : {a.kv_format}: K {k_bytes:g} + V {v_bytes:g} + scales 2x{s_bytes:g} = {elem_bytes:g} B/elem')
    print(f'weight format         : {a.weight_format}: {w_per_param:g} B/param')
    print(f'bandwidth             : ' + (f'{a.hbm_gbps:g} GB/s' if a.hbm_gbps else 'not given (no decode time floor)'))
    print(f'compute               : ' + (f'{a.tflops:g} TFLOPS' if a.tflops else 'not given (no prefill time floor)'))

    print()
    print('=== Capacity (peak context) ===')
    print(f'kv bytes/token        : {kv_tok:,.0f}  ({kv_tok / 1024:.2f} KiB)')
    print(f'weights               : {w_bytes / gb:.2f} GB')
    print(f'KV pool               : {pool / gb:.2f} GB -> {pool_tokens:,.0f} tokens')
    print(f'capacity              : {cap_req:.1f} requests at {peak_ctx:,} tokens each')
    print(f'capacity ratio        : {cap_ratio:.2f}  (concurrency / capacity)')
    if cap_ratio > 1.1:
        print('VERDICT: capacity-bound. Queueing / preemption / recompute will dominate.')
    elif cap_ratio >= 0.9:
        print('VERDICT: BORDERLINE (+-10%). GB/GiB, overhead or slack can flip it. Measure the real pool.')
    else:
        print('VERDICT: capacity is not the first limit.')

    print()
    print('=== Decode (average context) ===')
    print(f'effective concurrency : {eff:.1f}')
    print(f'bytes/step            : {step_bytes / gb:.2f} GB  (KV {kv_share * 100:.0f}%, weights {100 - kv_share * 100:.0f}%)')
    print(f'decode steps          : {steps:,.0f}  (num_prompts x output / concurrency)')
    decode_s = None
    if a.hbm_gbps:
        step_ms = step_bytes / (a.hbm_gbps * gb) * 1000
        decode_s = steps * step_ms / 1000
        print(f'step floor            : {step_ms:.2f} ms')
        print(f'decode total floor    : {decode_s:.1f} s')
        if a.measured_step_ms:
            print(f'achieved fraction     : {step_ms / a.measured_step_ms * 100:.0f}% of floor (measured {a.measured_step_ms:g} ms)')

    print()
    print('=== Prefill ===')
    print(f'linear FLOPs/request  : {lin / 1e12:.2f} TFLOPs')
    print(f'attn FLOPs/request    : {attn / 1e12:.2f} TFLOPs  ({attn_share * 100:.0f}% of prefill)')
    print(f'prefill keep fraction : {a.prefill_keep:g}')
    prefill_s = None
    if a.tflops:
        pre_req_s = (lin + attn) * a.prefill_keep / (a.tflops * 1e12)
        prefill_s = a.num_prompts * pre_req_s
        print(f'prefill floor/request : {pre_req_s * 1000:.1f} ms')
        print(f'prefill total floor   : {prefill_s:.1f} s  ({a.num_prompts} prompts)')

    p_share = None
    if decode_s is not None and prefill_s is not None:
        tokens = a.num_prompts * (a.prompt + a.output)
        serial = tokens / (prefill_s + decode_s)
        overlap = tokens / max(prefill_s, decode_s)
        p_share = prefill_s / (prefill_s + decode_s)
        print()
        print('=== Rough bounds ===')
        print(f'P/D split of floor    : {p_share * 100:.0f}% / {100 - p_share * 100:.0f}%')
        print(f'bound, serial P+D     : {serial:,.0f} tok/s')
        print(f'bound, full overlap   : {overlap:,.0f} tok/s')
        if a.measured_tok_s:
            print(f'measured / serial     : {a.measured_tok_s / serial * 100:.0f}%')

    print()
    print('=== First-lever hints (conditional; verify with profiles) ===')
    if cap_ratio > 1.1:
        print('- capacity-bound: KV compression / paging / admission before kernel tuning')
    if kv_share > 0.6:
        print('- KV dominates decode bytes: KV quantization beats weight quantization for decode')
    elif kv_share < 0.5:
        print('- weights dominate decode bytes: weight quantization first for decode')
    if p_share is None:
        print('- pass measured --hbm-gbps and --tflops to get the P/D split')
    elif p_share > 0.5:
        print('- prefill dominates the floor: weight/activation quantization, sparse prefill, fusion')
    else:
        print('- decode dominates the floor: fewer bytes per step, sampling tail, host gaps')
    print('Not included: queueing, recompute, GEMM inefficiency, sampling, host gaps.')


if __name__ == '__main__':
    main()