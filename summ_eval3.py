import json, glob, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "results_eval3"
def rows(f):
    out = []
    for l in open(f):
        try: out.append(json.loads(l))
        except Exception: pass
    return out
def p(d, *ks):
    for k in ks: d = (d or {}).get(k, {}) if isinstance(d, dict) else {}
    return d if d != {} else None
f1 = lambda v: "-" if v is None else (f"{v:.0f}" if abs(v) >= 10 else f"{v:.2f}")
for gdir in sorted(glob.glob(f"{root}/*/")):
    g = os.path.basename(gdir.rstrip("/")); print(f"\n################ {g}")
    f = gdir + "megakernel.jsonl"
    if os.path.exists(f):
        print("== latency (us)  [time model weights pre kind: wall p50 / p99]")
        for r in rows(f):
            if r.get("kind") in ("mk_stages", "mk_ablation"): continue
            print(f"  {r.get('ts','')[11:16]} {r.get('model','eou120m'):13s} {r.get('weights','fp16'):5s} pre={int(bool(r.get('pre_kernel')))} "
                  f"{r['kind']:30s} {f1(p(r,'wall_us','p50')):>6s} / {f1(p(r,'wall_us','p99')):>6s}")
    f = gdir + "vendor.jsonl"
    if os.path.exists(f):
        print("== vendor (full step, batch 1)  [wall p50 / p99, gpu p50, rel.err vs FP32]")
        for r in rows(f):
            if r.get("ok"):
                print(f"  {r['ts'][11:16]} {r.get('model','eou120m'):13s} {r['variant']:20s} {f1(p(r,'wall_us','p50')):>6s} / {f1(p(r,'wall_us','p99')):>6s}  gpu {f1(p(r,'gpu_us','p50')):>6s}  err {r.get('parity_rel_err_max',0):.1e}")
            else:
                print(f"  {r['ts'][11:16]} {r.get('model','eou120m'):13s} {r['variant']:20s} FAILED {r.get('error','')[:70]}")
    f = gdir + "megakernel_energy.jsonl"
    if os.path.exists(f):
        print("== energy  [kind mode: W, mJ/chunk (over idle), latency p50/p99 us]")
        for r in rows(f):
            print(f"  {r['ts'][11:16]} {r.get('model','eou120m'):13s} {r.get('weights','fp16'):5s} pre={int(bool(r.get('pre_kernel')))} {r['kind']:5s} {r['mode']:22s} "
                  f"{f1(r.get('watts')):>5s} W  {f1(r.get('mj_per_chunk')):>7s} mJ ({f1(r.get('mj_per_chunk_over_idle')):>6s})  {f1(p(r,'latency_us','p50')):>6s}/{f1(p(r,'latency_us','p99')):>6s}")
    f = gdir + "megakernel_serve.jsonl"
    if os.path.exists(f):
        print("== serving  [N impl: tick p50 / p99 us, per-stream us, mJ per stream-chunk, launches]")
        for r in rows(f):
            print(f"  {r['ts'][11:16]} {r.get('model','eou120m'):13s} {r.get('weights','fp16'):5s} ind={int(bool(r.get('independent')))} N={r['N']:3d} {r['impl']:16s} "
                  f"{f1(p(r,'wall_us','p50')):>7s} / {f1(p(r,'wall_us','p99')):>7s}  {f1(p(r,'wall_us','p50')/r['N']):>6s}  {f1(r.get('mj_per_stream_chunk')):>6s} mJ  x{r['launches']}")
    f = gdir + "megakernel_wer.jsonl"
    if os.path.exists(f):
        print("== WER")
        for r in rows(f):
            print(f"  {r['ts'][11:16]} {r.get('model','eou120m'):13s} {r.get('weights','fp16'):5s} pre={int(bool(r.get('pre_kernel')))} n={r.get('n_utts')} "
                  f"NeMo {100*r.get('wer_nemo',0):.2f}%  mk {100*r.get('wer_mk',0):.2f}%  differ {r.get('n_differ')}")
    f = gdir + "megakernel_persistent.jsonl"
    if os.path.exists(f):
        print("== persistent")
        for r in rows(f):
            if r["kind"] == "persistent_latency":
                print(f"  {r['ts'][11:16]} pre={int(bool(r.get('pre_kernel')))} {r['mode']:18s} b2b {f1(p(r,'b2b_us','p50'))}  paced {f1(p(r,'paced_us','p50'))}/{f1(p(r,'paced_us','p99'))}")
            elif r["kind"] == "persistent_parity":
                print(f"  {r['ts'][11:16]} pre={int(bool(r.get('pre_kernel')))} parity max|diff| {r['max_abs_diff']:.1e}")
