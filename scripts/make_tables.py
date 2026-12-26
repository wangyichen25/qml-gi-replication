"""Generate results/summary_tables.md from the result JSONs."""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
OUT = R / "summary_tables.md"

L = []


def add(s=""):
    L.append(s)


def pct(x, sd=None):
    return f"{x*100:.3f}" + (f" ± {sd*100:.3f}" if sd is not None else "")


def auc(x,sd):return f"{x:.3f} ± {sd:.3f}"

ilpd = json.load(open(R / "ilpd_results.json"))
ilpd_ph = json.load(open(R / "ilpd_posthoc.json"))

add("# Result tables — GI QML re-evaluation")
add()
add("## ILPD / QML-Liver (Donaire 2026) — paper claim: 84% acc, AUC 0.91")
add()
add("### Arms by protocol (mean ± SD over 5 seeds / 25 CV folds)")
add()
add("| protocol | arm | acc | AUC | F1 | sens | spec |")
add("|---|---|---|---|---|---|---|")
proto_names = {"A_official": "A verbatim split (leaky, thr .45)",
               "B_fixed": "B leak-fixed (thr .45)",
               "C_clean_cv": "C clean 5x5-fold CV (thr .5)"}
for pk, pname in proto_names.items():
    p = ilpd[pk]
    for arm, a in p["arms"].items():
        ms = a.get("mean_sd") or a.get("fold_mean_sd")
        add(f"| {pname} | {arm} | {pct(*ms['acc'])} | {auc(*ms['auc'])} | "
            f"{pct(*ms['f1'])} | {pct(*ms['sens'])} | {pct(*ms['spec'])} |")
add()
add("### Hybrid minus comparator, paired tests")
add()
add("| protocol | comparator | ΔAUC (95% CI) | p | Δacc (boot 95% CI) | p |")
add("|---|---|---|---|---|---|")
for pk, pname in proto_names.items():
    for arm, c in ilpd[pk]["hybrid_vs"].items():
        if pk == "C_clean_cv":
            d, b = c["auc_boot"], c["acc_boot"]
            add(f"| {pname} | {arm} | {d['delta']:+.4f} [{d['ci_lo']:+.4f},"
                f"{d['ci_hi']:+.4f}] | — | {b['delta']*100:+.1f} "
                f"[{b['ci_lo']*100:+.1f},{b['ci_hi']*100:+.1f}] | — |")
            continue
        d, b = c["delong"], c["acc_boot"]
        add(f"| {pname} | {arm} | {d['delta']:+.3f} [{d['ci_lo']:+.3f},"
            f"{d['ci_hi']:+.3f}] | {d['p']:.3g} | {b['delta']*100:+.1f} "
            f"[{b['ci_lo']*100:+.1f},{b['ci_hi']*100:+.1f}] | {b['p_boot']:.3g} |")
add()
add("Protocol C uses 10,000 paired stratified record bootstrap draws, keeping five repeats together. Intervals condition on fitted predictions. No protocol C P values.")
add()
add("### Surrogate fits to the trained 2-qubit layer (per seed)")
add()
add("| seed | order-1 (mean-field, 5 feats) min R² | max err | order-2 (9 feats) min R² | Δacc after swap |")
add("|---|---|---|---|---|")
for row in ilpd_ph["surrogate"]:
    o1, o2 = row["meanfield_order1"], row["trig_order2"]
    add(f"| {row['seed']} | {min(o1['r2_test']):.6f} | {o1['max_abs_err']:.1e} "
        f"| {min(o2['r2_test']):.6f} | {o1['acc_delta_vs_analytic']:+.4f} |")
add()
add("### Finite shots (inference-time, verbatim-split models, n=146)")
add()
add("| shots/expectation | acc | AUC |")
add("|---|---|---|")
for s, v in ilpd_ph["shots"].items():
    add(f"| {s} | {pct(v['acc_mean'], v['acc_sd'])} | "
        f"{v['auc_mean']:.3f} ± {v['auc_sd']:.3f} |")
add()
add("### Test-set resolution (binomial, p≈0.95 regime)")
add()
add("| claimed Δacc | Δ in test-set SE units (n=146) | n_test for 80% power |")
add("|---|---|---|")
for k, v in ilpd_ph["budget"].items():
    add(f"| {float(k.split('_')[1])*100:.0f} pp | {v['delta_in_se_units']:.2f} "
        f"| {v['n_test_for_80pct_power']:,} |")

add()
D = R / "deduplicated"
a = json.loads((D/"comparisons.json").read_text())
add("## Endoscopic images (Marzoug 2025), after deduplication")
add()
add("Training 2,900, validation 1,573, test 800. Values are percentages across five runs. The matched comparison uses the single-layer rescaled model.")
add()
add("| Model | Trainable parameters | Accuracy, mean ± SD |")
add("|---|---|---|")
for tag in ["original","bounded","scaled","depth2","matched","unbounded","tanh","fixed","standard"]:
    r=a[tag]
    add(f"| {tag} | {r['parameters']:,} | {pct(r['mean'],r['sd'])} |")
add()
add("### Single-layer rescaled circuit (tanh+π) minus matched bounded projection without circuit")
add()
add("| seed | Δacc | bootstrap 95% CI | boot p | McNemar p |")
add("|---|---|---|---|---|")
def boot_p(p):return "<0.001" if p < 0.001 else f"{p:.6g}"
for i,b in enumerate(a["paired"]):
    add(f"| {i} | {b['delta']*100:+.3f} pp | [{b['ci_lo']*100:+.3f},{b['ci_hi']*100:+.3f}] | {boot_p(b['p_boot'])} | {b['mcnemar']['p']:.6g} |")
add()
b=a['average']
add(f"Mean paired difference (scaled minus matched), percentage points: {100*b['delta']:.3f} (95% CI {100*b['ci_lo']:.3f} to {100*b['ci_hi']:.3f}).")
add()
wce_ph=json.loads((D/'wce_posthoc_fqdn_bounded_L1.json').read_text())
add("### Surrogate fits to the trained 4-qubit layers (order-4 trig, 81 feats/output)")
add()
add("| seed | min R² | max err | Δacc after swapping both layers |")
add("|---|---|---|---|")
for row in wce_ph["surrogate"]:
    o = row["order4"]
    add(f"| {row['seed']} | {o['min_r2']:.6f} | {o['max_abs_err']:.1e} | "
        f"{o['acc_delta']:+.4f} |")
add()
add("### Finite shots (inference-time, tanh-bounded models, n=800)")
add()
add("| shots/expectation | acc |")
add("|---|---|")
for s, v in wce_ph["shots"].items():
    add(f"| {s} | {pct(v['acc_mean'], v['acc_sd'])} |")
add()
add("### Test-set resolution (n=800, p≈0.95 regime)")
add()
add("| claimed Δacc | Δ in test-set SE units | n_test for 80% power |")
add("|---|---|---|")
for k, v in wce_ph["budget"].items():
    add(f"| {float(k.split('_')[1])*100:.2f} pp | {v['delta_in_se_units']:.2f} "
        f"| {v['n_test_for_80pct_power']:,} |")
add()

OUT.write_text("\n".join(L) + "\n")
print("wrote", OUT, f"({len(L)} lines)")
