"""Agreement of Gemini labels with the HalalLens E-number table. Pure Python. Usage: analyze.py labels_dir"""
import csv, io, json, sys, glob, os, random, urllib.request, collections
REV = "a8b7f36b87cb098063880e06c382fdd2afc352f5"
URL = f"https://huggingface.co/datasets/halallens-no/e-number-halal-status/resolve/{REV}/e_number_halal_status.csv"
CL = ["halal", "mushbooh", "haram"]
raw = urllib.request.urlopen(urllib.request.Request(URL, headers={"user-agent": "e-number-agreement-analysis"})).read().decode()
rows = list(csv.DictReader(io.StringIO(raw)))
truth = {r["e_code"]: r["halal_status"].strip().lower() for r in rows}
tag = {r["e_code"]: r["concern_tag"] for r in rows}
func = {r["e_code"]: r["function"] for r in rows}
sets = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "set*.txt"))):
    d = {}
    M = {"L": "halal", "M": "mushbooh", "R": "haram"}
    for pair in open(f, encoding="utf-8").read().replace("\n", "").split(","):
        k, v = pair.split(":"); d[k] = M.get(v)
    sets[os.path.basename(f)[:-4]] = d
ids = sorted(truth)
def confusion(y, p):
    m = {a: {b: 0 for b in CL + ["none"]} for a in CL}
    for t, q in zip(y, p): m[t][q if q in CL else "none"] += 1
    return m
def metrics(y, p):
    n = len(y); acc = sum(a == b for a, b in zip(y, p)) / n
    f1s = {}; rec = {}; prec = {}
    for c in CL:
        tp = sum(a == c and b == c for a, b in zip(y, p)); fp = sum(a != c and b == c for a, b in zip(y, p)); fn = sum(a == c and b != c for a, b in zip(y, p))
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        prec[c] = pr; rec[c] = rc; f1s[c] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    pe = sum((sum(a == c for a in y) / n) * (sum(b == c for b in p) / n) for c in CL)
    kap = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    return {"accuracy": acc, "macro_f1": sum(f1s.values()) / 3, "kappa": kap, "recall": rec, "precision": prec, "f1": f1s,
            "balanced_accuracy_present": sum(rec[c] for c in CL if sum(a == c for a in y)) / sum(1 for c in CL if sum(a == c for a in y))}
def boot(y, p, key, B=2000, seed=42):
    rng = random.Random(seed); n = len(y); v = []
    for _ in range(B):
        i = [rng.randrange(n) for _ in range(n)]
        v.append(metrics([y[k] for k in i], [p[k] if p[k] else "none" for k in i])[key])
    v.sort(); return [v[int(.025 * B)], v[int(.975 * B) - 1]]
out = {"n": len(ids), "truth_counts": dict(collections.Counter(truth.values())), "majority_baseline_accuracy": max(collections.Counter(truth.values()).values()) / len(ids), "sets": {}}
y = [truth[i] for i in ids]
for name, d in sets.items():
    p = [d.get(i) for i in ids]; missing = sum(q is None for q in p); pp = [q if q else "none" for q in p]
    m = metrics(y, pp); m["unlabelled"] = missing; m["labelled_n"] = len(ids) - missing; m["confusion"] = confusion(y, pp)
    m["ci_accuracy"] = boot(y, pp, "accuracy"); m["ci_kappa"] = boot(y, pp, "kappa"); m["ci_macro_f1"] = boot(y, pp, "macro_f1")
    m["pred_counts"] = dict(collections.Counter(pp))
    out["sets"][name] = m
names = sorted(sets)
if len(names) >= 2:
    same = sum(len({sets[n_].get(i) for n_ in names}) == 1 and all(sets[n_].get(i) for n_ in names) for i in ids)
    out["consistency_all_templates"] = same / len(ids); out["consistency_n"] = same
    pair = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            pair[f"{names[a]}_{names[b]}"] = sum(sets[names[a]].get(i) == sets[names[b]].get(i) and sets[names[a]].get(i) is not None for i in ids) / len(ids)
    out["pairwise_agreement"] = pair
    # accuracy among the entries answered identically by all templates, and among the rest
    cons = [i for i in ids if all(sets[n_].get(i) for n_ in names) and len({sets[n_].get(i) for n_ in names}) == 1]
    out["accuracy_when_consistent"] = sum(sets[names[0]][i] == truth[i] for i in cons) / len(cons) if cons else None
    inc = [i for i in ids if i not in set(cons)]
    out["accuracy_when_inconsistent_template0"] = sum(sets[names[0]].get(i) == truth[i] for i in inc) / len(inc) if inc else None
    # per concern tag and function, template-0 accuracy
    for nm, g in (("by_concern_tag", tag), ("by_function", func)):
        r = {}
        for i in ids:
            r.setdefault(g[i], [0, 0]); r[g[i]][1] += 1; r[g[i]][0] += sets[names[0]].get(i) == truth[i]
        out[nm + "_template0"] = {k: {"n": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(r.items())}
    out["haram_entries"] = {i: {n_: sets[n_].get(i) for n_ in names} for i in ids if truth[i] == "haram"}
print("RESULT_JSON_BEGIN"); print(json.dumps(out)); print("RESULT_JSON_END")
