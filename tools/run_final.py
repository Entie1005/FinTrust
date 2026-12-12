"""
Thuc nghiem cuoi ky FinTrust: (1) bo luat Negation hong, (2) cai thien giai phap bang huan luyen co tang cuong,
(3) XAI (SHAP cho XGBoost, occlusion theo cau cho HTML/MDRM/Event).

Chay thu (du lieu nho trong repo, khong can gia/pkl):
  python tools/run_final.py ablation --smoke --models xgb --seeds 3
  python tools/run_final.py improve  --smoke --models xgb --seeds 3
  python tools/run_final.py xai      --smoke --models xgb,html,mdrm,event --encoder hash --seeds 1
Chay that (can tools/prices_close.csv va dataset_n3.pkl nhu run_models.py):
  python tools/run_final.py ablation --models xgb --log tools/final_ablation_xgb.txt
  python tools/run_final.py improve  --models xgb --log tools/final_improve_xgb.txt
  python tools/run_final.py xai      --models xgb,html,mdrm,event --horizons 3,30 --seeds 3 --log tools/final_xai.txt
"""
import argparse, pathlib, sys, time, json, warnings, collections
import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fintrust_models as FM
import run_models as RM
import transforms as TF

SETS = FM.SETS                       # orig, add, neg, sym, tra
BASE = HERE.parent
f3 = lambda v: f"{np.mean(v):.3f}+-{np.std(v):.3f}"


def add_negc(task):
    """Them bo Negation 'sach' (bo luat hong) vao task; nhan dao nhu Negation goc."""
    task["te"]["negc"] = [TF.neg_text(t, TF.RULES_CLEAN) for t in task["te"]["orig"]]
    task["te"]["negB"] = [TF.neg_text(t, TF.RULES_B) for t in task["te"]["orig"]]   # nua luat khong dung de huan luyen
    return task


def setup(args):
    if args.log:
        sys.stdout = RM.Tee(args.log)
        if args.append:                      # chay lai sau khi bi ngat: ghi tiep vao log cu, khong xoa
            sys.stdout.f.close(); sys.stdout.f = open(args.log, "a", encoding="utf-8")
    pathlib.Path(args.cache).mkdir(parents=True, exist_ok=True)
    corpus = RM.SmokeCorpus() if args.smoke else RM.RealCorpus(args.pkl)
    horizons = [h for h in map(int, args.horizons.split(",")) if h in corpus.horizons]
    return corpus, horizons


def fit_predict(model, task, sets, seed):
    model.fit(task["tr"], task["ytr"], task["va"], task["yva"], seed)
    return {s: np.asarray(model.predict(task["te"][s])) for s in sets}


def metrics(P, task, sets):
    """ACC/F1/MCC theo nhan ky vong (neg, negc: nhan dao) va Consis cua tung bo."""
    mask, yn = task["mask"], task["yn"]
    out = {}
    for s in sets:
        y = (1 - yn) if s in ("neg", "negc", "negB") else yn
        p, yy = P[s][mask], y[mask]
        out[s] = dict(acc=(p == yy).mean(), f1=f1_score(yy, p, zero_division=0), mcc=matthews_corrcoef(yy, p))
        if s != "orig":
            flip = s in ("neg", "negc", "negB")
            out[s]["cons"] = ((P[s] != P["orig"]) if flip else (P[s] == P["orig"])).mean()
    return out


# ============================================================================= (1) ABLATION: bo luat hong
def cmd_ablation(args):
    corpus, horizons = setup(args)
    sets = ["orig", "neg", "negc"]
    tot = a = c = 0
    for t in corpus.task(horizons[0])["te"]["orig"]:
        for l in t.split("\n"):
            tot += 1; a += TF.line_changed(l, TF.RULES_ALL); c += TF.line_changed(l, TF.RULES_CLEAN)
    print(f"Dong bi thay tren {tot} dong test: 97 luat goc {a} ({a / tot:.1%}) | {len(TF.RULES_CLEAN)} luat sach {c} ({c / tot:.1%})")
    shared, res = {}, {}
    for name in args.models.split(","):
        name = name.strip(); fac = RM.make_factory(name, args, shared); res[name] = {}
        for n in horizons:
            task = add_negc(corpus.task(n)); t0 = time.time()
            if name == "html":
                m0 = fac()
                m0.enc.encode(list(dict.fromkeys(x for t in list(task["tr"]) + list(task["va"]) + [t for s in sets for t in task["te"][s]]
                                                 for x in FM.split_sentences(t, m0.max_sents))))
            model = fac(); R = {s: collections.defaultdict(list) for s in sets}; both = []
            for sd in range(args.seeds):
                P = fit_predict(model, task, sets, sd); M = metrics(P, task, sets)
                for s in sets:
                    for k, v in M[s].items():
                        R[s][k].append(v)
                both.append(((P["neg"] != P["orig"]) & (P["negc"] != P["orig"])).mean())
                print(f"  [{name}] {n}d seed {sd}: Consis Neg goc {M['neg']['cons']:.3f} | Neg sach {M['negc']['cons']:.3f} | doan tang {P['orig'].mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
            res[name][n] = R
            print(f"\n[{name.upper()}] ky han {n} ngay ({args.seeds} seed)")
            print(f"{'bo Negation':<22}{'Consis':>14}{'ACC (nhan dao)':>18}{'MCC':>14}")
            for s, lab in (("neg", "97 luat goc"), ("negc", f"{len(TF.RULES_CLEAN)} luat sach")):
                print(f"{lab:<22}{f3(R[s]['cons']):>14}{f3(R[s]['acc']):>18}{f3(R[s]['mcc']):>14}")
            d = np.array(R["negc"]["cons"]) - np.array(R["neg"]["cons"])
            print(f"Chenh Consis (sach - goc): {d.mean():+.3f} +- {d.std():.3f} | ACC orig {f3(R['orig']['acc'])} | "
                  f"ti le van ban dao du doan o CA HAI bo: {np.mean(both):.3f}")
    if args.json:
        json.dump({m: {str(h): {s: {k: [float(x) for x in v] for k, v in d.items()} for s, d in R.items()} for h, R in per.items()}
                   for m, per in res.items()}, open(args.json, "w"))


# ============================================================================= (2) IMPROVE: huan luyen co tang cuong
def augment(texts, y, kinds, rng):
    """Them ban bien doi cua van ban HUAN LUYEN (chi dung train, khong cham test).
    sym: giu nhan; negc: dao nhan (luat sach); add: ghep voi van ban cung nhan, giu nhan."""
    T, Y = list(texts), list(y)
    y = np.asarray(y)
    if "sym" in kinds:
        T += [TF.sym_text(t) for t in texts]; Y += list(y)
    if "negc" in kinds:
        T += [TF.neg_text(t, TF.RULES_CLEAN) for t in texts]; Y += list(1 - y)
    if "negA" in kinds:                       # chi dung nua luat A de huan luyen (kiem tra khai quat sang luat B)
        T += [TF.neg_text(t, TF.RULES_A) for t in texts]; Y += list(1 - y)
    if "add" in kinds:
        for i, t in enumerate(texts):
            same = np.where(y == y[i])[0]; same = same[same != i]
            if len(same):
                T.append(TF.add_text(t, texts[rng.choice(same)])); Y.append(y[i])
    return T, np.array(Y)


CONFIGS = [("goc", ()), ("+sym", ("sym",)), ("+negc", ("negc",)), ("+add", ("add",)),
           ("+sym+negc", ("sym", "negc")), ("+sym+negc+add", ("sym", "negc", "add")),
           ("+negA(giu-ra B)", ("negA",))]


def cmd_improve(args):
    corpus, horizons = setup(args)
    global CONFIGS
    if args.configs:                           # vd --configs goc,+negc,+sym+negc+add,negA
        keep = [c.strip() for c in args.configs.split(",")]
        CONFIGS = [(l, k) for l, k in CONFIGS if any(l == c or l.startswith(c) for c in keep)]
    sets = SETS + ["negc", "negB"]
    shared, res = {}, {}
    for name in args.models.split(","):
        name = name.strip(); fac = RM.make_factory(name, args, shared); res[name] = {}
        for n in horizons:
            task = add_negc(corpus.task(n)); res[name][n] = {}
            print("\n" + "=" * 78 + f"\n{name.upper()} | ky han {n} ngay | train {len(task['tr'])} (chua tang cuong), {args.seeds} seed")
            if name == "html":
                m0 = fac(); allt = []
                for _, kinds in CONFIGS:
                    allt += augment(task["tr"], task["ytr"], kinds, np.random.RandomState(0))[0]
                allt += list(task["va"]) + [t for s in sets for t in task["te"][s]]
                m0.enc.encode(list(dict.fromkeys(x for t in allt for x in FM.split_sentences(t, m0.max_sents))))
            for lab, kinds in CONFIGS:
                R = {s: collections.defaultdict(list) for s in sets}; t0 = time.time()
                for sd in range(args.seeds):
                    Ttr, Ytr = augment(task["tr"], task["ytr"], kinds, np.random.RandomState(sd))
                    t2 = dict(task); t2["tr"], t2["ytr"] = Ttr, Ytr
                    P = fit_predict(fac(), t2, sets, sd); M = metrics(P, task, sets)
                    for s in sets:
                        for k, v in M[s].items():
                            R[s][k].append(v)
                res[name][n][lab] = R
                c4 = np.mean([np.mean(R[s]["cons"]) for s in ("add", "neg", "sym", "tra")])
                print(f"  {lab:<16} ACC {f3(R['orig']['acc'])} MCC {f3(R['orig']['mcc'])} | Consis add {np.mean(R['add']['cons']):.3f} "
                      f"neg {np.mean(R['neg']['cons']):.3f} negc {np.mean(R['negc']['cons']):.3f} negB {np.mean(R['negB']['cons']):.3f} sym {np.mean(R['sym']['cons']):.3f} "
                      f"tra {np.mean(R['tra']['cons']):.3f} | TB4 {c4:.3f} ({time.time() - t0:.0f}s)", flush=True)
    print("\n" + "=" * 78 + "\nTONG HOP (trung binh cac ky han) - TB4 = trung binh Consis add/neg/sym/tra (dinh nghia bai bao)")
    for name, per in res.items():
        print(f"[{name.upper()}]  {'cau hinh':<16}{'ACC':>7}{'MCC':>8}{'add':>7}{'neg':>7}{'negc':>7}{'negB':>7}{'sym':>7}{'tra':>7}{'TB4':>7}")
        for lab, _ in CONFIGS:
            if not all(lab in per[h] for h in per):
                continue
            g = lambda s, k: np.mean([np.mean(per[h][lab][s][k]) for h in per])
            c4 = np.mean([g(s, "cons") for s in ("add", "neg", "sym", "tra")])
            print(f"        {lab:<16}{g('orig', 'acc'):>7.3f}{g('orig', 'mcc'):>8.3f}{g('add', 'cons'):>7.3f}{g('neg', 'cons'):>7.3f}"
                  f"{g('negc', 'cons'):>7.3f}{g('negB', 'cons'):>7.3f}{g('sym', 'cons'):>7.3f}{g('tra', 'cons'):>7.3f}{c4:>7.3f}")
    if args.json:
        json.dump({m: {str(h): {c: {s: {k: [float(x) for x in v] for k, v in d.items()} for s, d in R.items()} for c, R in cc.items()}
                       for h, cc in per.items()} for m, per in res.items()}, open(args.json, "w"))


# ============================================================================= (3) XAI
def xai_xgb(task, n, seed, out_prefix):
    import shap
    m = FM.XGBModel().fit(task["tr"], task["ytr"], task["va"], task["yva"], seed)
    names = np.array(m.vec.get_feature_names_out())
    X = {s: m.vec.transform(task["te"][s]).toarray() for s in ("orig", "add", "neg", "sym", "tra", "negc")}
    ex = shap.TreeExplainer(m.clf)
    S = {s: np.asarray(ex.shap_values(X[s])) for s in X}
    if S["orig"].ndim == 3:
        S = {s: v[..., 1] for s, v in S.items()}
    marg = {s: m.clf.predict(X[s], output_margin=True) for s in X}
    print(f"\n[XGB-SHAP] ky han {n} ngay, seed {seed}: 5000 dac trung TF-IDF, {len(X['orig'])} van ban test")
    imp = np.abs(S["orig"]).mean(0); sgn = S["orig"].mean(0)
    order = np.argsort(-imp)[:20]
    print("Top 20 tu theo muc anh huong trung binh |SHAP| (dau: >0 day du doan 'tang', <0 day 'giam'):")
    for i in order:
        print(f"   {names[i]:<18} |SHAP|={imp[i]:.4f}  trung binh co dau={sgn[i]:+.4f}")
    import csv
    with open(f"{out_prefix}_h{n}_top.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["word", "mean_abs_shap", "mean_shap"])
        for i in np.argsort(-imp)[:200]:
            w.writerow([names[i], f"{imp[i]:.6f}", f"{sgn[i]:+.6f}"])
    # --- tu Negation co quan trong khong?
    rule_words = {w for c, f, t in TF.RULES_ALL for w in (f, t)}
    clean_words = {w for c, f, t in TF.RULES_CLEAN for w in (f, t)}
    for lab, ws in (("97 luat goc", rule_words), (f"{len(TF.RULES_CLEAN)} luat sach", clean_words)):
        idx = [i for i, w in enumerate(names) if w in ws]
        share = imp[idx].sum() / imp.sum() if len(idx) else 0.0
        print(f"Tu cua {lab}: {len(idx)}/{len(names)} dac trung co mat trong TF-IDF; chiem {share:.1%} tong |SHAP| "
              f"(neu phan bo deu se la {len(idx) / len(names):.1%}); xep hang trung binh {np.mean([int((imp > imp[i]).sum()) for i in idx]) if idx else float('nan'):.0f}/{len(names)}")
    # --- dich chuyen khi bien doi
    print(f"{'bo':<6}{'|doi margin| TB':>16}{'ti le doi du doan':>20}{'tu dong gop nhieu nhat vao dich chuyen (|dSHAP| TB)'}")
    p0 = m.clf.predict(X["orig"])
    for s in ("add", "neg", "negc", "sym", "tra"):
        dm = np.abs(marg[s] - marg["orig"]).mean()
        flip = (m.clf.predict(X[s]) != p0).mean()
        dsh = np.abs(S[s] - S["orig"]).mean(0)
        top = ", ".join(f"{names[i]}({dsh[i]:.3f})" for i in np.argsort(-dsh)[:6])
        print(f"{s:<6}{dm:>16.3f}{flip:>20.3f}   {top}")
    d_neg = np.abs(marg["neg"] - marg["orig"])
    nchg = np.array([sum(TF.line_changed(l, TF.RULES_ALL) for l in t.split("\n")) for t in task["te"]["orig"]])
    if nchg.std() > 0 and d_neg.std() > 0:
        print(f"Tuong quan (so dong bi thay, |doi margin| Negation) = {np.corrcoef(nchg, d_neg)[0, 1]:+.3f}")
    # --- hinh
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        o = order[:15][::-1]
        ax[0].barh([names[i] for i in o], [sgn[i] for i in o], color=["#a54f06" if sgn[i] < 0 else "#0e747c" for i in o])
        ax[0].set_title(f"SHAP trung binh (co dau), top 15 tu, ky han {n} ngay"); ax[0].axvline(0, color="k", lw=.6)
        for s, c in (("neg", "#a54f06"), ("sym", "#0e747c"), ("tra", "#777"), ("add", "#c9a227")):
            ax[1].hist(marg[s] - marg["orig"], bins=25, alpha=.55, label=s, color=c)
        ax[1].set_title("Doi margin du doan khi bien doi"); ax[1].legend()
        plt.tight_layout(); plt.savefig(f"{out_prefix}_h{n}.png", dpi=160); plt.close()
    except Exception as e:
        print("(khong ve duoc hinh:", e, ")")


def occlusion(model, task, rules, max_docs, tag, out_prefix, n, seed):
    """Giai thich muc cau: bo tung cau, do muc giam logit. So sanh voi cau bi luat Negation thay."""
    stats = collections.defaultdict(list); top1 = []; examples = []
    texts = task["te"]["orig"][:max_docs]
    for di, t in enumerate(texts):
        sents = FM.split_sentences(t, model.max_sents if hasattr(model, "max_sents") else 120)
        if len(sents) < 3:
            continue
        variants = ["\n".join(sents)] + ["\n".join(sents[:k] + sents[k + 1:]) for k in range(len(sents))]
        lg = model._logits(model.feats(variants)).numpy()
        imp = lg[0] - lg[1:]                       # >0: bo cau nay lam logit giam => cau day du doan 'tang'
        ch = np.array([TF.line_changed(s, rules) for s in sents])
        a = np.abs(imp)
        if ch.any() and (~ch).any():
            stats["abs_changed"].append(a[ch].mean()); stats["abs_other"].append(a[~ch].mean())
            top1.append(bool(ch[int(a.argmax())])); stats["frac_changed"].append(ch.mean())
        if len(examples) < 3:
            k = np.argsort(-a)[:5]
            examples.append((di, [(float(imp[j]), bool(ch[j]), sents[j][:140]) for j in k]))
    print(f"\n[{tag}-OCCLUSION] ky han {n} ngay, seed {seed}, {len(texts)} van ban (bo tung cau, do doi logit)")
    if stats["abs_changed"]:
        ac, ao = np.mean(stats["abs_changed"]), np.mean(stats["abs_other"])
        print(f"  |anh huong| TB cua cau BI luat Negation thay: {ac:.4f} | cau khac: {ao:.4f} | ti so {ac / max(ao, 1e-9):.2f}")
        print(f"  Cau quan trong nhat nam trong nhom bi thay: {np.mean(top1):.1%} so van ban "
              f"(neu ngau nhien ~ {np.mean(stats['frac_changed']):.1%}) | {len(top1)} van ban co ca hai nhom cau")
    with open(f"{out_prefix}_{tag.lower()}_h{n}_s{seed}_examples.txt", "w", encoding="utf-8") as f:
        for di, ex in examples:
            f.write(f"# van ban {di}\n")
            for v, c, s in ex:
                f.write(f"{v:+.3f}\t{'BI_THAY' if c else '       '}\t{s}\n")


def cmd_xai(args):
    corpus, horizons = setup(args)
    shared = {}
    prefix = str(pathlib.Path(args.out_dir) / "xai"); pathlib.Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for name in args.models.split(","):
        name = name.strip()
        for n in horizons:
            task = add_negc(corpus.task(n))
            if name == "xgb":
                xai_xgb(task, n, 0, prefix + "_xgb")
            else:
                fac = RM.make_factory(name, args, shared)
                model = fac()
                if name == "html":
                    model.enc.encode(list(dict.fromkeys(x for t in list(task["tr"]) + list(task["va"]) + task["te"]["orig"]
                                                        for x in FM.split_sentences(t, model.max_sents))))
                for sd in range(args.seed0, args.seeds):
                    model.fit(task["tr"], task["ytr"], task["va"], task["yva"], sd)
                    occlusion(model, task, TF.RULES_ALL, args.max_docs, name.upper(), prefix, n, sd)

# ============================================================================= (4) NASDAQ: kiem tra tren du lieu ngoai
def cmd_nasdaq(args):
    """Huan luyen tren tap train cua bai bao, danh gia tren bo NASDAQ (tools/nasdaq_docs.pkl tu nasdaq_prepare.py):
    ACC/MCC so voi lop da so + Consis cua Negation (97 luat goc, 80 luat sach), Symmetric, Additive.
    Transitive bo qua (can danh sach ten cong ty de thay the)."""
    import pickle
    corpus, horizons = setup(args)
    docs = pickle.load(open(args.nasdaq, "rb"))
    tot = a = c = 0
    for d in docs:
        for l in d["text"].split("\n"):
            tot += 1; a += TF.line_changed(l, TF.RULES_ALL); c += TF.line_changed(l, TF.RULES_CLEAN)
    print(f"NASDAQ: {len(docs)} van ban, {tot} dong. Dong bi luat Negation thay: 97 luat goc {a} ({a / tot:.1%}) | "
          f"{len(TF.RULES_CLEAN)} luat sach {c} ({c / tot:.1%})")
    sets = ["orig", "add", "neg", "negc", "sym"]
    shared = {}
    for name in args.models.split(","):
        name = name.strip(); fac = RM.make_factory(name, args, shared)
        for n in horizons:
            task = corpus.task(n)
            ds = [d for d in docs if n in d["y"]]
            if len(ds) < 10:
                print(f"[{name}] {n} ngay: chi {len(ds)} van ban co nhan, bo qua"); continue
            yn = np.array([d["y"][n] for d in ds]); rng = np.random.RandomState(0)
            T = {"orig": [d["text"] for d in ds]}
            T["neg"] = [TF.neg_text(t, TF.RULES_ALL) for t in T["orig"]]
            T["negc"] = [TF.neg_text(t, TF.RULES_CLEAN) for t in T["orig"]]
            T["sym"] = [TF.sym_text(t) for t in T["orig"]]
            T["add"] = []
            for i, t in enumerate(T["orig"]):
                same = np.where(yn == yn[i])[0]; same = same[same != i]
                T["add"].append(TF.add_text(t, T["orig"][rng.choice(same)]) if len(same) else t)
            model = fac()
            if name == "html":
                model.enc.encode(list(dict.fromkeys(x for t in list(task["tr"]) + list(task["va"]) + [t for s2 in sets for t in T[s2]]
                                                    for x in FM.split_sentences(t, model.max_sents))))
            t2 = dict(task); t2["te"] = T; t2["yn"] = yn; t2["mask"] = np.ones(len(yn), bool)
            R = {s2: collections.defaultdict(list) for s2 in sets}
            for sd in range(args.seeds):
                P = fit_predict(model, t2, sets, sd); M = metrics(P, t2, sets)
                for s2 in sets:
                    for k, v in M[s2].items():
                        R[s2][k].append(v)
                R["orig"]["up"].append(P["orig"].mean())
                print(f"  [{name}] {n}d seed {sd}: ACC {M['orig']['acc']:.3f} | Consis neg {M['neg']['cons']:.3f} negc {M['negc']['cons']:.3f} "
                      f"sym {M['sym']['cons']:.3f} add {M['add']['cons']:.3f} | doan tang {P['orig'].mean():.2f}", flush=True)
            maj = max(yn.mean(), 1 - yn.mean())
            print(f"\n[{name.upper()}] NASDAQ, ky han {n} ngay: {len(ds)} van ban, ti le tang {yn.mean():.3f}, lop da so {maj:.3f}")
            print(f"  ACC {f3(R['orig']['acc'])} (hieu so voi lop da so {np.mean(R['orig']['acc']) - maj:+.3f}) | MCC {f3(R['orig']['mcc'])}")
            print(f"  Consis: neg(97 luat) {f3(R['neg']['cons'])} | neg(80 luat sach) {f3(R['negc']['cons'])} | "
                  f"sym {f3(R['sym']['cons'])} | add {f3(R['add']['cons'])}\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ablation", "improve", "xai", "nasdaq"])
    ap.add_argument("--models", default="xgb")
    ap.add_argument("--horizons", default="3,7,15,30")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--encoder", default="roberta-base")
    ap.add_argument("--max_sents", type=int, default=120)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--glove", default=None)
    ap.add_argument("--pkl", default=r"C:\Users\Dell\ACL2019\dataset_n3.pkl")
    ap.add_argument("--cache", default=str(BASE / "tools" / "cache"))
    ap.add_argument("--out_dir", default=str(BASE / "tools" / "xai_out"))
    ap.add_argument("--max_docs", type=int, default=113)
    ap.add_argument("--configs", default=None, help="(improve) chi chay cac cau hinh nay, vd goc,+negc,+sym+negc+add,+negA")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--nasdaq", default=str(BASE / "tools" / "nasdaq_docs.pkl"), help="(nasdaq) file tao boi nasdaq_prepare.py")
    ap.add_argument("--append", action="store_true", help="ghi tiep vao file --log thay vi ghi de (dung khi chay lai sau khi bi ngat)")
    ap.add_argument("--seed0", type=int, default=0, help="(xai) seed bat dau; vd da xong seed 0 thi chay --seed0 1 --seeds 3")
    ap.add_argument("--json", default=None)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    {"ablation": cmd_ablation, "improve": cmd_improve, "xai": cmd_xai, "nasdaq": cmd_nasdaq}[args.cmd](args)


if __name__ == "__main__":
    main()