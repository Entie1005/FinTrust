"""
Chay HTML, MRDM, Event, XGBoost tren 5 bo test cua FinTrust (orig, add, neg, sym, tra) o 4 ky han.
In bang giong run_horizons.py: ACC/F1/MCC, Consis (4 phep), giao dich, so voi lop da so.

Vi du:
  python tools\\run_models.py --smoke --models xgb,html,mdrm,event --encoder hash --seeds 2   (chay thu, du lieu nho)
  python tools\\run_models.py --models html --encoder roberta-base --seeds 10               (chay that)
  python tools\\run_models.py --models html --log tools\\models_html_out.txt                (dung --log, khong dung > cua PowerShell 5 vi no ghi UTF-16)
"""
import argparse, pathlib, pickle, re, sys, time, json, warnings
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fintrust_models as FM

SETS = FM.SETS
BASE = pathlib.Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- du lieu
def parse_date(x):
    try:
        return pd.to_datetime(str(x), format="%Y%m%d")
    except Exception:
        return pd.to_datetime(str(x))


class RealCorpus:
    """dataset_n3.pkl (build_dataset.py) + gia dong cua prices_close.csv + name_map.csv (giong run_horizons.py)."""

    def __init__(self, pkl):
        self.close = pd.read_csv(BASE / "tools" / "prices_close.csv", index_col=0, parse_dates=True)
        m = pd.read_csv(BASE / "tools" / "name_map.csv", keep_default_na=False)
        self.name2t = {n: str(t).replace(".", "-") for n, t in zip(m["name"], m["ticker"]) if t}
        norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
        self.norm = norm
        self.name2t_n = {norm(n): t for n, t in self.name2t.items()}
        D = pickle.load(open(pkl, "rb"))
        self.train, self.val, self.test = D["train"], D["val"], D["test"]
        self.keys = list(self.test["orig"].keys())
        self.dates = [parse_date(k[0]) for k in self.keys]
        self.horizons = (3, 7, 15, 30)
        print("Gia den ngay:", self.close.index.max().date())

    def pair(self, comp, d, n):
        t = self.name2t.get(comp) or self.name2t_n.get(self.norm(comp))
        if not t or t not in self.close.columns:
            return None
        s = self.close[t].dropna()
        if s.empty:
            return None
        pos = s.index.searchsorted(d); tp = s.index.searchsorted(d + pd.Timedelta(days=n))
        if pos == 0 or pos >= len(s) or tp >= len(s):
            return None
        return s.iloc[pos], s.iloc[tp]

    def lab(self, rows, n):
        out = []
        for ds, comp, txt, _ in rows:
            pp = self.pair(comp, parse_date(ds), n)
            if pp is not None:
                out.append((txt, int(pp[1] > pp[0])))
        return out

    def task(self, n):
        tr, va = self.lab(self.train, n), self.lab(self.val, n)
        pps = [self.pair(k[1], d, n) for k, d in zip(self.keys, self.dates)]
        mask = np.array([p is not None for p in pps])
        ret = np.array([(p[1] / p[0] - 1.0) if p else np.nan for p in pps])
        yn = np.array([int(p[1] > p[0]) if p else -1 for p in pps])
        return dict(n=n, tr=[t for t, _ in tr], ytr=np.array([y for _, y in tr]),
                    va=[t for t, _ in va], yva=np.array([y for _, y in va]),
                    te={s: [self.test[s][k][1] for k in self.keys] for s in SETS}, yn=yn, mask=mask, ret=ret)


class SmokeCorpus:
    """Chay thu: chi dung test set 113 van ban cua tac gia (co san trong repo), chia theo thoi gian 60/20/33.
    Chi ky han 3 ngay (nhan co san trong file), khong co gia nen khong mo phong giao dich."""
    horizons = (3,)

    def __init__(self):
        files = {"orig": "earnings_call_3days.npy", "add": "add_earnings_call_3days.npy", "neg": "neg_earnings_call_3days.npy",
                 "sym": "sym_earnings_call_3days.npy", "tra": "tra_earnings_call_3days.npy"}
        raw = {s: {(str(r[0]), str(r[2])): (int(float(r[1])), str(r[3]))
                   for r in np.load(BASE / "Data" / f, allow_pickle=True)} for s, f in files.items()}
        keys = sorted(raw["orig"].keys())
        self.k_tr, self.k_va, self.k_te = keys[:60], keys[60:80], keys[80:]
        self.raw = raw

    def task(self, n):
        g = lambda ks: ([self.raw["orig"][k][1] for k in ks], np.array([self.raw["orig"][k][0] for k in ks]))
        tr, ytr = g(self.k_tr); va, yva = g(self.k_va)
        yn = np.array([self.raw["orig"][k][0] for k in self.k_te])
        return dict(n=n, tr=tr, ytr=ytr, va=va, yva=yva,
                    te={s: [self.raw[s][k][1] for k in self.k_te] for s in SETS},
                    yn=yn, mask=np.ones(len(yn), bool), ret=None)


# ----------------------------------------------------------------------------- mo hinh
def make_factory(name, args, shared):
    if name == "xgb":
        return lambda: FM.XGBModel()
    if name == "html":
        if "enc" not in shared:
            shared["enc"] = FM.SentenceEncoder(args.encoder, cache_dir=args.cache, max_len=args.max_len)
        return lambda: FM.HTMLModel(shared["enc"], max_sents=args.max_sents)
    if name == "mdrm":
        return lambda: FM.MDRMModel(max_sents=args.max_sents, glove=args.glove)
    if name == "event":
        if "ex" not in shared:
            shared["ex"] = FM.EventExtractor(pathlib.Path(args.cache) / "events.pkl")
            print(f"  [Event] bo rut su kien: {shared['ex'].mode}"
                  + ("  (CANH BAO: heuristic tho, cai spaCy + en_core_web_sm de co ket qua dung)"
                     if shared["ex"].mode != "spacy" else ""))
        return lambda: FM.EventModel(shared["ex"], max_events=args.max_sents, glove=args.glove)
    raise SystemExit(f"mo hinh la: {name}")


def profit_sharpe(pred, rets):
    r = np.where(pred == 1, 1.0, -1.0) * rets
    sd = r.std(ddof=1)
    return r.mean() * 100, (r.mean() / sd if sd > 0 else 0.0)


def run_one(name, factory, task, seeds):
    t0 = time.time()
    mask, yn, ret = task["mask"], task["yn"], task["ret"]
    Y = {s: (1 - yn if s == "neg" else yn) for s in SETS}
    R = {s: {"acc": [], "f1": [], "mcc": [], "cons": [], "pr": [], "sh": []} for s in SETS}
    model = factory()
    if name == "html":                       # ma hoa truoc cho nhanh, in tien do 1 lan
        allt = list(task["tr"]) + list(task["va"]) + [t for s in SETS for t in task["te"][s]]
        sents = [x for t in allt for x in FM.split_sentences(t, model.max_sents)]
        model.enc.encode(list(dict.fromkeys(sents)))
    correct = np.zeros(mask.sum())
    for sd in seeds:
        model.fit(task["tr"], task["ytr"], task["va"], task["yva"], sd)
        P = {s: np.asarray(model.predict(task["te"][s])) for s in SETS}
        for s in SETS:
            p, yy = P[s][mask], Y[s][mask]
            R[s]["acc"].append((p == yy).mean())
            R[s]["f1"].append(f1_score(yy, p, zero_division=0))
            R[s]["mcc"].append(matthews_corrcoef(yy, p))
            R[s]["cons"].append(((P[s] != P["orig"]) if s == "neg" else (P[s] == P["orig"])).mean() if s != "orig" else 1.0)
            if ret is not None:
                pr, sh = profit_sharpe(p, ret[mask]); R[s]["pr"].append(pr); R[s]["sh"].append(sh)
        correct += (P["orig"][mask] == yn[mask])
        print(f"    seed {sd}: ACC orig {R['orig']['acc'][-1]:.3f} | Consis TB {np.mean([R[s]['cons'][-1] for s in SETS[1:]]):.3f}"
              f" | ty le doan 'tang' {P['orig'].mean():.2f}  ({time.time() - t0:.0f}s)", flush=True)
    return R, correct / len(seeds)


def report(name, n, R, correct, task):
    mask, yn, ret = task["mask"], task["yn"], task["ret"]
    f = lambda v: f"{np.mean(v):.3f}+-{np.std(v):.3f}"
    print(f"\n[{name}] ky han {n} ngay    ({len(R['orig']['acc'])} seed)")
    print(f"{'bo':<6}{'ACC':>14}{'F1':>14}{'MCC':>14}{'Consis*':>14}")
    for s in SETS:
        print(f"{s:<6}{f(R[s]['acc']):>14}{f(R[s]['f1']):>14}{f(R[s]['mcc']):>14}"
              f"{(f(R[s]['cons']) if s != 'orig' else '-'):>14}")
    ca = np.mean([np.mean(R[s]["cons"]) for s in SETS[1:]])
    print(f"Consis trung binh 4 phep: {ca:.3f}   (*tinh tren tat ca {len(mask)} van ban)")
    maj = max(yn[mask].mean(), 1 - yn[mask].mean())
    print(f"ACC orig {np.mean(R['orig']['acc']):.3f} (tot nhat trong cac seed {np.max(R['orig']['acc']):.3f}) | doan lop da so {maj:.3f}"
          f" | hieu {np.mean(R['orig']['acc']) - maj:+.3f}")
    if ret is not None:
        ru = ret[mask]
        buy = profit_sharpe(np.ones(len(ru), int), ru)
        print(f"Giao dich: Buy-all {buy[0]:.3f}/{buy[1]:.3f} | " +
              " | ".join(f"{s} {np.mean(R[s]['pr']):.3f}/{np.mean(R[s]['sh']):.3f}" for s in ("orig", "add", "neg", "sym", "tra")))


def summary(all_res):
    """Bang kieu Bang 2 (ACC/F1/MCC, orig va +FinTrust = TB 4 bo) va Bang 4 (Consis, TB cac ky han)."""
    print("\n" + "=" * 78 + "\nTONG HOP (trung binh cac ky han da chay; +FinTrust = TB 4 bo bien doi)\n" + "=" * 78)
    print(f"{'Mo hinh':<10}{'ACC':>8}{'+FT':>8}{'F1':>8}{'+FT':>8}{'MCC':>8}{'+FT':>8}   |  Consis:   Add    Neg    Sym    Tra    TB")
    rows = []
    for name, per_h in all_res.items():
        def agg(metric, sets):
            return np.mean([np.mean([np.mean(R[s][metric]) for s in sets]) for R in per_h.values()])
        tr = SETS[1:]
        cons = {s: agg("cons", [s]) for s in tr}
        line = (f"{name:<10}{agg('acc', ['orig']):>8.3f}{agg('acc', tr):>8.3f}{agg('f1', ['orig']):>8.3f}{agg('f1', tr):>8.3f}"
                f"{agg('mcc', ['orig']):>8.3f}{agg('mcc', tr):>8.3f}   |           "
                + " ".join(f"{cons[s]:>6.3f}" for s in tr) + f" {np.mean(list(cons.values())):>6.3f}")
        print(line)
        rows.append(dict(model=name, **{f"cons_{s}": cons[s] for s in tr}))
    return rows


class Tee:
    """Ghi dong thoi ra man hinh va file UTF-8 (tranh loi UTF-16 cua toan tu > trong Windows PowerShell 5)."""
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8"); self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s)

    def flush(self):
        self.o.flush(); self.f.flush()

    def isatty(self):                    # thu vien transformers goi sys.stdout.isatty()
        return False

    def __getattr__(self, name):         # cac thuoc tinh khac (encoding, ...) lay tu stdout that
        return getattr(self.o, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="xgb,html,mdrm,event")
    ap.add_argument("--horizons", default="3,7,15,30")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--encoder", default="roberta-base", help="mo hinh HuggingFace cho HTML (bert-large-uncased-whole-word-masking nhu bai goc; 'hash' de chay thu)")
    ap.add_argument("--max_sents", type=int, default=120, help="so cau toi da moi van ban")
    ap.add_argument("--max_len", type=int, default=64, help="so token toi da moi cau (encoder)")
    ap.add_argument("--glove", default=None, help="file glove.6B.100d.txt (tuy chon, cho MRDM va Event)")
    ap.add_argument("--pkl", default=r"C:\Users\Dell\ACL2019\dataset_n3.pkl")
    ap.add_argument("--cache", default=str(BASE / "tools" / "cache"))
    ap.add_argument("--smoke", action="store_true", help="chay thu tren du lieu nho trong repo")
    ap.add_argument("--json", default=None, help="ghi ket qua tong hop ra file json")
    ap.add_argument("--log", default=None, help="ghi log ra file UTF-8 (nen dung thay cho >)")
    args = ap.parse_args()
    if args.log:
        sys.stdout = Tee(args.log)
    pathlib.Path(args.cache).mkdir(parents=True, exist_ok=True)

    corpus = SmokeCorpus() if args.smoke else RealCorpus(args.pkl)
    horizons = [h for h in map(int, args.horizons.split(",")) if h in corpus.horizons]
    seeds = list(range(args.seeds))
    shared, all_res = {}, {}
    print(f"thiet bi: {FM.DEV} | mo hinh: {args.models} | ky han: {horizons} | so seed: {len(seeds)}"
          + (" | CHAY THU (du lieu nho)" if args.smoke else ""))
    for name in args.models.split(","):
        factory = make_factory(name.strip(), args, shared)
        all_res[name.strip().upper()] = {}
        for n in horizons:
            task = corpus.task(n)
            if len(set(task["ytr"])) < 2:
                print(f"[{name}] {n} ngay: train chi co 1 lop, bo qua"); continue
            print("\n" + "=" * 70 + f"\n{name.upper()} | KY HAN {n} NGAY | train {len(task['tr'])} val {len(task['va'])} "
                  f"test {int(task['mask'].sum())}/{len(task['mask'])} | ti le tang train {task['ytr'].mean():.3f} test {task['yn'][task['mask']].mean():.3f}")
            R, correct = run_one(name.strip(), factory, task, seeds)
            report(name.upper(), n, R, correct, task)
            all_res[name.strip().upper()][n] = R
    rows = summary({k: v for k, v in all_res.items() if v})
    if args.json:
        json.dump({m: {str(h): {s: {k: [float(x) for x in v] for k, v in d.items()} for s, d in R.items()} for h, R in per.items()}
                   for m, per in all_res.items()}, open(args.json, "w"))


if __name__ == "__main__":
    main()