# -*- coding: utf-8 -*-
"""Gop log 4 mo hinh (XGB, HTML, MDRM, Event) thanh bang so sanh, tuong quan Consis-ACC va hinh.
Chay: python tong_hop_4_mo_hinh.py   (doc logs/models_*_out.txt, ghi ket_qua_4_mo_hinh.json va hinh *.png)
"""
import re, json, pathlib
import numpy as np

HERE = pathlib.Path(__file__).parent
MODELS = ["XGB", "HTML", "MDRM", "EVENT"]
HZ = [3, 7, 15, 30]
SETS = ["orig", "add", "neg", "sym", "tra"]

# Gia tri bai bao (Bang 5 phu luc: ACC, MCC trung binh 4 ky han; Bang 4: Consis theo ky han 3/7/15/30)
PAPER_ACC = {"HTML": (.546, .521), "MDRM": (.555, .504), "EVENT": (.542, .512), "XGB": (.515, .507)}
PAPER_MCC = {"HTML": (.078, .040), "MDRM": (.059, .017), "EVENT": (.122, .006), "XGB": (.018, -.004)}
PAPER_CONSIS = {  # [Add, Neg, Sym, Tra] theo ky han 3,7,15,30
    "EVENT": {"add": [.903, .947, .664, .805], "neg": [.106, .035, .044, .018],
              "sym": [.947, .982, .929, .973], "tra": [.965, .991, .938, .973]},
    "HTML": {"add": [.894, .655, .876, .743], "neg": [.115, .212, .177, .009],
             "sym": [.894, .796, .841, .991], "tra": [.894, .850, .858, .991]},
    "MDRM": {"add": [.664, .894, .301, .735], "neg": [.248, .062, .053, .053],
             "sym": [.655, .894, .805, .885], "tra": [.823, .973, .938, .929]},
    "XGB": {"add": [.522, .487, .496, .504], "neg": [.071, .133, .124, .354],
            "sym": [1.0, .973, .973, .991], "tra": [.673, .788, .779, .761]},
}


def parse(path):
    txt = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    out = {}
    # tach theo khoi ky han
    for blk in re.split(r"\n={20,}\n(?=[A-Z]+ \| KY HAN)", txt):   # moi khoi = cac dong seed + bang tom tat cua mot ky han
        m = re.search(r"\[([A-Z]+)\] ky han (\d+) ngay", blk)
        if not m:
            continue
        h = int(m.group(2))
        d = {}
        for s in SETS:
            r = re.search(rf"^{s}\s+(-?[\d.]+)\+-(-?[\d.]+)\s+(-?[\d.]+)\+-(-?[\d.]+)\s+(-?[\d.]+)\+-(-?[\d.]+)(?:\s+(-?[\d.]+)\+-(-?[\d.]+))?",
                          blk, re.M)
            d[s] = {"acc": float(r.group(1)), "acc_sd": float(r.group(2)), "f1": float(r.group(3)),
                    "mcc": float(r.group(5)), "mcc_sd": float(r.group(6))}
            if r.group(7) is not None:
                d[s]["consis"] = float(r.group(7)); d[s]["consis_sd"] = float(r.group(8))
        g = re.search(r"ACC orig ([\d.]+) \(tot nhat trong cac seed ([\d.]+)\) \| doan lop da so ([\d.]+) \| hieu ([+-][\d.]+)", blk)
        d["best_seed_acc"] = float(g.group(2)); d["majority"] = float(g.group(3)); d["gap"] = float(g.group(4))
        d["consis_tb"] = float(re.search(r"Consis trung binh 4 phep: ([\d.]+)", blk).group(1))
        d["seeds"] = [(float(a), float(b)) for a, b in re.findall(r"seed \d+: ACC orig ([\d.]+) \| Consis TB [\d.]+ \| ty le doan 'tang' ([\d.]+)", blk)]
        t = re.search(r"Giao dich: Buy-all (-?[\d.]+)/(-?[\d.]+) \| orig (-?[\d.]+)/(-?[\d.]+) \| add (-?[\d.]+)/(-?[\d.]+) \| neg (-?[\d.]+)/(-?[\d.]+) \| sym (-?[\d.]+)/(-?[\d.]+) \| tra (-?[\d.]+)/(-?[\d.]+)", blk)
        v = [float(x) for x in t.groups()]
        d["trade"] = {k: (v[2 * i], v[2 * i + 1]) for i, k in enumerate(["buyall", "orig", "add", "neg", "sym", "tra"])}
        out[h] = d
    return out


def main():
    R = {}
    for m in MODELS:
        R[m] = parse(HERE / "logs" / f"models_{m.lower()}_out.txt")
        assert sorted(R[m]) == HZ, (m, sorted(R[m]))
    # ---- tong hop 4 ky han
    S = {}
    for m in MODELS:
        r = R[m]
        mean = lambda f: float(np.mean([f(r[h]) for h in HZ]))
        S[m] = {
            "acc": mean(lambda x: x["orig"]["acc"]),
            "acc_ft": mean(lambda x: np.mean([x[s]["acc"] for s in SETS[1:]])),
            "f1": mean(lambda x: x["orig"]["f1"]),
            "f1_ft": mean(lambda x: np.mean([x[s]["f1"] for s in SETS[1:]])),
            "mcc": mean(lambda x: x["orig"]["mcc"]),
            "mcc_ft": mean(lambda x: np.mean([x[s]["mcc"] for s in SETS[1:]])),
            "majority": mean(lambda x: x["majority"]),
            "best_acc": mean(lambda x: x["best_seed_acc"]),
            "consis": {s: mean(lambda x, s=s: x[s]["consis"]) for s in SETS[1:]},
            "consis_tb": mean(lambda x: x["consis_tb"]),
            "n_above_majority": int(sum(r[h]["gap"] > 0 for h in HZ)),
        }
        T = re.search(rf"^{m}\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+\|\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)",
                      (HERE / "logs" / f"models_{m.lower()}_out.txt").read_text(encoding="utf-8"), re.M)
        v = [float(x) for x in T.groups()]
        S[m].update({"acc": v[0], "acc_ft": v[1], "f1": v[2], "f1_ft": v[3], "mcc": v[4], "mcc_ft": v[5],
                     "consis": {"add": v[6], "neg": v[7], "sym": v[8], "tra": v[9]}, "consis_tb": v[10]})
        S[m]["paper_consis"] = {s: float(np.mean(PAPER_CONSIS[m][s])) for s in SETS[1:]}
        S[m]["paper_consis_tb"] = float(np.mean([np.mean(PAPER_CONSIS[m][s]) for s in SETS[1:]]))
    # ---- tuong quan Consis TB - ACC (16 cap mo hinh x ky han)
    xs, ys, xm, ym = [], [], [], []
    for m in MODELS:
        for h in HZ:
            xs.append(R[m][h]["consis_tb"]); ys.append(R[m][h]["orig"]["acc"])
    for m in MODELS:
        xm.append(S[m]["consis_tb"]); ym.append(S[m]["acc"])
    corr16 = float(np.corrcoef(xs, ys)[0, 1]); corr4 = float(np.corrcoef(xm, ym)[0, 1])
    # ---- tuong quan voi Consis bai bao (Spearman-free, don gian)
    ours = [S[m]["consis"][s] for m in MODELS for s in SETS[1:]]
    pap = [S[m]["paper_consis"][s] for m in MODELS for s in SETS[1:]]
    corr_paper = float(np.corrcoef(ours, pap)[0, 1])
    S["_corr"] = {"consis_acc_16": corr16, "consis_acc_4": corr4, "ours_vs_paper_consis": corr_paper}
    json.dump({"per_horizon": R, "summary": S}, open(HERE / "ket_qua_4_mo_hinh.json", "w"), indent=1)

    # ---- in bang
    print("Mo hinh  ACC  +FT  | paper ACC +FT | MCC +FT | paper MCC +FT | majority | #ky han > majority")
    for m in MODELS:
        s = S[m]
        print(f"{m:6s} {s['acc']:.3f} {s['acc_ft']:.3f} | {PAPER_ACC[m][0]:.3f} {PAPER_ACC[m][1]:.3f} | {s['mcc']:.3f} {s['mcc_ft']:.3f} | "
              f"{PAPER_MCC[m][0]:.3f} {PAPER_MCC[m][1]:.3f} | {s['majority']:.3f} | {s['n_above_majority']}/4")
    print("\nConsis Add/Neg/Sym/Tra (ta | bai bao) va TB")
    for m in MODELS:
        s = S[m]
        print(m, " ".join(f"{k}:{s['consis'][k]:.3f}|{s['paper_consis'][k]:.3f}" for k in SETS[1:]),
              f"TB:{s['consis_tb']:.3f}|{s['paper_consis_tb']:.3f}")
    print("\nTuong quan Consis TB - ACC: 16 cap", round(corr16, 3), "| 4 mo hinh", round(corr4, 3), "| bai bao 0.314")
    print("Tuong quan Consis cua ta voi bai bao (16 so):", round(corr_paper, 3))

    # ---- hinh
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = {"XGB": "#7a7a7a", "HTML": "#1f77b4", "MDRM": "#d98c00", "EVENT": "#2a9d4f"}
        # H1: Consis theo phep, ta vs bai bao
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        w = 0.2
        for j, (title, key) in enumerate([("Báo cáo (tự cài đặt, TB 10 seed)", "consis"), ("Bài báo FinTrust (Bảng 4, TB 4 kỳ hạn)", "paper_consis")]):
            for i, m in enumerate(MODELS):
                ax[j].bar(np.arange(4) + (i - 1.5) * w, [S[m][key][s] for s in SETS[1:]], w, label=m, color=cols[m])
            ax[j].set_xticks(range(4)); ax[j].set_xticklabels(["Add", "Neg", "Sym", "Tra"]); ax[j].set_title(title, fontsize=10)
            ax[j].grid(axis="y", alpha=.3)
        ax[0].set_ylabel("Consis"); ax[0].set_ylim(0, 1.2); ax[0].legend(ncol=4, fontsize=8, loc="upper center")
        plt.tight_layout(); plt.savefig(HERE / "hinh_consis_4_mo_hinh.png", dpi=200); plt.close()
        # H2: ACC orig va +FT so voi majority
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        x = np.arange(4)
        ax.bar(x - 0.27, [S[m]["acc"] for m in MODELS], 0.27, label="ACC gốc", color="#1f77b4")
        ax.bar(x, [S[m]["acc_ft"] for m in MODELS], 0.27, label="ACC +FinTrust", color="#d98c00")
        ax.bar(x + 0.27, [S[m]["majority"] for m in MODELS], 0.27, label="Lớp đa số", color="#bbbbbb")
        ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylim(0.4, 0.65); ax.set_ylabel("Accuracy (TB 4 kỳ hạn)")
        ax.legend(fontsize=8, ncol=3); ax.grid(axis="y", alpha=.3)
        plt.tight_layout(); plt.savefig(HERE / "hinh_acc_4_mo_hinh.png", dpi=200); plt.close()
        # H3: Consis TB vs ACC
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for m in MODELS:
            ax.scatter([R[m][h]["consis_tb"] for h in HZ], [R[m][h]["orig"]["acc"] for h in HZ], c=cols[m], label=m, s=28)
        ax.set_xlabel("Consis trung bình 4 phép"); ax.set_ylabel("ACC (bộ gốc)")
        ax.set_title(f"Tương quan Pearson = {corr16:.2f} (16 điểm)", fontsize=10); ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(HERE / "hinh_consis_vs_acc.png", dpi=200); plt.close()
    except Exception as e:  # khong co matplotlib thi bo qua hinh
        print("Khong ve duoc hinh:", e)


if __name__ == "__main__":
    main()
