"""
Chuan bi bo NASDAQ (Kaggle "Earnings Call Transcripts - NASDAQ 2016-2020") thanh du lieu co nhan gia, dung nhu bo cua bai bao:
  - doc moi file Transcripts\\<TICKER>\\YYYY-Mon-DD-TICKER.txt, bo tieu de dien gia / dong ke / khoi phap ly, tach thanh CAU
    (dung lai extract_sentences cua extension/negation_on_transcript.py), moi dong mot cau, bo dau '.' cuoi cau (giong du lieu tac gia)
  - tai gia dong cua (yfinance) cua cac ma, gan nhan tang/giam sau 3, 7, 15, 30 ngay LICH theo dung quy tac cua RealCorpus.pair
    (gia o ngay giao dich dau tien >= ngay goi, so voi gia o ngay giao dich dau tien >= ngay goi + n ngay)
  - ghi tools\\nasdaq_docs.pkl (nho, gui lai duoc) + in thong ke

Chay (trong venv, tu thu muc goc repo):
  pip install yfinance
  python tools\\nasdaq_prepare.py --root "C:\\Users\\Dell\\Downloads\\archive (2)\\Transcripts" --log tools\\nasdaq_prepare_out.txt
"""
import argparse, importlib.util, pathlib, pickle, re, sys
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_models as RM

HORIZONS = (3, 7, 15, 30)
MON = {m: i for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}


def load_extract():
    spec = importlib.util.spec_from_file_location("nt", ROOT / "extension" / "negation_on_transcript.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.extract_sentences


def parse_name(p):
    m = re.fullmatch(r"(\d{4})-([A-Za-z]{3})-(\d{1,2})-([A-Za-z0-9.\-]+)\.txt", p.name)
    if not m:
        return None
    return pd.Timestamp(int(m[1]), MON[m[2].title()], int(m[3])), m[4].upper()


def get_prices(tickers, lo, hi, cache):
    if cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(tickers) <= set(df.columns):
            return df
    import yfinance as yf
    cols = {}
    for t in tickers:
        h = yf.Ticker(t).history(start=str(lo.date()), end=str(hi.date()), auto_adjust=False)
        if h is None or h.empty:
            print(f"  CANH BAO: Yahoo khong tra gia cho {t}")
            continue
        s = h["Close"].copy(); s.index = pd.to_datetime(s.index).tz_localize(None).normalize(); cols[t] = s
    df = pd.DataFrame(cols).sort_index(); df.to_csv(cache); return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thu muc Transcripts (chua cac thu muc ma co phieu)")
    ap.add_argument("--out", default=str(HERE / "nasdaq_docs.pkl"))
    ap.add_argument("--prices_cache", default=str(HERE / "nasdaq_prices.csv"))
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    if a.log:
        sys.stdout = RM.Tee(a.log)
    extract = load_extract()
    files = sorted(pathlib.Path(a.root).rglob("*.txt"))
    docs = []
    for p in files:
        pn = parse_name(p)
        if pn is None:
            print("  bo qua (ten file la):", p.name); continue
        date, tk = pn
        sents = extract(p.read_text(encoding="utf-8", errors="replace"))
        sents = [s.rstrip().rstrip(".").strip() for s in sents]
        sents = [s for s in sents if len(s.split()) >= 2]
        docs.append(dict(ticker=tk, date=date, text="\n".join(sents), n_lines=len(sents)))
    print(f"Doc {len(docs)} transcript tu {len(files)} file; {len({d['ticker'] for d in docs})} ma; "
          f"{min(d['date'] for d in docs).date()} den {max(d['date'] for d in docs).date()}; "
          f"so dong/van ban TB {np.mean([d['n_lines'] for d in docs]):.0f}")
    tickers = sorted({d["ticker"] for d in docs})
    lo, hi = min(d["date"] for d in docs) - pd.Timedelta(days=10), max(d["date"] for d in docs) + pd.Timedelta(days=60)
    px = get_prices(tickers, lo, hi, pathlib.Path(a.prices_cache))
    print(f"Gia: {px.shape[1]} ma, {px.index.min().date()} den {px.index.max().date()}")
    for d in docs:
        d["y"], d["ret"] = {}, {}
        s = px[d["ticker"]].dropna() if d["ticker"] in px.columns else pd.Series(dtype=float)
        for n in HORIZONS:
            if s.empty:
                continue
            pos = s.index.searchsorted(d["date"]); tp = s.index.searchsorted(d["date"] + pd.Timedelta(days=n))
            if pos == 0 or pos >= len(s) or tp >= len(s):
                continue
            d["y"][n] = int(s.iloc[tp] > s.iloc[pos]); d["ret"][n] = float(s.iloc[tp] / s.iloc[pos] - 1.0)
    print(f"\n{'ky han':<8}{'co nhan':>9}{'ti le tang':>12}{'lop da so':>11}")
    for n in HORIZONS:
        ys = [d["y"][n] for d in docs if n in d["y"]]
        if ys:
            u = float(np.mean(ys)); print(f"{n:<8}{len(ys):>9}{u:>12.3f}{max(u, 1 - u):>11.3f}")
    print("\nSo van ban theo ma (co nhan 3 ngay / tong):")
    for t in tickers:
        dd = [d for d in docs if d["ticker"] == t]
        print(f"  {t:<6}{sum(3 in d['y'] for d in dd):>3}/{len(dd)}")
    pickle.dump(docs, open(a.out, "wb"))
    print(f"\nDa ghi {a.out}  ({pathlib.Path(a.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
