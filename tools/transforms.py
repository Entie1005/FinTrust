"""
Ham bien doi van ban (Negation, Symmetric) dung lai tu Code/generate_*.py, nhung chay duoc tren CHUOI van ban
(khong can file .npy) va cho phep BO cac luat Negation co van de.

  neg_text(text, rules)  : y het make_neg() cua tac gia nhung nhan danh sach luat `rules`
  sym_text(text)         : y het make_sym() cua tac gia
  RULES_ALL              : 97 luat goc (thu tu goc, luat nao khop truoc thang)
  RULES_CLEAN            : RULES_ALL tru cac luat trong BROKEN (danh sach cua tools/kiem_tra_luat_negation.py)

Kiem tra khop voi file cua tac gia:  python tools/transforms.py
"""
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_SRC = (ROOT / "Code/generate_neg_consis.py").read_text(encoding="utf-8")
_PAIRS = re.findall(r'(?:if|elif)\s+"\s*([^"]+?)\s*"\s+in sent:\s*\n\s*return sent\.replace\(\s*"\s*([^"]+?)\s*"\s*,\s*"\s*([^"]*?)\s*"', _SRC)
RULES_ALL = [(c, f, t) for c, f, t in _PAIRS]

# Luat gan nhu hong (danh gia cua nguoi viet bao cao, giong tools/kiem_tra_luat_negation.py)
BROKEN = {'with', 'within', 'sales', 'sale', 'buy', 'earnings', 'cost', 'margin', 'income', 'benefits', 'change',
          'opportunity', 'opportunities', 'no', 'like', 'full', 'add'}
RULES_CLEAN = [r for r in RULES_ALL if r[1] not in BROKEN]
RULES_A = RULES_CLEAN[0::2]      # nua luat de huan luyen tang cuong
RULES_B = RULES_CLEAN[1::2]      # nua luat con lai, chi dung de kiem tra khai quat


def replace_words(sent, rules):
    sent = sent.lower()
    for c, f, t in rules:
        if f" {c} " in sent:
            return sent.replace(f" {f} ", f" {t} ")
    return sent


def neg_text(text, rules=RULES_ALL):
    out = ""
    for j in text.replace("\n", ".\n").split("\n"):
        out += replace_words(j, rules) + " "
    return out.replace(". ", "\n")


def line_changed(line, rules=RULES_ALL):
    """True neu luat Negation thay tu trong dong nay (dung de dem dong bi thay)."""
    s = line.replace("\n", "") + "."
    return replace_words(s, rules) != s.lower()


def split_into_sub_sentences(t):
    return re.split(r'(?<=[,.] )', t)


def sym_text(text):
    out = ""
    for j in text.replace("\n", ".\n").split("\n"):
        parts = split_into_sub_sentences(j.lower())
        parts[-1] = parts[-1][:-1] + ","
        parts[-1] += " "
        for k in range(len(parts)):
            if k == len(parts) - 1:
                out += parts[-k - 1][:-2]
                out += ". "
            else:
                out += parts[-k - 1]
    return out.replace(". ", "\n")


def add_text(text, partner, max_lines=512):
    """Additive kieu tac gia: ghep hai van ban CUNG nhan (cat o max_lines dong)."""
    a = [l for l in str(text).split("\n") if l.strip()]
    b = [l for l in str(partner).split("\n") if l.strip()]
    return "\n".join((a + b)[:max_lines])


if __name__ == "__main__":
    print(f"So luat: goc {len(RULES_ALL)}, sach {len(RULES_CLEAN)} (bo {len(RULES_ALL) - len(RULES_CLEAN)})")
    orig = np.load(ROOT / "Data/earnings_call_3days.npy", allow_pickle=True)
    for nm, fn in (("neg", lambda t: neg_text(t, RULES_ALL)), ("sym", sym_text)):
        ref = np.load(ROOT / f"Data/{nm}_earnings_call_3days.npy", allow_pickle=True)
        ok = sum(fn(str(o[3])) == str(r[3]) for o, r in zip(orig, ref))
        print(f"{nm}: khop tac gia {ok}/{len(orig)} van ban")
    tot = ch_a = ch_c = 0
    for o in orig:
        for l in str(o[3]).split("\n"):
            tot += 1; ch_a += line_changed(l, RULES_ALL); ch_c += line_changed(l, RULES_CLEAN)
    print(f"Dong bi thay: bo 97 luat {ch_a}/{tot} ({ch_a / tot:.1%}) | bo luat sach {ch_c}/{tot} ({ch_c / tot:.1%})")
