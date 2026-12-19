"""Text normalisers used by the method (frozen; do not change)."""
import re
import unicodedata

# ---------------------------------------------------------------- G6 "does C2 differ from FB2D" normaliser
_DIG = {"0": "صفر", "1": "واحد", "2": "اثنين", "3": "ثلاثة", "4": "أربعة", "5": "خمسة", "6": "ستة", "7": "سبعة", "8": "ثمانية", "9": "تسعة"}
_TENS = {2: "عشرين", 3: "ثلاثين", 4: "أربعين", 5: "خمسين", 6: "ستين", 7: "سبعين", 8: "ثمانين", 9: "تسعين"}
_TEEN = {10: "عشرة", 11: "احدعش", 12: "اثنعش", 13: "ثلاثطعش", 14: "أربعطعش", 15: "خمسطعش", 16: "ستطعش", 17: "سبعطعش", 18: "ثمنطعش", 19: "تسعطعش"}
_AR_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_DISFLUENCIES = {"امم", "ام", "اه", "ااه", "ممم", "هممم", "اا"}


def _n2w(n):
    if n < 10:
        return _DIG[str(n)]
    if n < 20:
        return _TEEN[n]
    if n < 100:
        return (_DIG[str(n % 10)] + " و" if n % 10 else "") + _TENS[n // 10]
    if n < 1000:
        h = n // 100
        base = "مية" if h == 1 else ("مئتين" if h == 2 else _DIG[str(h)] + " مية")
        return base + (" و" + _n2w(n % 100) if n % 100 else "")
    th = n // 1000
    base = "ألف" if th == 1 else ("ألفين" if th == 2 else _n2w(th) + " آلاف")
    return base + (" و" + _n2w(n % 1000) if n % 1000 else "")


def _num(m):
    s = m.group(0)
    whole, _, frac = s.partition(".")
    out = [_n2w(int(whole))] if len(whole) <= 5 else [" ".join(_DIG[c] for c in whole)]
    if frac:
        out += ["فاصلة"] + [_DIG[c] for c in frac]
    return " " + " ".join(out) + " "


def normalize(text):
    """Arabic evaluation normaliser: digits -> number words, diacritics/tatweel removed, letters unified, punctuation and disfluencies removed."""
    t = text.translate(_AR_INDIC)
    t = re.sub(r"\d+(?:\.\d+)?", _num, t)
    t = re.sub("[ً-ْٰـ]", "", t)
    t = re.sub("[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    t = t.lower()
    t = re.sub(r"[^\w\s]|_", " ", t)
    t = re.sub(r"ة(?=\s|$)", "ه", t)
    toks = [w for w in t.split() if w not in _DISFLUENCIES]
    return " ".join(toks)


# ---------------------------------------------------------------- word normaliser used for the guard's differing-word spans
_AR_DIACRITICS = re.compile(r"[ً-ْٰـ]")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def normalize_phase1(text):
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _AR_DIACRITICS.sub("", t)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ى", "ي").replace("ة", "ه")
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip()
