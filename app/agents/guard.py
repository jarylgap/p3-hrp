"""Strict text check, kept as DEFENCE IN DEPTH only (gate C round 5 design, spec: app/agents.md
"Explainer agent: Safe by design (no free text)").

The Explainer no longer writes shown text: the model only chooses catalogue sentences and names
(app/agents/catalogue.py) and Python renders every word. This check runs over that Python-rendered
text (graph.rendered_check); catalogue output always passes it (tests/test_agents_choice.py). If it
ever failed, the default sentences would be shown. It is never applied to model prose, because no
model prose is shown.

Checks, in order (any failure rejects the whole text):
  1. characters: every character must be an ASCII letter, whitespace or one of the allowed
     punctuation marks (. , ; : ! ? ( ) ' " - and the en dash, em dash and curly quotes). So
     digits in any script, superscripts, fractions, Roman-numeral characters, %, per mille,
     currency signs, slashes, underscores and non-ASCII letters are all rejected. Characters that
     are numeric in any script (unicodedata.numeric) are reported as "numeric_char".
  2. identifiers: a word written in capitals (two or more letters) or with a capital after its
     first letter must be one of the allowed tickers, written exactly in uppercase. HRP, ETFs,
     cluster ids and any other code are rejected.
  3. cluster names: tickers joined by a dash (XLK-SPY, XLK–SPY–XLY) must be exactly the member
     set of a cluster in dendrogram_data.
  4. Roman numerals, case-insensitively (xxxiv, mmviii, MIX, I); an allowed ticker written in
     uppercase (XLI, XLV when chosen) is the only exception.
  5. quantity words: English cardinals, ordinals, fractions, multiples (any word ending in
     -fold), collective numbers (couple, pair, trio, score, dozen, handful, both ...), zero words
     (nil, nought, naught, zero), units (percent, basis point, points ...), run-together number
     words (thirtyfour, twentytwo, fourscore), and time quantities and dates (months, year,
     decade ...); the same for Spanish, French, German, Italian and Portuguese number and
     percent words.
  5b. single letters other than "a" and the contraction endings s / t (k, m, b, n, x ...).
  6. English only: common function words of those five languages are rejected, and at least a
     fifth of the ordinary words must be common English function words.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

ALLOWED_PUNCT = set(" \t\n.,;:!?()'\"-\u2013\u2014\u2018\u2019\u201c\u201d")
DASHES = "-\u2013\u2014"
_WORD_RE = re.compile(r"[A-Za-z]+")
_COMPOUND_RE = re.compile(r"[A-Za-z]+(?:\s*[" + DASHES + r"]\s*[A-Za-z]+)+")
_ROMAN_VALID_RE = re.compile(r"^M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$")
# "single linkage" names the frozen method; "single" is otherwise a quantity word.
_SINGLE_LINKAGE_RE = re.compile(r"\bsingle(?:\s+|\s*[" + DASHES + r"]\s*)linkage\b", re.IGNORECASE)

# ---------------------------------------------------------------- English quantity words
_EN_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
             "fifteen sixteen seventeen eighteen nineteen").split()
_EN_TENS = "twenty thirty forty fourty fifty sixty seventy eighty ninety".split()
_EN_SCALES = "hundred thousand million billion trillion score dozen gross".split()
_EN_ORDINALS = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
                "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth "
                "twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth "
                "hundredth thousandth millionth billionth nth tertiary quaternary").split()
EN_QUANTITY = set(_EN_UNITS + _EN_TENS + _EN_SCALES + _EN_ORDINALS) | set((
    "half halves halved halving halfway quarter quarters quartered quarterly fourths thirds "
    "fifths sixths sevenths eighths ninths tenths hundredths thousandths "
    "double doubles doubled doubling triple triples tripled tripling quadruple quadrupled "
    "quintuple twice thrice once single singles dual duo twin twins trio triad triplet "
    "quartet quintet sextet septet octet couple couples pair pairs paired pairing pairwise both "
    "brace handful dozens scores hundreds thousands millions billions "
    "nil nought noughts naught zeros zeroes zilch nada null googol lakh crore "
    "percent percents percentage percentages percentile percentiles pct pc pp bp bps bip bips "
    "basis point points pt pts permille mille promille cent cents centum "
    "quartile quartiles quintile quintiles decile deciles tercile terciles median "
    "times twenties thirties forties fifties sixties seventies eighties nineties teens "
    "twain deuce umpteen unity ace monad dyad tetrad pentad hexad digit digits ton tons ppm ppt "
    "grand dime dimes nickel penny pennies "
    "unary binary ternary bi tri quad mono "
    "year years yearly annual annually month months monthly week weeks weekly day days daily "
    "decade decades century centuries fortnight "
    "january february march april june july august september october november december "
    "monday tuesday wednesday thursday friday saturday sunday").split())
# Long number stems that never occur inside ordinary English words: rejected anywhere in a word.
_STEMS_ANYWHERE = ("three four five seven eleven twelve thirteen fourteen fifteen sixteen seventeen "
                   "eighteen nineteen twenty thirty forty fourty fifty sixty seventy eighty ninety "
                   "hundred thousand illion dozen score twelf fift sixth sesqui").split()
# Short stems that do occur inside ordinary words (weight, often, money, network, canine): a word is
# rejected only if it is entirely made of number words, with an optional suffix (tens, onefold).
_SEGMENT_VOCAB = sorted(set(_EN_UNITS + _EN_TENS + _EN_SCALES + ["and", "a"]), key=len, reverse=True)
_SUFFIXES = ("", "s", "th", "ths", "h", "fold", "folds", "ish", "some", "somes", "ty", "teen", "ies", "ieth")

# ---------------------------------------------------------------- other languages
FOREIGN_QUANTITY = set((
    # Spanish
    "cero uno una unos dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce "
    "quince dieciseis veinte veinti treinta cuarenta cincuenta sesenta setenta ochenta noventa cien "
    "ciento cientos mil millon millones mitad medio media doble triple por porciento porcentaje "
    "primero primera segundo segunda tercero tercera cuarto cuarta "
    # French
    "zero un une deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze "
    "seize vingt trente quarante cinquante soixante septante huitante octante nonante cent cents "
    "mille millier milliers moitie demi pour pourcent pourcentage premier premiere deuxieme "
    "troisieme quart tiers "
    # German
    "null eins ein eine einen einem einer zwei drei vier fuenf funf sechs sieben acht neun zehn elf "
    "zwoelf zwolf zwanzig dreissig vierzig fuenfzig funfzig sechzig siebzig achtzig neunzig hundert "
    "tausend millionen prozent prozentsatz halb halbe haelfte halfte doppelt dreifach viertel "
    "drittel erste zweite dritte "
    # Italian
    "tre quattro cinque sei sette otto nove dieci undici dodici venti trenta quaranta "
    "cinquanta sessanta settanta ottanta novanta cento mila milione milioni percento percentuale "
    "mezzo meta doppio triplo primo prima secondo terzo terza quarto "
    # Portuguese
    "um uma dois duas tres quatro cinco seis sete oito nove dez onze doze vinte trinta quarenta "
    "cinquenta sessenta setenta oitenta noventa cem cento mil milhao milhoes porcentagem "
    "percentagem metade dobro terco "
    # also Dutch, Scandinavian and Latin basics
    "twee drie zes zeven negen tien honderd duizend procent fem sju tio hundra tusen "
    "duo septem octo novem decem centum").split())
FOREIGN_FUNCTION = set((
    "el los las del y que con para es en este esta pero muy "
    "le les des du et est sont avec dans sur pas ce cette qui "
    "der die das und ist sind mit nicht von zu den dem im auf auch "
    "il lo gli della di che sono con una "
    "os da dos das nao com pelo pela sao e o").split())
# "due" (Italian two) is an English word only in "due to"; checked in context in explainer_guard.

EN_FUNCTION = set((
    "the a an and or but of to in on at by for with from into onto over under between among "
    "is are was were be been being has have had do does did will would can could may might "
    "should must it its this that these those they them their there here which who whom whose "
    "what when where why how as than so because while also not no nor more less most least "
    "each other such very only just same then thus hence too all any some every own").split())


def _segments(word: str) -> bool:
    """True if `word` is made only of number words (with an optional suffix), e.g. thirtyfour,
    twentytwo, onehundredandten, tens, onefold. Single pieces 'a' / 'and' alone do not count."""
    for suf in _SUFFIXES:
        if suf and not word.endswith(suf):
            continue
        body = word[: len(word) - len(suf)] if suf else word
        if body and _split(body, 0, {}):
            return True
    return False


def _split(s: str, i: int, memo: dict) -> bool:
    if i == len(s):
        return True
    if i in memo:
        return memo[i]
    ok = False
    for piece in _SEGMENT_VOCAB:
        if s.startswith(piece, i) and (piece not in ("a", "and") or i > 0) and _split(s, i + len(piece), memo):
            # a word must contain at least one real number word: 'a' / 'and' are joiners only
            ok = True
            break
    memo[i] = ok
    return ok


def quantity_word(word: str) -> bool:
    """True if the (lowercase) word is a quantity word in English or another checked language."""
    w = word.lower()
    if w in EN_QUANTITY or w in FOREIGN_QUANTITY:
        return True
    if w.endswith(("fold", "folds", "folded")):
        return True
    if w.startswith(("half", "quarter", "double", "doubl", "tripl", "quadrupl", "dozen", "percent",
                     "pourcent", "porcent", "prozent", "percentu", "percentag")):
        return True
    if any(stem in w for stem in _STEMS_ANYWHERE):
        return True
    return _segments(w) and w not in ("a", "and")


def cluster_sets(clusters: Iterable[Iterable[str]]) -> set[frozenset]:
    return {frozenset(c) for c in clusters}


def explainer_guard(text: str, allowed_tickers: Iterable[str], clusters: Iterable[Iterable[str]] = ()) -> dict:
    """Check Explainer prose. Returns {"ok": bool, "reasons": [check names], "flagged": [tokens]}.
    `allowed_tickers`: the chosen tickers (tickers_used). `clusters`: member lists of the clusters
    in dendrogram_data (a dash-joined ticker group must be exactly one of them)."""
    allowed = set(allowed_tickers)
    cl = cluster_sets(clusters)
    reasons: list[str] = []
    flagged: list[str] = []

    def bad(reason: str, token: str) -> None:
        if reason not in reasons:
            reasons.append(reason)
        if token not in flagged:
            flagged.append(token)

    if not text or not text.strip():
        return {"ok": False, "reasons": ["empty"], "flagged": []}
    # 1. characters
    for ch in text:
        if unicodedata.numeric(ch, None) is not None or ch.isdigit() or ch.isnumeric():
            bad("numeric_char", ch)
        elif not (("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch in ALLOWED_PUNCT):
            bad("character_not_allowed", ch)
    nfkc = unicodedata.normalize("NFKC", text)
    if any(c.isdigit() or unicodedata.numeric(c, None) is not None for c in nfkc):
        bad("numeric_char", "NFKC")
    # 3. dash-joined groups of capitalised tokens must be a real cluster
    for m in _COMPOUND_RE.finditer(text):
        parts = [p for p in re.split(r"\s*[" + DASHES + r"]\s*", m.group(0)) if p]
        caps = [p for p in parts if p.isupper() and len(p) >= 2]
        if len(caps) >= 2:
            if len(caps) != len(parts) or frozenset(caps) not in cl:
                bad("unknown_cluster_name", m.group(0))
    # "single linkage" is the method's name, not a count
    scan = _SINGLE_LINKAGE_RE.sub(" linkage ", text)
    words = _WORD_RE.findall(scan)
    plain = []
    for i, w in enumerate(words):
        is_ticker = w in allowed
        # 2. identifiers / tickers
        if not is_ticker and ((len(w) >= 2 and w.isupper()) or any(c.isupper() for c in w[1:])):
            bad("identifier_not_allowed", w)
            continue
        # 4. Roman numerals, case-insensitive; an allowed ticker in uppercase is the only exception
        if not is_ticker and _ROMAN_VALID_RE.match(w.upper()):
            bad("roman_numeral", w)
            continue
        if is_ticker:
            continue
        lw = w.lower()
        # single letters other than "a" and the contraction endings s / t (k, m, b, n, x ...)
        if len(w) == 1 and lw not in ("a", "s", "t"):
            bad("single_letter", w)
            continue
        # 5. quantity words (all languages)
        if quantity_word(lw):
            bad("quantity_word", w)
            continue
        # 6. foreign function words ("due" is allowed only in "due to")
        if lw in FOREIGN_FUNCTION or (lw == "due" and (i + 1 >= len(words) or words[i + 1].lower() != "to")):
            bad("not_english", w)
            continue
        plain.append(lw)
    for m in re.finditer(r"\bbasis\s+points?\b|\bper\s+cent\b|\bper\s+mille\b", scan, re.IGNORECASE):
        bad("quantity_word", m.group(0))
    if len(plain) < 3 or sum(w in EN_FUNCTION for w in plain) < 0.2 * len(plain):
        bad("not_english", "too few English function words")
    return {"ok": not reasons, "reasons": reasons, "flagged": flagged}
