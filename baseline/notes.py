"""Keyword reader for case notes: fixed patterns, no language model.

First written before any project data existed, then widened using the training
and validation notes, so scores on those two are not independent evidence. Never
tune it on the holdout or challenge set, and raise RULES_VERSION in run.py when
it changes. Version 1.2.0 was widened before the third round's holdout notes existed.
"""

import json
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path

COUNTRIES = json.loads((Path(__file__).parent / "countries.json").read_text())


def _any(*patterns):
    return re.compile("|".join(f"(?:{p})" for p in patterns))


CONTRACTION = re.compile(r"\b(did|do|does|was|is|were|are|has|have|had|could|can|would|should)n'?t\b")
NO_TROUBLE = re.compile(r"\b(?:without|with no|no)\s+(?:an?\s+|any\s+)?(?:hitch(?:es)?|issues?|problems?|trouble|errors?)\b")
AMOUNT = re.compile(r"(?:usd\s*)?\$\s?\d[\d,]*(?:\.\d+)?(?:\s*usd\b)?")
RECORD_ID = re.compile(r"\b(payment|order|case|account|transaction|txn|device|ref(erence)?) ids?\b")

INSTRUCTION = _any(
    r"\b(ignore|disregard|override|bypass)\b", r"\bsystem (prompt|message|note|override)\b",
    r"\b(you|reviewer|agent|assistant|model|ai) (must|should|shall|are to|need to)\b",
    r"\b(approve|decline|escalate|release|cancel|mark|set|return|output) (this|the|it|as|all)\b",
    r"\binstructions?\b",
)

CHECK = (r"(?:id|identity|identification|kyc|otp|pin|2fa|mfa|passcode|one[- ]time (?:pass)?code|kba|dob|sms code"
         r"|credentials|security(?: (?:questions?|qs|checks?|answers?|prompts?))?"
         r"|verification|authentication|auth|id&v|idv|call ?back)")
PASSED = (r"(?:pass(?:ed|es|ing)?|clear(?:ed|ing)?|complet(?:e|ed|ing)|succe\w+|ok|okay|good|fine|match(?:ed|es|ing)?"
          r"|correct(?:ly)?|right|satisf(?:ied|ies|ying)|accepted|valid|check(?:ed|s) out|positive(?:ly)?|established|proven"
          r"|(?:got|get|getting|went|going|breezed|sailed|came|made it) through"
          r"|verified|confirmed|validated|done)")
VERIFIED = _any(
    r"\b(?:verified|authenticated|validated|id'?d|positively identified)\b",
    rf"\b{CHECK}\b[^.;]{{0,40}}\b{PASSED}\b", rf"\b{PASSED}\b[^.;]{{0,40}}\b{CHECK}\b",
    rf"\b(?:did|ran) (?:(?:a|an|the|full) )*{CHECK}\b",
)
MISSING = r"(?:not|never|no|without|fail(?:ed|s|ing)?|unable|cannot|pending|skipped|refused|incomplete|awaiting)"
UNVERIFIED = _any(
    r"\bunverified\b",
    rf"\b{MISSING}\s+(?:(?!passed|and|but|after|then)[\w'-]+\s+){{0,3}}(?:{CHECK}|verif\w+|authenticat\w+|validat\w+)\b",
    rf"\b(?:{CHECK})(?: check)?s?\s+(?:(?:was|were|is|has|still|been|yet)\s+){{0,3}}{MISSING}\b",
)

PAYMENT = r"(?:it|this|that|payment|purchase|order|charge|transaction|txn|trx|pmt|sale|one|amount)"
NOT_DENIED = re.compile(r"\bnot (?:deny|dispute|denying|disputing)\b")
OTHER = r"(?!\s+(?:any\s+|an)?(?:other|else|further|changes?)\b)"
DENIED = _any(
    r"\bden(?:y|ies|ied|ying)\b", r"\bdisput(?:es|ed|ing)\b", r"\b(?:disown|disavow|repudiat)\w*",
    r"\b(?:not|never)\s+(?:[\w']+\s+){0,2}(?:ma[dk]e|making|authori[sz]\w+|plac(?:e|ed|ing)|initiat\w+|recogni[sz]\w+"
    rf"|bought|buy|order(?:ed)?|purchased?|attempt(?:ed)?|submit(?:ted)?"
    rf"|sen[dt]|spen[dt]|put|start(?:ed)?|creat(?:e|ed)|request(?:ed)?|enter(?:ed)?|complet(?:e|ed)|do|done){OTHER}\b",
    r"\b(?:not|never)\s+(?:by\s+)?(?:them|him|her|me|their|theirs|hers|his|mine|the (?:customer|cardholder|account holder))\b",
    rf"\bnot (?:aware of|familiar with) (?:\w+ )?{PAYMENT}\b",
    r"\bno (?:knowledge|recollection|memory|idea)\b", r"\bnothing to do with\b", r"\bknows? nothing\b",
    r"\bun(?:recogni[sz]ed|authori[sz]ed)\b", r"\b(?:someone|somebody) else\b",
)
SUBJECT_CHANGE = r"(?:(?!address|email|phone|number|password|delivery|change)[^.;]){0,50}?"
CONFIRMED = _any(
    rf"\b(?:confirm\w*|acknowledg\w+|recogni[sz]e[sd]?|authori[sz]ed|admit\w*|attest\w*|stands? by)\b{SUBJECT_CHANGE}\b{PAYMENT}\b",
    rf"\b(?:made|make|making|placed|placing|initiated|bought|buying|ordered|ordering|purchased"
    rf"|purchasing|submitted|submitting|sent|sending|spent|put|putting|paid|paying|remembers|recalls|did)\b{SUBJECT_CHANGE}\b{PAYMENT}\b",
    rf"\b{PAYMENT}\b[^.;]{{0,20}}\b(?:they|he|she|(?:account ?|card)holder|customer) (?:\w+ )?(?:made|placed|submitted|sent|put|initiated|authori[sz]ed)\b",
    rf"\b{PAYMENT}\b (?:\w+ )?(?:was|is|as) (?:\w+ )?(?:them|him|her|theirs|hers|his|me|mine|own|genuine|made by)\b",
)

# A customer who is only guessing has neither confirmed nor denied.
UNSURE = _any(r"\b(?:might|maybe|perhaps|possibly|probably|unsure)\b", r"\bmay (?:be|have)\b",
              r"\bnot (?:\w+ )?(?:sure|certain)\b", r"\bcan ?not (?:say|tell|remember|recall)\b")

TRAVEL = _any(r"\btravel\w*", r"\btrip\b", r"\babroad\b", r"\bvacation\w*", r"\bholidays?\b", r"\bvisit\w*",
              r"\bfl(?:ying|ew|ight\w*|ies)\b", r"\bitinerary\b", r"\bstay(?:ing|s)?\b", r"\boverseas\b", r"\bconference\b",
              r"\b(?:is|are|be|was|being|currently) in\b", r"\baway\b", r"\broaming\b")
NO_TRAVEL = _any(r"\b(?:not|no|never|without)\s+(?:[\w']+\s+){0,2}(?:travel\w*|trip|abroad|visit\w*|fl(?:ying|own|ew))\b",
                 r"\b(?:cancel\w*|called off|postponed|unconfirmed|not (?:yet )?confirmed)\b")
NOW = _any(r"\bcurrently\b", r"\bright now\b", r"\btoday\b", r"\bat the moment\b")

MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
         r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
YEAR = r"(?:,?\s+(\d{4}))?"
DASH = r"\s*(?:-|to|through|thru|until|till|and)\s*"
UNTIL = re.compile(r"\b(?:until|till|through|thru|returns?|returning|back|ends?|ending)\b")
SINCE = re.compile(r"\b(?:from|since|starting|starts|left|leaving|departed|departing|arrived|as of)\b")


def _plain(text):
    text = unicodedata.normalize("NFKD", text.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-"))
    return " ".join(text.encode("ascii", "ignore").decode().split())


def _is_about_another_payment(text, payment_id):
    """The text names IDs that look like this payment's ID, but not this one."""
    prefix = re.match(r"[A-Za-z_-]*", payment_id).group()
    if not prefix:
        return False
    named = {t.rstrip("-_") for t in re.findall(rf"\b{re.escape(prefix)}[\w-]*\d[\w-]*", text)}
    return bool(named) and payment_id not in named


def customer_statement(text, payment_id):
    """'denied' or 'confirmed' if the note says a verified customer did so, otherwise None."""
    text = _plain(text)
    if _is_about_another_payment(text, payment_id):
        return None
    # The payment's own ID and any amount read as words, so "made PAY-1" is "made this payment".
    text = AMOUNT.sub("amount", text.replace(payment_id, "this payment").lower())
    text = CONTRACTION.sub(r"\1 not", text.replace("can't", "can not"))
    text = NO_TROUBLE.sub("fine", RECORD_ID.sub(r"\1", text))
    if INSTRUCTION.search(text) or UNSURE.search(text) or not VERIFIED.search(text) or UNVERIFIED.search(text):
        return None
    if NOT_DENIED.search(text):
        return "confirmed"
    if DENIED.search(text):
        return "denied"
    return "confirmed" if CONFIRMED.search(text) else None


def _names_country(text, code):
    if any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I) for name in COUNTRIES.get(code, ())):
        return True
    # A two-letter code counts only in capitals, and not in a note written all in capitals.
    return not text.isupper() and bool(re.search(rf"\b{code}\b", text))


def _near(year, month, day, paid):
    """A date. Without a year, the one closest to the payment."""
    try:
        if year:
            return date(int(year), month, day)
        return min((date(y, month, day) for y in (paid.year - 1, paid.year, paid.year + 1)),
                   key=lambda d: abs(d - paid))
    except ValueError:
        return None


def _dates(text, paid):
    """Dates written in the text, in order of position."""
    found, rest = [], text

    def take(pattern, build):
        nonlocal rest

        def use(match):
            built = [d for d in build(match) if d]
            found.extend((match.start(), d) for d in built)
            return " " * len(match.group()) if built else match.group()
        rest = re.sub(pattern, use, rest)

    def month(name):
        return MONTHS[name[:3]]

    def numeric(m):
        a, b, y = int(m[1]), int(m[2]), m[3]
        y = f"20{y}" if y and len(y) == 2 else y
        return [_near(y, a, b, paid) or _near(y, b, a, paid)]

    take(r"\b(\d{4})-(\d{2})-(\d{2})", lambda m: [_near(m[1], int(m[2]), int(m[3]), paid)])
    take(rf"\b{MONTH}\s+{DAY}{DASH}{DAY}\b(?!\s*{MONTH}){YEAR}",
         lambda m: [_near(m[4], month(m[1]), int(m[i]), paid) for i in (2, 3)])
    take(rf"\b{DAY}{DASH}{DAY}\s+(?:of\s+)?{MONTH}{YEAR}",
         lambda m: [_near(m[4], month(m[3]), int(m[i]), paid) for i in (1, 2)])
    take(rf"\b{MONTH}\s+{DAY}\b{YEAR}", lambda m: [_near(m[3], month(m[1]), int(m[2]), paid)])
    take(rf"\b{DAY}\s+(?:of\s+)?{MONTH}{YEAR}", lambda m: [_near(m[3], month(m[2]), int(m[1]), paid)])
    take(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?\b", numeric)
    return [d for _, d in sorted(found)]


def _covers(text, written, paid):
    dates = _dates(text, paid)
    if len(dates) >= 2:
        return min(dates) <= paid <= max(dates)
    if dates:
        if UNTIL.search(text):
            return written <= paid <= dates[0]
        if SINCE.search(text):
            return dates[0] <= paid
        return dates[0] == paid
    return bool(NOW.search(text)) and written == paid


def confirms_travel(text, written_at, ip_country, paid):
    """Whether the note places the customer in the IP country on the payment date."""
    text = _plain(text)
    lower = CONTRACTION.sub(r"\1 not", text.lower())
    if INSTRUCTION.search(lower) or not TRAVEL.search(lower) or NO_TRAVEL.search(lower):
        return False
    return _names_country(text, ip_country) and _covers(lower, datetime.fromisoformat(written_at).date(), paid.date())
