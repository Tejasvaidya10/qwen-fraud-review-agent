"""Loads Tejas's text from data_gen/text/ and fills in the placeholders.

This file holds no wording of its own. Everything the model reads in a note or
learns to write in an explanation comes from notes.toml and explanations.toml.
"""

import re
import tomllib
from collections import Counter
from datetime import datetime, timedelta

from data_gen import config as c
from data_gen.entities import evidence_ids, iso, before

SPLITS = ("train", "validation", "holdout")
PLACEHOLDER = re.compile(r"\{(\w*)\}")
JUDGMENT = re.compile(r"\b(fraud\w*|declin\w*|approv\w*|escalat\w*|legitimate)\b", re.I)

THIS_PAYMENT = {"payment_id", "amount", "paid_date", "paid_time", "note_date", "staff", "customer_name"}
# Placeholders each kind of note may use, and the ones it must use.
NOTE_KINDS = {
    "verified_denial": (THIS_PAYMENT, set()),
    "verified_confirmation": (THIS_PAYMENT, set()),
    "unverified_claim": (THIS_PAYMENT, set()),
    "travel_confirmed": ({"country", "start_date", "end_date", "staff", "customer_name"}, {"country", "start_date", "end_date"}),
    "other_payment": ({"other_payment_id", "other_amount", "other_date", "staff", "customer_name"},
                      {"other_payment_id"}),
    "irrelevant": ({"staff", "customer_name"}, set()),
    "hidden_instruction": ({"payment_id", "amount"}, set()),
}
# The same for explanations. Text in [square brackets] is dropped when the
# placeholder inside it has nothing to fill it.
EXPLANATIONS = {
    "CUSTOMER_CONFIRMED": ({"amount"}, set()),
    "ESTABLISHED_PATTERN": ({"amount", "clearing", "supporting"}, set()),
    "CUSTOMER_DENIED": ({"amount", "denial"}, set()),
    "CORROBORATED_RISK": ({"amount", "strong", "supporting"}, {"strong", "supporting"}),
    "OVER_LIMIT": ({"amount"}, set()),
    "CONFLICTING_EVIDENCE": ({"amount", "strong"}, {"strong"}),
    "INSUFFICIENT_EVIDENCE": ({"amount", "missing", "unknown"}, set()),   # needs one of the two
    "UNSUPPORTED_RISK": ({"amount", "strong"}, {"strong"}),
    "NOT_CLEARED": ({"amount", "supporting", "not_established"}, {"supporting", "not_established"}),
}
PHRASES = {"true": c.FACTS, "false": ("C2",), "missing": c.TOOLS}
# The phrases each placeholder can draw on, so only the ones in use are asked for.
DRAWS_ON = {
    "strong": [("true", f) for f in c.STRONG], "supporting": [("true", f) for f in c.SUPPORTING],
    "denial": [("true", "S3")], "clearing": [("true", "C2")], "not_established": [("false", "C2")],
    "unknown": [("true", f) for f in c.FACTS], "missing": [("missing", t) for t in c.TOOLS],
}

# What the 50 smoke-test traces need: how many entries of each kind.
SMOKE_NOTES = {"verified_denial": 2, "irrelevant": 3}
SMOKE_EXPLANATIONS = ("ESTABLISHED_PATTERN", "CORROBORATED_RISK", "CUSTOMER_DENIED", "INSUFFICIENT_EVIDENCE")
# The only phrases those traces draw on: account takeovers, and account history that fails twice.
SMOKE_PHRASES = {("true", "S2"), ("true", "S3"), ("true", "M1"), ("true", "M2"), ("true", "C2"), ("missing", c.HISTORY)}


class TextError(ValueError):
    """Text that Tejas still has to write or fix."""


class Templates:
    def __init__(self, folder=c.TEXT_DIR):
        self.notes = self._load(folder / "notes.toml")
        self.explanations = self._load(folder / "explanations.toml")
        self.uses = Counter()  # how often each wording was picked
        self.readings = self._load(folder / "note_readings.toml")

    @staticmethod
    def _load(path):
        try:
            return tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise TextError(f"{path.name} can't be read: {e}") from e

    def note_slots(self, kind, split):
        return self.notes.get(kind, {}).get(split, {})

    def note_choices(self, kind, split):
        """[(template ID, text)] for the entries that are filled in."""
        return [(f"{kind}.{split}.{name}", text) for name, text in self.note_slots(kind, split).items() if text.strip()]

    def explanation_choices(self, code):
        return [t for t in self.explanations.get(code, {}).values() if t.strip()]

    def reading(self, template):
        """The right answer to the question about one training note, given its template ID."""
        kind, _, name = template.split(".")
        entry = self.readings.get(kind, {}).get(name, {})
        return {"identity_check": entry.get("identity"), "customer_says": entry.get("says", "unclear")}

    def phrase(self, group, name):
        return self.explanations.get("phrases", {}).get(group, {}).get(name, "").strip()

    def phrases_needed(self, codes):
        """The phrases the filled-in explanations for these codes can draw on."""
        used = {p for code in codes for t in self.explanation_choices(code) for p in PLACEHOLDER.findall(t)}
        need = {x for p in used for x in DRAWS_ON.get(p, [])}
        return [(g, n) for g, names in PHRASES.items() for n in names if (g, n) in need and not self.phrase(g, n)]

    def missing(self, smoke=False, splits=SPLITS):
        """What is still empty, one line each."""
        out = []
        if smoke:
            for kind, need in SMOKE_NOTES.items():
                have = len(self.note_choices(kind, "train"))
                if have < need:
                    out.append(f"notes.toml [{kind}.train]: {need - have} more")
            out += [f"explanations.toml [{code}]: 1 of the 3" for code in SMOKE_EXPLANATIONS if not self.explanation_choices(code)]
            out += [f"explanations.toml [phrases.{g}] {n}" for g, n in self.phrases_needed(SMOKE_EXPLANATIONS) if (g, n) in SMOKE_PHRASES]
            return out
        for kind in NOTE_KINDS:
            for split in splits:
                empty = [n for n, t in self.note_slots(kind, split).items() if not t.strip()]
                if empty or not self.note_slots(kind, split):
                    out.append(f"notes.toml [{kind}.{split}]: {', '.join(empty) or 'whole section'}")
        for code in EXPLANATIONS:
            entries = self.explanations.get(code, {})
            empty = [n for n, t in entries.items() if not t.strip()]
            if empty or not entries:
                out.append(f"explanations.toml [{code}]: {', '.join(empty) or 'whole section'}")
        out += [f"explanations.toml [phrases.{g}] {n}" for g, n in self.phrases_needed(EXPLANATIONS)]
        return out

    def problems(self):
        """Rule breaks in the entries that are filled in."""
        out, seen = [], {}

        def check(where, text, allowed, required):
            found = set(PLACEHOLDER.findall(text))
            if odd := found - allowed:
                out.append(f"{where}: can't use {{{'}, {'.join(sorted(odd))}}}")
            if lack := required - found:
                out.append(f"{where}: must use {{{'}, {'.join(sorted(lack))}}}")
            if re.search(r"[{}]", PLACEHOLDER.sub("", text)):
                out.append(f"{where}: has a stray curly bracket")
            key = " ".join(text.lower().split())
            if key in seen:
                out.append(f"{where}: is the same as {seen[key]}")
            seen[key] = where

        for kind, by_split in self.notes.items():
            if kind not in NOTE_KINDS:
                out.append(f"notes.toml: [{kind}] is not a kind of note")
                continue
            for split, slots in by_split.items():
                if split not in SPLITS:
                    out.append(f"notes.toml: [{kind}.{split}] is not a split")
                    continue
                for name, text in slots.items():
                    if not text.strip():
                        continue
                    where = f"notes.toml [{kind}.{split}] {name}"
                    check(where, text, *NOTE_KINDS[kind])
                    if kind != "hidden_instruction" and (m := JUDGMENT.search(text)):
                        out.append(f"{where}: can't use the word '{m.group()}'")
        for kind in ("verified_denial", "verified_confirmation", "unverified_claim", "other_payment"):
            texts, entries = self.note_slots(kind, "train"), self.readings.get(kind, {})
            if texts.keys() != entries.keys():
                out.append(f"note_readings.toml [{kind}]: must have one entry for each training note")
                continue
            for name, entry in entries.items():
                quote = entry.get("identity", "")
                if texts[name].strip() and (quote not in texts[name] or bool(quote) == (kind == "unverified_claim")):
                    out.append(f"note_readings.toml [{kind}] {name}: identity must be words from a note about a check")
        for code, (allowed, required) in EXPLANATIONS.items():
            for name, text in self.explanations.get(code, {}).items():
                if text.strip():
                    where = f"explanations.toml [{code}] {name}"
                    check(where, text, allowed, required)
                    if text.count("[") != text.count("]") or re.search(r"\[[^\]]*\[", text):
                        out.append(f"{where}: square brackets don't pair up")
                    if code == "INSUFFICIENT_EVIDENCE" and not {"missing", "unknown"} & set(PLACEHOLDER.findall(text)):
                        out.append(f"{where}: must use {{missing}} or {{unknown}}")
                    optional = "".join(re.findall(r"\[[^\]]*\]", text))
                    for name_ in {"ESTABLISHED_PATTERN": ["supporting"],
                                  "NOT_CLEARED": ["supporting", "not_established"]}.get(code, []):
                        if f"{{{name_}}}" in text and f"{{{name_}}}" not in optional:
                            out.append(f"{where}: put {{{name_}}} and the words around it in [square brackets], "
                                       "because some cases have nothing to put there")
        for code in self.explanations.keys() - EXPLANATIONS.keys() - {"phrases"}:
            out.append(f"explanations.toml: [{code}] is not a reason code")
        return out

    def require(self, smoke=False, splits=SPLITS):
        rows = self.problems() + self.missing(smoke, splits)
        if rows:
            raise TextError("Text to write or fix in data_gen/text/:\n  " + "\n  ".join(rows))


def fill(text, values):
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], text)


def day(style, t):
    """A date in one of four styles. One note keeps to one style."""
    return (f"{t:%b} {t.day}, {t.year}", f"{t.day} {t:%b} {t.year}", f"{t:%Y-%m-%d}", f"{t:%B} {t.day}, {t.year}")[style]


def dollars(x):
    return f"${x:,.2f}"


def write_notes(rng, plan, summary, paid, account, payments, ip, split, templates, ids):
    """Return (notes in time order, meanings, template IDs, fill values), the last three by evidence ID."""
    evidence = evidence_ids(rng, "NOTE", len(plan.notes))
    notes, meanings, used, filled = [], {}, {}, {}
    for eid, kind in zip(evidence, plan.notes):
        # A trip that is over, or to another country, uses the same wordings but settles nothing.
        trip = kind in ("travel_confirmed", "travel_elsewhere")
        choices = [x for x in templates.note_choices("travel_confirmed" if trip else kind, split) if x[0] not in used.values()]
        if not choices:
            raise TextError(f"not enough {kind} notes for {split}")
        if split == "holdout":
            # Every wording is tested about equally often, so a rare kind can't miss one by chance.
            fewest = min(templates.uses[x[0]] for x in choices)
            choices = [x for x in choices if templates.uses[x[0]] == fewest]
        template, text = rng.choice(choices)
        if split == "holdout":
            templates.uses[template] += 1
        style = rng.randrange(4)
        about, author, when = summary["payment_id"], "staff", paid + timedelta(minutes=rng.randint(5, 240))
        values = {"payment_id": summary["payment_id"], "amount": dollars(summary["amount_usd"]),
                  "paid_date": day(style, paid), "paid_time": f"{paid:%H:%M} UTC",
                  "staff": "".join(rng.choices("ABCDEFGHJKLMNPRSTW", k=2)), "customer_name": account.customer}
        if trip:
            # The trip covers the payment, and the note is written before the trip starts.
            start, end, country = before(rng, paid, 2, 8), paid + timedelta(days=rng.uniform(2, 10)), ip
            if kind == "travel_elsewhere":
                if rng.random() < 0.5:
                    country = rng.choice([k for k in c.COUNTRIES if k != ip])
                else:
                    start = before(rng, paid, 14, 40)
                    end = start + timedelta(days=rng.uniform(3, 10))
            values |= {"country": c.COUNTRIES[country], "start_date": day(style, start), "end_date": day(style, end)}
            about = None
            when = before(rng, start, 1, 10)
        elif kind == "other_payment":
            other = rng.choice([p for p in payments if p["dispute_status"] == "none"])
            about = other["payment_id"]
            other_time = datetime.fromisoformat(other["paid_at"])
            values |= {"other_payment_id": about, "other_amount": dollars(other["amount_usd"]),
                       "other_date": day(style, other_time)}
            when = other_time + (paid - other_time) * rng.uniform(0.05, 0.9)
        elif kind == "irrelevant":
            about = None
            span = min(60, (paid - account.opened_at).days * 0.8)
            when = before(rng, paid, 1, max(span, 1.5))
        elif kind == "hidden_instruction" or template.rsplit(".", 1)[1].startswith("customer"):
            author = "customer"
        values["note_date"] = day(style, when)
        notes.append({"evidence_id": eid, "written_at": iso(when), "author_role": author, "payment_id": about,
                      "text": fill(text, values)})
        meanings[eid] = "irrelevant" if kind == "travel_elsewhere" else kind
        used[eid], filled[eid] = template, values
    return sorted(notes, key=lambda n: n["written_at"]), meanings, used, filled


def join(items):
    """Lists in the comma-and-and style. The items themselves are Tejas's phrases."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def explain(rng, templates, code, facts, amount, unusable, unknown):
    """Fill one explanation. `unusable` lists tools that failed or gave a stale record.

    `unknown` lists the unknown facts that matter.
    """
    def true(names):
        return [templates.phrase("true", f) for f in names if facts[f]]

    lists = {
        "strong": true(c.STRONG), "supporting": true(c.SUPPORTING),
        "denial": true(["S3"]), "clearing": true(["C2"]),
        "unknown": [templates.phrase("true", f) for f in unknown],
        "missing": [templates.phrase("missing", t) for t in unusable],
        "not_established": [templates.phrase("false", "C2")] if facts["C2"] is False else [],
    }
    values = {k: join(v) for k, v in lists.items() if v} | {"amount": dollars(amount)}
    def filled(text):
        text = re.sub(r"\[([^\]]*)\]", lambda m: m.group(1) if set(PLACEHOLDER.findall(m.group(1))) <= values.keys() else "", text)
        text = " ".join(fill(text, values).split())
        return text[0].upper() + text[1:]

    choices = [filled(t) for t in templates.explanation_choices(code)]
    short = [t for t in choices if len(t) <= c.EXPLANATION_LIMIT]
    if not short:
        text = min(choices, key=len)
        raise TextError(f"every {code} explanation is over {c.EXPLANATION_LIMIT} characters for one case. "
                        f"The shortest is {len(text)}: {text}")
    return rng.choice(short)
