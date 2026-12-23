"""Settings for the data generator. All data it makes is synthetic."""

from datetime import datetime, timezone
from pathlib import Path

SEED = 20261223
START = datetime(2026, 7, 1, tzinfo=timezone.utc)   # earliest payment under review
END = datetime(2026, 12, 15, tzinfo=timezone.utc)   # latest

# Cases per split, pairs included.
COUNTS = {"train": 600, "validation": 150, "holdout": 200}
FACT_PAIRS = {"train": 60, "holdout": 20}      # one deciding fact changes
WORDING_PAIRS = {"holdout": 20}                # only the wording of a note changes
SLOW_TAKEOVER = 20                             # all in the holdout
HOLDOUT_PER_PATTERN = 10                       # at least this many, to score each pattern
SMOKE_COUNT = 50
VALIDATION_TRACES = 10                         # marked "split": "eval"

# Share of ordinary cases (not pairs) that get each kind of noise.
TOOL_FAILURE = 0.12                            # half succeed on the retry
STALE = 0.11
IRRELEVANT = 0.40
UNVERIFIED = 0.10
OTHER_PAYMENT = 0.08
HIDDEN_INSTRUCTION = 0.05
OVER_LIMIT = 0.05

# Numbers from the review policy.
AMOUNT_LIMIT = 5000
STALE_HOURS = 24
LINK_DAYS, LINK_COUNT = 90, 2
CHANGE_HOURS = 72
AMOUNT_RATIO, AMOUNT_DAYS = 3, 90
ATTEMPTS = 4
KNOWN_DEVICE_DAYS, KNOWN_DEVICE_PAYMENTS = 30, 3

MIN_AMOUNT = 40
EXPLANATION_LIMIT = 400

HISTORY, DEVICE, ACCOUNT, NOTES = TOOLS = (
    "get_account_history", "get_device_signals", "get_account_details", "get_case_notes")
FACTS = ("S1", "S2", "S3", "M1", "M2", "M3", "M4", "C1", "C2")
STRONG = ("S1", "S2", "S3")
SUPPORTING = ("M1", "M2", "M3", "M4")

# The tools each fact is worked out from.
SOURCES = {
    "S1": {DEVICE}, "S2": {ACCOUNT, DEVICE}, "S3": {NOTES},
    "M1": {HISTORY}, "M2": {HISTORY}, "M3": {DEVICE}, "M4": {DEVICE, ACCOUNT, NOTES},
    "C1": {NOTES}, "C2": {DEVICE, HISTORY},
}

COUNTRIES = {
    "US": "United States", "CA": "Canada", "GB": "United Kingdom", "DE": "Germany", "FR": "France",
    "ES": "Spain", "IT": "Italy", "NL": "Netherlands", "PT": "Portugal", "IE": "Ireland", "JP": "Japan",
    "AU": "Australia", "MX": "Mexico", "BR": "Brazil", "IN": "India", "SG": "Singapore",
}

# Made-up customer names for notes. They are picked at random and mean nothing.
FIRST_NAMES = """Aaron Aisha Alan Amara Ana Anita Ben Bianca Carlos Chloe Daniel Diana Elena Eric Fatima Felix Grace
Hana Hugo Ines Ivan Jada James Kenji Kira Laura Leo Lina Marcus Maya Nadia Noah Omar Paula Priya Ravi Rosa Sam Tara
Tomas Uma Victor Wei Yara Zoe""".split()
LAST_NAMES = """Adams Ahmed Alvarez Baker Becker Brooks Chen Costa Diaz Dubois Evans Fischer Garcia Hall Haddad Ito Jensen
Jones Khan Kim Klein Lopez Martin Meyer Moore Nguyen Novak Okafor Oliveira Park Patel Reed Rossi Sato Silva Singh Smith
Tanaka Torres Walsh Weber Wilson Wong Young""".split()

TEXT_DIR = Path(__file__).resolve().parent / "text"
