"""Conservative arithmetic guard for explicitly aligned astronomical periods.

This is not a general numerical fact checker. It overrides no NLI result for
unmatched entities/properties, negation, ranges, mixed measurements or small
rounding differences. Its narrow purpose is catching clear time-unit conflicts
such as Jupiter's orbital period being described as 12 days versus 12 years.
"""
import re
import unicodedata


UNIT_DAYS = {"year": 365.25, "month": 365.25 / 12, "day": 1., "hour": 1. / 24}
RULE_VERSION = "astronomical-time-v1"
ROUNDING_TOLERANCE = .03
MIN_CONFLICT_RATIO = 1.25
_UNIT = (r"years?|months?|days?|hours?|y[ıi]l(?:da|d[ıi]r|[ıi]d[ıi]r|[ıi]nda|[ıi]n|l[ıi]k|[ıi])?|"
         r"g[üu]n(?:de|d[üu]r|[üu]d[üu]r|[üu]nde|[üu]n|l[üu]k|[üu])?|"
         r"saat(?:te|tir|idir|inde|in|lik|i)?|ay(?:da|d[ıi]r|[ıi]d[ıi]r|[ıi]nda|l[ıi]k)?")
_QUANTITY = re.compile(r"(?<![\w.,])(?P<number>\d+(?:[.,]\d+)*)\s*(?:(?:Earth|D[üu]nya)\s+)?(?P<unit>" + _UNIT + r")(?!\w)", re.IGNORECASE)
_UNSAFE = re.compile(r"\b(?:not|no|never|without|neither|cannot|can't|degil|degildir|olmayan|yok|surmez|tamamlamaz|donmez|"
                     r"between|arasinda|at least|at most|up to|en az|en cok|more than|less than|fazla|azdir|"
                     r"might|could|may|perhaps|belki)\b")
_RANGE = re.compile(r"\d[\d.,]*\s*(?:[-–—]|to\b|or\b|ila\b|veya\b)\s*\d")
_ALIASES = {
    "jupiter": ("jupiter",), "saturn": ("saturn",), "mars": ("mars",),
    "venus": ("venus",), "mercury": ("mercury", "merkur"),
    "neptune": ("neptune", "neptun"), "uranus": ("uranus",),
    "earth": ("earth", "dunya"), "moon": ("moon", "ay"), "sun": ("sun", "gunes"),
    "pluto": ("pluto", "pluton"),
}
_ORBIT = re.compile(r"\b(?:orbital period|orbit(?:al)? duration|orbit(?:ing)? around|"
                    r"(?:complete[sd]?|makes?|takes?)\b.{0,65}\borbit|"
                    r"yorunge(?:si|sinin)? (?:suresi|periyodu)|yorunge periyodu|"
                    r"gunes\b.{0,65}\b(?:tur|turu|turunu|donus|donusu|donusunu|dolan|dolanir|dolanim))\b")
_ROTATION = re.compile(r"\b(?:rotation period|rotational period|rotates?|spins?|"
                       r"kendi ekseni|donme (?:suresi|periyodu)|gun uzunlugu)\b")


def _normal(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
                   if not unicodedata.combining(c))


def _sentences(text):
    start = 0
    for boundary in re.finditer(r"[.!?](?=\s|$)|\n+", text):
        end = boundary.end()
        yield text[start:end], start, end
        start = end
    if start < len(text):
        yield text[start:], start, len(text)


def _unit(raw):
    normalized = _normal(raw)
    if normalized.startswith(("year", "yil")):
        return "year"
    if normalized.startswith(("month", "ay")):
        return "month"
    if normalized.startswith(("day", "gun")):
        return "day"
    return "hour"


def _number(raw, unit_raw):
    """Use the unit's language for decimal/grouping marks; reject mixed forms."""
    turkish = _normal(unit_raw).startswith(("yil", "gun", "saat", "ay"))
    if "," in raw and "." in raw:
        if turkish:
            raw = raw.replace(".", "").replace(",", ".")
        else:
            raw = raw.replace(",", "")
    elif "," in raw:
        if turkish:
            if raw.count(",") != 1:
                return None
            raw = raw.replace(",", ".")
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", raw):
            raw = raw.replace(",", "")
        else:
            return None
    elif turkish and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw):
        raw = raw.replace(".", "")
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if 0 < value < 1e12 else None


def _close(left, right):
    return abs(left - right) / max(left, right) <= ROUNDING_TOLERANCE


def _measurement(sentence, offset=0):
    normal = _normal(sentence)
    if _UNSAFE.search(normal) or _RANGE.search(normal):
        return None
    properties = []
    if _ORBIT.search(normal):
        properties.append("orbital_period")
    if _ROTATION.search(normal):
        properties.append("rotation_period")
    if len(properties) != 1:
        return None
    quantities, entity_text = [], list(sentence)
    for match in _QUANTITY.finditer(sentence):
        value = _number(match["number"], match["unit"])
        if value is None:
            return None
        unit = _unit(match["unit"])
        quantities.append({"value": value, "unit": unit, "days": value * UNIT_DAYS[unit],
                           "start": offset + match.start(), "end": offset + match.end()})
        entity_text[match.start():match.end()] = [" "] * (match.end() - match.start())
    if not quantities or any(not _close(q["days"], quantities[0]["days"]) for q in quantities[1:]):
        return None
    tokens = set(re.findall(r"[a-z]+", _normal("".join(entity_text))))
    entities = {entity for entity, aliases in _ALIASES.items() if tokens & set(aliases)}
    if properties[0] == "orbital_period":
        # The Sun in 'orbit around the Sun' is the reference body, not the
        # target whose period is being measured.
        entities.discard("sun")
    if len(entities) != 1:
        return None
    return {"property": properties[0], "entity": next(iter(entities)), "quantities": quantities,
            "start": offset, "end": offset + len(sentence)}


def _aligned_measurements(sentence, offset):
    measurement = _measurement(sentence, offset)
    if measurement:
        return [measurement]
    # A common astronomy sentence states the rotation period, then explicitly
    # restates the subject before its orbital period. Only split a comma-led
    # coordination when BOTH resulting clauses independently identify one
    # unambiguous entity/property/quantity. Implicit mixed clauses stay unknown.
    normal = _normal(sentence)
    if not (_ORBIT.search(normal) and _ROTATION.search(normal)):
        return []
    boundaries = list(re.finditer(r",\s+(?:and|ve)\s+", sentence, re.IGNORECASE))
    if len(boundaries) != 1:
        return []
    boundary = boundaries[0]
    left = _measurement(sentence[:boundary.start()], offset)
    right = _measurement(sentence[boundary.end():], offset + boundary.end())
    return [left, right] if left and right and left["property"] != right["property"] else []


def check_quantity_relation(claim, evidence):
    """Return a clear aligned time conflict, otherwise None (leave NLI alone).

    Matching converted values are not a proof that the entire claim is true.
    Mixed/contradictory evidence does not receive an arithmetic override.
    """
    if not isinstance(claim, str) or not isinstance(evidence, str):
        raise ValueError("claim and evidence must be strings")
    # Multiple independent claims must be extracted by the caller first.
    claim_parts = [s for s, _, _ in _sentences(claim) if s.strip()]
    if len(claim_parts) != 1:
        return None
    target = _measurement(claim)
    if target is None:
        return None
    candidates = []
    for sentence, start, _ in _sentences(evidence):
        for measurement in _aligned_measurements(sentence, start):
            if measurement["entity"] == target["entity"] and measurement["property"] == target["property"]:
                candidates.append(measurement)
    if not candidates:
        return None
    target_days = target["quantities"][0]["days"]
    values = [item["quantities"][0]["days"] for item in candidates]
    if any(_close(target_days, value) for value in values):
        return None
    if any(not _close(value, values[0]) for value in values[1:]):
        return None
    evidence_days = values[0]
    ratio = max(target_days, evidence_days) / min(target_days, evidence_days)
    if ratio < MIN_CONFLICT_RATIO:
        return None
    return {"label": "contradiction", "reason": "numeric_unit_conflict",
            "rule_version": RULE_VERSION,
            "scope": "explicit_astronomical_time_quantity", "entity": target["entity"],
            "property": target["property"], "claim_quantities": target["quantities"],
            "evidence_quantities": candidates[0]["quantities"],
            "evidence_span": {"start": candidates[0]["start"], "end": candidates[0]["end"]},
            "ratio": ratio, "rounding_tolerance": ROUNDING_TOLERANCE,
            "minimum_conflict_ratio": MIN_CONFLICT_RATIO}
