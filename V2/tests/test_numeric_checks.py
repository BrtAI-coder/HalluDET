import pytest

from web_verifier.numeric_checks import check_quantity_relation


@pytest.mark.parametrize("claim,evidence", [
    ("Jupiter completes one orbit around the Sun in 12 Earth days.",
     "Jupiter makes a complete orbit around the Sun in about 12 Earth years (4,333 Earth days)."),
    ("Jüpiter Güneş etrafındaki bir turunu 12 Dünya gününde tamamlar.",
     "Jüpiter Güneş etrafındaki bir turunu yaklaşık 12 Dünya yılında tamamlar."),
    ("Jüpiter'in yörünge süresi 12 Dünya günüdür.",
     "Jupiter has an orbital period of 11.86 Earth years."),
    ("Saturn has an orbital period of 29 Earth days.", "Saturn has an orbital period of 29.46 Earth years."),
    ("Mars has a rotation period of 24 Earth days.", "Mars has a rotation period of 24.6 hours."),
])
def test_clear_explicit_time_unit_conflicts(claim, evidence):
    report = check_quantity_relation(claim, evidence)
    assert report is not None
    assert report["label"] == "contradiction" and report["reason"] == "numeric_unit_conflict"
    assert report["ratio"] > 20
    assert report["evidence_quantities"][0]["value"] > 0


@pytest.mark.parametrize("claim,evidence", [
    ("Jupiter has an orbital period of 12 years.", "Jupiter has an orbital period of 11.86 years."),
    ("Earth has an orbital period of 365.25 days.", "Earth has an orbital period of one year."),
    ("Earth has an orbital period of 365.25 days.", "Earth has an orbital period of 1 year."),
    ("Jüpiter'in yörünge süresi 4.333 Dünya günüdür.", "Jupiter has an orbital period of 11.86 Earth years."),
    ("Mars has a rotation period of 1 day.", "Mars has a rotation period of 24 hours."),
    ("Jupiter has an orbital period of 12 years.", "Jupiter has an orbital period of 10.5 years."),
])
def test_matching_conversions_and_small_discrepancies_do_not_override(claim, evidence):
    assert check_quantity_relation(claim, evidence) is None


@pytest.mark.parametrize("claim,evidence", [
    ("Jupiter has an orbital period of 12 days.", "Saturn has an orbital period of 12 years."),
    ("Jupiter has a rotation period of 12 days.", "Jupiter has an orbital period of 12 years."),
    ("Jupiter has an orbital period of 12 days.", "Jupiter's age is 12 years."),
    ("Jupiter does not have an orbital period of 12 days.", "Jupiter has an orbital period of 12 years."),
    ("Jupiter has an orbital period of 12 days.", "Jupiter does not have an orbital period of 12 years."),
    ("Jupiter has an orbital period of 12 days.", "Jupiter has an orbital period between 11 and 12 years."),
    ("Jupiter has an orbital period of 12 days.", "Jupiter has an orbital period of 10-12 years."),
    ("Jupiter has an orbital period of 12 days.", "Jupiter may have an orbital period of 12 years."),
    ("Jupiter has an orbital period of 12 days.", "Jupiter and Saturn have an orbital period of 12 years."),
    ("Jupiter has an orbital period of 12 days.", "Jupiter has an orbital period of 12 days. Jupiter has an orbital period of 12 years."),
    ("Jupiter has an orbital period of 12 days.", "Jupiter rotates in 10 hours and makes an orbit around the Sun in 12 years."),
])
def test_ambiguous_different_property_or_unmatched_evidence_never_overrides(claim, evidence):
    assert check_quantity_relation(claim, evidence) is None


def test_arithmetic_trace_refers_to_exact_evidence_offsets():
    evidence = "A heading. Jupiter has an orbital period of 12 Earth years. A footer."
    report = check_quantity_relation("Jupiter has an orbital period of 12 Earth days.", evidence)
    assert report
    quantity = report["evidence_quantities"][0]
    assert evidence[quantity["start"]:quantity["end"]] == "12 Earth years"
    span = report["evidence_span"]
    assert "orbital period" in evidence[span["start"]:span["end"]]


def test_non_string_inputs_are_rejected():
    with pytest.raises(ValueError, match="strings"):
        check_quantity_relation(None, "evidence")


def test_explicit_coordinated_rotation_and_orbit_are_separated_conservatively():
    evidence = ("One day on Jupiter takes 9.9 hours (the time it takes Jupiter to rotate once), "
                "and Jupiter makes a complete orbit around the Sun in about 12 Earth years (4,333 Earth days).")
    report = check_quantity_relation("Jupiter completes one orbit around the Sun in 12 Earth days.", evidence)
    assert report and report["property"] == "orbital_period"
    assert report["ratio"] > 350
    assert check_quantity_relation("Jupiter has a rotation period of 10 hours.", evidence) is None
    assert check_quantity_relation("Jupiter completes one orbit around the Sun in about 12 Earth years.", evidence) is None

