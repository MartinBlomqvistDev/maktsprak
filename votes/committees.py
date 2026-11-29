"""The committee behind a vote, read from the designation of its report."""

from __future__ import annotations

# The committees whose reports the chamber votes on, by the code their
# designations start with: FiU1 is the Finance Committee's first report.
COMMITTEES: dict[str, str] = {
    "AU": "Arbetsmarknadsutskottet",
    "CU": "Civilutskottet",
    "FiU": "Finansutskottet",
    "FöU": "Försvarsutskottet",
    "JuU": "Justitieutskottet",
    "KU": "Konstitutionsutskottet",
    "KrU": "Kulturutskottet",
    "MJU": "Miljö- och jordbruksutskottet",
    "NU": "Näringsutskottet",
    "SfU": "Socialförsäkringsutskottet",
    "SkU": "Skatteutskottet",
    "SoU": "Socialutskottet",
    "TU": "Trafikutskottet",
    "UbU": "Utbildningsutskottet",
    "UFöU": "Sammansatta utrikes- och försvarsutskottet",
    "UU": "Utrikesutskottet",
}

# Votes outside a committee report, such as a motion on an event of greater
# importance, have designations of digits only.
OTHER = "övrigt"


def committee_of(designation: str) -> str:
    """The committee code a report designation starts with.

    Args:
        designation: The ``beteckning`` of the vote, for example ``FiU1``.

    Returns:
        The letters before the first digit, for example ``FiU``, or
        :data:`OTHER` when the designation has none.
    """
    letters = []
    for char in designation.strip():
        if char.isdigit():
            break
        letters.append(char)
    code = "".join(letters)
    return code if code.isalpha() else OTHER
