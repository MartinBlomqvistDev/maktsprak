"""Reading vote documents: summaries, published pages and member rows."""

from __future__ import annotations

import pytest

from votes.documents import counter_parties_of, counterproposal_of, question_of, subject_of
from votes.published import parse_published
from votes.raw import NO_PARTY, party_file, party_of_file
from votes.tables import split_member_rows

HEAD = "Omröstning: betänkande 2025/26:JuU2 Titel, förslagspunkt 2\n Titel\n"
DATE = " Datum: 2025-09-17  Omröstning i sakfrågan\n"


class TestQuestion:
    def test_line_before_the_table_header(self):
        summary = HEAD + DATE + " Utskottets förslag mot reservation 4 (MP)\n Parti\n Ja\n"
        assert question_of(summary) == ("Utskottets förslag mot reservation 4 (MP)", True)

    def test_header_glued_onto_the_line(self):
        summary = HEAD + DATE + " Utskottets förslag mot reservation 1 S, C Parti\n Ja\n"
        assert question_of(summary) == ("Utskottets förslag mot reservation 1 S, C", True)

    def test_cut_inside_the_line(self):
        summary = HEAD + DATE + " Utskottets förslag mot reservation 1 (V, L,"
        assert question_of(summary) == ("Utskottets förslag mot reservation 1 (V, L,", False)

    def test_cut_before_the_line(self):
        assert question_of(HEAD + DATE.rstrip("\n")) == (None, False)

    def test_document_without_the_line(self):
        assert question_of(HEAD + DATE + " Parti\n Ja\n") == (None, True)

    def test_subject(self):
        assert subject_of(HEAD + DATE) == "sakfrågan"
        assert subject_of(HEAD + " Datum: 2019-04-03  Omröstning i motivfrågan\n") == "motivfrågan"


class TestCounterproposal:
    def test_only_lines_against_the_committee(self):
        assert (
            counterproposal_of("Utskottets förslag mot reservation 4 (MP)") == "reservation 4 (MP)"
        )
        assert counterproposal_of("Bifall till motionen") is None
        assert counterproposal_of(None) is None

    @pytest.mark.parametrize(
        ("text", "parties"),
        [
            ("reservation 4 (MP)", "MP"),
            ("reservation 1 (S, V, C, MP)", "S,V,C,MP"),
            ("reservation 1 S, C", "S,C"),
            ("reservation 18 M, C, KD, L", "M,C,KD,L"),
            ("reservation 1 (V, L,", None),
            ("reservation 3", None),
        ],
    )
    def test_parties(self, text, parties):
        assert counter_parties_of(text) == parties


PAGE = """<div class="votprot"><h2>Omröstning</h2>
<table class="vottabell" summary="Voteringsresultat"><caption><b>Omröstning i sakfrågan</b><br />
Utskottets förslag mot reservation 4 (MP)</caption>
<thead><tr><th>Parti</th><th>Ja</th><th>Nej</th><th>Avstående</th><th>Frånvarande</th></tr></thead>
<tbody>
<tr><th class="parti">S</th><td>93</td><td>0</td><td>0</td><td>13</td></tr>
<tr><th class="parti">MP</th><td>0</td><td>14</td><td>2</td><td>2</td></tr>
<tr><th class="parti">-</th><td>2</td><td>0</td><td>0</td><td>0</td></tr>
<tr><th>Totalt</th><td>95</td><td>14</td><td>2</td><td>15</td></tr>
</tbody></table>
<table><tr><td>Anna</td><td>S</td><td>1</td><td>2</td><td>3</td></tr></table></div>"""


class TestPublished:
    def test_party_table_and_caption(self):
        result = parse_published(PAGE)
        assert result.parties == {"S": (93, 0, 0, 13), "MP": (0, 14, 2, 2), "-": (2, 0, 0, 0)}
        assert result.total == (95, 14, 2, 15)
        assert result.question == "Utskottets förslag mot reservation 4 (MP)"
        assert "Omröstning i sakfrågan" in result.caption

    def test_older_page_puts_the_caption_in_the_first_row(self):
        page = (
            '<table class="vottabell"><tr class="sakfragan"><td colspan="5">'
            "<h4>Omröstning i sakfrågan</h4><p>Utskottets förslag mot reservation 6 (L)</p>"
            "</td></tr><tr><th>Parti</th><th>Ja</th><th>Nej</th><th>Avstående</th>"
            "<th>Frånvarande</th></tr><tr><td>L</td><td>0</td><td>18</td><td>0</td><td>2</td></tr>"
            "<tr><td>Totalt</td><td>0</td><td>18</td><td>0</td><td>2</td></tr></table>"
        )
        result = parse_published(page)
        assert result.question == "Utskottets förslag mot reservation 6 (L)"
        assert result.parties == {"L": (0, 18, 0, 2)}

    def test_page_without_result_table(self):
        with pytest.raises(ValueError):
            parse_published("<html><body>nothing</body></html>")


class TestMemberRows:
    def test_split_per_subject_and_party(self):
        rows = [
            {"avser": "sakfrågan", "parti": "S", "rost": "Ja"},
            {"avser": "sakfrågan", "parti": "S", "rost": "Nej"},
            {"avser": "motivfrågan", "parti": "S", "rost": "Frånvarande"},
            {"avser": "motivfrågan", "parti": "M", "rost": "Avstår"},
        ]
        split = split_member_rows(rows)
        total, parties = split["sakfrågan"]
        assert total == {"yes": 1, "no": 1, "abstain": 0, "absent": 0}
        assert parties["S"] == {"yes": 1, "no": 1, "abstain": 0, "absent": 0}
        assert split["motivfrågan"][1]["M"]["abstain"] == 1


def test_file_name_of_members_without_party_round_trips():
    assert party_of_file(party_file(NO_PARTY)) == NO_PARTY
    assert party_of_file(party_file("SD")) == "SD"


PROTOCOL = """§ 7 Beslut om ärenden som slutdebatterats vid dagens sammanträde
NU9 Elmarknadsfrågor
Punkt 2 (Övergripande om elmarknaden)
1. utskottet
2. res. 3 (V, MP)
Votering:
148 för utskottet
34 för res. 3
112 avstod
55 frånvarande
Kammaren biföll utskottets förslag.
Partivis fördelning av rösterna:
För utskottet: 63 SD, 57 M, 14 KD, 14 L
För res. 3: 21 V, 13 MP
Avstod: 90 S, 21 C, 1 \u2013
Frånvarande: 16 S, 9 SD, 11 M, 3 V, 3 C, 5 KD, 5 MP,
2 L, 1 \u2013
49
Prot. 2023/24:92 Punkt 9 (Nätanslutning)
4 april 1. utskottet
2. res. 15 (S, V, MP)
Förberedande votering:
125 för res. 15
21 för res. 16
Huvudvotering:
148 för utskottet
125 för res. 15
Kammaren biföll utskottets förslag.
Partivis fördelning av rösterna:
För utskottet: 63 SD, 57 M, 14 KD, 14 L
För res. 15: 90 S, 21 V, 13 MP, 1 -
Avstod: 21 C
"""


class TestProtocol:
    def test_breakdown_of_an_item(self):
        from votes.protocol import breakdown, item_block

        printed = breakdown(item_block(PROTOCOL, "NU9", 2))
        assert printed["yes"] == {"SD": 63, "M": 57, "KD": 14, "L": 14}
        assert printed["no"] == {"V": 21, "MP": 13}
        assert printed["abstain"] == {"S": 90, "C": 21, "-": 1}
        assert printed["absent"]["L"] == 2 and printed["absent"]["-"] == 1

    def test_item_after_a_page_header_and_a_preliminary_vote(self):
        from votes.protocol import breakdown, item_block

        printed = breakdown(item_block(PROTOCOL, "NU9", 9))
        assert printed["no"] == {"S": 90, "V": 21, "MP": 13, "-": 1}
        assert printed["abstain"] == {"C": 21}

    def test_heading_after_the_page_header(self):
        from votes.protocol import breakdown, item_block

        text = PROTOCOL.replace("NU9 Elmarknadsfrågor", "Prot. 2023/24:92 NU9 Elmarknadsfrågor")
        assert breakdown(item_block(text, "NU9", 2))["no"] == {"V": 21, "MP": 13}

    def test_item_not_in_the_protocol(self):
        from votes.protocol import item_block

        assert item_block(PROTOCOL, "NU9", 4) is None
        assert item_block(PROTOCOL, "JuU2", 1) is None
