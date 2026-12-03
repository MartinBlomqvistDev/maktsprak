"""Tests for search/corpus/final.py, the final protocols that corpus v2 reads (F06)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import date
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from search.corpus.final import (
    FetchedProtocol,
    FinalProtocol,
    ProtocolManifest,
    ProtocolSpeech,
    fetch_protocols,
    final_speech,
    fold,
    is_preliminary,
    likeness,
    load_protocols,
    name_words,
    protocol_speeches,
    read_status_record,
    speaker_in_heading,
    words_of,
)
from search.corpus.links import HostThrottle

#: A final protocol as the Riksdag's status record holds it: an item of
#: business, two speeches, the end of the sitting.
PROTOCOL_HTML = (
    '<div class="sidhuvud_publikation">Riksdagens protokoll</div>'
    '<h1><a name="rub1"></a>4 § Svar på interpellation 2013/14:163 om Israel</h1>'
    '<div class="indrag">Talmannen meddelade att debatten börjar.</div>'
    '<h2><a name="anf29"></a><a name="{B07DA78B}"></a>Anf.  29  FREDRIK MALM (FP):</h2>'
    '<div class="indrag">Herr talman! Det har sagts en hel del här.\xa0 </div>'
    '<div class="indrag">Det är <i>en</i> sida som faller offer.</div>'
    "Första raden<br>andra raden<br>"
    '<h2><a name="anf30"></a>Anf.  30  Utrikesminister CARL BILDT (M) replik:</h2>'
    '<div class="indrag">Herr talman! Tack.</div>'
    '<div class="indrag">Överläggningen var härmed avslutad.</div>'
    '<h1><a name="rub2"></a>20 § Kammaren åtskildes kl. 18.30.</h1>'
    '<div class="indrag">Vid protokollet</div>'
)


def status_record(dok_id: str = "H10950", title: str = "Riksdagens protokoll 2013/14:50") -> dict:
    """Build a protocol's status record as data.riksdagen.se serves it."""
    return {
        "dokumentstatus": {
            "dokument": {
                "dok_id": dok_id,
                "titel": title,
                "status": "justerat",
                "systemdatum": "2014-01-22 10:43:17",
                "html": PROTOCOL_HTML,
            }
        }
    }


def protocol(final: bool = True) -> FinalProtocol:
    """Read the protocol above, as the final one or as a snabbprotokoll."""
    title = "Riksdagens protokoll 2013/14:50" if final else "Riksdagens snabbprotokoll 2013/14:50"
    return FinalProtocol("H10950", title, "justerat", protocol_speeches(PROTOCOL_HTML))


class TestReading:
    def test_each_speech_runs_from_its_heading_to_the_next(self):
        speeches = protocol_speeches(PROTOCOL_HTML)

        assert sorted(speeches) == [29, 30]
        assert speeches[29] == ProtocolSpeech(
            29,
            "Anf. 29 FREDRIK MALM (FP):",
            (
                "Herr talman! Det har sagts en hel del här.",
                "Det är en sida som faller offer.",
                "Första raden",
                "andra raden",
            ),
        )
        assert speeches[30].paragraphs == (
            "Herr talman! Tack.",
            "Överläggningen var härmed avslutad.",
        )

    def test_text_under_a_heading_without_a_speech_belongs_to_no_speech(self):
        speeches = protocol_speeches(PROTOCOL_HTML)

        held = [paragraph for speech in speeches.values() for paragraph in speech.paragraphs]
        assert "Talmannen meddelade att debatten börjar." not in held
        assert "Vid protokollet" not in held

    def test_a_heading_without_the_anchor_gives_its_number_in_its_text(self):
        text = (
            "<style>p { margin: 0 }</style>"
            '<h2><a name="_Toc401573347"><span>Anf.</span><span>\xa0</span><span>1</span>'
            "<span>\xa0</span><span>ULF BERG</span><span>\xa0(M):</span></a></h2>"
            '<p class="NormalIndent"><span>Herr talman! </span><nobr>Tack.</nobr></p>'
        )

        assert protocol_speeches(text) == {
            1: ProtocolSpeech(1, "Anf. 1 ULF BERG (M):", ("Herr talman! Tack.",))
        }

    def test_a_protocol_that_prints_its_headings_as_paragraphs_gives_no_speech(self):
        text = '<div id="page_3"><p class="p37">Anf. 1 TALMANNEN:</p><p>Jag vill.</p></div>'

        assert protocol_speeches(text) == {}

    def test_an_element_the_reading_does_not_know_raises(self):
        with pytest.raises(ValueError, match="<img>"):
            protocol_speeches('<h2><a name="anf1"></a>Anf. 1 A (S):</h2><div>Tack.<img></div>')

    def test_a_number_that_opens_two_speeches_raises(self):
        twice = '<h2><a name="anf1"></a>Anf. 1 A (S):</h2><div>Tack.</div>' * 2
        with pytest.raises(ValueError, match="speech 1 twice"):
            protocol_speeches(twice)

    def test_the_status_record_gives_the_title_the_status_and_the_speeches(self, tmp_path):
        path = tmp_path / "H10950.json"
        path.write_text(json.dumps(status_record()), encoding="utf-8")

        read = read_status_record(path, "H10950")

        assert (read.title, read.status, read.final) == (
            "Riksdagens protokoll 2013/14:50",
            "justerat",
            True,
        )
        assert sorted(read.speeches) == [29, 30]

    def test_a_status_record_of_another_protocol_raises(self, tmp_path):
        path = tmp_path / "H10950.json"
        path.write_text(json.dumps(status_record("H10951")), encoding="utf-8")
        with pytest.raises(ValueError, match="not the status record of protocol H10950"):
            read_status_record(path, "H10950")

    def test_a_record_from_a_snabbprotokoll_is_told_by_its_protocols_title(self):
        assert is_preliminary({"dok_titel": "Riksdagens snabbprotokoll 2013/14:50 Onsdagen"})
        assert not is_preliminary({"dok_titel": "Riksdagens protokoll 2013/14:50 Onsdagen"})
        assert not is_preliminary({"dok_titel": None})


class TestSpeaker:
    def test_the_speaker_is_taken_out_of_the_heading(self):
        assert speaker_in_heading("Anf. 29 FREDRIK MALM (FP):") == "FREDRIK MALM (FP)"

    def test_the_name_leaves_the_party_and_the_reply_out(self):
        assert name_words("JEPPE JOHNSSON (s) replik") == ("jeppe", "johnsson")
        assert name_words("Utrikesminister CARL BILDT (M) replik:") == ("carl", "bildt")
        assert name_words("Jeppe Johnsson (M):") == ("jeppe", "johnsson")

    def test_a_title_only_one_version_prints_does_not_make_another_speaker(self):
        assert name_words("MAUD OLOFSSON (c)") == name_words("Näringsminister MAUD OLOFSSON (c):")
        assert name_words("Statsrådet MARIA LARSSON (KD)") != name_words(
            "Statsrådet GUNILLA CARLSSON (M)"
        )


class TestFinalSpeech:
    RECORD = ["Herr talman! Det har sagt en hel del här.", "Det är en sida som faller offer."]

    def test_the_speech_is_read_from_its_final_protocol(self):
        found = final_speech(protocol(), 29, "FREDRIK MALM (FP)", self.RECORD)

        assert found.outcome == "rebuilt"
        assert found.paragraphs[0] == "Herr talman! Det har sagts en hel del här."
        assert found.likeness is not None and found.likeness > 0.6

    @pytest.mark.parametrize(
        ("given", "number", "speaker", "outcome"),
        [
            (None, 29, "FREDRIK MALM (FP)", "protocol_missing"),
            (protocol(final=False), 29, "FREDRIK MALM (FP)", "protocol_not_final"),
            (protocol(), 31, "FREDRIK MALM (FP)", "speech_missing"),
            (protocol(), 29, "PETER HULTQVIST (S)", "other_speaker"),
        ],
    )
    def test_a_speech_its_final_protocol_cannot_give_is_kept_and_says_why(
        self, given, number, speaker, outcome
    ):
        assert final_speech(given, number, speaker, self.RECORD).outcome == outcome

    def test_a_text_unlike_the_records_is_no_speech_of_its(self):
        found = final_speech(protocol(), 30, "Utrikesminister CARL BILDT (M)", self.RECORD)

        assert found.outcome == "other_text"
        assert found.paragraphs == ()

    def test_folding_writes_dashes_and_quotation_marks_one_way(self):
        assert (
            fold("2017\u20132018 och \u201dröstköp\u201d\xa0\u2013 ja")
            == '2017-2018 och "röstköp" - ja'
        )

    def test_the_words_leave_punctuation_off_their_ends(self):
        assert words_of("Bistånd, till exempel, \u201dvet\u201d jag.") == [
            "Bistånd",
            "till",
            "exempel",
            "vet",
            "jag",
        ]

    def test_likeness_is_the_share_of_words_in_order_two_texts_share(self):
        assert likeness(["a", "b", "c", "d"], ["a", "b", "c", "d"]) == 1.0
        assert likeness(["a", "b"], ["c", "d"]) == 0.0


def entry(dok_id: str, body: bytes, title: str = "Riksdagens protokoll") -> FetchedProtocol:
    """Record a status record in a manifest, as a fetch would have."""
    return FetchedProtocol(
        dok_id=dok_id,
        file=f"{dok_id}.json",
        url=f"https://example.org/{dok_id}.json",
        bytes=len(body),
        sha256=hashlib.sha256(body).hexdigest(),
        fetched=date(2026, 11, 27),
        title=title,
        status="justerat",
        system_date="2014-01-22 10:43:17",
    )


class TestManifest:
    def test_the_protocols_are_listed_once_in_order(self):
        body = b"{}"
        with pytest.raises(ValidationError, match="ordered by id"):
            ProtocolManifest(files=(entry("H2", body), entry("H1", body)))
        with pytest.raises(ValidationError, match="ordered by id"):
            ProtocolManifest(files=(entry("H1", body), entry("H1", body)))

    def test_a_protocol_is_final_once_its_title_names_no_snabbprotokoll(self):
        assert entry("H1", b"{}").final
        assert not entry("H1", b"{}", "Riksdagens snabbprotokoll 2013/14:1").final

    def test_a_file_that_differs_from_its_hash_is_not_read(self, tmp_path):
        body = json.dumps(status_record()).encode("utf-8")
        (tmp_path / "H10950.json").write_bytes(body + b" ")
        manifest = ProtocolManifest(files=(entry("H10950", body),))
        with pytest.raises(ValueError, match="does not match the SHA-256"):
            load_protocols(manifest, tmp_path, ["H10950"])

    def test_only_the_protocols_asked_for_are_read(self, tmp_path):
        body = json.dumps(status_record()).encode("utf-8")
        (tmp_path / "H10950.json").write_bytes(body)
        manifest = ProtocolManifest(files=(entry("H10950", body),))

        assert load_protocols(manifest, tmp_path, ["H10950", "H10951"]).keys() == {"H10950"}
        assert load_protocols(manifest, tmp_path, []) == {}


class TestFetch:
    TEMPLATE = "https://data.example/dokumentstatus/{dok_id}.json"

    @staticmethod
    def throttle() -> HostThrottle:
        async def no_sleep(_: float) -> None:
            return None

        return HostThrottle(2.0, sleep=no_sleep)

    def fetch(self, tmp_path: Path, handler, dok_ids, known=None) -> ProtocolManifest:  # noqa: ANN001
        async def run() -> ProtocolManifest:
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                return await fetch_protocols(
                    dok_ids,
                    url_template=self.TEMPLATE,
                    raw_dir=tmp_path,
                    known=known or ProtocolManifest(),
                    client=client,
                    throttle=self.throttle(),
                    today=date(2026, 11, 27),
                    backoff_seconds=0.0,
                )

        return asyncio.run(run())

    def test_each_status_record_is_fetched_once_and_recorded(self, tmp_path):
        asked: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            asked.append(str(request.url))
            dok_id = request.url.path.rsplit("/", 1)[-1].removesuffix(".json")
            return httpx.Response(200, json=status_record(dok_id))

        manifest = self.fetch(tmp_path, handler, ["H10950", "H10948"])
        again = self.fetch(tmp_path, handler, ["H10950", "H10948"], known=manifest)

        assert [item.dok_id for item in manifest.files] == ["H10948", "H10950"]
        assert manifest.files[1].title == "Riksdagens protokoll 2013/14:50"
        assert (
            manifest.files[1].sha256
            == hashlib.sha256((tmp_path / "H10950.json").read_bytes()).hexdigest()
        )
        assert len(asked) == 2
        assert again == manifest

    def test_a_protocol_the_host_does_not_have_is_left_out(self, tmp_path):
        manifest = self.fetch(tmp_path, lambda request: httpx.Response(404), ["H10950"])

        assert manifest.files == ()
        assert not (tmp_path / "H10950.json").exists()

    def test_a_failure_that_may_not_recur_is_tried_again(self, tmp_path):
        answers = iter([httpx.Response(503), httpx.Response(200, json=status_record())])

        manifest = self.fetch(tmp_path, lambda request: next(answers), ["H10950"])

        assert [item.dok_id for item in manifest.files] == ["H10950"]

    def test_a_body_that_is_not_the_protocols_record_is_refused(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=status_record("H10951"))

        with pytest.raises(ValueError, match="not the status record of H10950"):
            self.fetch(tmp_path, handler, ["H10950"])
        assert not (tmp_path / "H10950.json").exists()

    def test_a_file_on_disk_that_no_manifest_vouches_for_stops_the_fetch(self, tmp_path):
        (tmp_path / "H10950.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="does not match the manifest"):
            self.fetch(tmp_path, lambda request: httpx.Response(200), ["H10950"])
