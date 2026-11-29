"""Party positions, contested votes, agreement, committees and session labels."""

from __future__ import annotations

import pandas as pd
import pytest

from votes.committees import OTHER, committee_of
from votes.config import check_session, session_slug, sessions_between
from votes.positions import ABSTAIN, NO, YES, agreement, is_contested, party_position


class TestPartyPosition:
    def test_majority_of_present_members(self):
        assert party_position(yes=60, no=2, abstain=0) == YES
        assert party_position(yes=0, no=14, abstain=2) == NO
        assert party_position(yes=0, no=2, abstain=16) == ABSTAIN

    def test_no_member_present_has_no_position(self):
        assert party_position(yes=0, no=0, abstain=0) is None

    def test_shared_top_has_no_position(self):
        assert party_position(yes=1, no=1, abstain=0) is None
        assert party_position(yes=0, no=3, abstain=3) is None

    def test_shared_count_below_the_top_does_not_matter(self):
        assert party_position(yes=5, no=1, abstain=1) == YES


class TestContested:
    def test_needs_both_ja_and_nej(self):
        assert is_contested([YES, NO, ABSTAIN])
        assert not is_contested([YES, YES, ABSTAIN])
        assert not is_contested([NO, ABSTAIN, None])

    def test_parties_without_position_are_ignored(self):
        assert is_contested([None, YES, None, NO])
        assert not is_contested([None, None])


class TestAgreement:
    @pytest.fixture
    def votes(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "period": ["p1", "p1", "p1", "p2"],
                "A": [YES, YES, NO, YES],
                "B": [YES, NO, NO, None],
                "C": [ABSTAIN, YES, NO, YES],
            }
        )

    def test_counts_only_votes_where_both_took_a_position(self, votes):
        table = agreement(votes, ["A", "B", "C"]).set_index(["a", "b"])
        assert table.loc[("A", "B"), "votes"] == 3
        assert table.loc[("A", "B"), "agreed"] == 2
        assert table.loc[("A", "C"), "votes"] == 4
        assert table.loc[("A", "C"), "agreed"] == 3

    def test_abstaining_against_voting_is_disagreement(self, votes):
        table = agreement(votes, ["A", "C"]).set_index(["a", "b"])
        assert table.loc[("A", "C"), "share"] == pytest.approx(0.75)

    def test_grouped(self, votes):
        table = agreement(votes, ["A", "B"], by=["period"]).set_index(["period", "a", "b"])
        assert table.loc[("p1", "A", "B"), "share"] == pytest.approx(2 / 3)
        assert table.loc[("p2", "A", "B"), "votes"] == 0
        assert pd.isna(table.loc[("p2", "A", "B"), "share"])


class TestCommittee:
    @pytest.mark.parametrize(
        ("designation", "code"),
        [("FiU1", "FiU"), ("FöU12", "FöU"), ("UFöU2", "UFöU"), ("MJU32", "MJU"), ("0311-1", OTHER)],
    )
    def test_letters_before_the_first_digit(self, designation, code):
        assert committee_of(designation) == code


class TestSessions:
    def test_between_includes_both_ends(self):
        assert sessions_between("2018/19", "2021/22") == [
            "2018/19",
            "2019/20",
            "2020/21",
            "2021/22",
        ]

    def test_century(self):
        assert sessions_between("2099/00", "2099/00") == ["2099/00"]

    def test_slug(self):
        assert session_slug("2025/26") == "202526"

    @pytest.mark.parametrize("label", ["2025/27", "2025-26", "25/26"])
    def test_malformed_label_is_refused(self, label):
        with pytest.raises(ValueError):
            check_session(label)
