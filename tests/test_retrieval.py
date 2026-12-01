import math

import pytest

from retrieval.benchmark import is_relevant, score_ranking
from retrieval.corpus import Chunk, clause_of
from retrieval.retrievers import BM25, Hybrid, ReleaseFiltered, requested_release


def chunk(i, spec="38321", release="19", section="5.4.4 Scheduling Request", text="x"):
    return Chunk(id=str(i), spec=spec, version=f"{release}.0.0", release=release,
                 section=section, clause=clause_of(section), text=text)


@pytest.mark.parametrize("section, clause", [
    ("5.4.4 Scheduling Request", "5.4.4"),
    ("5.1.1a Initialization of variables", "5.1.1a"),
    ("A.2 New QoS Flow with RQoS", "A.2"),
    ("Foreword", ""),
])
def test_clause_of(section, clause):
    assert clause_of(section) == clause


def test_relevance_includes_subclauses_but_not_siblings():
    q = {"spec": "38321", "gold": ["5.4"]}
    assert is_relevant(chunk(0, section="5.4 UL-SCH data transfer"), q)
    assert is_relevant(chunk(1, section="5.4.4 Scheduling Request"), q)
    assert not is_relevant(chunk(2, section="5.40 Something else"), q)
    assert not is_relevant(chunk(3, spec="38300", section="5.4 Other spec"), q)


def test_relevance_respects_requested_release():
    q = {"spec": "38300", "gold": ["6.10"], "release": "18"}
    ba = "6.10 Bandwidth Adaptation"
    assert is_relevant(chunk(0, spec="38300", release="18", section=ba), q)
    assert not is_relevant(chunk(1, spec="38300", release="19", section=ba), q)


def test_score_ranking_hand_values():
    chunks = [chunk(0, section="5.1 Other"), chunk(1, section="5.4.4 SR"),
              chunk(2, section="5.4.4 SR")]
    q = {"spec": "38321", "gold": ["5.4.4"]}
    s = score_ranking([0, 1, 2], chunks, q)
    assert s["hit@1"] == 0.0 and s["hit@5"] == 1.0
    assert s["mrr@10"] == pytest.approx(0.5)
    ideal = 1 + 1 / math.log2(3)
    assert s["ndcg@10"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(4)) / ideal)


@pytest.mark.parametrize("query, rel", [
    ("According to Release 18 of TS 38.300, ...", "18"),
    ("In Rel-19 TS 38.300 which events trigger RA?", "19"),
    ("Which events trigger random access?", None),
])
def test_requested_release(query, rel):
    assert requested_release(query) == rel


class Fixed:
    def __init__(self, ranking, name="fixed"):
        self.ranking, self.name = ranking, name

    def search(self, query, k):
        return self.ranking[:k]


def test_release_filter_only_acts_on_scoped_queries():
    chunks = [chunk(0, release="19"), chunk(1, release="18"), chunk(2, release="19")]
    f = ReleaseFiltered(Fixed([0, 1, 2]), chunks)
    assert f.search("In Release 18, what is SR?", 3) == [1]
    assert f.search("What is SR?", 3) == [0, 1, 2]


def test_rrf_rewards_agreement():
    h = Hybrid(Fixed([0, 1, 2], "a"), Fixed([2, 1, 0], "b"), depth=3)
    assert h.search("q", 3)[0] == 1 or h.search("q", 3)[:2] == [0, 2]  # symmetric ties
    h2 = Hybrid(Fixed([5, 1, 2], "a"), Fixed([1, 6, 7], "b"), depth=3)
    assert h2.search("q", 1) == [1]  # ranked by both lists beats a single first place


def test_bm25_finds_the_matching_chunk():
    chunks = [chunk(0, text="random access preamble transmission"),
              chunk(1, text="scheduling request sr-TransMax counter"),
              chunk(2, text="power headroom report type 1")]
    assert BM25(chunks).search("SR transmissions counter", 1) == [1]
