import numpy as np
import pytest
from fastapi.testclient import TestClient

from research import central, handoff
from research.api import create_app
from research.central import Findings, Plan
from research.evidence import Finding, problem
from research.handoff import MAX_TURNS, Turn
from research.llm import NoAnswer
from research.steps import NOT_FOUND, Draft, Sentence
from research.store import Library, Paper, fuse, load_papers, words

PAPERS = [
    Paper("1", "Fast poses", "We estimate human poses on a phone at 30 frames per second. Accuracy drops in the dark.", 2020, "pose"),
    Paper("2", "Lane finder", "A network that finds road lanes in rain and at night using few labels.", 2022, "lanes"),
    Paper("3", "Depth from one photo", "We predict depth from a single photo without any depth labels.", 2018, "depth"),
]
POSE = Finding(claim="Poses run on a phone.", paper_id="1", quote="We estimate human poses on a phone at 30 frames per second")
LANE = Finding(claim="Lanes are found at night.", paper_id="2", quote="finds road lanes in rain and at night")
FAKE = Finding(claim="Poses run at 500 fps.", paper_id="1", quote="We estimate human poses at 500 frames per second")


def count_words(texts, is_question):
    """A tiny stand-in for the embedding model: hashes words into 64 slots."""
    out = np.zeros((len(texts), 64)) + 1e-3
    for row, text in zip(out, texts):
        for w in words(text):
            row[sum(map(ord, w)) % 64] += 1
    return out


@pytest.fixture(scope="module")
def library():
    return Library(PAPERS, count_words)


class Scripted:
    """A stand-in for the language model. `replies` maps each answer shape to a list or a function."""

    def __init__(self, **replies):
        self.replies, self.prompts = replies, []

    def ask(self, system, prompt, shape):
        self.prompts.append((shape.__name__, prompt))
        reply = self.replies[shape.__name__]
        return reply(prompt) if callable(reply) else reply.pop(0)


def draft(*numbers):
    return Draft(sentences=[Sentence(text=f"Sentence {i}.", findings=n) for i, n in enumerate(numbers, start=1)])


def test_a_real_quote_passes_whatever_its_spacing_and_case():
    shown = {"1": PAPERS[0]}
    assert problem(POSE, shown) is None
    assert problem(POSE.model_copy(update={"quote": '"we estimate  HUMAN poses\non a phone"'}), shown) is None


@pytest.mark.parametrize("change, why", [
    ({"quote": "We estimate human poses on a phone at 60 frames"}, "not in the abstract"),
    ({"quote": "at 30 frames per sec"}, "not in the abstract"),
    ({"quote": "on a phone"}, "too short"),
    ({"quote": ""}, "too short"),
    ({"paper_id": "2"}, "not given"),
])
def test_a_wrong_quote_is_caught(change, why):
    assert why in problem(POSE.model_copy(update=change), {"1": PAPERS[0]})


def test_fusion_prefers_what_both_lists_like():
    assert fuse([["a", "b", "c"], ["b", "d", "a"]])[:2] == ["b", "a"]
    assert fuse([["a", "b"], []]) == ["a", "b"]


@pytest.mark.parametrize("mode", ["hybrid", "meaning", "words"])
def test_search_finds_the_right_paper(library, mode):
    assert library.search("road lanes at night", 1, mode)[0].id == "2"
    assert {p.id for p in library.search("photo depth human lanes", 3, mode, since=2020)} <= {"1", "2"}


def test_word_search_returns_nothing_without_a_match(library):
    assert library.search("zebra", 3, "words") == []


def test_counts(library):
    assert library.counts("year") == {"2018": 1, "2020": 1, "2022": 1}


def test_central_answers_each_part_and_cites(library):
    def research(prompt):
        return Findings(findings=[LANE] if "Question: lanes" in prompt else [POSE])

    llm = Scripted(Plan=[Plan(parts=["human poses phone", "lanes road night", " "])], Findings=research,
                   Draft=lambda prompt: draft([1], [2]))
    r = central.answer(llm, library, "poses and lanes?")
    assert r.path == ["planner", "researcher", "researcher", "writer"]
    assert {f.paper_id for f in r.findings} == {"1", "2"} and "[1]" in r.answer and "[2]" in r.answer


def test_an_invented_quote_never_reaches_the_writer(library):
    llm = Scripted(Plan=[Plan(parts=["human poses phone"])], Findings=[Findings(findings=[FAKE, POSE])], Draft=[draft([1])])
    r = central.answer(llm, library, "how fast?")
    assert r.findings == [POSE] and "not in the abstract" in r.rejected[0]
    assert "500" not in llm.prompts[-1][1]


def test_with_no_evidence_the_answer_says_so(library):
    llm = Scripted(Plan=[Plan(parts=["poses"])], Findings=[Findings(findings=[FAKE])], Draft=[])
    r = central.answer(llm, library, "how fast?")
    assert r.answer == NOT_FOUND and "Draft" not in [name for name, _ in llm.prompts]


def test_sentences_without_a_source_are_left_out(library):
    llm = Scripted(Plan=[Plan(parts=["poses"])], Findings=[Findings(findings=[POSE])], Draft=[draft([1], [], [7], [0])])
    r = central.answer(llm, library, "how fast?")
    assert r.answer == "Sentence 1. [1]" and len(r.rejected) == 3


def test_handoff_agents_choose_who_goes_next(library):
    llm = Scripted(Turn=[Turn(findings=[POSE], next="critic", search="lanes at night"),
                         Turn(findings=[LANE], next="finish", search="")], Draft=[draft([1, 2])])
    r = handoff.answer(llm, library, "human poses on a phone?")
    assert r.path == ["methods", "critic", "writer"]
    assert "This search: lanes at night" in llm.prompts[1][1] and "Poses run on a phone." in llm.prompts[1][1]
    assert r.answer == "Sentence 1. [1, 2]"


def test_handoff_always_stops(library):
    llm = Scripted(Turn=lambda prompt: Turn(findings=[], next="evidence", search="more"))
    r = handoff.answer(llm, library, "go round forever")
    assert len(r.path) == MAX_TURNS + 1 and r.answer == NOT_FOUND


def test_both_designs_respect_the_year(library):
    plan = Scripted(Plan=[Plan(parts=["depth photo"])], Findings=[Findings(findings=[])])
    turn = Scripted(Turn=[Turn(findings=[], next="finish", search="")])
    for design, llm in ((central, plan), (handoff, turn)):
        design.answer(llm, library, "depth from a photo", since=2020)
        assert 'id="3"' not in llm.prompts[-1][1]


def test_api(library):
    llm = Scripted(Plan=lambda p: Plan(parts=["human poses"]), Findings=lambda p: Findings(findings=[POSE]), Draft=lambda p: draft([1]))
    client = TestClient(create_app(library, llm))
    assert client.post("/ask", json={"question": "how fast are poses?"}).json()["answer"] == "Sentence 1. [1]"
    assert client.get("/search", params={"q": "road lanes", "k": 1}).json()[0]["url"] == "https://arxiv.org/abs/2"
    assert client.get("/counts/topic").json()["pose"] == 1
    assert client.get("/counts/title").status_code == 422
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_api_reports_a_model_failure(library):
    def refuse(prompt):
        raise NoAnswer("refusal")

    assert TestClient(create_app(library, Scripted(Plan=refuse))).post("/ask", json={"question": "anything"}).status_code == 502


def test_the_paper_file_is_clean():
    papers = load_papers()
    assert len(papers) == len({p.id for p in papers}) > 200
    assert all(len(p.abstract) > 200 and p.title and p.year > 1990 for p in papers)
