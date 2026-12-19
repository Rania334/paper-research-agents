# Paper research agents

Ask a question about computer vision research. Agents search 300 arXiv abstracts and write a short answer where every sentence points to a real quote.

I built the same task two ways, to compare a team with a boss and a team without one:

| Design | How it works | Trade-off |
|---|---|---|
| [Centralised](research/central.py) | A planner splits the question, and researchers work in parallel | Covers more, but the plan is fixed before anyone reads |
| [Decentralised](research/handoff.py) | Each agent does its part, then picks who goes next | Can follow a lead, but may stop too early and needs a limit |

```
centralised:    planner --> researcher, researcher, ... --> writer
decentralised:  methods <--> evidence <--> critic --> writer
```

Both use LangGraph, the same search and the same checks.

## Stopping made-up answers

1. Each finding must copy a quote from a paper the agent was shown.
2. Plain code checks that the quote really is in that abstract. If it is not, the finding is dropped before the writer sees it.
3. A sentence that points to no checked finding is left out of the answer.
4. If nothing survives, the answer is "The papers in this library do not answer that."

This proves the quote is real. It does not prove that the claim reads the quote correctly.

## Which search works best?

The test has 40 questions, each with one known paper. 28 describe a paper in different words, and 12 use a method's name.

| Search | Right paper first | In the top 5 | MRR@10 |
|---|---|---|---|
| Words (BM25) | 18 of 40 | 25 of 40 | 0.53 |
| **Meaning (embeddings in Qdrant)** | **26 of 40** | **37 of 40** | **0.76** |
| Both, merged with rank fusion | 23 of 40 | 33 of 40 | 0.68 |

I expected the mix to win, but it did worse. On reworded questions, word search ranked the wrong papers highly and pulled the mix down. On names, all three were perfect. So the default is search by meaning.

The set is small, so treat this as a guide for this library only.

## Which design works better?

I ran both once on the 28 reworded questions, using Claude Haiku 5.5.

| | Centralised | Decentralised |
|---|---|---|
| Cited the known paper | 27 of 28 | 24 of 28 |
| Findings with a checked quote | 167 | 71 |
| Findings rejected by the quote check | 0 | 1 |
| Model calls | 140 | 61 |
| Total cost | $0.057 | $0.030 |

The centralised design found more, for about twice the cost. The decentralised team rarely worked as a team: in 21 of 28 questions, the first agent finished alone. When its first search missed the paper, it often had no second chance.

A gap of three questions is small, and these are one-paper questions. Harder questions that need several papers could turn out differently.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q          # needs no API key
python -m evals.search       # rebuilds the search results above, also free
```

To ask questions, set `ANTHROPIC_API_KEY`, then start the API and open http://localhost:8000/docs:

```bash
uvicorn --factory research.api:from_env
```

| Route | Use |
|---|---|
| `POST /ask` | Ask a question. Choose `central` or `handoff`, and optionally a first year |
| `GET /search` | Search only, with no language model |
| `GET /counts/topic` | Papers per topic or year, from SQL |

To repeat the comparison of the two designs, run `python -m evals.compare --model claude-haiku-5-5`. It calls the real model, so it costs money.

## Limits

- It reads abstracts, not full papers.
- The API has no login or rate limit, so run it on your own computer only.

## Data

Abstracts come from arXiv, which releases its metadata under CC0. `python -m scripts.fetch_papers` downloads them again. Thank you to arXiv for use of its open access interoperability.

Code: MIT licence.

---

More of my work: [rania334.github.io/portfolio](https://rania334.github.io/portfolio/)
