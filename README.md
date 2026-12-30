
# MiniSearch
A small bilingual (English / Persian) search engine written in Python with FastAPI.
The ranking algorithms are implemented from scratch, without search libraries.

## Features
- Inverted index with **BM25** and **TF-IDF cosine similarity** ranking
- Text normalization for English and Persian
- Explainable results: see how much each query term added to every score
- REST API with automatic documentation, plus a small web interface
- Unit tests and a reproducible evaluation script


## API

| Method     | Path                                      | Description |

| GET        | `/api/search?q=graph&method=bm25&top_k=5` | Ranked results |
| POST       | `/api/documents`                           | Add a document: `{"title": "...", "text": "..."}` |

## Project structure

```
app/engine.py     indexing and ranking (no third-party code)
app/loader.py     loads the sample data
app/main.py       FastAPI endpoints
app/static/       web interface
data/             sample documents and labelled queries
tests/            unit tests
evaluate.py       ranking comparison
```


## Evaluation

`python evaluate.py` on 21 documents and 12 hand-labelled queries:

| Method       | MRR       | Recall@3 |
| TF-IDF       | 0.958      | 1.000 |
| BM25         | 1.000     | 1.000 |

The dataset is tiny and written for this demo, so these numbers only check that
the system behaves sensibly. They do not show that one method is better in general.

## Tests

```bash
python -m unittest -v
```

## Limitations and future work
- Documents added through the API are kept in memory and lost on restart.
- No stemming, so "path" and "paths" are different terms.
- TF-IDF recomputes document norms on each query, which will not scale.
- Next steps: persistence, stemming, a public benchmark, and embedding-based retrieval.

## Author
Darya kordeh
