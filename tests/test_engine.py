
import unittest

from app.engine import Document, SearchEngine, tokenize


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_removes_stopwords(self):
        self.assertEqual(tokenize("The Graph and THE tree"), ["graph", "tree"])

    def test_unifies_arabic_and_persian_letters(self):
        self.assertEqual(tokenize("كتابي"), tokenize("کتابی"))


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.engine = SearchEngine()
        self.engine.add(Document(1, "Graphs", "shortest path in a graph"))
        self.engine.add(Document(2, "Sorting", "sort an array quickly"))

    def test_both_methods_rank_the_matching_document_first(self):
        for method in ("bm25", "tfidf"):
            self.assertEqual(self.engine.search("graph path", method)[0].document.id, 1)

    def test_score_is_the_sum_of_term_scores(self):
        result = self.engine.search("graph path")[0]
        self.assertAlmostEqual(result.score, sum(result.term_scores.values()))

    def test_unknown_words_return_nothing(self):
        self.assertEqual(self.engine.search("quantum"), [])

    def test_duplicate_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.add(Document(1, "Again", "text"))


if __name__ == "__main__":
    unittest.main()
