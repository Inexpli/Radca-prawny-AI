import unittest

from config import CONFIG, DATA_SOURCES, UI_MAX_NEW_TOKENS
from ingest_data import clean_noise, parse_legal_act
from rag_utils import generation_token_budget, truncate_reranker_query


class WordTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(tokens)


class ArticleParsingTests(unittest.TestCase):
    def test_article_number_variants_remain_separate(self):
        text = """## Rozdział I
Art. 22. Pierwszy.
- Art. 22 [1a] . Drugi.
**Art. 385^2.** Trzeci.
Art. 556 1 . Czwarty.
Art. 556². Piąty.
2. Art. 63. Szósty.
Art. 43ba. Siódmy.
Art. 67 [18] . Ósmy.
"""
        articles = parse_legal_act(clean_noise(text), "Test")
        self.assertEqual(
            [article["metadata"]["article"] for article in articles],
            ["Art. 22", "Art. 22¹a", "Art. 385²", "Art. 556¹",
             "Art. 556²", "Art. 63", "Art. 43ba", "Art. 67¹⁸"],
        )
        self.assertIn("Piąty", articles[4]["text"])

    def test_chapter_belongs_to_its_article(self):
        articles = parse_legal_act(
            "## Rozdział I\nArt. 1. Treść.\n## Rozdział II\nArt. 2. Treść.", "Test"
        )
        self.assertEqual(
            [article["metadata"]["chapter"] for article in articles],
            ["Rozdział I", "Rozdział II"],
        )

    def test_noise_does_not_hide_indexed_articles(self):
        text = "Art. 1. Treść.\nOpracowano na podstawie ustawy\nPominięte.\nArt. 2 [1] . Dalej."
        articles = parse_legal_act(clean_noise(text), "Test")
        self.assertEqual(len(articles), 2)
        self.assertNotIn("Pominięte", articles[0]["text"])
        self.assertEqual(articles[1]["metadata"]["article"], "Art. 2¹")


class RagLimitsTests(unittest.TestCase):
    def test_short_query_unchanged(self):
        self.assertEqual(truncate_reranker_query("a  b", WordTokenizer(), 3), "a  b")

    def test_long_query_keeps_both_ends(self):
        self.assertEqual(truncate_reranker_query("a b c d e f", WordTokenizer(), 4), "a b e f")
        self.assertEqual(truncate_reranker_query("a b c", WordTokenizer(), 1), "a")
        with self.assertRaises(ValueError):
            truncate_reranker_query("a", WordTokenizer(), 0)

    def test_generation_respects_context(self):
        self.assertEqual(generation_token_budget(3072, 8192, 4000), 3072)
        self.assertEqual(generation_token_budget(3072, 8192, 8000), 192)
        with self.assertRaises(ValueError):
            generation_token_budget(100, 8192, 8192)
        with self.assertRaises(ValueError):
            generation_token_budget(0, 8192, 100)

    def test_defaults_fit_ui_and_reranker(self):
        default = CONFIG["GENERATING_CONFIG"]["max_new_tokens"]
        self.assertLessEqual(UI_MAX_NEW_TOKENS["min"], default)
        self.assertLessEqual(default, UI_MAX_NEW_TOKENS["max"])
        self.assertLess(CONFIG["RAG"]["RERANKER_QUERY_MAX_TOKENS"], CONFIG["RAG"]["RERANKER_MAX_LENGTH"])
        self.assertTrue(all(source["url"].startswith("https://api.sejm.gov.pl/") for source in DATA_SOURCES))


if __name__ == "__main__":
    unittest.main()
