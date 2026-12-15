import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from retriever import chunk_pages, is_relevant, split_text


class TestChunking(unittest.TestCase):
    def test_short_text_one_chunk(self):
        chunks = split_text("Plants make food by photosynthesis.", page=3)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page"], 3)

    def test_long_text_multiple_chunks_with_overlap(self):
        text = " ".join(f"word{i}" for i in range(500))
        chunks = split_text(text, page=1, chunk_size=200, overlap=50)
        self.assertGreater(len(chunks), 1)
        # consecutive chunks overlap: last words of chunk 0 appear in chunk 1
        tail = chunks[0]["text"].split()[-3:]
        self.assertTrue(all(w in chunks[1]["text"] for w in tail))

    def test_empty_text_no_chunks(self):
        self.assertEqual(split_text("   ", page=1), [])

    def test_chunk_pages_preserves_page_numbers(self):
        pages = [{"page": 1, "text": "Alpha text."},
                 {"page": 7, "text": "Beta text from page seven."}]
        chunks = chunk_pages(pages)
        self.assertEqual({c["page"] for c in chunks}, {1, 7})


class TestSentenceChunksAndRelevance(unittest.TestCase):
    def test_chunks_prefer_sentence_boundaries(self):
        sentences = " ".join(f"Sentence number {i} explains a concept clearly." for i in range(40))
        chunks = split_text(sentences, page=1, chunk_size=200, overlap=40)
        self.assertGreater(len(chunks), 1)
        # all but the last chunk should end at a sentence boundary
        for chunk in chunks[:-1]:
            self.assertTrue(chunk["text"].rstrip().endswith("."), chunk["text"][-30:])

    def test_relevance_gate(self):
        self.assertTrue(is_relevant([{"score": 0.72}]))
        self.assertFalse(is_relevant([{"score": 0.05}]))
        self.assertFalse(is_relevant([]))


if __name__ == "__main__":
    unittest.main()
