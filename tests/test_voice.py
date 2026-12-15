import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from voice_input import clean_question


class TestCleanQuestion(unittest.TestCase):
    def test_adds_question_mark(self):
        self.assertEqual(clean_question("what gas do plants absorb"),
                         "what gas do plants absorb?")

    def test_keeps_existing_question_mark(self):
        self.assertEqual(clean_question("When did the revolution start?"),
                         "When did the revolution start?")

    def test_collapses_whitespace(self):
        self.assertEqual(clean_question("  what   is   photosynthesis  "),
                         "what is photosynthesis?")

    def test_silence_hallucination_filtered(self):
        # Whisper outputs rows of dots on silence (seen in AppTest clicking)
        self.assertEqual(clean_question(". . . . . ."), "")
        self.assertEqual(clean_question("Thank you."), "")

    def test_empty(self):
        self.assertEqual(clean_question(""), "")
        self.assertEqual(clean_question(None), "")


if __name__ == "__main__":
    unittest.main()
