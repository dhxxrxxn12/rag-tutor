import math
import os
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from voice_input import clean_question, is_silent


def _wav(path, samples):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"".join(struct.pack("<h", s) for s in samples))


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

    def test_silence_gate(self):
        with tempfile.TemporaryDirectory() as d:
            silent = os.path.join(d, "s.wav")
            _wav(silent, [0] * 1600)
            self.assertTrue(is_silent(silent))
            loud = os.path.join(d, "l.wav")
            _wav(loud, [int(20000 * math.sin(i / 10)) for i in range(1600)])
            self.assertFalse(is_silent(loud))

    def test_empty(self):
        self.assertEqual(clean_question(""), "")
        self.assertEqual(clean_question(None), "")


if __name__ == "__main__":
    unittest.main()
