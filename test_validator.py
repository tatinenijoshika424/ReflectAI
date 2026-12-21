
import unittest

from validator import validate_evidence


class TestEvidenceValidator(unittest.TestCase):

    def test_valid_quote(self):

        result = validate_evidence(
            'The writer said "I felt nervous".',
            "I felt nervous before the meeting."
        )

        self.assertTrue(result["valid"])


    def test_fabricated_quote(self):

        result = validate_evidence(
            'The writer said "I felt angry".',
            "I felt nervous before the meeting."
        )

        self.assertFalse(result["valid"])


    def test_historical_evidence(self):

        result = validate_evidence(
            'Previously, the writer said "I felt proud".',
            "Today was an ordinary day.",
            matches=[
                {
                    "id": 1,
                    "reflection": "I felt proud yesterday."
                }
            ]
        )

        self.assertTrue(result["valid"])


    def test_multiple_quotes(self):

        result = validate_evidence(
            '"I felt nervous" and "I felt angry".',
            "I felt nervous before the meeting."
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["quotes_checked"], 2
        )


    def test_no_quotes(self):

        result = validate_evidence(
            "Insufficient evidence.",
            "Today was an ordinary day."
        )

        self.assertTrue(result["valid"])


if __name__ == "__main__":

    unittest.main(verbosity=2)
