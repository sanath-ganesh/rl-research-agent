import re


class CriticAgent:
    """
    Simple critic that scores text based on whether
    it appears to contain a CODE_ token and has reasonable length.
    """

    def score(self, text):
        """
        Returns a score in [0,1].
        Heuristics:
        - If it contains CODE_<digits>: +0.5
        - If length is between 3 and 50 tokens: +0.5
        """
        if not text:
            return 0.0

        tokens = text.split()
        length_score = 0.0
        if 3 <= len(tokens) <= 50:
            length_score = 0.5

        code_score = 0.0
        if re.search(r"\bCODE_\d+\b", text):
            code_score = 0.5

        return min(1.0, length_score + code_score)
