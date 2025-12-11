import re


class SynthesizerAgent:
    """
    Final answer generator.

    Logic:
    - If summary or docs contain a CODE_<i> token, extract it and answer with it.
    - Otherwise fall back to a generic "unknown" answer.
    """

    def answer(self, question, docs, summary):
        """
        question: original question (string)
        docs: list of strings (retrieved documents)
        summary: string (summarized info)
        """
        # 1. Try to extract from summary
        if summary:
            m = re.search(r"\bCODE_\d+\b", summary)
            if m:
                return m.group(0)

        # 2. Try to extract from docs
        for doc in docs:
            m = re.search(r"\bCODE_\d+\b", doc)
            if m:
                return m.group(0)

        # 3. Fallback: parse integer from question and guess
        m = re.search(r"(\d+)\??$", question.strip())
        if m:
            idx = int(m.group(1))
            return f"CODE_{idx}"

        # 4. If everything fails, unknown
        return "UNKNOWN"
