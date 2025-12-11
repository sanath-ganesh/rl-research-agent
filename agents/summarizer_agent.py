import textwrap


class SummarizerAgent:
    """
    Simple heuristic summarizer that truncates documents and keeps key phrases.
    """

    def summarize(self, docs, max_words=20):
        """
        docs: list of document strings
        returns: short summary string
        """
        if not docs:
            return ""

        # concatenate docs with separation
        full_text = " ".join(docs)
        tokens = full_text.split()
        if len(tokens) <= max_words:
            summary = full_text
        else:
            summary = " ".join(tokens[:max_words]) + " ..."

        # Wrap to make it nicer in logs (optional)
        return textwrap.shorten(summary, width=200, placeholder=" ...")
