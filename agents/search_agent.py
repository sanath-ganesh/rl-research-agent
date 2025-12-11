import re


class SearchAgent:
    """
    Simple synthetic search agent.

    We assume questions look like:
        "What is the code for item i?"
    and the correct answer is:
        "CODE_i"

    Each search method returns a list of "documents" (strings)
    that embed the correct code in slightly different ways.
    """

    def __init__(self):
        pass

    def _extract_item_index(self, query):
        """
        Parse trailing integer from the query, e.g.,
        "What is the code for item 7?" -> 7
        """
        m = re.search(r"(\d+)\??$", query.strip())
        if m:
            return int(m.group(1))
        return None

    def _make_doc(self, source_name, query):
        idx = self._extract_item_index(query)
        if idx is None:
            # fallback generic doc
            return f"{source_name} document: no specific item index found for query '{query}'."

        code = f"CODE_{idx}"
        return f"{source_name} document: The code for item {idx} is {code}. Remember: {code}."

    def search_web(self, query):
        """
        Pretend to query a web search engine.
        """
        doc = self._make_doc("WEB", query)
        return [doc]

    def search_local(self, query):
        """
        Pretend to query a local corpus / vector DB.
        """
        doc = self._make_doc("LOCAL", query)
        return [doc]

    def search_scholar(self, query):
        """
        Pretend to query an academic search engine.
        """
        doc = self._make_doc("SCHOLAR", query)
        return [doc]
