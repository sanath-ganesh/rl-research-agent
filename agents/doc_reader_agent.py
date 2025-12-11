
class DocReaderAgent:
    """
    In this synthetic setup, documents are already plain text,
    so "reading" just passes them through. In a real system,
    this would fetch and chunk the content.
    """

    def read(self, doc_text):
        # Here we could imagine extracting sections, but we just return as-is.
        return doc_text
