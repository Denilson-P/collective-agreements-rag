"""Deterministically validate collective bargaining document content."""

import re
import unicodedata


class CollectiveAgreementValidator:
    """Reject unrelated uploads before object storage and vector indexing.

    Requires explicit identification of a collective agreement or amendment
    plus independent evidence of labor-negotiation structure. The validation
    is conservative and is not a legal authenticity or validity check.
    """

    _INSTRUMENT = re.compile(
        r"\b(?:convencao|acordo)\s+coletiv[oa]\s+(?:de\s+)?trabalho\b"
        r"|\btermo\s+aditivo\s+(?:a|ao|da|do)\s+"
        r"(?:convencao|acordo)\s+coletiv[oa]\b"
        r"|\binstrumento\s+coletivo\s+de\s+trabalho\b"
    )
    _STRUCTURE = (
        re.compile(r"\bclausula\s+(?:[a-z]+|[0-9]+)\b"),
        re.compile(r"\bsindicat(?:o|os|al|ais)\b"),
        re.compile(r"\bcategoria\s+(?:profissional|economica|laboral)\b"),
        re.compile(r"\b(?:vigencia|data\s+base)\b"),
        re.compile(r"\b(?:empregadores|empregados|trabalhadores)\b"),
    )

    @staticmethod
    def _normalize(content: str) -> str:
        """Normalize accents and whitespace for reliable text matching.

        Args:
            content: Extracted document text.

        Returns:
            str: Lowercase unaccented text with normalized whitespace.
        """
        decomposed = unicodedata.normalize("NFKD", content)
        plain = "".join(char for char in decomposed if not unicodedata.combining(char))
        return " ".join(plain.lower().split())

    def validate(self, content: str) -> None:
        """Validate that extracted content resembles a bargaining instrument.

        Args:
            content: Text extracted from a candidate upload.

        Raises:
            ValueError: If there is no identifiable collective instrument
                supported by independent labor-document structure.
        """
        normalized = self._normalize(content)
        if not self._INSTRUMENT.search(normalized):
            raise ValueError(
                "O arquivo não parece ser uma convenção ou acordo coletivo "
                "de trabalho. Envie um instrumento coletivo válido."
            )

        evidence = sum(bool(pattern.search(normalized)) for pattern in self._STRUCTURE)
        if evidence < 2:
            raise ValueError(
                "O documento menciona um instrumento coletivo, mas não apresenta "
                "estrutura suficiente (cláusulas, sindicato, categoria ou vigência)."
            )
