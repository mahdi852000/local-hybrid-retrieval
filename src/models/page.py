from dataclasses import dataclass


@dataclass
class Page:
    document_id: str
    page_number: int | None
    text: str