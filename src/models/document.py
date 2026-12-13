from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    id: str
    file_name: str
    file_path: Path
    file_type: str


