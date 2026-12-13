from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from src.models.document import Document


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

    def load_documents(self, directory: Path) -> list[Document]:

        if not directory.is_dir():
            raise NotADirectoryError(directory)

        documents = []

        for file_path in sorted(directory.rglob("*")):

            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue

            document = Document(
                id=str(uuid5(
                    NAMESPACE_URL,
                    file_path.relative_to(directory).as_posix()
                )),
                file_name=file_path.name,
                file_path=file_path,
                file_type=file_path.suffix.lower().lstrip(".")
            )

            documents.append(document)

        return documents
