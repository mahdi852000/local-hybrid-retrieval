import pytest

from src.models.page import Page
from src.preprocessing.text_chunker import TextChunker


def test_chunk_with_overlap():
    page = Page(
        document_id="doc-1",
        page_number=1,
        text="one two three four five six seven eight"
    )

    chunker = TextChunker(
        chunk_size=4,
        overlap=2
    )

    chunks = chunker.chunk([page])

    assert len(chunks) == 3

    assert chunks[0].text == "one two three four"
    assert chunks[1].text == "three four five six"
    assert chunks[2].text == "five six seven eight"

    assert [c.chunk_index for c in chunks] == [0, 1, 2]

    assert all(c.document_id == "doc-1" for c in chunks)
    assert all(c.page_number == 1 for c in chunks)

    assert len({c.id for c in chunks}) == 3


def test_empty_text():
    page = Page(
        document_id="doc-1",
        page_number=1,
        text="   \n\t  "
    )

    chunker = TextChunker()

    assert chunker.chunk([page]) == []


@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (0, 0),
        (-1, 0),
        (4, -1),
        (4, 4),
        (4, 5)
    ]
)
def test_invalid_configuration(chunk_size, overlap):
    with pytest.raises(ValueError):
        TextChunker(
            chunk_size=chunk_size,
            overlap=overlap
        )