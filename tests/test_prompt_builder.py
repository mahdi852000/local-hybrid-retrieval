import pytest

from src.generation.prompt_builder import PromptBuilder


def test_prompt_contains_query():

    builder = PromptBuilder()

    prompt = builder.build(
        query="What is OPC UA?",
        context="OPC UA enables industrial interoperability."
    )

    assert "What is OPC UA?" in prompt


def test_prompt_contains_context():

    builder = PromptBuilder()

    context = "[S1] OPC UA enables industrial interoperability."

    prompt = builder.build(
        query="What is OPC UA?",
        context=context
    )

    assert context in prompt


def test_prompt_contains_instructions():

    builder = PromptBuilder()

    prompt = builder.build(
        query="What is OPC UA?",
        context="Example context"
    )

    assert "Answer using only the provided context." in prompt
    assert "Do not invent information." in prompt
    assert "Cite supporting sources" in prompt


def test_empty_query():

    builder = PromptBuilder()

    with pytest.raises(ValueError):
        builder.build(
            query="  ",
            context="Example context"
        )


def test_empty_context():

    builder = PromptBuilder()

    prompt = builder.build(
        query="What is OPC UA?",
        context=""
    )

    assert "If the context is insufficient" in prompt
    assert "What is OPC UA?" in prompt