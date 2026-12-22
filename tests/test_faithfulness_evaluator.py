import json

from unittest.mock import Mock

import pytest

from src.generation.ollama_client import OllamaClient
from src.evaluation.faithfulness_evaluator import (
    FaithfulnessEvaluator
)


def test_faithfulness_score():

    judge = Mock(spec=OllamaClient)

    judge.generate.return_value = json.dumps({
        "claims": [
            {
                "claim": "OPC UA supports interoperability.",
                "supported": True,
                "evidence": "OPC UA supports interoperability."
            },
            {
                "claim": "OPC UA uses blockchain.",
                "supported": False,
                "evidence": ""
            }
        ]
    })

    evaluator = FaithfulnessEvaluator(judge)

    result = evaluator.evaluate(
        answer="OPC UA supports interoperability and uses blockchain.",
        context="OPC UA supports interoperability."
    )

    assert result.score == 0.5
    assert len(result.claims) == 2


def test_no_claims():

    judge = Mock(spec=OllamaClient)

    judge.generate.return_value = '{"claims": []}'

    result = FaithfulnessEvaluator(judge).evaluate(
        answer="Insufficient information.",
        context=""
    )

    assert result.score is None


def test_invalid_json():

    judge = Mock(spec=OllamaClient)

    judge.generate.return_value = "Invalid response"

    evaluator = FaithfulnessEvaluator(judge)

    with pytest.raises(RuntimeError):

        evaluator.evaluate(
            answer="Example answer",
            context="Example context"
        )


def test_invalid_claim_structure():

    judge = Mock(spec=OllamaClient)

    judge.generate.return_value = json.dumps({
        "claims": [
            {
                "claim": "Example claim",
                "supported": "false",
                "evidence": ""
            }
        ]
    })

    evaluator = FaithfulnessEvaluator(judge)

    with pytest.raises(RuntimeError):

        evaluator.evaluate(
            answer="Example answer",
            context="Example context"
        )