from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric
)

from deepeval.test_case import LLMTestCase


class DeepEvalEvaluator:

    def __init__(self, ground_truth_map):

        self.gt = ground_truth_map

        self.answer_metric = AnswerRelevancyMetric(
            threshold=0.5
        )

        self.faithfulness_metric = FaithfulnessMetric(
            threshold=0.5
        )

        self.hallucination_metric = HallucinationMetric(
            threshold=0.5
        )

    def evaluate(self, result):

        query = result.get("query", "")

        response = result.get("response", "")

        context = result.get("context", [])

        expected = self.gt.get(query, "")

        test_case = LLMTestCase(
            input=query,
            actual_output=response,
            expected_output=expected,
            retrieval_context=context
        )

        self.answer_metric.measure(test_case)

        self.faithfulness_metric.measure(test_case)

        self.hallucination_metric.measure(test_case)

        return {

            "answer_relevancy":
                self.answer_metric.score,

            "faithfulness":
                self.faithfulness_metric.score,

            "hallucination":
                self.hallucination_metric.score
        }