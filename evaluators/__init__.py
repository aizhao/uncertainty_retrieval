# evaluators/__init__.py

from evaluators.tirg_evaluator import SimpleEvaluator
from evaluators.cirr_evaluator import CIRREvaluator


def get_evaluator_cls(configs):
    evaluator_code = configs["evaluator"]

    if evaluator_code == "simple":
        return SimpleEvaluator
    elif evaluator_code == "cirr":
        return CIRREvaluator
    else:
        raise ValueError(
            "There's no evaluator that has {} as a code".format(evaluator_code)
        )