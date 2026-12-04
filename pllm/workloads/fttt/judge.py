"""Nominal typed judge implementations for the FTTT host boundary."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from pllm.host import Completion, ControlReason
from pllm.workloads.fttt.types import (
    FTTTJudgeResult,
)


class FTTTJudge(ABC):
    """Judges one completion; implementations run on the host, outside the task graph."""

    @abstractmethod
    def judge(self, completion: Completion) -> FTTTJudgeResult:
        raise NotImplementedError


class FTTTDefaultJudge(FTTTJudge):
    def judge(self, completion: Completion) -> FTTTJudgeResult:
        text = completion.text.strip().lower()
        words = set(re.findall(r"[a-z0-9_']+", text))
        negative = {
            "not",
            "no",
            "never",
            "neither",
            "cannot",
            "can't",
            "isn't",
            "wasn't",
            "aren't",
            "doesn't",
            "don't",
            "didn't",
            "won't",
            "unsolved",
            "unsuccessful",
            "fail",
            "failed",
            "failure",
            "incorrect",
            "wrong",
            "error",
            "bad",
            "mistake",
        }
        if words & {"correct", "passed", "success", "solved"} and not words & negative:
            return FTTTJudgeResult(
                True,
                1.0,
                "correct",
                (),
                "correct",
                "fttt_default",
                ControlReason.CORRECT_OUTPUT.value,
            )
        if completion.finish_reason.value != "stop":
            feedback = "Generation did not finish cleanly: " + completion.finish_reason.value + "."
        else:
            feedback = "Your answer is incorrect."
        return FTTTJudgeResult(
            False,
            0.0,
            feedback,
            (),
            "incorrect",
            "fttt_default",
            "",
        )


__all__ = ["FTTTDefaultJudge", "FTTTJudge"]
