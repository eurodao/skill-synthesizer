from __future__ import annotations

from typing import Protocol

from skill_synthesizer.synthesis_format.perception import ReasonSegmentation
from skill_synthesizer.synthesis_format.perception_evidence import PerceptionEvidence
from skill_synthesizer.synthesis_format.understanding import SkillUnderstanding


class Reasoner(Protocol):
    def reason(
        self, evidence: PerceptionEvidence
    ) -> tuple[ReasonSegmentation, SkillUnderstanding]:
        """Interpret perception evidence and return step segmentation and understanding."""
        ...
