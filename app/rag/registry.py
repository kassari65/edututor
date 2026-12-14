"""Multi-subject & persona configuration registry loaded from `subjects/*.yaml`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PersonaSummary:
    persona_id: str
    display_name: str
    profile_path: Path
    source_ids: tuple[str, ...]
    profile: dict[str, Any]


@dataclass(frozen=True)
class SubjectConfig:
    subject_id: str
    display_name: str
    display_name_vi: str
    tier: str
    evaluation_scope: str
    description: str
    knowledge_collection: str
    persona_collection: str
    personas: dict[str, PersonaSummary]
    eval_path: Path


class SubjectRegistry:
    """In-memory config-driven registry supporting arbitrary subjects and lecturer personas."""

    def __init__(self, repo_root: Path, subjects_dir: str = "subjects") -> None:
        self._repo_root = repo_root
        self._subjects_dir = (
            Path(subjects_dir) if Path(subjects_dir).is_absolute() else repo_root / subjects_dir
        )
        self._subjects: dict[str, SubjectConfig] = {}
        self.reload()

    def reload(self) -> None:
        self._subjects.clear()
        if not self._subjects_dir.exists():
            return
        for yaml_path in sorted(self._subjects_dir.glob("*.yaml")):
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if not raw or "subject_id" not in raw:
                continue
            personas: dict[str, PersonaSummary] = {}
            for p_raw in raw.get("personas", []):
                p_path = self._repo_root / p_raw["profile_path"]
                profile = (
                    json.loads(p_path.read_text(encoding="utf-8"))
                    if p_path.exists()
                    else {"persona_id": p_raw["persona_id"], "display_name": p_raw["display_name"]}
                )
                personas[p_raw["persona_id"]] = PersonaSummary(
                    persona_id=p_raw["persona_id"],
                    display_name=p_raw["display_name"],
                    profile_path=p_path,
                    source_ids=tuple(p_raw.get("source_ids", [])),
                    profile=profile,
                )

            cols = raw.get("collections", {})
            sid = raw["subject_id"]
            self._subjects[sid] = SubjectConfig(
                subject_id=sid,
                display_name=raw.get("display_name", sid),
                display_name_vi=raw.get("display_name_vi", raw.get("display_name", sid)),
                tier=raw.get("tier", "secondary"),
                evaluation_scope=raw.get("evaluation_scope", "demo"),
                description=str(raw.get("description", "")).strip(),
                knowledge_collection=cols.get("knowledge", f"edututor_{sid}_knowledge"),
                persona_collection=cols.get("persona", f"edututor_{sid}_persona"),
                personas=personas,
                eval_path=self._repo_root / raw.get("eval_path", f"data/eval/{sid}_eval.jsonl"),
            )

    def list_subjects(self) -> list[SubjectConfig]:
        # Order primary first, then secondary_full, then secondary_compact
        tier_rank = {"primary": 0, "secondary_full": 1, "secondary_compact": 2}
        return sorted(
            self._subjects.values(),
            key=lambda s: (tier_rank.get(s.tier, 9), s.subject_id),
        )

    def get_subject(self, subject_id: str) -> SubjectConfig:
        if subject_id not in self._subjects:
            available = ", ".join(sorted(self._subjects))
            raise KeyError(f"Unknown subject_id '{subject_id}'. Available: {available}")
        return self._subjects[subject_id]

    def get_persona(self, subject_id: str, persona_id: str) -> PersonaSummary:
        subject = self.get_subject(subject_id)
        if persona_id not in subject.personas:
            available = ", ".join(sorted(subject.personas))
            raise KeyError(
                f"Unknown persona_id '{persona_id}' for subject '{subject_id}'. "
                f"Available: {available}"
            )
        return subject.personas[persona_id]
