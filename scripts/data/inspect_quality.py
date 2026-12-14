"""Audit processed datasets and print a structured quality report.

Usage:
    uv run python -m scripts.data.inspect_quality
"""

from __future__ import annotations

import json
import statistics
from collections import Counter

from scripts.data.fetch_sources import REPO_ROOT, load_subject_configs
from scripts.data.parse_and_clean import PROCESSED_DIR


def audit_all() -> None:
    configs = load_subject_configs()
    grand_kb = 0
    grand_ex = 0

    print("=" * 78)
    print("EDUTUTOR MULTI-SUBJECT DATA QUALITY AUDIT")
    print("=" * 78)

    for cfg in configs:
        sid = cfg["subject_id"]
        sub_dir = PROCESSED_DIR / sid
        kb_path = sub_dir / "knowledge_chunks.jsonl"
        ex_path = sub_dir / "persona_exemplars.jsonl"

        kb = [
            json.loads(line)
            for line in kb_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ex = [
            json.loads(line)
            for line in ex_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        grand_kb += len(kb)
        grand_ex += len(ex)

        tokens = [r["token_est"] for r in kb]
        by_source = Counter(r["source_id"] for r in kb)
        by_type = Counter(r["content_type"] for r in kb)
        by_persona = Counter(r["persona_id"] for r in ex)
        by_intent = Counter(r["intent"] for r in ex)
        formula_pct = 100.0 * sum(1 for r in kb if r["has_formula"]) / max(1, len(kb))
        code_pct = 100.0 * sum(1 for r in kb if r["has_code"]) / max(1, len(kb))
        empty_count = sum(1 for r in kb if len(r["content"].strip()) < 100)

        print(f"\nSubject: {sid} ({cfg['display_name']}) | tier={cfg['tier']}")
        print(f"  Knowledge Chunks : {len(kb)} (empty/short={empty_count})")
        print(
            f"  Token Length     : min={min(tokens)}, median={int(statistics.median(tokens))}, "
            f"mean={int(statistics.mean(tokens))}, max={max(tokens)}"
        )
        print(f"  Formula / Code   : formulas={formula_pct:.1f}%, code={code_pct:.1f}%")
        print(f"  By Source        : {dict(by_source)}")
        print(f"  By Content Type  : {dict(by_type)}")
        print(f"  Persona Exemplars: {len(ex)} -> {dict(by_persona)}")
        print(f"  Exemplar Intents : {dict(by_intent)}")

        # Check eval & persona files
        eval_path = REPO_ROOT / cfg["eval_path"]
        eval_cnt = (
            len(
                [
                    line
                    for line in eval_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            )
            if eval_path.exists()
            else 0
        )
        persona_status = {
            p["persona_id"]: (REPO_ROOT / p["profile_path"]).exists()
            for p in cfg.get("personas", [])
        }
        print(f"  Persona Profiles : {persona_status}")
        print(f"  Eval Questions   : {eval_cnt} ({cfg['eval_path']})")

    ped_path = PROCESSED_DIR / "pedagogy" / "mathdial_moves.jsonl"
    if ped_path.exists():
        ped = [
            json.loads(line)
            for line in ped_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ped_counts = Counter(r["move_type"] for r in ped)
        print(f"\nPedagogy (MathDial): {len(ped)} turns -> {dict(ped_counts)}")

    print("\n" + "=" * 78)
    print(f"TOTAL ACROSS 3 SUBJECTS: {grand_kb} knowledge chunks | {grand_ex} persona exemplars")
    print("=" * 78)


if __name__ == "__main__":
    audit_all()
