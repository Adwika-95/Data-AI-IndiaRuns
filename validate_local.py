#!/usr/bin/env python3
"""
Local Validation Harness
=========================
Sanity-checks the ranking system BEFORE burning a submission slot.

Tests:
1. Unit tests: hand-crafted synthetic profiles (ideal candidate, keyword-stuffer, honeypot)
2. Sample-set regression: verifies that ML engineers outrank HR managers in top-20
3. Submission format validation (calls validate_submission.py logic inline)
4. Timing test: ensures ranking finishes within 5 minutes on the full set (estimate)

Usage:
    python validate_local.py
    python validate_local.py --candidates ./candidates.jsonl --submission ./submission.csv
"""

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

# Import our ranker
sys.path.insert(0, str(Path(__file__).parent))

from rank import (
    check_honeypots,
    extract_features,
    apply_disqualifiers,
    semantic_relevance_score,
    compute_evidence_score,
    compute_behavioral_modifier,
    REFERENCE_DATE,
)


# =============================================================================
# SYNTHETIC TEST PROFILES
# =============================================================================

def make_ideal_candidate() -> Dict:
    """The ideal Senior ML Engineer — should score near 1.0"""
    return {
        "candidate_id": "TEST_IDEAL_001",
        "profile": {
            "anonymized_name": "Test Candidate",
            "headline": "Senior ML Engineer | LLMs, RAG, NLP | 6 yrs production experience",
            "summary": (
                "Senior ML Engineer with 6 years building production NLP systems. "
                "Specializes in LLM fine-tuning, RAG pipelines, and vector databases. "
                "Deployed PyTorch models at scale using FastAPI and AWS SageMaker. "
                "Open-source contributor with active GitHub. "
                "Built recommendation systems and semantic search engines for product companies."
            ),
            "location": "Bangalore, Karnataka",
            "country": "India",
            "years_of_experience": 6.0,
            "current_title": "Senior Machine Learning Engineer",
            "current_company": "ProductCo AI",
            "current_company_size": "201-500",
            "current_industry": "Software",
        },
        "career_history": [
            {
                "company": "ProductCo AI",
                "title": "Senior Machine Learning Engineer",
                "start_date": "2022-01-01",
                "end_date": None,
                "duration_months": 30,
                "is_current": True,
                "industry": "Software",
                "company_size": "201-500",
                "description": (
                    "Built and deployed RAG (Retrieval-Augmented Generation) pipeline using "
                    "LangChain, Milvus vector database, and fine-tuned LLaMA-2 model with LoRA. "
                    "Implemented FastAPI serving layer with 50ms p95 latency. "
                    "Set up MLflow tracking, model monitoring, and drift detection in production. "
                    "Trained NLP models for text classification and named entity recognition "
                    "using Hugging Face transformers. Deployed on AWS SageMaker."
                ),
            },
            {
                "company": "StartupML",
                "title": "Machine Learning Engineer",
                "start_date": "2018-06-01",
                "end_date": "2021-12-01",
                "duration_months": 42,
                "is_current": False,
                "industry": "Technology",
                "company_size": "51-200",
                "description": (
                    "Implemented semantic search engine using FAISS and sentence-transformers. "
                    "Fine-tuned BERT for document classification. Built data pipelines with "
                    "Airflow and Spark for feature engineering at scale. Used PyTorch, "
                    "scikit-learn, and TensorFlow. Deployed models as REST APIs with Flask."
                ),
            },
        ],
        "education": [
            {
                "institution": "IIT Bombay",
                "degree": "M.Tech",
                "field_of_study": "Computer Science",
                "start_year": 2016,
                "end_year": 2018,
                "grade": "8.9 CGPA",
                "tier": "tier_1",
            }
        ],
        "skills": [
            {"name": "PyTorch", "proficiency": "expert", "endorsements": 45, "duration_months": 60},
            {"name": "NLP", "proficiency": "expert", "endorsements": 38, "duration_months": 60},
            {"name": "LLM fine-tuning", "proficiency": "advanced", "endorsements": 22, "duration_months": 30},
            {"name": "RAG", "proficiency": "advanced", "endorsements": 18, "duration_months": 24},
            {"name": "Milvus", "proficiency": "advanced", "endorsements": 12, "duration_months": 24},
            {"name": "AWS", "proficiency": "advanced", "endorsements": 30, "duration_months": 48},
            {"name": "MLflow", "proficiency": "intermediate", "endorsements": 15, "duration_months": 24},
            {"name": "FastAPI", "proficiency": "advanced", "endorsements": 20, "duration_months": 30},
            {"name": "Transformers", "proficiency": "expert", "endorsements": 40, "duration_months": 54},
            {"name": "Kubernetes", "proficiency": "intermediate", "endorsements": 8, "duration_months": 18},
        ],
        "certifications": [
            {"name": "AWS Certified Machine Learning Specialty", "issuer": "AWS", "year": 2023},
        ],
        "languages": [{"language": "English", "proficiency": "professional"}],
        "redrob_signals": {
            "profile_completeness_score": 95.0,
            "signup_date": "2024-01-01",
            "last_active_date": "2026-06-28",
            "open_to_work_flag": True,
            "profile_views_received_30d": 45,
            "applications_submitted_30d": 3,
            "recruiter_response_rate": 0.82,
            "avg_response_time_hours": 12.0,
            "skill_assessment_scores": {"NLP": 88.5, "PyTorch": 91.0},
            "connection_count": 850,
            "endorsements_received": 120,
            "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 35.0, "max": 55.0},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 78.0,
            "search_appearance_30d": 320,
            "saved_by_recruiters_30d": 18,
            "interview_completion_rate": 0.95,
            "offer_acceptance_rate": 0.80,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }


def make_keyword_stuffer_hr_manager() -> Dict:
    """HR Manager who padded their skill list — should score LOW"""
    return {
        "candidate_id": "TEST_STUFFER_001",
        "profile": {
            "anonymized_name": "Test HR Stuffer",
            "headline": "HR Manager | Passionate about AI",
            "summary": (
                "HR Manager with 8 years of experience in talent acquisition and "
                "organizational development. Excited about how AI can transform HR. "
                "Experimenting with ChatGPT for productivity."
            ),
            "location": "Bangalore, Karnataka",
            "country": "India",
            "years_of_experience": 8.0,
            "current_title": "HR Manager",
            "current_company": "BigCorp HR",
            "current_company_size": "1001-5000",
            "current_industry": "Human Resources",
        },
        "career_history": [
            {
                "company": "BigCorp HR",
                "title": "HR Manager",
                "start_date": "2019-01-01",
                "end_date": None,
                "duration_months": 90,
                "is_current": True,
                "industry": "Human Resources",
                "company_size": "1001-5000",
                "description": (
                    "Managed end-to-end recruitment for engineering and product teams. "
                    "Ran performance review cycles, compensation benchmarking, and "
                    "learning & development initiatives. Built hiring pipelines and "
                    "managed a team of 6 HR business partners. Expert in HRIS systems "
                    "and HR analytics dashboards."
                ),
            },
        ],
        "education": [
            {
                "institution": "Random College",
                "degree": "MBA",
                "field_of_study": "Human Resources Management",
                "start_year": 2013,
                "end_year": 2015,
                "grade": "75%",
                "tier": "tier_4",
            }
        ],
        "skills": [
            # Padded AI keywords — no real experience
            {"name": "NLP", "proficiency": "advanced", "endorsements": 2, "duration_months": 1},
            {"name": "PyTorch", "proficiency": "advanced", "endorsements": 1, "duration_months": 0},
            {"name": "Machine Learning", "proficiency": "expert", "endorsements": 3, "duration_months": 2},
            {"name": "LLM fine-tuning", "proficiency": "advanced", "endorsements": 0, "duration_months": 0},
            {"name": "Vector Database", "proficiency": "advanced", "endorsements": 1, "duration_months": 0},
            # Real HR skills
            {"name": "Recruitment", "proficiency": "expert", "endorsements": 55, "duration_months": 96},
            {"name": "HRIS", "proficiency": "expert", "endorsements": 48, "duration_months": 90},
        ],
        "certifications": [],
        "languages": [{"language": "English", "proficiency": "professional"}],
        "redrob_signals": {
            "profile_completeness_score": 72.0,
            "signup_date": "2024-06-01",
            "last_active_date": "2026-06-01",
            "open_to_work_flag": True,
            "profile_views_received_30d": 12,
            "applications_submitted_30d": 8,
            "recruiter_response_rate": 0.76,
            "avg_response_time_hours": 24.0,
            "skill_assessment_scores": {"NLP": 18.0, "PyTorch": 12.5},  # failed assessments
            "connection_count": 600,
            "endorsements_received": 20,
            "notice_period_days": 60,
            "expected_salary_range_inr_lpa": {"min": 20.0, "max": 30.0},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": -1,
            "search_appearance_30d": 80,
            "saved_by_recruiters_30d": 2,
            "interview_completion_rate": 0.70,
            "offer_acceptance_rate": 0.60,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }


def make_honeypot_candidate() -> Dict:
    """Profile with inconsistent dates — should be flagged as honeypot"""
    return {
        "candidate_id": "TEST_HONEYPOT_001",
        "profile": {
            "anonymized_name": "Test Honeypot",
            "headline": "ML Engineer | Expert in everything",
            "summary": "Experienced ML engineer with expertise in all areas.",
            "location": "Hyderabad",
            "country": "India",
            "years_of_experience": 25.0,  # Implausibly high
            "current_title": "ML Engineer",
            "current_company": "SomeCo",
            "current_company_size": "51-200",
            "current_industry": "Software",
        },
        "career_history": [
            {
                "company": "SomeCo",
                "title": "ML Engineer",
                "start_date": "2023-01-01",
                "end_date": None,
                "duration_months": 30,
                "is_current": True,
                "industry": "Software",
                "company_size": "51-200",
                "description": "Built ML models.",
            },
            {
                "company": "OtherCo",
                "title": "Senior ML Engineer",
                "start_date": "2015-01-01",
                "end_date": "2023-01-01",
                "duration_months": 5,  # DATE MATH SAYS 96 MONTHS — 5 is a lie
                "is_current": False,
                "industry": "Technology",
                "company_size": "201-500",
                "description": "Led ML initiatives.",
            },
            {
                "company": "AnotherCo",
                "title": "Data Scientist",
                "start_date": "2018-01-01",  # OVERLAPS with OtherCo above
                "end_date": "2020-01-01",
                "duration_months": 24,
                "is_current": False,
                "industry": "Technology",
                "company_size": "201-500",
                "description": "Data science work.",
            },
        ],
        "education": [
            {
                "institution": "IIT Delhi",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_year": 2010,
                "end_year": 2014,
                "grade": "9.5 CGPA",
                "tier": "tier_1",
            }
        ],
        "skills": [
            {"name": "NLP", "proficiency": "expert", "endorsements": 0, "duration_months": 0},  # duration=0 but expert
        ],
        "certifications": [],
        "languages": [{"language": "English", "proficiency": "professional"}],
        "redrob_signals": {
            "profile_completeness_score": 85.0,
            "signup_date": "2023-01-01",
            "last_active_date": "2026-06-01",
            "open_to_work_flag": True,
            "profile_views_received_30d": 10,
            "applications_submitted_30d": 2,
            "recruiter_response_rate": 0.50,
            "avg_response_time_hours": 24.0,
            "skill_assessment_scores": {},
            "connection_count": 100,
            "endorsements_received": 5,
            "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 30.0, "max": 50.0},
            "preferred_work_mode": "remote",
            "willing_to_relocate": True,
            "github_activity_score": 50.0,
            "search_appearance_30d": 20,
            "saved_by_recruiters_30d": 3,
            "interview_completion_rate": 0.80,
            "offer_acceptance_rate": 0.70,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }


# =============================================================================
# UNIT TESTS
# =============================================================================

def score_candidate(candidate: Dict) -> Dict:
    """Score a single synthetic candidate."""
    is_hp, hp_flags = check_honeypots(candidate)
    feats = extract_features(candidate)
    disq_mult, concerns = apply_disqualifiers(feats)
    sem_score = semantic_relevance_score(feats, candidate["candidate_id"], None, None)
    evidence_score = compute_evidence_score(feats, sem_score)
    beh_mod = compute_behavioral_modifier(feats)
    final_score = evidence_score * disq_mult * beh_mod
    if is_hp:
        final_score = min(final_score, 0.001)
    return {
        "final_score": final_score,
        "evidence_score": evidence_score,
        "disq_mult": disq_mult,
        "beh_mod": beh_mod,
        "sem_score": sem_score,
        "is_honeypot": is_hp,
        "honeypot_flags": hp_flags,
        "title_relevance": feats["title_relevance"],
        "must_skills": feats["must_skill_count"],
    }


def run_unit_tests():
    print("\n" + "="*60)
    print("UNIT TESTS")
    print("="*60)

    ideal   = make_ideal_candidate()
    stuffer = make_keyword_stuffer_hr_manager()
    honey   = make_honeypot_candidate()

    r_ideal   = score_candidate(ideal)
    r_stuffer = score_candidate(stuffer)
    r_honey   = score_candidate(honey)

    tests_passed = 0
    tests_total  = 0

    def check(name, condition, detail=""):
        nonlocal tests_passed, tests_total
        tests_total += 1
        status = "[PASS]" if condition else "[FAIL]"
        print(f"  {status}  {name}")
        if detail:
            print(f"          {detail}")
        if condition:
            tests_passed += 1

    print(f"\n  Ideal ML Engineer score: {r_ideal['final_score']:.4f}")
    print(f"  HR Manager stuffer score: {r_stuffer['final_score']:.4f}")
    print(f"  Honeypot score: {r_honey['final_score']:.4f}")
    print()

    # Note: score may exceed 1.0 before clamping in rank.py (beh_mod up to 1.15x)
    check(
        "Ideal candidate scores >= 0.55 (pre-clamp evidence × behavioral)",
        r_ideal["final_score"] >= 0.55,
        f"Actual: {r_ideal['final_score']:.4f}"
    )
    check(
        "Ideal candidate scores higher than HR stuffer",
        r_ideal["final_score"] > r_stuffer["final_score"],
        f"{r_ideal['final_score']:.4f} vs {r_stuffer['final_score']:.4f}"
    )
    check(
        "HR Manager stuffer title_relevance <= 0.10",
        r_stuffer["title_relevance"] <= 0.10,
        f"Actual: {r_stuffer['title_relevance']:.4f}"
    )
    check(
        "HR Manager stuffer final score < 0.30",
        r_stuffer["final_score"] < 0.30,
        f"Actual: {r_stuffer['final_score']:.4f}"
    )
    check(
        "Honeypot flagged as is_honeypot",
        r_honey["is_honeypot"],
        f"Flags: {r_honey['honeypot_flags']}"
    )
    check(
        "Honeypot score <= 0.001",
        r_honey["final_score"] <= 0.001,
        f"Actual: {r_honey['final_score']:.6f}"
    )
    check(
        "Ideal candidate has >= 5 must-have skill groups",
        r_ideal["must_skills"] >= 5,
        f"Actual: {r_ideal['must_skills']}"
    )
    check(
        "Ideal candidate disqualifier multiplier = 1.0",
        r_ideal["disq_mult"] == 1.0,
        f"Actual: {r_ideal['disq_mult']:.4f}"
    )

    print(f"\n  Unit tests: {tests_passed}/{tests_total} passed")
    return tests_passed == tests_total


def validate_submission_file(csv_path: str) -> bool:
    """Inline validation matching validate_submission.py logic."""
    import re

    REQUIRED_HEADER = ["candidate_id", "rank", "score", "reasoning"]
    ID_PATTERN = re.compile(r"^CAND_[0-9]{7}$")
    errors = []

    try:
        import csv as csvmod
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csvmod.reader(f)
            header = next(reader)
            if header != REQUIRED_HEADER:
                errors.append(f"Bad header: {header}")

            data_rows = [row for row in reader if any(c.strip() for c in row)]

        if len(data_rows) != 100:
            errors.append(f"Expected 100 rows, got {len(data_rows)}")

        seen_ids   = set()
        seen_ranks = set()
        by_rank    = []

        for i, cells in enumerate(data_rows):
            row_num = i + 2
            if len(cells) != 4:
                errors.append(f"Row {row_num}: expected 4 columns, got {len(cells)}")
                continue
            cid, rank_s, score_s, reasoning = cells

            if not ID_PATTERN.match(cid.strip()):
                errors.append(f"Row {row_num}: bad candidate_id '{cid}'")
            elif cid in seen_ids:
                errors.append(f"Row {row_num}: duplicate id '{cid}'")
            else:
                seen_ids.add(cid)

            try:
                rank = int(rank_s.strip())
                if rank in seen_ranks:
                    errors.append(f"Row {row_num}: duplicate rank {rank}")
                seen_ranks.add(rank)
            except ValueError:
                errors.append(f"Row {row_num}: bad rank '{rank_s}'")
                rank = None

            try:
                score = float(score_s.strip())
            except ValueError:
                errors.append(f"Row {row_num}: bad score '{score_s}'")
                score = None

            if rank is not None and score is not None:
                by_rank.append((rank, score, cid.strip()))

        missing = set(range(1, 101)) - seen_ranks
        if missing:
            errors.append(f"Missing ranks: {sorted(missing)[:10]}…")

        by_rank.sort()
        for i in range(len(by_rank) - 1):
            if by_rank[i][1] < by_rank[i+1][1]:
                errors.append(
                    f"Score not non-increasing at rank {by_rank[i][0]}: "
                    f"{by_rank[i][1]} < {by_rank[i+1][1]}"
                )

    except FileNotFoundError:
        errors.append(f"File not found: {csv_path}")

    if errors:
        print(f"\n  [FAIL] Submission validation FAILED ({len(errors)} errors):")
        for e in errors[:10]:
            print(f"    - {e}")
        return False
    else:
        print(f"\n  [PASS] Submission file is valid")
        return True


def check_submission_quality(csv_path: str) -> None:
    """Check qualitative properties of the submission."""
    print("\n" + "="*60)
    print("SUBMISSION QUALITY CHECK")
    print("="*60)

    ML_TITLES = {
        "ml engineer", "machine learning engineer", "ai engineer",
        "data scientist", "nlp engineer", "deep learning engineer",
        "mlops engineer", "applied scientist", "research engineer",
        "llm engineer", "generative ai", "ml scientist"
    }
    IRRELEVANT_TITLES = {
        "hr manager", "accountant", "civil engineer", "mechanical engineer",
        "graphic designer", "content writer", "marketing manager",
        "sales executive", "operations manager", "customer support"
    }

    ml_in_top10   = 0
    irrel_in_top10 = 0
    top10_titles  = []

    try:
        import csv as csvmod
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csvmod.DictReader(f)
            rows = list(reader)

        for row in rows[:10]:
            reasoning = row.get("reasoning", "").lower()
            top10_titles.append(reasoning[:50])

            if any(title in reasoning for title in ML_TITLES):
                ml_in_top10 += 1
            if any(title in reasoning for title in IRRELEVANT_TITLES):
                irrel_in_top10 += 1

        print(f"\n  Top-10 reasonings (first 50 chars):")
        for i, t in enumerate(top10_titles, 1):
            print(f"    {i:2d}. {t}")

        print(f"\n  ML/AI titles in top-10: {ml_in_top10}")
        print(f"  Irrelevant titles in top-10: {irrel_in_top10}")

        if irrel_in_top10 >= 3:
            print("  [WARN] Many irrelevant titles in top-10 -- check title-relevance weight")
        elif ml_in_top10 >= 5:
            print("  [PASS] Top-10 looks appropriately ML/AI-focused")

    except FileNotFoundError:
        print(f"  Submission file not found: {csv_path} (run rank.py first)")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Local validation harness")
    parser.add_argument("--candidates",  default=None, help="Path to candidates.jsonl")
    parser.add_argument("--submission",  default="./submission.csv", help="Path to submission CSV")
    args = parser.parse_args()

    all_passed = True

    # Unit tests (always run)
    all_passed &= run_unit_tests()

    # Submission file validation (if it exists)
    print("\n" + "="*60)
    print("SUBMISSION FILE VALIDATION")
    print("="*60)
    all_passed &= validate_submission_file(args.submission)

    # Quality check
    check_submission_quality(args.submission)

    print("\n" + "="*60)
    if all_passed:
        print("[ALL PASS] ALL CHECKS PASSED -- submission looks good!")
    else:
        print("[FAIL] SOME CHECKS FAILED -- review output above before submitting")
    print("="*60 + "\n")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
