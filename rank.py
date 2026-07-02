#!/usr/bin/env python3
"""
RedrRob AI Candidate Ranker — Main Entry Point
===============================================
Architecture v2: Multi-layer scoring with semantic career-narrative matching.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Runtime constraints: ≤5 min, ≤16 GB RAM, CPU-only, no network.
Pre-computed artifacts (embeddings, company registry) are loaded from ./artifacts/.
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── optional numpy (fast dot product for cosine sim) ──────────────────────────
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# ── optional sentence-transformers (loaded only if pre-computed cache is stale) ─
try:
    from sentence_transformers import SentenceTransformer
    HAS_SBERT = True
except ImportError:
    HAS_SBERT = False

# =============================================================================
# CONSTANTS — Job Description (Senior AI/ML Engineer, India)
# =============================================================================

JD_TEXT = """
Senior AI Engineer -- Founding Team, Redrob AI (Series A, India).
Own the intelligence layer of a recruiting platform: ranking, retrieval, and
candidate-JD matching systems. First 90 days: audit existing BM25 + rules,
ship a v2 hybrid/embedding-based ranker, stand up eval infra (NDCG/MRR/MAP,
offline-to-online correlation, A/B testing).

Experience: 5-9 years, flexible if other signals are strong. Ideal profile is
roughly 6-8 years total, 4-5 of which are applied ML/AI at PRODUCT companies
(not pure services), with at least one end-to-end ranking/search/recommendation
system shipped to real users at meaningful scale.

Must-have (hard requirements):
- Production experience with embeddings-based retrieval (sentence-transformers,
  OpenAI embeddings, BGE, E5, or similar) deployed to real users -- handled
  embedding drift, index refresh, retrieval-quality regression in production.
- Production experience with a vector DB or hybrid search stack (Pinecone,
  Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS, or similar).
- Strong Python, real code quality.
- Hands-on experience designing evaluation frameworks for ranking systems
  (NDCG, MRR, MAP, offline/online correlation, A/B interpretation).

Nice-to-have (not disqualifying if absent):
- LLM fine-tuning (LoRA/QLoRA/PEFT), learning-to-rank (XGBoost/neural),
  HR-tech/marketplace background, distributed systems / large-scale inference,
  open-source contributions.

Location: Pune/Noida preferred (hybrid, quarterly offsite travel expected).
Hyderabad, Pune, Mumbai, Delhi NCR candidates also welcome. Outside India:
case-by-case, no visa sponsorship. Notice period: sub-30-day strongly
preferred (org can buy out up to 30 days); 30+ day notice raises the bar
but is still in scope.

EXPLICIT DISQUALIFIERS (do not rank near top):
- Pure-research career, zero production deployment.
- No hands-on coding in the last 18 months (moved into architecture/tech-lead
  roles that no longer write production code) -- this role writes code.
- "AI experience" that is recent (<12 months) LangChain-calls-OpenAI work
  with no substantial pre-LLM-era ML production experience.
- Title-chaser pattern: seniority escalation (Senior -> Staff -> Principal)
  via company switches with <18 months tenure per role.
- Framework-enthusiast profile: LangChain-tutorial-style GitHub / "how I
  built X with hot framework" blogging with no systems-level substance.
- Services-only career (TCS, Infosys, Wipro, Cognizant, HCL, Tech Mahindra,
  Capgemini, Accenture, etc.) with NO product-company experience anywhere
  in the history. (If currently at a services firm but with prior product
  experience, that's fine -- not a disqualifier.)
- Primary expertise in computer vision, speech, or robotics WITHOUT
  significant NLP/IR exposure.
- Entirely closed-source proprietary work for 5+ years with zero external
  validation (no papers, talks, or open-source).
"""

# ── Must-have skill keywords (canonical + semantic aliases) ──────────────────

MUST_HAVE_SKILLS = {
    # Core ML/AI — group name → list of synonymous terms
    "python": ["python", "pytorch", "tensorflow", "keras", "jax", "sklearn", "scikit-learn"],
    "nlp": ["nlp", "natural language processing", "bert", "gpt", "transformers", "llm",
            "large language model", "t5", "roberta", "sentence transformers", "hugging face",
            "text classification", "named entity recognition", "ner", "question answering",
            "language model", "tokenization", "attention mechanism"],
    "llm_finetuning": ["fine-tuning", "fine tuning", "finetuning", "lora", "qlora", "peft",
                       "rlhf", "instruction tuning", "sft", "reward model"],
    "rag": ["rag", "retrieval augmented generation", "retrieval-augmented", "embedding pipeline",
            "semantic search", "vector search", "hybrid search"],
    "vector_db": ["vector database", "vector db", "pinecone", "weaviate", "milvus", "qdrant",
                  "faiss", "chroma", "pgvector", "opensearch", "annoy", "nmslib"],
    "ml_ops": ["mlops", "ml ops", "ml pipeline", "model serving", "model deployment",
               "mlflow", "weights & biases", "wandb", "model monitoring", "drift detection",
               "a/b testing ml", "feature store", "bentoml", "seldon", "triton", "torchserve"],
    "production_ml": ["production", "prod", "rest api", "fastapi", "flask ml", "grpc", "serving",
                      "model api", "inference", "latency optimization", "batch inference"],
    "cloud": ["aws", "gcp", "azure", "sagemaker", "vertex ai", "azure ml", "cloud",
              "s3", "ec2", "lambda", "emr", "databricks"],
    "embeddings": ["embeddings", "word2vec", "glove", "fasttext", "sentence embeddings",
                   "text embeddings", "bi-encoder", "cross-encoder", "dense retrieval"],
    "deep_learning": ["deep learning", "neural network", "cnn", "rnn", "lstm", "transformer",
                      "attention", "self-attention", "multi-head attention", "ResNet", "YOLO",
                      "object detection", "image classification", "computer vision cv"],
}

NICE_TO_HAVE_SKILLS = {
    "kubernetes": ["kubernetes", "k8s", "docker", "container"],
    "spark_data": ["spark", "pyspark", "kafka", "airflow", "dbt", "data pipeline", "etl"],
    "statistics": ["statistics", "probability", "bayesian", "statistical modeling",
                   "hypothesis testing", "experimental design"],
    "git_oss": ["github", "open source", "oss", "git", "pull request", "open-source"],
}

# ── Occupation relevance taxonomy ─────────────────────────────────────────────
# Scores from 0.0 (completely irrelevant) to 1.0 (exact match)

TITLE_RELEVANCE: Dict[str, float] = {
    # Perfect / near-perfect
    "senior machine learning engineer": 1.0,
    "senior ml engineer": 1.0,
    "ml engineer": 0.95,
    "machine learning engineer": 0.95,
    "ai engineer": 0.92,
    "senior ai engineer": 1.0,
    "nlp engineer": 0.93,
    "applied scientist": 0.88,
    "research engineer": 0.82,
    "data scientist": 0.75,
    "senior data scientist": 0.78,
    "ml scientist": 0.88,
    "deep learning engineer": 0.92,
    "llm engineer": 0.95,
    "generative ai engineer": 0.95,
    "computer vision engineer": 0.72,   # adjacent but less NLP
    "mlops engineer": 0.85,
    "ai researcher": 0.80,
    "machine learning scientist": 0.88,
    "principal ml engineer": 1.0,
    "staff ml engineer": 1.0,
    "junior ml engineer": 0.65,
    "junior machine learning engineer": 0.65,
    "associate ml engineer": 0.60,
    # Engineering adjacent — higher floor
    "software engineer": 0.35,
    "backend engineer": 0.30,
    "data engineer": 0.40,
    "analytics engineer": 0.38,
    "platform engineer": 0.28,
    "full stack engineer": 0.22,
    "frontend engineer": 0.15,
    "devops engineer": 0.22,
    # Completely irrelevant — strong penalty
    "hr manager": 0.04,
    "accountant": 0.04,
    "civil engineer": 0.04,
    "mechanical engineer": 0.06,
    "graphic designer": 0.04,
    "content writer": 0.06,
    "marketing manager": 0.04,
    "sales executive": 0.04,
    "operations manager": 0.04,
    "customer support": 0.04,
    "project manager": 0.10,
    "business analyst": 0.12,
    "product manager": 0.14,
    "ux designer": 0.05,
    "recruiter": 0.03,
}

# Services-company industry identifiers (industry field, not name)
SERVICES_INDUSTRIES = {
    "it services", "it consulting", "bpo", "outsourcing", "consulting",
    "staffing", "it staffing", "managed services", "system integration",
    "information technology and services"
}

PRODUCT_INDUSTRIES = {
    "software", "saas", "technology", "internet", "fintech", "edtech",
    "healthtech", "e-commerce", "gaming", "ai", "artificial intelligence",
    "semiconductors", "product", "b2b software"
}

# Well-known services companies (name fragments) — supplementary to industry field
SERVICES_COMPANY_FRAGMENTS = [
    "tcs", "infosys", "wipro", "cognizant", "hcl", "tech mahindra",
    "capgemini", "accenture", "ibm services", "mindtree", "mphasis",
    "hexaware", "ltimindtree", "niit", "kpit"
]

# JD explicitly names Pune/Noida as preferred (hybrid office, quarterly
# offsite travel expected) and separately lists Hyderabad/Pune/Mumbai/Delhi
# NCR as "welcome to apply." Bangalore isn't named in the JD at all — still
# a major India tech hub, so it gets partial credit, not full credit.
TOP_LOCATIONS = {"pune", "noida"}
WELCOME_LOCATIONS = {
    "hyderabad", "mumbai", "delhi", "ncr", "delhi ncr", "gurugram", "gurgaon",
}
OTHER_INDIA_TECH_HUBS = {"bangalore", "bengaluru"}

REFERENCE_DATE = date(2026, 7, 1)

# =============================================================================
# LAYER 0 — HONEYPOT / INTEGRITY FILTER
# =============================================================================

def check_honeypots(
    candidate: Dict,
    company_registry: Optional[Dict] = None,
) -> Tuple[bool, List[str]]:
    """
    Returns (is_honeypot, reasons).
    Honeypots are forced to the bottom of the ranking regardless of score.
    Implements a battery of consistency checks — not just the two documented examples.

    company_registry is optional (defaults to None so existing callers, e.g.
    validate_local.py's synthetic unit tests, keep working unchanged). When
    provided (company_name -> {earliest_start_date, earliest_start_source, ...}),
    it enables check 9 below — the only cross-candidate consistency check in
    this battery, everything else here is single-candidate self-consistency.
    """
    flags: List[str] = []
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})

    yoe = profile.get("years_of_experience", 0)

    # ── 1. Age / work-history temporal consistency ────────────────────────────
    # Min plausible start age = 18, so max career span = current_age - 18
    # We can't know age, but we CAN check if claimed duration exceeds career dates
    total_duration = sum(r.get("duration_months", 0) for r in career)
    if total_duration > yoe * 12 * 1.15 + 6:   # allow 15% rounding + 6 mo grace
        flags.append(
            f"Duration sum ({total_duration}mo) exceeds YoE ({yoe}yr) by >15%"
        )

    # ── 2. is_current consistency — more than one "current" role ─────────────
    current_roles = [r for r in career if r.get("is_current", False)]
    if len(current_roles) > 1:
        flags.append(f"Multiple is_current=True roles ({len(current_roles)})")

    # ── 3. Skill proficiency vs duration_months ────────────────────────────────
    for skill in skills:
        name = skill.get("name", "")
        prof = skill.get("proficiency", "")
        dur  = skill.get("duration_months", 1)
        if prof in ("advanced", "expert") and dur == 0:
            flags.append(f"Skill '{name}' rated {prof} but duration_months=0")

    # ── 4. Skill claimed but not present in career descriptions ───────────────
    # (soft check — only flag if there's an assessment score for an unlisted skill)
    career_text = " ".join(r.get("description", "") for r in career).lower()
    assessment_scores = signals.get("skill_assessment_scores", {})
    skill_names_lower = {s.get("name", "").lower() for s in skills}
    for assessed_skill in assessment_scores:
        if assessed_skill.lower() not in skill_names_lower:
            flags.append(
                f"Assessment score exists for '{assessed_skill}' not in skills list"
            )

    # ── 5. Start/end date math vs duration_months (>6 mo discrepancy) ─────────
    for r in career:
        start_str = r.get("start_date", "")
        end_str   = r.get("end_date", "")
        claimed   = r.get("duration_months", -999)
        if start_str and end_str:
            try:
                sd = date.fromisoformat(start_str)
                ed = date.fromisoformat(end_str)
                actual = (ed.year - sd.year) * 12 + (ed.month - sd.month)
                if abs(actual - claimed) > 6:
                    flags.append(
                        f"Duration mismatch for '{r.get('title','')}' at "
                        f"'{r.get('company','')}': claimed {claimed}mo, "
                        f"date math gives {actual}mo"
                    )
            except ValueError:
                pass

    # ── 6. End date before start date ─────────────────────────────────────────
    for r in career:
        start_str = r.get("start_date", "")
        end_str   = r.get("end_date", "")
        if start_str and end_str:
            try:
                if date.fromisoformat(end_str) < date.fromisoformat(start_str):
                    flags.append(
                        f"End date before start date at '{r.get('company','')}'"
                    )
            except ValueError:
                pass

    # ── 7. Overlapping non-current roles (>3 month overlap) ───────────────────
    non_current = [
        r for r in career
        if not r.get("is_current", False)
        and r.get("start_date") and r.get("end_date")
    ]
    for i in range(len(non_current)):
        for j in range(i + 1, len(non_current)):
            r1, r2 = non_current[i], non_current[j]
            try:
                s1 = date.fromisoformat(r1["start_date"])
                e1 = date.fromisoformat(r1["end_date"])
                s2 = date.fromisoformat(r2["start_date"])
                e2 = date.fromisoformat(r2["end_date"])
                overlap_start = max(s1, s2)
                overlap_end   = min(e1, e2)
                if overlap_end > overlap_start:
                    overlap_months = (
                        (overlap_end.year - overlap_start.year) * 12
                        + (overlap_end.month - overlap_start.month)
                    )
                    if overlap_months > 3:
                        flags.append(
                            f"Overlapping roles: "
                            f"'{r1.get('title','')}' and '{r2.get('title','')}' "
                            f"overlap {overlap_months}mo"
                        )
            except (ValueError, KeyError):
                pass

    # ── 8. YoE exceeds feasible career length (< 16 years to start working) ──
    earliest_start = None
    for r in career:
        try:
            sd = date.fromisoformat(r.get("start_date", ""))
            if earliest_start is None or sd < earliest_start:
                earliest_start = sd
        except ValueError:
            pass
    if earliest_start:
        career_span_years = (REFERENCE_DATE - earliest_start).days / 365.25
        if yoe > career_span_years * 1.1 + 0.5:
            flags.append(
                f"YoE ({yoe}) exceeds career-date span ({career_span_years:.1f}yr)"
            )

    # ── 9. Age-vs-tenure vs. company registry (cross-candidate check) ─────────
    # registry[company].earliest_start_date is the earliest start_date recorded
    # for that company across the whole 100K-candidate pool, acting as a
    # founding-date proxy. If this candidate isn't the one who set that date,
    # and they claim to have started at the company more than 2 years before
    # the earliest date anyone else in the dataset recorded working there,
    # that's a plausible fabrication/data-integrity signal — the company has
    # no attested presence that far back except this one claim.
    if company_registry:
        cid = candidate.get("candidate_id", "")
        for r in career:
            company = r.get("company", "").strip()
            start_str = r.get("start_date", "")
            if not company or not start_str:
                continue
            reg_entry = company_registry.get(company)
            if not reg_entry:
                continue
            if reg_entry.get("earliest_start_source") == cid:
                continue  # this candidate is the source of the registry date
            reg_earliest_str = reg_entry.get("earliest_start_date", "")
            if not reg_earliest_str:
                continue
            try:
                candidate_start = date.fromisoformat(start_str)
                reg_earliest = date.fromisoformat(reg_earliest_str)
            except ValueError:
                continue
            gap_years = (reg_earliest - candidate_start).days / 365.25
            if gap_years > 2.0:
                flags.append(
                    f"Claims start at '{company}' on {start_str}, "
                    f"{gap_years:.1f}yr before earliest verified presence "
                    f"({reg_earliest_str}) elsewhere in dataset"
                )

    is_honeypot = len(flags) >= 1  # Any single flag triggers honeypot
    return is_honeypot, flags


# =============================================================================
# LAYER 1 — STRUCTURED FEATURE EXTRACTION
# =============================================================================

def extract_features(candidate: Dict) -> Dict[str, Any]:
    """
    Extract all structured features used in scoring.
    This is the single, canonical feature extraction function.
    """
    profile = candidate.get("profile", {})
    career  = candidate.get("career_history", [])
    skills  = candidate.get("skills", [])
    edu     = candidate.get("education", [])
    certs   = candidate.get("certifications", [])
    signals = candidate.get("redrob_signals", {})

    feats: Dict[str, Any] = {}

    # ── Basic profile ─────────────────────────────────────────────────────────
    feats["yoe"]           = profile.get("years_of_experience", 0.0)
    feats["current_title"] = profile.get("current_title", "").strip()
    feats["location"]      = profile.get("location", "").lower()
    feats["country"]       = profile.get("country", "").lower()
    feats["industry"]      = profile.get("current_industry", "").lower()
    feats["headline"]      = profile.get("headline", "").lower()
    feats["summary"]       = profile.get("summary", "")

    # ── YoE band fit ───────────────────────────────────────────────────────────
    # JD explicitly states 5–9y is the target, 6–8y is the "ideal profile," and
    # that it will "seriously consider candidates outside the band if other
    # signals are strong" — so this is a soft peak, not a hard cutoff.
    yoe = feats["yoe"]
    if 6.0 <= yoe <= 8.0:
        feats["yoe_score"] = 1.0
    elif 5.0 <= yoe < 6.0 or 8.0 < yoe <= 9.0:
        feats["yoe_score"] = 0.92
    elif 3.5 <= yoe < 5.0 or 9.0 < yoe <= 11.0:
        feats["yoe_score"] = 0.65   # outside band but plausible if other signals strong
    elif 2.0 <= yoe < 3.5 or 11.0 < yoe <= 14.0:
        feats["yoe_score"] = 0.40
    else:
        feats["yoe_score"] = 0.20   # far outside band (<2y or >14y)

    # ── Title relevance ───────────────────────────────────────────────────────
    title_lower = feats["current_title"].lower()
    title_rel   = None
    for key, score in TITLE_RELEVANCE.items():
        if key in title_lower:
            title_rel = max(title_rel or 0.0, score)
    if title_rel is None:
        # No exact taxonomy match. Rather than crushing to a flat 0.10 floor
        # (title_relevance is the single highest-weighted feature), fall back
        # to a coarse token check so unusual-but-relevant titles like
        # "AI/ML Lead" or "Head of AI" aren't punished purely for phrasing.
        AI_TOKENS = ["ai", "ml", "machine learning", "nlp", "data scien",
                     "deep learning", "artificial intelligence", "llm"]
        NON_AI_SENIOR_TOKENS = ["engineer", "developer", "architect", "lead", "scientist"]
        has_ai_token = any(tok in title_lower for tok in AI_TOKENS)
        has_generic_eng_token = any(tok in title_lower for tok in NON_AI_SENIOR_TOKENS)
        if has_ai_token and has_generic_eng_token:
            title_rel = 0.55   # plausibly relevant but unrecognized phrasing
        elif has_ai_token:
            title_rel = 0.40
        else:
            title_rel = 0.10   # genuinely off-domain title
    feats["title_relevance"] = title_rel

    # ── Career-sequence features ───────────────────────────────────────────────
    career_sorted = sorted(
        career,
        key=lambda r: r.get("start_date", "0000-00-00"),
        reverse=True,  # most recent first
    )

    # Title-chaser pattern: seniority escalation with short tenures
    tenures = [r.get("duration_months", 0) for r in career]
    avg_tenure = (sum(tenures) / len(tenures)) if tenures else 0
    short_tenure_count = sum(1 for t in tenures if 0 < t < 18)
    feats["title_chaser_flag"] = (
        short_tenure_count >= 2 and avg_tenure < 22
    )

    # Services-only career detection — reads full array
    has_product_company = False
    has_services_only   = True
    for r in career:
        r_industry = r.get("industry", "").lower().strip()
        company_nm = r.get("company", "").lower()

        is_services = (
            r_industry in SERVICES_INDUSTRIES
            or any(frag in company_nm for frag in SERVICES_COMPANY_FRAGMENTS)
        )
        if not is_services:
            has_services_only = False

        is_product = (
            r_industry in PRODUCT_INDUSTRIES
            or r.get("company_size", "") in ("11-50", "51-200", "201-500")
            and not is_services
        )
        if is_product:
            has_product_company = True

    # services-only is only a disqualifier if NEVER worked at product company
    feats["services_only_flag"] = has_services_only and not has_product_company

    # Hands-on coding recency — check most recent 1–2 roles for management vs. hands-on
    MANAGEMENT_SIGNALS = [
        "managed a team", "head of", "director of", "vp of", "chief",
        "no longer coding", "not coding", "purely strategic",
        "architectural oversight", "people management"
    ]
    HANDS_ON_SIGNALS = [
        "implemented", "built", "trained", "fine-tuned", "deployed", "wrote",
        "engineered", "developed", "coded", "programmed", "researched",
        "architected and implemented", "shipped"
    ]
    recent_roles = career_sorted[:2]
    recent_text  = " ".join(r.get("description", "") for r in recent_roles).lower()
    mgmt_score   = sum(1 for sig in MANAGEMENT_SIGNALS if sig in recent_text)
    hands_on_score = sum(1 for sig in HANDS_ON_SIGNALS if sig in recent_text)
    feats["architect_no_code_flag"] = (mgmt_score >= 2 and hands_on_score < 2)

    # Pure-research-no-production flag
    RESEARCH_SIGNALS = ["phd research", "published paper", "academic", "university lab",
                        "no production", "no deployment", "theoretical"]
    PRODUCTION_SIGNALS = ["production", "deployed", "served", "api", "prod", "shipped",
                          "inference", "million users", "scale"]
    all_career_text = " ".join(r.get("description", "") for r in career).lower()
    research_hits = sum(1 for sig in RESEARCH_SIGNALS if sig in all_career_text)
    prod_hits     = sum(1 for sig in PRODUCTION_SIGNALS if sig in all_career_text)
    feats["pure_research_flag"] = research_hits >= 2 and prod_hits == 0

    # CV/Speech/Robotics-only without NLP/IR exposure — JD explicitly does
    # not want this profile ("you'd be re-learning fundamentals here").
    CV_SPEECH_ROBOTICS_TERMS = [
        "computer vision", "image classification", "object detection", "yolo",
        "resnet", "cnn", "speech recognition", "speech-to-text", "asr",
        "text-to-speech", "robotics", "slam", "autonomous navigation",
        "sensor fusion", "lidar", "motion planning",
    ]
    NLP_IR_TERMS = [
        "nlp", "natural language", "text classification", "named entity",
        "question answering", "language model", "bert", "gpt", "llm",
        "transformer", "retrieval", "search ranking", "information retrieval",
        "embedding", "semantic search", "rag", "tokenization",
    ]
    skill_names_all_lower = [s.get("name", "").lower() for s in skills]
    combined_text_for_domain = all_career_text + " " + feats["headline"] + " " + " ".join(skill_names_all_lower)
    cv_hits  = sum(1 for t in CV_SPEECH_ROBOTICS_TERMS if t in combined_text_for_domain)
    nlp_hits = sum(1 for t in NLP_IR_TERMS if t in combined_text_for_domain)
    feats["cv_speech_robotics_only_flag"] = cv_hits >= 2 and nlp_hits == 0

    # Recent-LangChain-only: "AI experience" is <12mo of LangChain-calls-OpenAI
    # work with no substantial pre-LLM-era (pre ~2023) production ML history.
    PRE_LLM_ML_SIGNALS = [
        "trained a model", "trained model", "feature engineering", "xgboost",
        "random forest", "gradient boosting", "recommendation system",
        "ranking model", "classification model", "regression model",
        "scikit-learn", "sklearn", "model in production", "deployed model",
        "a/b test", "click-through", "ctr model", "fraud model",
    ]
    LLM_FRAMEWORK_ONLY_SIGNALS = ["langchain", "llamaindex", "openai api", "call openai", "gpt wrapper"]
    LLM_CUTOFF = date(2025, 7, 1)   # "recent" = within last 12 months of REFERENCE_DATE
    recent_ai_roles, older_roles = [], []
    for r in career:
        try:
            sd = date.fromisoformat(r.get("start_date", ""))
        except ValueError:
            sd = None
        text = r.get("description", "").lower()
        if sd and sd >= LLM_CUTOFF:
            recent_ai_roles.append(text)
        else:
            older_roles.append(text)
    recent_ai_text = " ".join(recent_ai_roles)
    older_text     = " ".join(older_roles)
    has_recent_langchain_only_signal = any(t in recent_ai_text for t in LLM_FRAMEWORK_ONLY_SIGNALS)
    has_pre_llm_production_evidence  = any(t in older_text for t in PRE_LLM_ML_SIGNALS)
    feats["recent_langchain_only_flag"] = (
        has_recent_langchain_only_signal and not has_pre_llm_production_evidence
    )

    # Closed-source-only for 5+ years with zero external validation (no OSS,
    # no papers/talks). We can only observe OSS/GitHub signal in this schema.
    OSS_SIGNALS = ["open source", "open-source", "published paper", "conference talk", "oss contributor"]
    has_oss_text_signal = any(t in all_career_text for t in OSS_SIGNALS)
    has_oss_skill_signal = any(
        "open source" in n or n in ("git", "github") for n in skill_names_all_lower
    )
    github_score = signals.get("github_activity_score", -1)
    has_github_signal = github_score is not None and github_score > 5
    # NOTE: this signal is inherently weak given the schema — most candidates
    # simply don't populate an OSS/GitHub field either way, so "no OSS signal"
    # is absence of evidence, not evidence of a closed-source-only career.
    # Require a longer tenure (7y+, closer to the JD's "5+ years" phrasing
    # applied strictly) before treating it as a real disqualifier, and it's
    # applied as a soft penalty (see apply_disqualifiers) rather than a hard gate.
    feats["closed_source_flag"] = (
        yoe >= 7.0
        and not has_oss_text_signal
        and not has_oss_skill_signal
        and not has_github_signal
    )

    # ── Skill analysis ─────────────────────────────────────────────────────────
    assessment_scores = signals.get("skill_assessment_scores", {})
    skill_list_lower  = [(s.get("name", "").lower(), s) for s in skills]

    must_have_hits   = set()
    nice_to_have_hits = set()
    trust_weights    = []

    for group_name, synonyms in MUST_HAVE_SKILLS.items():
        for skill_name_lower, skill_obj in skill_list_lower:
            if any(syn in skill_name_lower or skill_name_lower in syn for syn in synonyms):
                # Trust score: proficiency × endorsements × assessment-validation
                prof_map    = {"beginner": 0.4, "intermediate": 0.65, "advanced": 0.85, "expert": 1.0}
                prof_score  = prof_map.get(skill_obj.get("proficiency", "beginner"), 0.4)
                endorse_sc  = min(skill_obj.get("endorsements", 0) / 30.0, 1.0)
                dur_sc      = min(skill_obj.get("duration_months", 0) / 24.0, 1.0)

                # Assessment-score cross-validation (catches self-inflation)
                raw_name = skill_obj.get("name", "")
                if raw_name in assessment_scores:
                    assessed = assessment_scores[raw_name]
                    # If assessed much lower than claimed proficiency, downweight
                    prof_claimed_val = {"beginner": 25, "intermediate": 50, "advanced": 75, "expert": 90}
                    prof_claimed_num = prof_claimed_val.get(skill_obj.get("proficiency", "beginner"), 50)
                    if assessed < prof_claimed_num - 25:
                        prof_score *= 0.55   # Significant self-inflation penalty

                trust = (prof_score * 0.5 + endorse_sc * 0.25 + dur_sc * 0.25)
                trust_weights.append(trust)
                must_have_hits.add(group_name)
                break

    for group_name, synonyms in NICE_TO_HAVE_SKILLS.items():
        for skill_name_lower, _ in skill_list_lower:
            if any(syn in skill_name_lower or skill_name_lower in syn for syn in synonyms):
                nice_to_have_hits.add(group_name)
                break

    n_must    = len(MUST_HAVE_SKILLS)
    n_nice    = len(NICE_TO_HAVE_SKILLS)
    must_pct  = len(must_have_hits) / max(n_must, 1)
    nice_pct  = len(nice_to_have_hits) / max(n_nice, 1)

    feats["must_skill_count"]   = len(must_have_hits)
    feats["nice_skill_count"]   = len(nice_to_have_hits)
    feats["must_skill_coverage"] = must_pct
    feats["nice_skill_coverage"] = nice_pct
    feats["avg_skill_trust"]     = sum(trust_weights) / max(len(trust_weights), 1)

    # ── Location / availability ───────────────────────────────────────────────
    loc_str = feats["location"].replace(",", " ")
    in_top      = any(pl in loc_str for pl in TOP_LOCATIONS)
    in_welcome  = any(pl in loc_str for pl in WELCOME_LOCATIONS)
    in_other_hub = any(pl in loc_str for pl in OTHER_INDIA_TECH_HUBS)
    is_india     = feats["country"] in ("india", "in")
    willing_relocate = signals.get("willing_to_relocate", False)

    if in_top:
        feats["location_score"] = 1.0
    elif in_welcome:
        feats["location_score"] = 0.88
    elif in_other_hub:
        feats["location_score"] = 0.70   # major India tech hub, not JD-named
    elif is_india and willing_relocate:
        feats["location_score"] = 0.55
    elif is_india:
        feats["location_score"] = 0.40
    elif willing_relocate:
        feats["location_score"] = 0.30   # JD: outside-India is case-by-case, no visa sponsorship
    else:
        feats["location_score"] = 0.15

    # Notice period (prefer ≤60 days)
    notice_days = signals.get("notice_period_days", 90)
    if notice_days <= 30:
        feats["notice_score"] = 1.0
    elif notice_days <= 60:
        feats["notice_score"] = 0.85
    elif notice_days <= 90:
        feats["notice_score"] = 0.65
    elif notice_days <= 120:
        feats["notice_score"] = 0.45
    else:
        feats["notice_score"] = 0.25

    # ── Education ─────────────────────────────────────────────────────────────
    edu_tier_map = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.55, "tier_4": 0.35, "unknown": 0.45}
    STEM_FIELDS = {
        "computer science", "information technology", "machine learning",
        "artificial intelligence", "data science", "statistics", "mathematics",
        "electronics", "electrical engineering", "computer engineering",
        "software engineering", "information systems"
    }
    highest_edu_score = 0.3
    has_stem_degree   = False
    has_grad_degree   = False
    for e in edu:
        tier  = e.get("tier", "unknown")
        field = e.get("field_of_study", "").lower()
        deg   = e.get("degree", "").lower()
        tier_score = edu_tier_map.get(tier, 0.35)
        if any(f in field for f in STEM_FIELDS):
            has_stem_degree = True
            tier_score = min(tier_score + 0.15, 1.0)
        if deg in ("m.tech", "m.e.", "m.s.", "m.sc", "phd", "ph.d", "ms", "mtech", "msc"):
            has_grad_degree = True
            tier_score = min(tier_score + 0.10, 1.0)
        highest_edu_score = max(highest_edu_score, tier_score)

    feats["edu_score"]       = highest_edu_score
    feats["has_stem_degree"] = has_stem_degree
    feats["has_grad_degree"] = has_grad_degree

    # AI/ML certifications bonus
    AI_CERT_KEYWORDS = [
        "tensorflow", "pytorch", "aws certified machine learning", "google professional ml",
        "deep learning", "nlp", "hugging face", "azure ai", "databricks certified"
    ]
    cert_names = " ".join(c.get("name", "").lower() for c in certs)
    feats["ai_cert_count"] = sum(1 for kw in AI_CERT_KEYWORDS if kw in cert_names)

    # ── Behavioral signals (sentinel-aware) ───────────────────────────────────
    # Sentinel values: offer_acceptance_rate=-1 → no history, github=-1 → no github
    rr = signals.get("recruiter_response_rate", 0.5)
    feats["recruiter_response_rate"] = rr

    ice = signals.get("interview_completion_rate", 0.5)
    feats["interview_completion_rate"] = ice

    oar_raw = signals.get("offer_acceptance_rate", -1)
    # -1 means no history — treat neutrally (0.5)
    feats["offer_acceptance_rate"] = 0.5 if oar_raw < 0 else oar_raw

    github_raw = signals.get("github_activity_score", -1)
    # -1 means no github linked. BUG FIX: previously mapped to 0, which is
    # indistinguishable from "linked but zero activity" and silently penalized
    # every candidate without GitHub in the weighted behavioral composite below.
    # Track presence separately so the modifier can treat it as truly neutral.
    feats["has_github"] = github_raw >= 0
    feats["github_activity_score"] = github_raw if github_raw >= 0 else 0.0

    # Last active recency
    try:
        last_active = date.fromisoformat(signals.get("last_active_date", "2020-01-01"))
        days_inactive = (REFERENCE_DATE - last_active).days
        if days_inactive <= 30:
            feats["recency_score"] = 1.0
        elif days_inactive <= 90:
            feats["recency_score"] = 0.85
        elif days_inactive <= 180:
            feats["recency_score"] = 0.65
        elif days_inactive <= 365:
            feats["recency_score"] = 0.45
        else:
            feats["recency_score"] = 0.20
    except ValueError:
        feats["recency_score"] = 0.40

    feats["open_to_work"]          = signals.get("open_to_work_flag", False)
    feats["profile_completeness"]  = signals.get("profile_completeness_score", 50.0) / 100.0
    feats["saved_by_recruiters"]   = min(signals.get("saved_by_recruiters_30d", 0) / 10.0, 1.0)
    feats["verified"]              = (
        signals.get("verified_email", False) or signals.get("verified_phone", False)
    )

    # ── All career text (for semantic/keyword matching downstream) ────────────
    feats["_career_text"] = all_career_text
    feats["_headline"]    = feats["headline"]
    feats["_summary"]     = feats["summary"].lower()

    return feats


# =============================================================================
# LAYER 2 — DISQUALIFIER GATE
# =============================================================================

def apply_disqualifiers(feats: Dict) -> Tuple[float, List[str]]:
    """
    Returns a multiplier (0.0–1.0) and list of active disqualifiers.
    Applied multiplicatively BEFORE behavioral signals.
    """
    mult     = 1.0
    concerns = []

    if feats.get("title_chaser_flag", False):
        mult *= 0.35
        concerns.append("Title-chaser pattern detected (frequent short tenures with seniority escalation)")

    if feats.get("services_only_flag", False):
        mult *= 0.40
        concerns.append("Services-only career trajectory (no product-company experience identified)")

    if feats.get("architect_no_code_flag", False):
        mult *= 0.45
        concerns.append("Recent roles suggest management/architecture without hands-on ML coding")

    if feats.get("pure_research_flag", False):
        mult *= 0.50
        concerns.append("Career appears to be pure research with no production deployment evidence")

    if feats.get("cv_speech_robotics_only_flag", False):
        mult *= 0.45
        concerns.append("Primary expertise appears CV/speech/robotics without NLP or IR exposure")

    if feats.get("recent_langchain_only_flag", False):
        mult *= 0.40
        concerns.append("AI experience looks like recent (<12mo) LangChain/OpenAI-API work with no pre-LLM-era production ML history")

    # closed_source_flag is intentionally NOT scored here: with this schema,
    # "no OSS/GitHub signal" is true for a large fraction of the pool simply
    # because the field is commonly left empty, not because those candidates
    # are provably closed-source-only. It's too noisy to gate score on with
    # confidence, so it's computed and available (e.g. for manual review)
    # but does not move the ranking.

    return mult, concerns


# =============================================================================
# LAYER 3 — SEMANTIC CAREER NARRATIVE SCORING
# =============================================================================

def load_or_compute_jd_embedding(artifacts_dir: Path) -> Optional[object]:
    """
    Load pre-computed JD embedding. Returns numpy array or None.
    """
    jd_path = artifacts_dir / "jd_embedding.npy"
    if jd_path.exists() and HAS_NUMPY:
        return np.load(str(jd_path))
    return None


def cosine_similarity(a, b) -> float:
    """Cosine similarity between two numpy arrays."""
    if not HAS_NUMPY:
        return 0.5  # fallback
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def semantic_relevance_score(
    feats: Dict,
    candidate_id: str,
    embedding_cache: Optional[Dict],
    jd_embedding: Optional[object],
) -> float:
    """
    Returns semantic relevance score [0, 1].
    Uses pre-computed embedding if available, otherwise falls back to
    keyword-weighted heuristic on career text.
    """
    # Try embedding-based similarity
    if (embedding_cache is not None
            and candidate_id in embedding_cache
            and jd_embedding is not None):
        cand_emb = embedding_cache[candidate_id]
        return (cosine_similarity(jd_embedding, cand_emb) + 1.0) / 2.0  # normalize to [0,1]

    # ── Fallback: keyword-in-career-text heuristic ────────────────────────────
    # This is the semantic fallback that finds "equivalent work" in career descriptions
    career_text = feats.get("_career_text", "") + " " + feats.get("_headline", "") + " " + feats.get("_summary", "")

    # Expanded concept groups (finding equivalent work even if buzzwords not used)
    SEMANTIC_CONCEPTS = {
        # LLM / NLP work described differently
        "nlp_work": [
            "text classification", "named entity", "question answering", "text generation",
            "language model", "transformer", "bert", "gpt", "llm", "nlp pipeline",
            "natural language", "document understanding", "information extraction",
            "tokenization", "embedding", "semantic similarity", "sentence",
        ],
        "rag_work": [
            "retrieval augmented", "rag pipeline", "document retrieval", "vector search",
            "semantic search", "embedding store", "knowledge base retrieval",
            "context retrieval", "similarity search", "nearest neighbor",
        ],
        "vector_work": [
            "vector database", "pinecone", "weaviate", "milvus", "faiss", "qdrant",
            "chromadb", "ann", "approximate nearest", "high-dimensional vector",
            "embedding index", "vector index",
        ],
        "ml_production": [
            "model serving", "model deployment", "production model", "model api",
            "rest api", "inference endpoint", "model in production", "deployed model",
            "model monitoring", "drift", "a/b test", "shadow mode",
            "recommendation system", "ranking model", "prediction service",
            "real-time inference", "batch inference",
        ],
        "llm_training": [
            "fine-tuning", "finetuning", "lora", "qlora", "peft", "rlhf",
            "instruction tuning", "pre-training", "model training",
            "custom model", "trained on", "model weights",
        ],
        "python_ml": [
            "pytorch", "tensorflow", "keras", "scikit-learn", "sklearn",
            "hugging face", "transformers library", "langchain", "python",
            "pandas", "numpy", "deep learning", "neural network",
        ],
        "data_at_scale": [
            "spark", "distributed training", "large-scale", "million", "billion",
            "feature pipeline", "data pipeline", "etl ml", "feature engineering",
            "feature store", "data warehouse for ml",
        ],
    }

    # Continuous scoring: each bucket contributes a fraction based on how many
    # distinct terms hit (capped), not just a binary present/absent. A binary
    # hit-or-miss per bucket quantizes every candidate into one of only
    # len(SEMANTIC_CONCEPTS)+1 buckets, which flattens differentiation at the
    # top of the ranking — exactly where NDCG@10 is most sensitive.
    concept_hits = 0.0
    max_concepts = len(SEMANTIC_CONCEPTS)
    for concept_terms in SEMANTIC_CONCEPTS.values():
        n_hit = sum(1 for term in concept_terms if term in career_text)
        if n_hit > 0:
            # diminishing returns: 1 hit = 0.6 of the bucket, more hits push toward 1.0
            concept_hits += min(0.6 + 0.1 * (n_hit - 1), 1.0)

    return concept_hits / max_concepts


# =============================================================================
# LAYER 4 — COMPOSITE SCORE
# =============================================================================

WEIGHT = {
    "title_relevance":    0.25,   # Domain gate — highest weight (fix for HR-tops-list bug)
    "semantic_relevance": 0.20,   # Career narrative fit
    "must_skill_coverage": 0.18,  # Trust-weighted skill coverage
    "yoe_score":          0.10,
    "location_score":     0.06,
    "edu_score":          0.06,
    "notice_score":       0.03,
    "nice_skill_coverage": 0.04,
    "ai_cert_bonus":      0.02,
    "profile_completeness": 0.03,
    "saved_by_recruiters":  0.03,
}

def compute_evidence_score(feats: Dict, semantic_score: float) -> float:
    """
    Combine all features into a base evidence score [0, 1].
    """
    # Normalize skill coverage by average trust weight
    adjusted_skill = feats["must_skill_coverage"] * (0.5 + 0.5 * feats["avg_skill_trust"])
    ai_cert_bonus  = min(feats["ai_cert_count"] * 0.15, 0.3)

    score = (
        WEIGHT["title_relevance"]     * feats["title_relevance"]
        + WEIGHT["semantic_relevance"]  * semantic_score
        + WEIGHT["must_skill_coverage"] * adjusted_skill
        + WEIGHT["yoe_score"]           * feats["yoe_score"]
        + WEIGHT["location_score"]      * feats["location_score"]
        + WEIGHT["edu_score"]           * feats["edu_score"]
        + WEIGHT["notice_score"]        * feats["notice_score"]
        + WEIGHT["nice_skill_coverage"] * feats["nice_skill_coverage"]
        + WEIGHT["ai_cert_bonus"]       * ai_cert_bonus
        + WEIGHT["profile_completeness"]* feats["profile_completeness"]
        + WEIGHT["saved_by_recruiters"] * feats["saved_by_recruiters"]
    )
    return max(0.0, min(1.0, score))


def compute_behavioral_modifier(feats: Dict) -> float:
    """
    Multiplicative behavioral modifier — sentinel-aware, bounded [0.6, 1.15].
    """
    rr  = feats["recruiter_response_rate"]   # [0,1]
    ice = feats["interview_completion_rate"]  # [0,1]
    oar = feats["offer_acceptance_rate"]      # [0,1] (sentinels already handled)
    rec = feats["recency_score"]              # [0,1]
    otw = 1.1 if feats["open_to_work"] else 1.0

    # If GitHub isn't linked, drop its weight entirely and renormalize across
    # the remaining signals rather than scoring the missing signal as 0 —
    # that was a real bug (indistinguishable from "linked, zero activity").
    weights = {"rr": 0.30, "ice": 0.20, "oar": 0.15, "rec": 0.25, "gh": 0.10}
    values  = {"rr": rr, "ice": ice, "oar": oar, "rec": rec}
    if feats.get("has_github", False):
        values["gh"] = min(feats["github_activity_score"] / 100.0, 1.0)
    else:
        del weights["gh"]
    total_weight = sum(weights.values())
    behavioral = sum(values[k] * w for k, w in weights.items()) / total_weight
    # behavioral is [0, 1] → map to modifier [0.6, 1.15]
    modifier = 0.60 + behavioral * 0.55
    modifier *= otw
    # Hard bound
    return max(0.60, min(1.15, modifier))


# =============================================================================
# REASONING GENERATOR — fact-dense, concern-aware, grounded
# =============================================================================

def generate_reasoning(
    candidate: Dict,
    feats: Dict,
    score: float,
    disqualifier_mult: float,
    concerns: List[str],
    semantic_score: float,
    honeypot_flags: List[str],
) -> str:
    """
    Generates a unique, fact-dense reasoning string that:
    - Cites the 2–4 factors that most drove the score
    - States a concern when one exists (even at high rank)
    - Only includes claims directly verifiable in the schema
    - Varies across candidates (not a fixed template)
    """
    profile  = candidate.get("profile", {})
    signals  = candidate.get("redrob_signals", {})
    career   = candidate.get("career_history", [])

    cid      = candidate.get("candidate_id", "")
    title    = profile.get("current_title", "")
    yoe      = profile.get("years_of_experience", 0)
    company  = profile.get("current_company", "")
    location = profile.get("location", "")

    rr  = signals.get("recruiter_response_rate", 0)
    ice = signals.get("interview_completion_rate", 0)
    n_must  = feats["must_skill_count"]
    n_nice  = feats["nice_skill_count"]
    notice  = signals.get("notice_period_days", 90)
    github  = signals.get("github_activity_score", -1)

    # ── Identify the top positive evidence ────────────────────────────────────
    positives = []

    if feats["title_relevance"] >= 0.85:
        positives.append(f"{title} at {company}")
    elif feats["title_relevance"] >= 0.6:
        positives.append(f"Adjacent ML role: {title}")

    if n_must >= 5:
        positives.append(f"{n_must} verified AI/ML skill groups matched")
    elif n_must >= 3:
        positives.append(f"{n_must} AI/ML skill groups matched")

    if semantic_score >= 0.75:
        positives.append("strong career-narrative fit with JD requirements")
    elif semantic_score >= 0.55:
        positives.append("partial career-narrative alignment")

    if feats["yoe_score"] >= 0.9:
        positives.append(f"{yoe:.1f} yrs (ideal 6–8y band)")

    if feats["location_score"] >= 0.9:
        positives.append(f"located in {location}")

    if github > 0:
        positives.append(f"GitHub activity score {github:.0f}/100")

    if feats["ai_cert_count"] > 0:
        positives.append(f"{feats['ai_cert_count']} AI/ML certification(s)")

    if n_nice >= 2:
        positives.append(f"{n_nice} nice-to-have skills (MLOps, cloud, data-eng)")

    if rr >= 0.7:
        positives.append(f"recruiter response rate {rr:.0%}")

    # ── Build the reasoning string ─────────────────────────────────────────────
    parts = []

    # Lead with the two strongest positives
    if positives:
        parts.append("; ".join(positives[:3]) + f" | {yoe:.1f} yrs exp")
    else:
        parts.append(f"{title} with {yoe:.1f} yrs exp")

    # Notice period if notable
    if notice <= 30:
        parts.append(f"immediately available ({notice}d notice)")
    elif notice >= 120:
        parts.append(f"long notice period ({notice}d)")

    # Honeypot alert takes priority
    if honeypot_flags:
        parts.append("⚠ INTEGRITY FLAG: " + honeypot_flags[0])
    elif concerns:
        for concern in concerns[:2]:
            parts.append(f"⚠ Concern: {concern}")
    elif score < 0.35:
        parts.append("Low domain relevance — likely off-target role")

    return ". ".join(parts)[:300]   # hard cap at 300 chars per spec


# =============================================================================
# MAIN RANKING PIPELINE
# =============================================================================

def load_artifacts(
    artifacts_dir: Path,
) -> Tuple[Optional[Dict], Optional[object], Optional[Dict]]:
    """Load pre-computed embeddings, JD embedding, and company registry."""
    embedding_cache  = None
    jd_embedding     = None
    company_registry = None

    cache_path = artifacts_dir / "candidate_embeddings.npz"
    jd_path    = artifacts_dir / "jd_embedding.npy"
    reg_path   = artifacts_dir / "company_registry.json"

    if HAS_NUMPY and cache_path.exists():
        print(f"[INFO] Loading pre-computed embeddings from {cache_path} …")
        data = np.load(str(cache_path), allow_pickle=True)
        embedding_cache = dict(data)
        print(f"[INFO] Loaded {len(embedding_cache)} cached embeddings")

    if HAS_NUMPY and jd_path.exists():
        jd_embedding = np.load(str(jd_path))
        print("[INFO] Loaded JD embedding")

    if reg_path.exists():
        with open(reg_path, "r", encoding="utf-8") as f:
            company_registry = json.load(f)
        print(f"[INFO] Loaded company registry ({len(company_registry)} companies)")
    else:
        print("[INFO] No company registry found — honeypot check 9 (age-vs-tenure "
              "cross-check) will be skipped")

    return embedding_cache, jd_embedding, company_registry


def rank_candidates(
    candidates_path: str,
    output_path: str,
    artifacts_dir: str = "./artifacts",
    top_n: int = 100,
) -> None:
    t0 = time.time()
    art_dir = Path(artifacts_dir)

    # ── Load artifacts ─────────────────────────────────────────────────────────
    embedding_cache, jd_embedding, company_registry = load_artifacts(art_dir)

    # ── Stream candidates ──────────────────────────────────────────────────────
    print(f"[INFO] Streaming candidates from {candidates_path} …")
    scored: List[Dict] = []
    honeypotted: List[Dict] = []

    n_processed = 0
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue

            n_processed += 1
            cid = candidate.get("candidate_id", f"UNKNOWN_{n_processed}")

            # ── Layer 0: Honeypot gate ─────────────────────────────────────
            is_hp, hp_flags = check_honeypots(candidate, company_registry)

            # ── Layer 1: Feature extraction ────────────────────────────────
            feats = extract_features(candidate)

            # ── Layer 2: Disqualifiers ─────────────────────────────────────
            disq_mult, concerns = apply_disqualifiers(feats)

            # ── Layer 3: Semantic career relevance ─────────────────────────
            sem_score = semantic_relevance_score(
                feats, cid, embedding_cache, jd_embedding
            )

            # ── Layer 4: Evidence score ────────────────────────────────────
            evidence_score = compute_evidence_score(feats, sem_score)

            # ── Layer 5: Behavioral modifier ───────────────────────────────
            beh_mod = compute_behavioral_modifier(feats)

            # ── Composite final score ──────────────────────────────────────
            final_score = evidence_score * disq_mult * beh_mod

            # Honeypot gets forced to bottom (score capped at 0.001)
            if is_hp:
                final_score = min(final_score, 0.001)

            entry = {
                "candidate_id": cid,
                "score":         round(min(max(final_score, 0.0001), 0.9999), 4),
                "evidence_score": evidence_score,
                "disq_mult":     disq_mult,
                "beh_mod":       beh_mod,
                "sem_score":     sem_score,
                "feats":         feats,
                "concerns":      concerns,
                "honeypot_flags": hp_flags,
                "candidate":     candidate,
            }
            if is_hp:
                honeypotted.append(entry)
            else:
                scored.append(entry)

            if n_processed % 10000 == 0:
                elapsed = time.time() - t0
                print(f"[INFO] Processed {n_processed} candidates in {elapsed:.1f}s …")

    print(f"[INFO] Total processed: {n_processed} | Honeypots: {len(honeypotted)}")

    # ── Sort: non-honeypots first by score desc, then honeypots ───────────────
    scored.sort(key=lambda x: (-x["score"], x["candidate_id"]))
    # Tie-break on candidate_id ascending (per spec)
    all_ranked = scored + sorted(honeypotted, key=lambda x: x["candidate_id"])

    # ── Take top 100 ──────────────────────────────────────────────────────────
    top_candidates = all_ranked[:top_n]

    # Enforce strictly non-increasing scores (prevents validation failure)
    # and assign integer ranks 1..100
    if top_candidates:
        prev_score = top_candidates[0]["score"]
        for i, entry in enumerate(top_candidates):
            if entry["score"] > prev_score:
                entry["score"] = prev_score
            prev_score = entry["score"]

    # ── Write submission CSV ───────────────────────────────────────────────────
    print(f"[INFO] Writing submission to {output_path} …")
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, entry in enumerate(top_candidates, start=1):
            reasoning = generate_reasoning(
                candidate=entry["candidate"],
                feats=entry["feats"],
                score=entry["score"],
                disqualifier_mult=entry["disq_mult"],
                concerns=entry["concerns"],
                semantic_score=entry["sem_score"],
                honeypot_flags=entry["honeypot_flags"],
            )
            writer.writerow([
                entry["candidate_id"],
                rank,
                f"{entry['score']:.4f}",
                reasoning,
            ])

    elapsed = time.time() - t0
    print(f"[INFO] Done. Ranked {len(top_candidates)} candidates in {elapsed:.1f}s")

    # ── Summary stats ──────────────────────────────────────────────────────────
    if top_candidates:
        top10_titles = [e["candidate"]["profile"]["current_title"] for e in top_candidates[:10]]
        print("\n[INFO] Top-10 candidate titles:")
        for i, t in enumerate(top10_titles, 1):
            print(f"  {i:2d}. {t}")
        hp_in_top100 = sum(1 for e in top_candidates if e["honeypot_flags"])
        print(f"\n[INFO] Honeypots in top-100: {hp_in_top100} (spec requires <10)")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="RedrRob AI Candidate Ranker — produces submission.csv"
    )
    parser.add_argument(
        "--candidates",
        default="./candidates.jsonl",
        help="Path to candidates.jsonl (default: ./candidates.jsonl)",
    )
    parser.add_argument(
        "--out",
        default="./submission.csv",
        help="Output CSV path (default: ./submission.csv)",
    )
    parser.add_argument(
        "--artifacts",
        default="./artifacts",
        help="Directory containing pre-computed artifacts (default: ./artifacts)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=100,
        help="Number of candidates to include (default: 100)",
    )
    args = parser.parse_args()

    rank_candidates(
        candidates_path=args.candidates,
        output_path=args.out,
        artifacts_dir=args.artifacts,
        top_n=args.top_n,
    )


if __name__ == "__main__":
    main()
