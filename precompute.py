#!/usr/bin/env python3
"""
Offline Pre-computation Script
================================
Run ONCE before ranking. Produces:
    artifacts/jd_embedding.npy          — JD embedding (sentence-transformer)
    artifacts/candidate_embeddings.npz  — Per-candidate career-text embeddings
    artifacts/company_registry.json     — Company name → {industry, size, min_start_date}

This script CAN use the network and GPU. The ranking step (rank.py) uses
only the artifacts produced here and works CPU-only with no network.

Usage:
    python precompute.py --candidates ./candidates.jsonl --model all-MiniLM-L6-v2
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import date

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    print("[ERROR] numpy is required: pip install numpy")
    sys.exit(1)

try:
    from sentence_transformers import SentenceTransformer
    HAS_SBERT = True
except ImportError:
    print("[WARNING] sentence-transformers not available. Install with:")
    print("  pip install sentence-transformers")
    HAS_SBERT = False


JD_TEXT = """
Senior AI Engineer -- Founding Team, Redrob AI (Series A, India).
Own the intelligence layer of a recruiting platform: ranking, retrieval, and
candidate-JD matching systems. Ideal profile: 6-8 years total experience,
4-5 of which are applied ML/AI at PRODUCT companies (not pure services),
having shipped an end-to-end ranking, search, or recommendation system to
real users at meaningful scale. Must-have: production experience with
embeddings-based retrieval (sentence-transformers, OpenAI embeddings, BGE,
E5) deployed to real users; production experience with a vector DB or hybrid
search stack (Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch,
FAISS); strong Python; hands-on experience designing evaluation frameworks
for ranking systems (NDCG, MRR, MAP, offline/online correlation, A/B
interpretation). Nice-to-have: LLM fine-tuning (LoRA/QLoRA/PEFT),
learning-to-rank, HR-tech background, distributed systems, open-source
contributions. Location: Pune/Noida preferred, hybrid with quarterly
offsite travel; Hyderabad/Mumbai/Delhi NCR also welcome. Does NOT want:
pure-research-only candidates with no production deployment; no hands-on
coding in the last 18 months (architecture/tech-lead only); recent (<12mo)
LangChain-calls-OpenAI-only experience with no pre-LLM-era production ML
history; title-chasers (seniority escalation via <18-month tenures);
services-only careers with zero product-company experience; CV/speech/
robotics-only expertise without significant NLP/IR exposure; closed-source-
only careers of 5+ years with no external validation.
"""


def build_candidate_text(candidate: dict) -> str:
    """Build a rich text representation of a candidate for embedding."""
    profile = candidate.get("profile", {})
    career  = candidate.get("career_history", [])
    skills  = candidate.get("skills", [])
    edu     = candidate.get("education", [])

    parts = []

    # Headline and summary (most signal-rich)
    parts.append(profile.get("headline", ""))
    parts.append(profile.get("summary", ""))

    # Current title and industry
    parts.append(f"Current role: {profile.get('current_title', '')} at {profile.get('current_company', '')}")
    parts.append(f"Industry: {profile.get('current_industry', '')}")

    # Full career descriptions (most text, most signal)
    for r in career:
        role_header = f"{r.get('title','')} at {r.get('company','')} ({r.get('industry','')})"
        parts.append(role_header)
        parts.append(r.get("description", ""))

    # Skills
    skill_names = [s.get("name", "") for s in skills]
    parts.append("Skills: " + ", ".join(skill_names))

    # Education
    for e in edu:
        parts.append(f"{e.get('degree','')} in {e.get('field_of_study','')} from {e.get('institution','')}")

    return " ".join(filter(None, parts))


def build_company_registry(candidates_path: str) -> dict:
    """
    Build company registry: company_name → {industry, company_size,
    earliest_start_date, earliest_start_source}
    Used for honeypot detection (age-vs-tenure check).

    earliest_start_source is the candidate_id that contributed the earliest
    start_date on record for that company. This is stored so the honeypot
    check in rank.py can exclude a candidate's own contribution when
    comparing them against the registry — otherwise a candidate could never
    be flagged for pre-dating the registry entry they themselves set.
    """
    print("[INFO] Building company registry …")
    registry = {}
    n = 0

    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            cid = candidate.get("candidate_id", "")

            for r in candidate.get("career_history", []):
                company = r.get("company", "").strip()
                if not company:
                    continue
                start_date = r.get("start_date", "")

                if company not in registry:
                    registry[company] = {
                        "industry": r.get("industry", ""),
                        "company_size": r.get("company_size", ""),
                        "earliest_start_date": start_date,
                        "earliest_start_source": cid,
                    }
                else:
                    existing = registry[company]["earliest_start_date"]
                    if start_date and (not existing or start_date < existing):
                        registry[company]["earliest_start_date"] = start_date
                        registry[company]["earliest_start_source"] = cid

            if n % 20000 == 0:
                print(f"  … processed {n} candidates, {len(registry)} unique companies")

    print(f"[INFO] Company registry: {len(registry)} companies from {n} candidates")
    return registry


def precompute_embeddings(
    candidates_path: str,
    artifacts_dir: Path,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Company registry ────────────────────────────────────────────────────
    registry = build_company_registry(candidates_path)
    reg_path = artifacts_dir / "company_registry.json"
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    print(f"[INFO] Saved company registry → {reg_path}")

    if not HAS_SBERT:
        print("[WARNING] Skipping embeddings (sentence-transformers not installed)")
        print("          Ranking will use keyword-heuristic fallback instead.")
        return

    # ── 2. Load model ──────────────────────────────────────────────────────────
    print(f"[INFO] Loading sentence-transformer model: {model_name} …")
    model = SentenceTransformer(model_name)

    # ── 3. JD embedding ────────────────────────────────────────────────────────
    print("[INFO] Computing JD embedding …")
    jd_emb = model.encode(JD_TEXT, convert_to_numpy=True)
    jd_path = artifacts_dir / "jd_embedding.npy"
    np.save(str(jd_path), jd_emb)
    print(f"[INFO] Saved JD embedding ({jd_emb.shape}) → {jd_path}")

    # ── 4. Candidate embeddings ────────────────────────────────────────────────
    print("[INFO] Computing candidate embeddings (this may take several minutes) …")

    candidate_ids   = []
    candidate_texts = []

    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid  = candidate.get("candidate_id", "")
            text = build_candidate_text(candidate)
            candidate_ids.append(cid)
            candidate_texts.append(text)

    n_total = len(candidate_ids)
    print(f"[INFO] {n_total} candidates to embed …")

    # Batch encode
    all_embeddings = []
    for i in range(0, n_total, batch_size):
        batch = candidate_texts[i:i + batch_size]
        embs  = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        all_embeddings.append(embs)
        if (i // batch_size) % 50 == 0:
            print(f"  … {i}/{n_total} embedded")

    import numpy as np
    all_embs = np.vstack(all_embeddings)   # shape: [n_candidates, embedding_dim]

    # Save as compressed npz with IDs as keys
    emb_path = artifacts_dir / "candidate_embeddings.npz"
    save_dict = {cid: emb for cid, emb in zip(candidate_ids, all_embs)}
    np.savez_compressed(str(emb_path), **save_dict)
    print(f"[INFO] Saved {len(save_dict)} embeddings → {emb_path}")
    print(f"[INFO] Pre-computation complete!")


def main():
    parser = argparse.ArgumentParser(description="Pre-compute embeddings and company registry")
    parser.add_argument("--candidates", default="./candidates.jsonl")
    parser.add_argument("--artifacts",  default="./artifacts")
    parser.add_argument("--model",      default="all-MiniLM-L6-v2",
                        help="Sentence-transformer model name")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    precompute_embeddings(
        candidates_path=args.candidates,
        artifacts_dir=Path(args.artifacts),
        model_name=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
