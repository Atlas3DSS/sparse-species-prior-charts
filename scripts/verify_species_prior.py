#!/usr/bin/env python3
"""Standalone S=0 Verifier for Atlas3DSS/sparse-species-prior-charts."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def verify_hygiene() -> None:
    for p in ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or p.name == "verify_species_prior.py":
            continue
        if p.suffix in (".md", ".py", ".json", ".txt", ".html", ".csv"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            low = txt.lower()
            for tok in ("walk the dogs", "4 dogs", "dog-1", "dog-2", "dog-3", "dog-4", "monkeyism"):
                if tok in low:
                    raise AssertionError(f"Forbidden token '{tok}' in {p}")
            if re.search(r"/home/[A-Za-z0-9._-]+/", txt):
                raise AssertionError(f"Home path leak in {p}")


def verify_strict_sums() -> int:
    lines = [ln.strip() for ln in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        exp, rel = ln.split("  ", 1)
        act = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if act != exp:
            raise AssertionError(f"SHA256 mismatch on {rel}")
    return len(lines)


def verify_invariants(res: dict) -> None:
    assert res["certifies_zero_unknowns"] is False
    t1 = res["MVP_T1_cross_species_generalization"]["macro"]
    assert t1["n_calls"] == 3181 and t1["n_species"] == 7
    assert t1["local_beats_universal_species_count"] == 7
    assert t1["prior_1d_beats_universal_species_count"] >= 6
    assert t1["mean_local_chart_animal_cv_auroc"] > t1["mean_universal_10d_loso_auroc"] + 0.10
    assert t1["mean_prior_1d_duration_auroc"] > t1["mean_universal_10d_loso_auroc"] + 0.05

    t2 = res["MVP_T2_morton_sign_consistency"]
    assert t2["log_dur"]["pos_species"] == 7
    assert t2["log_centroid"]["by_species"]["Pig"] < -0.50 and t2["log_centroid"]["by_species"]["WildBoar"] > 0.50

    assert "compute_environment" in res
    t4 = res["MVP_T4_purr_growl_cry_diphthong"]
    assert t4["is_synthetic"] is True
    assert t4["data_origin"] == "synthetic_parametric_sine_noise_waveforms"
    assert t4["certifies_zero_unknowns"] is False
    assert t4["naive_1d_cat_misclassified_as_dog_growl"] is True
    assert t4["local_2d_all_three_separated"] is True
    assert t4["toggle_off_matches_naive_1d_exact"] is True and t4["toggle_off_diff"] == 0.0

    wavs = sorted((ROOT / "docs" / "audio").glob("*.wav"))
    assert len(wavs) == 8
    for wp in wavs:
        with wave.open(str(wp), "rb") as wf:
            assert wf.getframerate() == 44100 and wf.getnchannels() == 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-sums", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    verify_hygiene()
    if args.recompute:
        from scripts.run_species_prior_benchmark import run_benchmark

        res = run_benchmark()
    else:
        res = json.loads((ROOT / "results" / "sparse_species_prior_results.json").read_text(encoding="utf-8"))
    verify_invariants(res)
    n_sums = verify_strict_sums() if args.strict_sums else 0
    print(f"VERIFY_SPECIES_PRIOR_OK | calls=3181 | species=7 | local_vs_uni=7/7 | dur_sign=7/7 | audio=8/8 | toggle_off=0.0 | strict_sums={n_sums}")


if __name__ == "__main__":
    main()
