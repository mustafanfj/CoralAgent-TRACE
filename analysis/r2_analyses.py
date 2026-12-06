"""Post-hoc analyses for Reviewer 2 (no API calls).

R2.3  Scoring robustness: re-score every system with stricter rules and check that the comparisons hold.
      S0 reported scorer (quick_semantic_score, partial credit 0.5 counted as 0.5)
      S1 full match only (score == 1)
      S2 exact match only: normalised string equality, or the same yes/no, or the same number;
         no substring, word-overlap or colour-set rules
R2.5  Visible-bleaching operating points from the stored evidence (prior, focused VQA, GUARD, final answer).
Writes analysis/R2_analyses.md
"""
import gzip
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from coralagent import evaluation as E  # noqa: E402
from coralagent import v12_core as V  # noqa: E402

R = os.path.join(HERE, "..", "results", "v13")
out = []


def p(s=""):
    print(s)
    out.append(s)


def load(m):
    return {r["sample_id"]: r for r in map(json.loads, gzip.open(os.path.join(R, f"{m}.jsonl.gz")))}


def s0(r):
    return V.quick_semantic_score(r["question"], r["answer_gt"], r.get("answer_pred") or "", r["question_type"])


def s1(r):
    return 1.0 if s0(r) >= 1.0 else 0.0


def s2(r):
    g, a = V.normalize_for_match_v12(r["answer_gt"]), V.normalize_for_match_v12(r.get("answer_pred") or "")
    if not g or not a:
        return 0.0
    if g == a:
        return 1.0
    gy, ay = V.yes_no_for_match(g), V.yes_no_for_match(a)
    if gy is not None and ay is not None:
        return float(gy == ay)
    gn, an = V.numeric_for_match(g), V.numeric_for_match(a)
    if gn is not None and an is not None:
        return float(abs(gn - an) < 1e-9)
    return 0.0


A3 = load("A3v13_trace")
B0b, B1, B2 = load("B0b_strict_v13"), load("B1_gpt41_v13"), load("B2_grok_v13")
E5, E6, E7 = load("E5_single_call_same_info"), load("E6_self_consistency"), load("E7a_generic_gpt5_agent")
H = sorted(k for k, r in A3.items() if r["split"] == "H")
H100 = sorted(k for k in E6 if k in A3 and A3[k]["split"] == "H")

p("# Reviewer 2 analyses (post hoc, no API calls)")
p()
p("## R2.3 Reference answers on the held-out set")
refs = [V.normalize_for_match_v12(A3[k]["answer_gt"]) for k in H]
yn = sum(V.yes_no_for_match(x) is not None for x in refs)
num = sum(V.yes_no_for_match(x) is None and V.numeric_for_match(x) is not None for x in refs)
short = sum(len(x.split()) <= 3 for x in refs)
p(f"- n = {len(refs)}; yes/no {yn} ({yn / len(refs):.1%}); numeric {num} ({num / len(refs):.1%}); "
  f"three words or fewer {short} ({short / len(refs):.1%})")
p(f"- by type: {dict(Counter(A3[k]['question_type'] for k in H))}")
p()
p("## R2.3 Scoring robustness")
p("Accuracy and paired difference (CoralAgent-TRACE minus comparator, pp, 95% image-cluster CI) under each scorer.")
p()
comps = [("Strict GPT-5", B0b, H), ("GPT-4.1", B1, H), ("Grok-4.3", B2, H), ("Generic GPT-5 agent", E7, H100),
         ("Single GPT-5 call", E5, H100), ("GPT-5 self-consistency", E6, H100), ("Strict GPT-5 (subset)", B0b, H100)]
p("| Comparator | Set | Scorer | TRACE acc | Comparator acc | Difference (95% CI) | McNemar p |")
p("|---|---|---|---|---|---|---|")
for name, d, keys in comps:
    ks = [k for k in keys if k in d]
    for sname, f in [("S0 reported", s0), ("S1 full match", s1), ("S2 exact only", s2)]:
        a = [f(A3[k]) for k in ks]
        b = [f(d[k]) for k in ks]
        bs = E.paired_bootstrap([(A3[k]["image_id"], x, y) for k, x, y in zip(ks, a, b)])
        bb = sum(1 for x, y in zip(a, b) if x >= 0.5 > y)
        cc = sum(1 for x, y in zip(a, b) if y >= 0.5 > x)
        p(f"| {name} | {'H' if keys is H else 'H100'} | {sname} | {sum(a) / len(a):.3f} | {sum(b) / len(b):.3f} | "
          f"{100 * bs['diff']:+.1f} ({100 * bs['ci_low']:+.1f} to {100 * bs['ci_high']:+.1f}) | "
          f"{E.mcnemar_exact(bb, cc):.3f} |")
p()
for name, d, keys in [("CoralAgent-TRACE", A3, H), ("Strict GPT-5", B0b, H), ("GPT-4.1", B1, H), ("Grok-4.3", B2, H)]:
    c0 = sum(s0(d[k]) >= 1 for k in keys if k in d)
    c2 = sum(s2(d[k]) >= 1 for k in keys if k in d)
    p(f"- {name}: answers credited by S0 {c0}, of which credited by exact match {c2} ({c2 / max(1, c0):.1%})")

# ---------------------------------------------------------------- R2.5 bleaching operating points
p()
p("## R2.5 Visible-bleaching operating points (held-out, post hoc)")
task = [k for k in H if E.in_visible_bleaching_task(A3[k]["question"], A3[k]["question_type"])
        and E.label(A3[k]["question"], A3[k]["question_type"], A3[k]["answer_gt"]) in
        ("visible_bleaching", "no_visible_bleaching")]
pos = [k for k in task if E.label(A3[k]["question"], A3[k]["question_type"], A3[k]["answer_gt"]) == "visible_bleaching"]
neg = [k for k in task if k not in pos]
p(f"- task questions {len(task)}: visible {len(pos)}, none {len(neg)}")


def pr(k, ans):
    r = A3[k]
    return E.prediction(r["question"], r["question_type"], ans)


def src(k):
    r = A3[k]
    v = r.get("verifier") or {}
    return {"final": pr(k, r["answer_pred"]), "prior": pr(k, r.get("baseline_prior_answer")),
            "focused": pr(k, r.get("focused_vqa_answer")), "guard": pr(k, v.get("suggested_answer")),
            "supported": v.get("supported", r.get("verifier_supported"))}


S = {k: src(k) for k in task}


def rates(flag):
    tp = sum(flag(k) for k in pos)
    fp = sum(flag(k) for k in neg)
    return tp / len(pos), 1 - fp / len(neg), tp / max(1, tp + fp), tp, fp


rules = [
    ("Default (final answer)", lambda k: S[k]["final"] == "visible_bleaching"),
    ("Flag if final or focused VQA says visible", lambda k: "visible_bleaching" in (S[k]["final"], S[k]["focused"])),
    ("Flag if any evidence source says visible", lambda k: "visible_bleaching" in (S[k]["final"], S[k]["focused"],
                                                                                    S[k]["prior"], S[k]["guard"])),
]
p()
p("| Operating point | Sensitivity | Specificity | Precision | TP | FP |")
p("|---|---|---|---|---|---|")
for name, f in rules:
    se, spc, prc, tp, fp = rates(f)
    p(f"| {name} | {se:.3f} | {spc:.3f} | {prc:.3f} | {tp} | {fp} |")
for name, d in [("Strict GPT-5", B0b), ("GPT-4.1", B1), ("Grok-4.3", B2)]:
    tp = sum(E.prediction(d[k]["question"], d[k]["question_type"], d[k].get("answer_pred")) == "visible_bleaching" for k in pos if k in d)
    fp = sum(E.prediction(d[k]["question"], d[k]["question_type"], d[k].get("answer_pred")) == "visible_bleaching" for k in neg if k in d)
    p(f"| {name} (reference) | {tp / len(pos):.3f} | {1 - fp / len(neg):.3f} | {tp / max(1, tp + fp):.3f} | {tp} | {fp} |")

# evidence-based referral: answer accepted when the evidence sources agree; otherwise referred to an analyst
p()
p("### Evidence-based referral (screening workflow)")
p("A case is referred when the evidence sources disagree (prior, focused VQA and final answer not all equal) or GUARD"
  " did not mark the answer as supported. A bleached case counts as caught if flagged as bleached or referred.")


def referred(k):
    vals = {S[k]["final"], S[k]["prior"], S[k]["focused"]}
    return len(vals - {None}) > 1 or S[k]["supported"] is False


caught = sum(S[k]["final"] == "visible_bleaching" or referred(k) for k in pos)
ref_all = sum(referred(k) for k in task)
acc_kept = [k for k in task if not referred(k)]
acc = sum(S[k]["final"] == E.label(A3[k]["question"], A3[k]["question_type"], A3[k]["answer_gt"]) for k in acc_kept)
p(f"- bleached cases caught (flagged or referred): {caught}/{len(pos)} = {caught / len(pos):.3f}")
p(f"- referral workload: {ref_all}/{len(task)} = {ref_all / len(task):.3f} of task questions")
p(f"- accuracy of the answers accepted without referral: {acc}/{len(acc_kept)} = {acc / max(1, len(acc_kept)):.3f}")
missed_both = sum(S[k]["prior"] != "visible_bleaching" and S[k]["focused"] != "visible_bleaching" for k in pos
                  if S[k]["final"] != "visible_bleaching")
p(f"- missed cases where prior and focused VQA both did not see bleaching: {missed_both}/"
  f"{sum(S[k]['final'] != 'visible_bleaching' for k in pos)}")
open(os.path.join(HERE, "R2_analyses.md"), "w").write("\n".join(out) + "\n")
