"""Turn radiology reports into labels with Gemma 2, running on a Kaggle GPU.

We never ask the model to write an answer. For each report and each finding it gets a yes/no
question, and we read how much probability it puts on "Yes" against "No" as its first word. That
gives a score between 0 and 1 that keeps the model's hesitation, with nothing to parse.

QUESTIONS below holds the 12 questions. Most of the medical knowledge in this project is there:
what counts as a tear, how big an effusion has to be, which words hint at osteoarthritis when the
report doesn't name it.

    python extract_labels_gemma.py probe      --limit 40    # measure the speed
    python extract_labels_gemma.py validate                 # score the 58 labelled studies
    python extract_labels_gemma.py run                      # score the 4,349 others
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# The 9B model takes about 21 GB, which fits across Kaggle's two T4 GPUs. It has to be the
# instruction-tuned version ("-it"): the base model doesn't answer questions.
DEFAULT_MODEL = "/kaggle/input/gemma-2/transformers/gemma-2-9b-it/1"

LABELS = ['ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus', 'Medial OA', 'Lateral OA',
          'PF OA', 'Effusion', 'Synovitis', "Baker's", 'Contusion', 'Fracture']

# One question per finding, spelling out what counts as yes and what doesn't.
QUESTIONS = {
"ACL": """Does this knee MRI report describe an injury to the ANTERIOR CRUCIATE LIGAMENT (ACL)?
Count as yes: partial tear, complete tear, rupture, grade 2 or higher sprain.
Count as no: intact, normal, "no tear", or mucoid/myxoid degeneration without a tear.""",

"MCL": """Does this report describe an injury to the MEDIAL COLLATERAL LIGAMENT (MCL)?
Count as yes: partial tear, complete tear, grade 2 or higher sprain.
Count as no: intact, normal, or an isolated grade 1 sprain with only periligamentous oedema.""",

"Medial Meniscus": """Does this report describe a TEAR of the MEDIAL (internal) meniscus?
Count as yes: any tear reaching the articular surface, radial/horizontal/bucket-handle/root tear.
Count as no: normal, "not torn", or intrasubstance degeneration that does NOT reach the surface.
Be careful: the LATERAL meniscus is a different structure -- ignore findings about it.""",

"Lateral Meniscus": """Does this report describe a TEAR of the LATERAL (external) meniscus?
Count as yes: any tear reaching the articular surface, radial/horizontal/bucket-handle/root tear.
Count as no: normal, "not torn", or intrasubstance degeneration that does NOT reach the surface.
Be careful: the MEDIAL meniscus is a different structure -- ignore findings about it.""",

"Medial OA": """Does this report describe OSTEOARTHRITIS or CARTILAGE DAMAGE in the MEDIAL
tibiofemoral compartment? Reports rarely say "osteoarthritis" -- the signal is cartilage
vocabulary: chondropathy, chondromalacia, chondrosis, chondral ulcer/fissure, cartilage
thinning or loss, osteophytes, joint space narrowing, subchondral cysts.
Count as yes: any of the above in the medial compartment, or "tricompartmental OA".
Count as no: medial cartilage intact or normal.""",

"Lateral OA": """Does this report describe OSTEOARTHRITIS or CARTILAGE DAMAGE in the LATERAL
tibiofemoral compartment? The signal is cartilage vocabulary: chondropathy, chondromalacia,
chondrosis, chondral ulcer/fissure, cartilage thinning or loss, osteophytes, joint space
narrowing. Count as yes: any of the above in the lateral compartment, or "tricompartmental OA".
Count as no: lateral cartilage intact or normal.""",

"PF OA": """Does this report describe OSTEOARTHRITIS or CARTILAGE DAMAGE in the PATELLOFEMORAL
compartment (patella, patellar facets, trochlea)? The signal is cartilage vocabulary:
chondromalacia patellae, retropatellar chondropathy, trochlear chondral loss, patellar
osteophytes. Count as yes: any of the above, or "tricompartmental OA".
Count as no: patellar and trochlear cartilage intact or normal.""",

"Effusion": """Does this report describe a JOINT EFFUSION of at least moderate volume?
Count as yes: moderate, large, marked, massive, or abundant joint effusion / hemarthrosis.
Count as no: no effusion, or only a trace / small / mild / minimal effusion.
Note the threshold: a merely small effusion counts as NO.""",

"Synovitis": """Does this report explicitly describe SYNOVITIS?
Count as yes: the words synovitis, synovial thickening, synovial hypertrophy, or synovial
proliferation appear.
Count as no: the report does not mention the synovium at all.
Do NOT infer synovitis from effusion, bursitis, or fat-pad oedema.""",

"Baker's": """Does this report describe a BAKER'S CYST (popliteal cyst)?
Count as yes: a Baker's / popliteal cyst is present, especially if measured or called moderate
or large. Count as no: "no popliteal cyst", "no Baker's cyst", or only a trace cyst.""",

"Contusion": """Does this report describe a BONE CONTUSION (bone bruise / traumatic bone marrow
oedema)? Count as yes: bone contusion, bone bruise, kissing contusion, contusional marrow
oedema, or bone marrow oedema in a clearly traumatic context.
Count as no: no bone contusion, or subchondral oedema that is reactive to cartilage loss
(degenerative rather than traumatic). MUSCLE contusion is not bone contusion -- that is a no.""",

"Fracture": """Does this report describe a FRACTURE?
Count as yes: any fracture, including avulsion, Segond, subchondral insufficiency, stress, or
osteochondral impaction fracture.
Count as no: "no fracture" or "no acute fracture".""",
}

PREAMBLE = """You are a musculoskeletal radiologist reading knee MRI reports.
Reports may be in English, Spanish, Turkish, Croatian, Greek, German, Bulgarian, Dutch or
French. Read the source language directly.

A finding is NOT present merely because the anatomy is named -- reports describe every
structure and most are normal. Watch for negation ("sin signos de rotura", "geen",
"yoktur", "bez znakova", "ohne", "no evidence of").

Answer the question with exactly one word: Yes or No."""


def build_prompt(tok, report: str, label: str) -> str:
    user = f"{PREAMBLE}\n\n<report>\n{report.strip()}\n</report>\n\n{QUESTIONS[label]}"
    return tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
    )


def yes_no_token_ids(tok) -> tuple[list[int], list[int]]:
    """Collect every surface form the model might emit, so we sum the full mass."""
    def ids_for(words):
        out = set()
        for w in words:
            for variant in (w, " " + w):
                enc = tok.encode(variant, add_special_tokens=False)
                if enc:
                    out.add(enc[0])
        return sorted(out)

    yes = ids_for(["Yes", "yes", "YES"])
    no = ids_for(["No", "no", "NO"])
    overlap = set(yes) & set(no)
    if overlap:
        sys.exit(f"Yes/No token ids collide: {overlap} -- prompt needs rewording")
    return yes, no


@torch.no_grad()
def score_batch(model, tok, prompts: list[str], yes_ids, no_ids, device) -> np.ndarray:
    """P(Yes) at the first answer position, for a batch of prompts."""
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    # logits_to_keep=1 builds the vocabulary distribution for the LAST position only.
    # Without it HF materialises batch x seq_len x 256128 floats -- ~3.4 GB at batch 12,
    # 99.8% of which the [:, -1, :] slice below throws away. That was the OOM.
    try:
        out = model(**enc, logits_to_keep=1)
    except TypeError:
        out = model(**enc, num_logits_to_keep=1)            # transformers < 4.49 spelling
    logits = out.logits[:, -1, :].float()                   # left padding -> -1 is the answer slot
    p = torch.softmax(logits, dim=-1)
    p_yes = p[:, yes_ids].sum(dim=-1)
    p_no = p[:, no_ids].sum(dim=-1)
    return (p_yes / (p_yes + p_no)).cpu().numpy()           # renormalise over just Yes/No


def load_model(args):
    print(f"Loading {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"                                # required: last position must be real
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # fp16, not bf16: Kaggle's T4 is Turing and has no bf16 silicon -- it emulates in
    # software and crawls. eager attention is required: Gemma-2 soft-caps its attention
    # logits and the SDPA/flash kernels skip that, which silently corrupts the scores.
    kw = dict(device_map="auto", torch_dtype=torch.float16, attn_implementation="eager")
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        kw.pop("torch_dtype")
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
    return tok, model


def load_train(base=None) -> pd.DataFrame:
    if base is None:
        cands = ["/kaggle/input/rsna-knee-abnormality-detection",
                 "/kaggle/input/competitions/rsna-knee-abnormality-detection", "."]
        base = next((p for p in cands if os.path.exists(os.path.join(p, "train.csv"))), None)
        if base is None:
            hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
            base = os.path.dirname(hits[0]) if hits else None
    if base is None:
        sys.exit("Could not find train.csv -- pass --data-dir")
    return pd.read_csv(os.path.join(base, "train.csv"))


def auc(scores, y) -> float:
    scores, y = np.asarray(scores, float), np.asarray(y, int)
    p, n = scores[y == 1], scores[y == 0]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    gt = (p[:, None] > n[None, :]).sum()
    eq = (p[:, None] == n[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(p) * len(n)))


OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


def score_reports(model, tok, reports, yes_ids, no_ids, device, batch_size,
                  attn_budget=5_000_000) -> pd.DataFrame:
    """One row per report, one column per label.

    Batches are sized by content, not by a fixed count. Eager attention allocates
    batch x heads x L x L floats, so cost grows with the SQUARE of report length:
    a 1,100-token report costs 4x what a 550-token one does. We hold
    batch x L^2 under attn_budget, which lets short reports run wide and long ones
    run narrow, instead of making every batch pay for the worst report in the set.
    """
    # All 12 prompts for a report differ only in the trailing question (~40 tokens),
    # so one measurement per report is enough to size its batches.
    lens = [len(tok.encode(build_prompt(tok, r, LABELS[0]), add_special_tokens=False))
            for r in reports]
    order = sorted(range(len(reports)), key=lambda i: lens[i])   # short first: denser batches
    jobs = [(i, lab) for i in order for lab in LABELS]

    out = np.zeros((len(reports), len(LABELS)))
    t0, done, s = time.time(), 0, 0
    while s < len(jobs):
        L = max(lens[i] for i, _ in jobs[s:s + batch_size])
        n = max(1, min(batch_size, attn_budget // max(L * L, 1)))
        chunk = jobs[s:s + n]

        while True:                                              # out of memory: try again with half the batch
            prompts = [build_prompt(tok, reports[i], lab) for i, lab in chunk]
            try:
                scores = score_batch(model, tok, prompts, yes_ids, no_ids, device)
                break
            except OOM:
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                chunk = chunk[:len(chunk) // 2]
                print(f"\n  OOM at L={L} -- retrying with batch {len(chunk)}", flush=True)

        for (i, lab), sc in zip(chunk, scores):
            out[i, LABELS.index(lab)] = sc
        s += len(chunk)
        done += len(chunk)
        rate = done / (time.time() - t0)
        eta = (len(jobs) - done) / rate / 60
        print(f"\r  {done}/{len(jobs)} passes  {rate:.1f}/s  ETA {eta:.1f} min", end="", flush=True)
    print()
    return pd.DataFrame(out, columns=LABELS)


def run_probe(args):
    """Measure real throughput on a small slice before committing to the full run."""
    tok, model = load_model(args)
    yes_ids, no_ids = yes_no_token_ids(tok)
    print(f"Yes ids {yes_ids} | No ids {no_ids}")
    train = load_train(args.data_dir).head(args.limit)
    dev = next(model.parameters()).device
    t0 = time.time()
    P = score_reports(model, tok, list(train.Report.astype(str)), yes_ids, no_ids, dev, args.batch_size, args.attn_budget)
    el = time.time() - t0
    per = el / len(train)
    print(f"\n{per:.2f} s/report -> 4349 reports = {per * 4349 / 3600:.1f} h "
          f"({'fits' if per * 4349 < 8.5 * 3600 else 'DOES NOT FIT'} in one 9h session)")
    print(P.round(3).head(10).to_string())


def run_validate(args):
    """The number that matters: per-label AUC against the 58 gold studies."""
    tok, model = load_model(args)
    yes_ids, no_ids = yes_no_token_ids(tok)
    train = load_train(args.data_dir)
    gold = train[train[LABELS].notna().all(axis=1)].copy()
    print(f"Validating on {len(gold)} gold studies\n")

    dev = next(model.parameters()).device
    P = score_reports(model, tok, list(gold.Report.astype(str)), yes_ids, no_ids, dev, args.batch_size, args.attn_budget)
    P.insert(0, "StudyInstanceUID", gold.StudyInstanceUID.values)
    P.to_csv("gold58_gemma_scores.csv", index=False)

    rows = []
    for c in LABELS:
        y = gold[c].values.astype(int)
        s = P[c].values
        rows.append({"label": c, "n_pos": int(y.sum()), "AUC": round(auc(s, y), 3),
                     "mean_p_pos": round(float(s[y == 1].mean()), 2),
                     "mean_p_neg": round(float(s[y == 0].mean()), 2)})
    res = pd.DataFrame(rows).sort_values("AUC")
    print(res.to_string(index=False))
    print(f"\nMacro-AUC of the text extractor on gold: {res.AUC.mean():.3f}")
    print("The image model is trained on scores like these.")

    print_language_breakdown(gold, P)
    print("\nWrote gold58_gemma_scores.csv")


def find_input(name, root="/kaggle/input",
               skip=("competitions", "models", "rsna-knee-abnormality-detection")):
    """Find a file among attached inputs (e.g. another notebook's output) without
    walking into the competition mount, which holds every DICOM."""
    if os.path.exists(name):
        return name
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath == root:
            dirnames[:] = [d for d in dirnames if d not in skip]
        if name in filenames:
            return os.path.join(dirpath, name)
    return None


def language_of(gold: pd.DataFrame):
    """Language per gold study. langdetect is absent on Kaggle with internet off, so
    fall back to the language column saved by notebook 01 (attach its output)."""
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
        return gold.Report.astype(str).apply(detect).values
    except ImportError:
        path = find_input("gold_58.csv")
        if path is None:
            return None
        lang = pd.read_csv(path).set_index("StudyInstanceUID")["lang"]
        return gold.StudyInstanceUID.map(lang).fillna("unknown").values


def print_language_breakdown(gold: pd.DataFrame, P: pd.DataFrame):
    """Per-language macro-AUC. P must be row-aligned with gold."""
    langs = language_of(gold)
    if langs is None:
        print("\nPer-language breakdown skipped: no langdetect and no gold_58.csv input attached")
        return
    print("\nPer-language macro-AUC (tiny n -- directional only; labels with one class are skipped):")
    for lg in pd.Series(langs).value_counts().index:
        rows = np.flatnonzero(langs == lg)                     # positions, not train.csv index
        sub = gold.iloc[rows]
        m = np.nanmean([auc(P[c].values[rows], sub[c].values.astype(int)) for c in LABELS])
        print(f"  {lg}: n={len(sub):2d}  macro-AUC={m:.3f}")


def run_langs(args):
    """CPU only: per-language AUC from an earlier validate's gold58_gemma_scores.csv."""
    path = find_input("gold58_gemma_scores.csv")
    if path is None:
        sys.exit("gold58_gemma_scores.csv not found -- run validate, or attach the notebook that did")
    train = load_train(args.data_dir)
    gold = train[train[LABELS].notna().all(axis=1)].copy()
    P = pd.read_csv(path).set_index("StudyInstanceUID").loc[gold.StudyInstanceUID].reset_index()
    print(f"Scores from {path}")
    print_language_breakdown(gold, P)


def run_full(args):
    tok, model = load_model(args)
    yes_ids, no_ids = yes_no_token_ids(tok)
    train = load_train(args.data_dir)
    todo = train if args.all else train[train[LABELS].isna().all(axis=1)]
    out = "pseudo_labels.csv"
    if args.shard:
        # 4,349 reports take ~11.6 h, over Kaggle's 9 h session. Every n-th row
        # (interleaved) gives each shard the same mix of report lengths, so they finish
        # in about the same time. Merge the pseudo_labels_shard*.csv files afterwards.
        i, n = map(int, args.shard.split("/"))
        todo = todo.iloc[i::n]
        out = f"pseudo_labels_shard{i}of{n}.csv"
    print(f"Scoring {len(todo)} reports x {len(LABELS)} labels -> {out}\n")

    dev = next(model.parameters()).device
    P = score_reports(model, tok, list(todo.Report.astype(str)), yes_ids, no_ids, dev, args.batch_size, args.attn_budget)
    P.insert(0, "StudyInstanceUID", todo.StudyInstanceUID.values)

    # Synovitis is the finding reports say least about: more than half of the labelled cases
    # never mention it. It often comes with an effusion, so where the model is unsure we lean on
    # its effusion score. On the 58, 63% of knees with an effusion had synovitis, 22% without.
    unsure = P.Synovitis.between(0.35, 0.65)
    P.loc[unsure, "Synovitis"] = 0.22 + (0.63 - 0.22) * P.loc[unsure, "Effusion"]
    print(f"Applied effusion-conditioned Synovitis prior to {int(unsure.sum())} reports")

    P.to_csv(out, index=False)
    print(f"Wrote {out}  ({len(P)} studies)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "validate", "run", "langs"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=40)
    # 5 million always fitted on two T4s; 9 million ran out of memory on long reports.
    ap.add_argument("--attn-budget", type=int, default=5_000_000,
                    help="cap on batch_size * seq_len^2; lower it if you still OOM")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--all", action="store_true", help="run: include the 58 gold studies too")
    ap.add_argument("--shard", default=None, help="run: 'i/n' scores every n-th report starting at i")
    a = ap.parse_args()
    {"probe": run_probe, "validate": run_validate, "run": run_full, "langs": run_langs}[a.mode](a)
