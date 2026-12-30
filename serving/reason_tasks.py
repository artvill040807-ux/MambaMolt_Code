"""Loading, prompts and scoring of MATH-500, Minerva Math, GPQA Diamond and AIME."""

import types
import argparse, json, os, re, time, random

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default="math500,minerva,gpqa")
ap.add_argument("--method", required=True)
ap.add_argument(
    "--system",
    default="none",
    help="system message (Nano '/think', Nemotron-H Reasoning \"{'reasoning': True}\", none = no system message)",
)
ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--top_p", type=float, default=0.95)
ap.add_argument("--max_new_tokens", type=int, default=8192)
ap.add_argument("--samples", type=int, default=1, help="samples per item (accuracy = mean over all samples)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--shard", default="0/1", help="k/n: only items with index i %% n == k")
ap.add_argument(
    "--cb", type=int, default=1, help="1: continuous batching (next item into a finished row), 0: by batches"
)
ap.add_argument(
    "--batch",
    type=int,
    default=16,
    help="items generated together (left padding; next batch after the whole batch finishes)",
)
ap.add_argument("--out_prefix", required=True, help="results = {out_prefix}_{task}.json")
a = types.SimpleNamespace(
    **{x.dest: x.default for x in ap._actions if x.dest != "help"}
)  # argparse defaults (never parses sys.argv)

TAIL = "Please reason step by step, and put your final answer within \\boxed{}."
TAIL_MC = (
    "Please reason step by step, and put the letter of your final answer (A, B, C, or D) within \\boxed{}."
)


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    d = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return s[j + 1 : k]
    return None


def norm(s):
    if s is None:
        return None
    s = (
        str(s)
        .strip()
        .strip("$")
        .replace("\\!", "")
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("dfrac", "frac")
        .replace("tfrac", "frac")
    )
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    return s.replace(" ", "").rstrip(".")


try:
    from math_verify import parse as mv_parse, verify as mv_verify

    HAVE_MV = True
except Exception:
    HAVE_MV = False


def correct_math(pred, gold):
    if pred is None:
        return False
    if HAVE_MV:
        try:
            if mv_verify(mv_parse("$" + gold + "$"), mv_parse("$" + pred + "$")):
                return True
        except Exception:
            pass
    return norm(pred) == norm(gold)


def letter(pred, text):
    for s in (pred or "",):
        m = re.findall(r"\b([ABCD])\b", s.replace("\\text{", " ").replace("}", " "))
        if m:
            return m[-1]
    m = re.findall(r"[Aa]nswer(?: is)?[:\s]*\(?([ABCD])\)?", text)
    return m[-1] if m else None


def load_task(task):
    """[(question prompt, answer, metadata)]"""
    from datasets import load_dataset

    out = []
    if task == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for ex in ds:
            out.append(
                (
                    f"{ex['problem']}\n{TAIL}",
                    str(ex["answer"]),
                    {"level": ex.get("level"), "subject": ex.get("subject")},
                )
            )
    elif task == "minerva":
        ds = load_dataset("math-ai/minervamath", split="test")
        cols = ds.column_names
        PK = next(c for c in ("problem", "question") if c in cols)
        AK = next(c for c in ("answer", "solution") if c in cols)
        for ex in ds:
            g = str(ex[AK])
            gb = last_boxed(g)
            out.append((f"{ex[PK]}\n{TAIL}", gb if gb is not None else g, {}))
    elif task == "gpqa":
        ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
        for i, ex in enumerate(ds):
            ch = [
                ex["Correct Answer"],
                ex["Incorrect Answer 1"],
                ex["Incorrect Answer 2"],
                ex["Incorrect Answer 3"],
            ]
            order = list(range(4))
            random.Random(1000 + i).shuffle(order)  # option order fixed per item (same for all methods)
            opts = [str(ch[j]).strip() for j in order]
            gold = "ABCD"[order.index(0)]
            q = f"{ex['Question'].strip()}\n\nA) {opts[0]}\nB) {opts[1]}\nC) {opts[2]}\nD) {opts[3]}\n\n{TAIL_MC}"
            out.append((q, gold, {"domain": ex.get("High-level domain")}))
    return out
