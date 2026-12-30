"""Evaluation text of the pure GDN perplexity scripts."""

from datasets import load_dataset

C4_CHUNKS = 77  # the first 77 chunks of the concatenated C4 validation text, as in harness/granite_common.py


def texts(name, seqlen=2048):
    if name == "wiki":
        return load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]
    ds = load_dataset(
        "allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"}, split="validation"
    )
    out, n = [], 0
    for d in ds.select(range(3000))["text"]:
        out.append(d)
        n += len(d) // 3
        if n > int(C4_CHUNKS * seqlen * 1.4) * 1.5:
            break
    return out
