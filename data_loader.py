import hashlib
from datasets import load_dataset
from tqdm.auto import tqdm

_ALIASES = {
    "question":  ["question", "query", "input", "prompt"],
    "answer":    ["answer", "response", "output", "label", "answers"],
    "documents": ["documents", "context", "contexts", "passages", "docs"],
}


def _field(row, key):
    for alias in _ALIASES[key]:
        if alias in row:
            val = row[alias]
            if key == "answer" and isinstance(val, (list, dict)):
                val = val[0] if isinstance(val, list) else str(val)
            return val
    return ""


def _make_id(domain, idx, p_idx):
    h = hashlib.md5(f"{domain}:{idx}:{p_idx}".encode()).hexdigest()[:12]
    return f"{domain}_{h}"


def load_ragbench(config):
    all_docs = []
    for domain in config["domains"]:
        print(f"Loading: {domain}")
        try:
            ds = load_dataset(
                "rungalileo/ragbench", domain,
                split=config["split"], trust_remote_code=True
            )
        except Exception as e:
            print(f"  ✗ {domain}: {e}")
            continue

        n = min(config["max_samples_per_domain"], len(ds))
        ds = ds.select(range(n))
        print(f"  → {n} rows")

        for idx, row in enumerate(tqdm(ds, desc=domain, leave=False)):
            question = _field(row, "question")
            answer   = _field(row, "answer")
            passages = _field(row, "documents")

            if isinstance(passages, str):
                passages = [passages]
            elif isinstance(passages, list):
                passages = [p if isinstance(p, str) else str(p) for p in passages]
            else:
                passages = [str(passages)]

            for p_idx, passage in enumerate(passages):
                if passage.strip():
                    all_docs.append({
                        "id":       _make_id(domain, idx, p_idx),
                        "text":     passage.strip(),
                        "domain":   domain,
                        "question": question,
                        "answer":   answer,
                        "source":   f"{domain}:row{idx}:p{p_idx}",
                    })

    print(f"\n✅ Total documents: {len(all_docs)}")
    return all_docs
