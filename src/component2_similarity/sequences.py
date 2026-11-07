"""Component 2 — attach amino-acid sequences to candidate enzymes.

add_sequences(candidates_df) -> DataFrame   # + sequence column

A sequence source is any callable list[str] (accessions) -> dict[accession, sequence].
The default fetches from the UniProt REST API in batches; a local Swiss-Prot FASTA
reader with the same signature can be passed as `source=` instead. Accessions the
source doesn't return (e.g. merged or obsoleted entries) get a missing sequence.
"""

import time

import pandas as pd
import requests

UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
BATCH_SIZE = 100  # accessions per request; keeps the query URL well under length limits
USER_AGENT = "enzyme-screening/0.1 (python-requests)"


def fetch_uniprot_rest(accessions, batch_size=BATCH_SIZE, retries=3, timeout=60):
    """Sequences for `accessions` from UniProt's REST search, `batch_size` per request."""
    accessions = list(dict.fromkeys(accessions))
    sequences = {}
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for start in range(0, len(accessions), batch_size):
            batch = accessions[start:start + batch_size]
            params = {
                "query": " OR ".join(f"accession:{acc}" for acc in batch),
                "fields": "accession,sequence",
                "format": "tsv",
                "size": len(batch),
            }
            text = _get(session, params, retries, timeout)
            for line in text.splitlines()[1:]:  # skip "Entry\tSequence" header
                acc, seq = line.split("\t")
                sequences[acc] = seq
    return sequences


def _get(session, params, retries, timeout):
    for attempt in range(retries + 1):
        resp = session.get(UNIPROT_SEARCH_URL, params=params, timeout=timeout)
        if resp.status_code not in (429, 500, 502, 503, 504) or attempt == retries:
            resp.raise_for_status()
            return resp.text
        time.sleep(int(resp.headers.get("Retry-After", 2 ** attempt)))


def add_sequences(candidates_df: pd.DataFrame, source=fetch_uniprot_rest) -> pd.DataFrame:
    sequences = source(candidates_df["uniprot_id"].tolist()) if len(candidates_df) else {}
    return candidates_df.assign(sequence=candidates_df["uniprot_id"].map(sequences))
