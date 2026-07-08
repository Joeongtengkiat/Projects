from conllu import parse_incr, TokenList
import numpy as np
import os
import torch
import random

def read_conllu(input):
    corpus = []
    with open(input, "r", encoding="utf-8") as f:
        for sentence in parse_incr(f):
            if sentence.metadata:  # only if there is metadata
                verse_dict = {**dict(sentence.metadata)}  # unpack all metadata as top-level keys
                verse_dict["tokens"] = [dict(token) for token in sentence]  # add tokens
                corpus.append(verse_dict)
    print(f"[SUCCESS] Read {len(corpus)} sentences from {input}")
    return corpus

def write_conllu(corpus, output, verses=None):
    count = 0
    with open(output, "w", encoding="utf-8") as f:
        for verse in corpus:
            # If filtering by sent_id
            if verses and verse.get("sent_id", "") not in verses:
                continue

            # Extract tokens
            tokens = verse.get("tokens", [])
            token_list = TokenList(tokens)

            # Set all other top-level keys as metadata
            metadata = {k: v for k, v in verse.items() if k != "tokens"}
            token_list.metadata = metadata

            # Write serialized sentence to file
            f.write(token_list.serialize())
            count += 1

    print(f"[SUCCESS] Wrote {count} sentences to {output}")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_pos_tag():
    return ['ADJ','ADP','ADV','AUX','CCONJ','DET','INTJ','NOUN','NUM','PART','PRON','PROPN','PUNCT','SCONJ','SYM','VERB','X']