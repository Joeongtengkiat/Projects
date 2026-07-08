from conllu import parse_incr
from nltk.tag import DefaultTagger, UnigramTagger, BigramTagger
import pickle

DEFAULT_TAG = 'NOUN'  # Default tag for unknown words

def read_ud_corpus(file_path):
    """Parses a single CoNLL-U file and returns sentences in NLTK format [('word', 'UPOS')]."""
    sentences = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for tokenlist in parse_incr(f):
                tagged_sentence = [
                    (token['form'], token['upos']) 
                    for token in tokenlist 
                    if token.get('upos') is not None and token['upos'] != 'PUNCT'
                ]
                if tagged_sentence:
                    sentences.append(tagged_sentence)
    except FileNotFoundError:
        print(f"ERROR: UD file not found at: {file_path}")
        return []
    return sentences

def train_tagger(training_data):
    """Trains and returns the NLTK Backoff Tagger chain."""
    default_tagger = DefaultTagger(DEFAULT_TAG) 
    bigram_tagger = BigramTagger(training_data, backoff=default_tagger)
    final_tagger = UnigramTagger(training_data, backoff=bigram_tagger)
    return final_tagger

def save_tagger(tagger_object, filename):
    """Saves the trained NLTK tagger object directly to the specified file."""
    try:
        with open(filename, 'wb') as fout:
            pickle.dump(tagger_object, fout)
        print(f"Tagger successfully saved to the current directory as {filename}")
    except Exception as e:
        print(f"Error saving tagger: {e}")

def load_tagger(filename):
    """Loads the trained NLTK tagger object."""
    try:
        with open(filename, 'rb') as fin:
            return pickle.load(fin)
    except FileNotFoundError:
        print(f"❌ ERROR: Model file not found at {filename}. Cannot evaluate.")
        return None

def read_ekk_gold_standard(file_path):
    """Parses the EKK CoNLL-U evaluation file and extracts sentences."""
    sentences = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for tokenlist in parse_incr(f):
                tagged_sentence = [
                    (token['form'], token['upos']) 
                    for token in tokenlist 
                    if token.get('upos') is not None
                ]
                if tagged_sentence:
                    sentences.append(tagged_sentence)
        print(f"✅ Loaded {len(sentences)} EKK Gold Standard sentences.")
        return sentences
    except FileNotFoundError:
        print(f"❌ ERROR: EKK Gold Standard file not found at: {file_path}")
        return []