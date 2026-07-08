from datasets import Dataset
import numpy as np
from sklearn.metrics import classification_report, accuracy_score

def convert_to_hf_format(data):
    # Convert data to Hugging Face Dataset format
    tokens = []
    pos_tags = []
    for sent in data:
        tok_list = [t["form"] for t in sent["tokens"]]
        tag_list = [t["upos"] for t in sent["tokens"]]
        tokens.append(tok_list)
        pos_tags.append(tag_list)
    return Dataset.from_dict({"tokens": tokens, "pos_tags": pos_tags})

def encode_labels(data, label_list):
    data["pos_tags"] = [label_list.index(tag) if tag in label_list else -100 for tag in data["pos_tags"]]
    return data

def tokenize_and_align_labels(data, tokenizer):
    # Tokenize the input tokens
    tokenized_inputs = tokenizer(
        data["tokens"], truncation=True, is_split_into_words=True, padding="max_length", max_length=128
    )

    labels = []
    # Align labels with tokenized inputs
    for i, label in enumerate(data["pos_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        label_ids = []
        previous_word_idx = None
        # Create label ids aligned to tokens
        for word_idx in word_ids:
            # Special tokens have a word id of None
            if word_idx is None:
                label_ids.append(-100)
            # Only label the first token of a given word
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            # For subsequent tokens of a word, assign -100
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

def compute_metrics(p):
    predictions, labels = p
    # Get predicted class indices
    predictions = np.argmax(predictions, axis=2)

    # Flatten predictions and labels, ignoring -100
    true_predictions = []
    true_labels = []
    for pred_seq, label_seq in zip(predictions, labels):
        for p, l in zip(pred_seq, label_seq):
            if l != -100:
                true_predictions.append(p)
                true_labels.append(l)

    # Calculate classification report
    report = classification_report(true_labels, true_predictions, output_dict=True, zero_division=0)
    accuracy = accuracy_score(true_labels, true_predictions)

    # Return metrics
    return {
        "accuracy": accuracy,
        "precision": report["weighted avg"]["precision"],
        "recall": report["weighted avg"]["recall"],
        "f1": report["weighted avg"]["f1-score"],
    }