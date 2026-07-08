import torch
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score

from src.utils import get_pos_tag

def predict_pos(sentence, model, tokenizer, label_list, device=None, full_label_list=get_pos_tag()):
    model.eval()

    # Convert string -> list of words
    if isinstance(sentence, str):
        sentence = sentence.split()

    # Tokenize — keep as BatchEncoding object (not dict yet!)
    inputs = tokenizer(sentence, return_tensors="pt", is_split_into_words=True, truncation=True)

    # Save word_ids BEFORE moving tensors
    word_ids = inputs.word_ids(batch_index=0)

    # Move inputs to the same device as the model
    device = next(model.parameters()).device
    tensor_inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**tensor_inputs)
        logits = outputs.logits  # [batch, seq_len, num_labels]

        # Keep only the logits for labels that exist in label_list
        keep_indices = [full_label_list.index(lbl) for lbl in label_list]
        logits = logits[:, :, keep_indices]

        predictions = logits.argmax(-1)[0].tolist()

    # Align subwords → words
    word_predictions = []
    prev_word_idx = None
    for word_idx, label_id in zip(word_ids, predictions):
        if word_idx is not None and word_idx != prev_word_idx:
            word_predictions.append(label_list[label_id])
        prev_word_idx = word_idx

    return list(zip(sentence, word_predictions))

def evaluate_pos(test_dataset, model, tokenizer, label_list):
    y_true = []
    y_pred = []

    # Iterate through the dataset and collect true and predicted labels
    for verse in tqdm(test_dataset, desc="Predicting POS tags"):
        tokens = [token["form"] for token in verse["tokens"]]
        gold_labels = [token["upos"] for token in verse["tokens"]]

        result = predict_pos(tokens, model, tokenizer, label_list)
        predicted_labels = [tag for _, tag in result]

        for gold, pred in zip(gold_labels, predicted_labels):
            if gold.lower() != 'unk':
                y_true.append(gold)
                y_pred.append(pred)

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, zero_division=0)
    return accuracy, report