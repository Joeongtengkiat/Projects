# Name: Saengrungkongka Pitchaya
# Matric Number: U2520371F

# Name: Joe Ong Teng Kiat
# Matric Number: U2522073C

# Name: Xu Hanwen
# Matric Number: U2522613H

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from tqdm import tqdm

from src.utils import read_conllu, write_conllu, set_seed
from src.test_function import evaluate_pos, predict_pos

# Set random seed for reproducibility
set_seed(42)

# Load datasets
datasets_path = "./datasets/"
ewt_test = read_conllu(datasets_path + 'et_ewt-ud-test.conllu')
edt_test = read_conllu(datasets_path + 'et_edt-ud-test.conllu')
ekk_bible = read_conllu(datasets_path + 'ekk-eng-tagged-ekk-x-bible_parsed.conllu')

# Load pre-trained model and tokenizer
model_path = "PitchayaS/xlm-roberta-estonian-pos"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Labels that model can predict
label_list = ['ADJ','ADP','ADV','AUX','CCONJ','DET','INTJ','NOUN','NUM',
              'PART','PRON','PROPN','PUNCT','SCONJ','SYM','VERB','X']

# Evaluate model on test datasets
test_dataset = edt_test + ewt_test
accuracy_udt, report_udt = evaluate_pos(test_dataset, model, tokenizer, label_list)
accuracy_bible, report_bible = evaluate_pos(ekk_bible, model, tokenizer, label_list)

output_text = (
    f"POS tagging accuracy on UDT datasets: {accuracy_udt:.4f}\n"
    f"{report_udt}\n\n"
    f"POS tagging accuracy on Bible verses: {accuracy_bible:.4f}\n"
    f"{report_bible}\n"
)

with open("./outputs/output.txt", "w", encoding="utf-8") as f:
    f.write(output_text)

# Predict POS tags for Bible verses

for verse in tqdm(ekk_bible, desc="Predicting POS tags"):
    # Prepare the sentence for prediction
    test_sentence = [token["form"] for token in verse["tokens"]]
    result = predict_pos(test_sentence, model, tokenizer, label_list)
    for i in range(len(result)):
        word, tag = result[i]
        token = verse["tokens"][i]
        if token["form"] == word and token["upos"] == "unk":
            token["upos"] = tag 

write_conllu(ekk_bible, './outputs/ekk-eng-tagged-ekk-x-bible_parsed-annotated.conllu')