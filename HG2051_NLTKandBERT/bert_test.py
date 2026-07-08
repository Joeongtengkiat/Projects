import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from src.utils import read_conllu, set_seed, get_pos_tag
from src.test_function import evaluate_pos

set_seed(42)

datasets_path = "./datasets/"
ewt_test = read_conllu(datasets_path + 'et_ewt-ud-test.conllu')
edt_test = read_conllu(datasets_path + 'et_edt-ud-test.conllu')
ekk_bible = read_conllu(datasets_path + 'ekk-eng-tagged-ekk-x-bible_parsed.conllu')

model_path = "PitchayaS/xlm-roberta-estonian-pos"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

label_list = ['ADJ','ADP','ADV','AUX','CCONJ','DET','INTJ','NOUN','NUM',
              'PART','PRON','PROPN','PUNCT','SCONJ','SYM','VERB','X']

# test_dataset = edt_test + ewt_test
# accuracy, report = evaluate_pos(test_dataset, model, tokenizer, label_list)
# print(f"POS tagging accuracy on UDT datasets: {accuracy:.4f}")
# print(report)

accuracy, report = evaluate_pos(ekk_bible, model, tokenizer, label_list)
print(f"POS tagging accuracy on Bible verses: {accuracy:.4f}")
print(report)