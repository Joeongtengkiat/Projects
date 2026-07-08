# Project 2b - POS Tagging for Estonian Sentences

## Overview
This project compares two POS‑tagging approaches for Estonian text:
- An NLTK-based tagger trained with UDT data.
- A BERT-based tagger trained with UDT data using Huggingface's Transformers library.

Both approaches were evaluated using accuracy, recall, precision, and F1-score to compare their performance. In the end, the BERT-based model outperformed the NLTK-based model.

Datasets used include:
- Universal Dependencies Treebank (UDT)
    - [Estonian Dependency Treebank (EDT)](https://github.com/UniversalDependencies/UD_Estonian-EDT)
    - [Estonian Web Treebank (EWT)](https://github.com/UniversalDependencies/UD_Estonian-EWT)
- [TaggedPBC Estonian (EKK) bible corpus](https://github.com/lingdoc/taggedPBC/blob/main/corpora/conllu/ekk-eng-tagged-ekk-x-bible_parsed.conllu)

## Prerequisites
- Python 3.8+ (use a virtual environment).
- For the BERT experiments, install a torch build compatible with your CUDA version if you intend to use a GPU.

## Quick setup
1. Clone the repository.
2. Create and activate a virtualenv.
3. Install dependencies: `pip install -r requirements.txt`.

## How to run

**Main script**
- `python project2.py` - runs BERT model evalutation and tag the bible corpus.  
    Output: 
    - `ekk-eng-tagged-ekk-x-bible_parsed-annotated.conllu`
    - `output.txt` (BERT evaluation results)

**NLTK model**
- Train: `python nltk_analysis.py`  
    Output: `outputs/estonian_pos_tagger_cv_final.pkl`
- Evaluate: `python nltk_evaluation.py`  
    Output: `outputs/ekk_evaluation_report_NLTK.txt`
- Helper functions: `src/nltk.py`

**BERT model**
- Train: `python bert_train.py`
- Test: `python bert_test.py`  
    Output: `output.txt` (evaluation results)
- Helper functions: `src/train_function.py`, `src/test_function.py`, `src/utils.py`
- Final model on [huggingface](https://huggingface.co/PitchayaS/xlm-roberta-estonian-pos)

## Files

**Code**
- `main.ipynb` - Jupyter notebook for exploratory analysis and experiments
- `src` - directory containing helper functions for NLTK and BERT models

**Outputs**
- `outputs/estonian_pos_tagger_cv_final.pkl` - trained NLTK model (pickle)
- `outputs/ekk_evaluation_report_NLTK.txt` - NLTK evaluation report
- `ekk-eng-tagged-ekk-x-bible_parsed-annotated.conllu` - final tagged bible verses
- `output.txt` - BERT model evaluation

**Datasets**
- `ekk-eng-tagged-ekk-x-bible_parsed.conllu` - EKK partial annotated bible corpus
- `et_edt-ud-train.conllu`, `et_edt-ud-dev.conllu`, `et_edt-ud-test.conllu` - EDT splits
- `et_ewt-ud-train.conllu`, `et_ewt-ud-dev.conllu`, `et_ewt-ud-test.conllu` - EWT splits