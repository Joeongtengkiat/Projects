import random
from statistics import mean

from src.nltk import read_ud_corpus, train_tagger, save_tagger

UD_FILE_PATHS = [
    'datasets\et_edt-ud-train.conllu',
    'datasets\et_edt-ud-dev.conllu',
    'datasets\et_ewt-ud-dev.conllu',
    'datasets\et_edt-ud-train.conllu',
    'datasets\est-eng-tagged-est-x-bible-1968_parsed.conllu'
]
MODEL_FILENAME = 'outputs\estonian_pos_tagger_cv_final.pkl'
NUM_FOLDS = 10

if __name__ == "__main__":
    
    # Load and Combine Data
    print("--- 1. Loading and Combining Data ---")
    master_corpus = []
    for path in UD_FILE_PATHS:
        data = read_ud_corpus(path)
        master_corpus.extend(data)
    
    if len(master_corpus) < NUM_FOLDS * 2:
        print(f"Cannot proceed: Insufficient data for {NUM_FOLDS}-fold cross-validation.")
        exit()

    random.seed(42)
    random.shuffle(master_corpus) # Shuffle for cross-validation
    print(f"Total combined sentences: {len(master_corpus)}")
    
    # B. 3-Fold Cross-Validation
    print("\n--- 2. Running Cross-Validation ---")
    
    fold_size = len(master_corpus) // NUM_FOLDS
    accuracies = []
    
    for i in range(NUM_FOLDS):
        print(f"\n--- Running Fold {i + 1}/{NUM_FOLDS} ---")
        
        # Split: Test is the current fold; Training is all other data
        start_index = i * fold_size
        end_index = start_index + fold_size
        
        test_set = master_corpus[start_index:end_index]
        training_set = master_corpus[:start_index] + master_corpus[end_index:]
        
        # Train and Evaluate
        tagger = train_tagger(training_set)
        
        try:
            accuracy = tagger.evaluate(test_set)
            accuracies.append(accuracy)
            print(f"  Training Size: {len(training_set)} | Test Size: {len(test_set)} | Accuracy: {accuracy:.4f}")
        except Exception as e:
            print(f"  Evaluation failed for fold {i + 1}: {e}")
            
    # Report Final Accuracy
    if accuracies:
        avg_accuracy = mean(accuracies)
        print("\n=======================================================")
        print(f"| Average {NUM_FOLDS}-Fold Cross-Validation Accuracy: {avg_accuracy:.4f} |")
        print("=======================================================")
        
    # Train Final Model on 100% of Data and Save
    print("\n--- 3. Training Final Model on ALL Data ---")
    
    # Train the final model using the entire master corpus for maximum performance
    final_tagger_full = train_tagger(master_corpus)
    
    # Save the model
    save_tagger(final_tagger_full, MODEL_FILENAME)