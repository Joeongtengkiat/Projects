from sklearn.metrics import classification_report

from src.nltk import load_tagger, read_ekk_gold_standard

# --- Configuration ---
MODEL_FILENAME = 'outputs\estonian_pos_tagger_cv_final.pkl'
EKK_EVAL_FILE = 'datasets\ekk-eng-tagged-ekk-x-bible_parsed.conllu' 
REPORT_FILENAME = 'outputs\ekk_evaluation_report_NLTK.txt' # <-- Output filename

# --- Main Evaluation Execution ---

if __name__ == "__main__":
    
    final_tagger_est = load_tagger(MODEL_FILENAME)
    ekk_evaluation_data = read_ekk_gold_standard(EKK_EVAL_FILE)
    
    if final_tagger_est and ekk_evaluation_data:
        print("\n--- Running Cross-Dialect Evaluation (EST → EKK) ---")
        
        # 1. Prepare parallel lists of true and predicted tags
        y_true = []
        y_pred = []

        for sentence in ekk_evaluation_data:
            tokens = [word for word, tag in sentence]
            gold_tags = [tag for word, tag in sentence]
            
            # Predict tags
            predicted_tags_tuples = final_tagger_est.tag(tokens)
            predicted_tags = [tag for word, tag in predicted_tags_tuples]
            
            for i in range(len(gold_tags)):
                if gold_tags[i] != 'unk':
                    y_true.append(gold_tags[i])
                    y_pred.append(predicted_tags[i])

        # 2. Generate the Classification Report and Save to File
        try:
            report = classification_report(y_true, y_pred, zero_division=0)
            
            # --- FILE OUTPUT INTEGRATION ---
            with open(REPORT_FILENAME, 'w', encoding='utf-8') as f:
                f.write("=======================================================\n")
                f.write(" Cross-Dialect POS Tagging Classification Report on bible verses\n")
                f.write("=======================================================\n")
                f.write(report)
                
            print(f"\n✅ Evaluation report saved to {REPORT_FILENAME}")
            
            # Print to console for immediate verification
            print("\n--- Summary Report (Printed to Console) ---")
            print(report)

        except Exception as e:
            print(f"❌ Could not generate or save classification report: {e}")