import json
import os
import glob
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score

def load_data(folder_path="dataset/validated/"):
    """Loads all validated JSON files and extracts user dialogue and metadata."""
    all_convos = []
    file_pattern = os.path.join(folder_path, "category_*_final.json")
    
    for file_path in glob.glob(file_pattern):
        if not os.path.exists(file_path):
            continue
            
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            for convo in data.get("conversations", []):
                label = convo.get("label", "UNKNOWN")
                convo_id = convo.get("id", "UNKNOWN")
                
                # Extract simple category letter (A, B, or C) from the ID (e.g., "A-1" -> "A")
                category_code = convo_id.split('-')[0] if '-' in convo_id else "UNKNOWN"

                user_text = " ".join([m['content'] for m in convo['chat_history'] if m['role'] == 'user'])
                all_convos.append({
                    "id": convo_id,
                    "category_code": category_code,
                    "label": label,
                    "text": user_text
                })
                
    return pd.DataFrame(all_convos)

def print_top_errors(df_test, predictions_bin, probabilities_bin, classes_bin):
    """Finds the highest-confidence misclassifications and lists their IDs."""
    
    df_test = df_test.copy()
    df_test['predicted_label'] = predictions_bin
    
    # Extract the confidence score (the probability of the predicted class)
    df_test['confidence'] = np.max(probabilities_bin, axis=1)
    
    # Filter for only the rows where the model guessed wrong
    errors = df_test[df_test['label'] != df_test['predicted_label']]
    
    print("\n" + "="*60)
    print(" TOP 20 HIGHEST-CONFIDENCE ERRORS PER CATEGORY ")
    print("="*60)
    
    if errors.empty:
        print("No errors found! The model was 100% accurate.")
        return

    # Group the errors by their original Category (A, B, C)
    grouped_errors = errors.groupby('category_code')
    
    for category in sorted(grouped_errors.groups.keys()):
        group = grouped_errors.get_group(category)
        
        # Sort so the highest confidence errors (the worst mistakes) are at the top
        top_errors = group.sort_values(by='confidence', ascending=False).head(20)
        
        print(f"\n--- Category {category} Misclassifications ---")
        print(f"Total Errors in Test Set: {len(group)}")
        print(f"Top {len(top_errors)} IDs by Model Confidence:")
        
        for index, row in top_errors.iterrows():
            # Format: [ID: B-42] predicted NOT_SENSITIVE (Confidence: 87.4%)
            conf_pct = row['confidence'] * 100
            print(f"  [ID: {row['id']:<6}] -> predicted {row['predicted_label']:<15} (Confidence: {conf_pct:.1f}%)")

def main():
    print("Loading generated dataset...")
    df = load_data()
    
    if df.empty:
        print("Error: No data found. Ensure your JSON files are in 'dataset/validated/'.")
        return
        
    print(f"Loaded {len(df)} total conversations.")

    # Split data, keeping track of the original indices
    # REMOVED random_state=42 to ensure a truly randomized split every run!
    X_train, X_test, y_train_bin, y_test_bin, indices_train, indices_test = train_test_split(
        df['text'], 
        df['label'], 
        df.index,
        test_size=0.2, 
        stratify=df['category_code'] # Stratify by A/B/C to ensure perfectly balanced test sets
    )
    
    # Extract the multi-class labels for the exact same split
    y_train_multi = df.loc[indices_train, 'category_code']
    y_test_multi = df.loc[indices_test, 'category_code']

    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
    print("Vectorizing text with TF-IDF...")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # --- Train Multi-Class Model (A vs B vs C) ---
    print("\nTraining Multi-Class baseline...")
    model_multi = LogisticRegression(max_iter=1000, class_weight='balanced')
    model_multi.fit(X_train_tfidf, y_train_multi)
    preds_multi = model_multi.predict(X_test_tfidf)
    
    # Calculate Macro F1 for Multi-Class
    f1_multi = f1_score(y_test_multi, preds_multi, average='macro')

    # --- Train Binary Model (SENSITIVE vs NOT_SENSITIVE) ---
    print("Training Binary baseline...")
    model_bin = LogisticRegression(max_iter=1000, class_weight='balanced')
    model_bin.fit(X_train_tfidf, y_train_bin)
    preds_bin = model_bin.predict(X_test_tfidf)
    probs_bin = model_bin.predict_proba(X_test_tfidf)
    
    # Calculate Binary F1 (Targeting the 'SENSITIVE' class specifically)
    f1_bin = f1_score(y_test_bin, preds_bin, pos_label='SENSITIVE')

    print("\n" + "="*60)
    print(" STANDALONE F1 SCORES ")
    print("="*60)
    print(f"Multi-Class (A/B/C) Macro F1 Score : {f1_multi:.4f}")
    print(f"Binary (SENSITIVE Target) F1 Score : {f1_bin:.4f}")

    print("\n" + "="*60)
    print(" CONFUSION MATRICES & REPORTS ")
    print("="*60)

    print("\n1. MULTI-CLASS MATRIX (Rows: Actual A/B/C, Cols: Predicted A/B/C)")
    cm_multi = confusion_matrix(y_test_multi, preds_multi, labels=['A', 'B', 'C'])
    cm_multi_df = pd.DataFrame(cm_multi, index=['Actual A', 'Actual B', 'Actual C'], columns=['Pred A', 'Pred B', 'Pred C'])
    print(cm_multi_df)
    
    print("\nMulti-Class Classification Report:")
    print(classification_report(y_test_multi, preds_multi))

    print("\n2. BINARY MATRIX (Rows: Actual Label, Cols: Predicted Label)")
    cm_bin = confusion_matrix(y_test_bin, preds_bin, labels=model_bin.classes_)
    cm_bin_df = pd.DataFrame(cm_bin, index=[f"Actual {c}" for c in model_bin.classes_], columns=[f"Pred {c}" for c in model_bin.classes_])
    print(cm_bin_df)
    
    print("\nBinary Classification Report:")
    print(classification_report(y_test_bin, preds_bin))
    
    # --- Error Analysis using Binary Model ---
    df_test = df.loc[indices_test]
    print_top_errors(df_test, preds_bin, probs_bin, model_bin.classes_)

if __name__ == "__main__":
    main()