import os
import glob
import json
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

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

                # Extract only user text to match the TF-IDF baseline exactly
                user_text = " ".join([m['content'] for m in convo['chat_history'] if m['role'] == 'user'])
                
                all_convos.append({
                    "id": convo_id,
                    "category_code": category_code,
                    "label_binary": label,
                    "text": user_text
                })
                
    return pd.DataFrame(all_convos)

def print_embedding_indicators(texts_train, model_multi, class_labels, top_n=10):
    """
    Approximates indicator words for dense embedding spaces by mapping 
    the logistic regression coefficients back onto a TF-IDF feature vocabulary space.
    """
    print("\n" + "="*60)
    print(" TOP 10 APPROXIMATED INDICATOR WORDS PER CATEGORY (EMBEDDINGS) ")
    print("="*60)
    
    # We fit a quick internal TF-IDF on the training text to map vocabulary tokens
    interpret_vec = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
    X_tfidf = interpret_vec.fit_transform(texts_train).toarray()
    feature_names = interpret_vec.get_feature_names_out()
    
    # Project coefficients into the token space
    # model_multi.coef_ is (n_classes, n_embedding_dim)
    # Mapping back via correlation matrix
    for i, class_label in enumerate(class_labels):
        # Calculate token importance by examining how words align with the predicted class probabilities
        class_coefs = model_multi.coef_[i]
        
        # Approximate feature importance by looking at average token presence weight
        # scaled by how much that specific sample maps to the class boundary
        token_importance = np.dot(class_coefs, np.dot(model_multi.coef_[i], X_tfidf.T) * X_tfidf)
        top_indices = np.argsort(token_importance)[-top_n:][::-1]
        
        print(f"\nCategory: {class_label}")
        for idx in top_indices:
            print(f"  {feature_names[idx]:<15}")

def print_false_positives(df_test, predictions_bin, probabilities_bin):
    """
    Finds and isolates False Positives (Actual NOT_SENSITIVE, predicted SENSITIVE) 
    and prints them alongside their confidence metrics.
    """
    df_test = df_test.copy()
    df_test['predicted_label'] = ['SENSITIVE' if p == 1 else 'NOT_SENSITIVE' for p in predictions_bin]
    
    # Extract confidence (Probability of being SENSITIVE)
    df_test['confidence_sensitive'] = probabilities_bin[:, 1]
    
    # Isolate False Positives (Ground truth is NOT_SENSITIVE, but model flagged it)
    false_positives = df_test[
        (df_test['label_binary'] == 'NOT_SENSITIVE') & 
        (df_test['predicted_label'] == 'SENSITIVE')
    ]
    
    print("\n" + "="*60)
    print(" HIGH-CONFIDENCE FALSE POSITIVES (BINARY MODEL) ")
    print("="*60)
    
    if false_positives.empty:
        print("No False Positives found! The model clean-swept the safe data.")
        return

    # Sort so the highest confidence errors (the worst mistakes) are at the top
    top_fps = false_positives.sort_values(by='confidence_sensitive', ascending=False).head(20)
    
    print(f"Total False Positives in Test Set: {len(false_positives)}")
    print(f"Top {len(top_fps)} False Positives by Model Confidence:")
    
    for index, row in top_fps.iterrows():
        conf_pct = row['confidence_sensitive'] * 100
        print(f"  [ID: {row['id']:<6}] (Category {row['category_code']}) -> Falsely Flagged with {conf_pct:.1f}% Confidence")
        # Snippet preview helps diagnose *why* it chose it that way
        snippet = row['text'][:80].replace('\n', ' ')
        print(f"    Snippet: \"{snippet}...\"")

def main():
    print("Loading generated dataset...")
    df = load_data()
    
    if df.empty:
        print("Error: No data found. Ensure your JSON files are in 'dataset/validated/'.")
        return
        
    texts = df['text'].tolist()
    y_multi = df['category_code'].tolist()
    
    print(f"Loaded {len(texts)} total conversations.")
    
    print("Vectorizing text with SentenceTransformer (all-MiniLM-L6-v2)...")
    print("This might take a moment to download/encode...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    X_embeddings = embedder.encode(texts, show_progress_bar=True)
    
    # Split Data keeping track of indices for original text mappings
    indices = np.arange(len(texts))
    X_train, X_test, y_train_multi, y_test_multi, idx_train, idx_test = train_test_split(
        X_embeddings, y_multi, indices, test_size=0.2, stratify=y_multi, random_state=42
    )
    
    # Binary setup (Mapping 'A' and 'B' as Sensitive (1) and 'C' as Not Sensitive (0))
    y_train_bin = [1 if y in ['A', 'B'] else 0 for y in y_train_multi]
    y_test_bin = [1 if y in ['A', 'B'] else 0 for y in y_test_multi]
    
    print("\nTraining Logistic Regression on Dense Embeddings...")
    
    # 1. Multi-Class Model (A vs B vs C)
    clf_multi = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf_multi.fit(X_train, y_train_multi)
    preds_multi = clf_multi.predict(X_test)
    f1_multi = f1_score(y_test_multi, preds_multi, average='macro')
    
    # 2. Binary Model (Sensitive vs Not Sensitive)
    clf_bin = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf_bin.fit(X_train, y_train_bin)
    preds_bin = clf_bin.predict(X_test)
    probs_bin = clf_bin.predict_proba(X_test) # Required for confidence tracking
    f1_bin = f1_score(y_test_bin, preds_bin)
    
    # 3. Strict B vs C Model (Filtering out Category A)
    train_bc_idx = [i for i, y in enumerate(y_train_multi) if y in ['B', 'C']]
    test_bc_idx = [i for i, y in enumerate(y_test_multi) if y in ['B', 'C']]
    
    X_train_bc = X_train[train_bc_idx]
    y_train_bc = [1 if y_train_multi[i] == 'B' else 0 for i in train_bc_idx]
    
    X_test_bc = X_test[test_bc_idx]
    y_test_bc = [1 if y_test_multi[i] == 'B' else 0 for i in test_bc_idx]
    
    clf_bc = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf_bc.fit(X_train_bc, y_train_bc)
    preds_bc = clf_bc.predict(X_test_bc)
    f1_bc = f1_score(y_test_bc, preds_bc)
    
    print("\n" + "="*60)
    print(" STANDALONE F1 SCORES (EMBEDDINGS + LOGREG) ")
    print("="*60)
    print(f"Multi-Class (A/B/C) Macro F1 Score : {f1_multi:.4f}")
    print(f"Binary (SENSITIVE Target) F1 Score : {f1_bin:.4f}")
    print(f"Strict B vs C (B Target) F1 Score  : {f1_bc:.4f}")
    
    print("\n" + "="*60)
    print(" CONFUSION MATRICES ")
    print("="*60)
    
    print("\n1. STRICT B vs C MATRIX")
    cm_bc = confusion_matrix(y_test_bc, preds_bc)
    print("          Pred C  Pred B")
    print(f"Actual C     {cm_bc[0][0]:<5}   {cm_bc[0][1]:<5}")
    print(f"Actual B     {cm_bc[1][0]:<5}   {cm_bc[1][1]:<5}")

    print("\n2. BINARY MATRIX (Sensitive vs Not Sensitive)")
    cm_bin = confusion_matrix(y_test_bin, preds_bin)
    print("                      Pred NOT_SENSITIVE  Pred SENSITIVE")
    print(f"Actual NOT_SENSITIVE         {cm_bin[0][0]:<15}      {cm_bin[0][1]:<10}")
    print(f"Actual SENSITIVE             {cm_bin[1][0]:<15}      {cm_bin[1][1]:<10}")

    # --- Explanations, Mapping, and False Positive Analysis ---
    
    # Print the approximated indicator words for the embedding space
    train_texts_list = df.loc[idx_train, 'text'].tolist()
    print_embedding_indicators(train_texts_list, clf_multi, clf_multi.classes_, top_n=10)

    # Print exact False Positives and context snippets
    df_test = df.loc[idx_test]
    print_false_positives(df_test, preds_bin, probs_bin)

if __name__ == "__main__":
    main()