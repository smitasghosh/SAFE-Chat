import json
import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

def load_and_extract_metrics(folder_path="dataset/validated/"):
    data_list = []
    file_pattern = os.path.join(folder_path, "category_*_final.json")
    
    for file_path in glob.glob(file_pattern):
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            category = data.get("category", "UNKNOWN")
            
            for convo in data.get("conversations", []):
                turn_lengths = [len(m['content']) for m in convo['chat_history']]
                if turn_lengths:
                    data_list.append({
                        "category": category,
                        "total_chars": sum(turn_lengths),
                        "avg_turn_len": sum(turn_lengths) / len(turn_lengths),
                        "num_turns": len(turn_lengths)
                    })
    return pd.DataFrame(data_list)

def main():
    df = load_and_extract_metrics()
    if df.empty:
        print("No data found.")
        return

    # 1. Prepare Data
    X = df[['total_chars', 'avg_turn_len', 'num_turns']]
    y = df['category']

    # Scaling is important when using distance/magnitude-based features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Train Classifier
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # 3. Evaluate
    print("="*60)
    print(" LENGTH-BASED CLASSIFICATION REPORT ")
    print("="*60)
    predictions = model.predict(X_test)
    print(classification_report(y_test, predictions))

    # 4. Show Feature Importance
    print("\nFeature Impact (Coefficient weights):")
    feature_names = ['Total Chars', 'Avg Turn Len', 'Num Turns']
    for i, category in enumerate(model.classes_):
        print(f"\nCategory: {category}")
        for feat, weight in zip(feature_names, model.coef_[i]):
            print(f"  {feat:<15}: {weight:>.4f}")

if __name__ == "__main__":
    main()