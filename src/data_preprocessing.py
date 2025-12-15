import pandas as pd
import re
from sklearn.utils import resample
import os
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s!?]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_and_process_jigsaw(path):
    print("Loading Jigsaw dataset...")
    jigsaw = pd.read_csv(path)

    toxic_columns = [
        'toxic',
        'severe_toxic',
        'obscene',
        'threat',
        'insult',
        'identity_hate'
    ]

    jigsaw['label'] = jigsaw[toxic_columns].max(axis=1)

    jigsaw = jigsaw[['comment_text', 'label']]

    jigsaw['comment_text'] = jigsaw['comment_text'].apply(clean_text)

    jigsaw.dropna(inplace=True)
    jigsaw = jigsaw[jigsaw['comment_text'].str.len() > 5]
    jigsaw.drop_duplicates(subset='comment_text', inplace=True)

    print(f"Jigsaw samples after cleaning: {len(jigsaw)}")
    return jigsaw

def load_and_process_davidson(path):
    print("Loading Davidson dataset...")
    davidson = pd.read_csv(path)

    davidson = davidson[['tweet', 'class']]

    davidson['label'] = davidson['class'].apply(
        lambda x: 0 if x == 2 else 1
    )

    davidson.rename(columns={'tweet': 'comment_text'}, inplace=True)
    davidson = davidson[['comment_text', 'label']]

    davidson['comment_text'] = davidson['comment_text'].apply(clean_text)

    davidson.dropna(inplace=True)
    davidson = davidson[davidson['comment_text'].str.len() > 5]
    davidson.drop_duplicates(subset='comment_text', inplace=True)

    print(f"Davidson samples after cleaning: {len(davidson)}")
    return davidson

def merge_and_balance(jigsaw, davidson):
    print("Merging datasets...")
    data = pd.concat([jigsaw, davidson], ignore_index=True)
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)

    toxic = data[data.label == 1]
    nontoxic = data[data.label == 0]

    if len(toxic) > len(nontoxic):
        toxic = resample(toxic,
                         replace=False,
                         n_samples=len(nontoxic),
                         random_state=42)
    else:
        nontoxic = resample(nontoxic,
                            replace=False,
                            n_samples=len(toxic),
                            random_state=42)

    balanced_data = pd.concat([toxic, nontoxic])
    balanced_data = balanced_data.sample(frac=1, random_state=42).reset_index(drop=True)

    print("Final dataset size:", len(balanced_data))
    print("Label distribution:")
    print(balanced_data['label'].value_counts())

    return balanced_data

if __name__ == "__main__":

    JIGSAW_PATH = "D:/Cyber_Bullying/data/raw/jigsaw_train.csv"
    DAVIDSON_PATH = "D:/Cyber_Bullying/data/raw/davidson_labeled_data.csv"
    OUTPUT_PATH = "data/processed/final_dataset.csv"

    
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)


    jigsaw_data = load_and_process_jigsaw(JIGSAW_PATH)
    davidson_data = load_and_process_davidson(DAVIDSON_PATH)

    final_dataset = merge_and_balance(jigsaw_data, davidson_data)

    final_dataset.to_csv(OUTPUT_PATH, index=False)

    print("Data preprocessing completed successfully!")
    print(f"Final dataset saved at: {OUTPUT_PATH}")
