import pandas as pd
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score, classification_report
from datasets import Dataset

MODEL_PATH = "D:/Cyber_Bullying/src/models/distilbert"
DATA_PATH = "D:/Cyber_Bullying/data/processed/final_dataset.csv"

print("Loading model and tokenizer...")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

test_df = df.sample(3000, random_state=42)

dataset = Dataset.from_pandas(test_df)

def tokenize(batch):
    return tokenizer(
        batch["comment_text"],
        padding=True,
        truncation=True,
        max_length=128
    )

dataset = dataset.map(tokenize, batched=True)
dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)

print("Running predictions...")
predictions = []
true_labels = []

with torch.no_grad():
    for item in dataset:
        outputs = model(
            input_ids=item["input_ids"].unsqueeze(0),
            attention_mask=item["attention_mask"].unsqueeze(0)
        )
        pred = torch.argmax(outputs.logits, dim=1).item()
        predictions.append(pred)
        true_labels.append(item["label"].item())

print("\nAccuracy:", accuracy_score(true_labels, predictions))
print("\nClassification Report:")
print(classification_report(true_labels, predictions, target_names=["Not Toxic", "Toxic"]))
