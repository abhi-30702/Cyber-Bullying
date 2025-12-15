import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

MODEL_PATH = "D:/Cyber_Bullying/src/models/distilbert"

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()


def predict_text(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=1).item()

    return prediction

if __name__ == "__main__":
    print("Type a sentence (type 'exit' to stop)\n")

    while True:
        text = input(">> ")

        if text.lower() == "exit":
            break

        result = predict_text(text)

        if result == 1:
            print("Prediction: Toxic / Cyberbullying\n")
        else:
            print("Prediction: Not Toxic\n")
