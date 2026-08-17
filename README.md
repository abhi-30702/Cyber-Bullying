# 🛡️ Cyberbullying Detection System

An AI-powered **Cyberbullying Detection System** that uses **Natural Language Processing (NLP)** and **DistilBERT** to identify toxic and cyberbullying-related content in text. The system analyzes user input, predicts whether the content is toxic, provides a confidence score, detects commonly used toxic words, and estimates the severity of the content.

## 📌 Overview

Cyberbullying and toxic communication have become major concerns across social media and online communication platforms. This project aims to provide an automated solution for identifying potentially harmful text using a fine-tuned **DistilBERT sequence-classification model**.

The system combines data from the **Jigsaw Toxic Comment Classification dataset** and the **Davidson Hate Speech dataset**, preprocesses and balances the data, and fine-tunes DistilBERT for binary classification:

* `0` → Non-Toxic
* `1` → Toxic / Cyberbullying

The trained model can then be used through a **Streamlit web application** or a **secure chat application**.

## ✨ Features

* 🤖 AI-based cyberbullying and toxic-content detection
* 🧠 DistilBERT-based NLP classification
* 📊 Confidence score for predictions
* 🚨 Toxic-word detection
* 📈 Toxicity probability visualization
* ⚠️ Severity-level estimation
* 💬 Secure chat interface
* 🧹 Automated text preprocessing
* ⚖️ Dataset balancing
* 📦 Model training and evaluation pipeline
* 🖥️ Interactive Streamlit interface

## 🏗️ System Architecture

```text
                    ┌──────────────────────┐
                    │   Raw Datasets       │
                    │                      │
                    │  Jigsaw + Davidson   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Data Preprocessing   │
                    │                      │
                    │ Cleaning             │
                    │ Label Conversion     │
                    │ Duplicate Removal    │
                    │ Dataset Balancing    │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   DistilBERT Model   │
                    │                      │
                    │ Tokenization         │
                    │ Fine-Tuning          │
                    │ Binary Classification│
                    └──────────┬───────────┘
                               │
                               ▼
                 ┌─────────────────────────────┐
                 │      Trained Model          │
                 └──────────────┬──────────────┘
                                │
                  ┌─────────────┴─────────────┐
                  ▼                           ▼
        ┌───────────────────┐       ┌───────────────────┐
        │ Streamlit Detector│       │ Secure Chat App   │
        │                   │       │                   │
        │ Text Analysis     │       │ Message Filtering │
        │ Confidence        │       │ Toxicity Check    │
        │ Severity          │       │ Safe Messages     │
        └───────────────────┘       └───────────────────┘
```

## 🧰 Technologies Used

| Technology                | Purpose                                    |
| ------------------------- | ------------------------------------------ |
| Python                    | Core programming language                  |
| PyTorch                   | Deep learning framework                    |
| Hugging Face Transformers | DistilBERT implementation                  |
| DistilBERT                | Text classification model                  |
| Pandas                    | Dataset processing                         |
| Scikit-learn              | Dataset splitting and evaluation           |
| Hugging Face Datasets     | Dataset conversion and processing          |
| Streamlit                 | Web application interface                  |
| Matplotlib                | Prediction visualization                   |
| Regex                     | Text preprocessing and toxic-word matching |

## 📂 Project Structure

```text
Cyber-Bullying/
│
├── app/
│   └── chat_app.py
│
├── data/
│   ├── raw/
│   │   ├── jigsaw_train.csv
│   │   └── davidson_labeled_data.csv
│   │
│   └── processed/
│       └── final_dataset.csv
│
├── src/
│   ├── app.py
│   ├── data_preprocessing.py
│   ├── predict.py
│   ├── test_model.py
│   └── train_model.py
│
├── models/
│   └── distilbert/
│
├── one.py
├── requirements.txt
└── README.md
```

## 📊 Dataset

The project uses two publicly available datasets:

### 1. Jigsaw Toxic Comment Dataset

The Jigsaw dataset contains online comments labeled according to different forms of toxic behavior, including:

* Toxic
* Severe Toxic
* Obscene
* Threat
* Insult
* Identity Hate

These categories are converted into a binary toxic/non-toxic label during preprocessing.

### 2. Davidson Hate Speech Dataset

The Davidson dataset contains tweets categorized into hate speech, offensive language, and neither.

For this project, the labels are converted into a binary classification format.

The two datasets are subsequently merged and balanced before model training.

## 🧹 Data Preprocessing

The preprocessing pipeline performs the following operations:

1. Load the Jigsaw and Davidson datasets.
2. Select the required text and label columns.
3. Convert labels into binary classes.
4. Convert text to lowercase.
5. Remove URLs.
6. Remove HTML tags.
7. Remove unwanted special characters.
8. Normalize whitespace.
9. Remove missing values.
10. Remove very short comments.
11. Remove duplicate comments.
12. Merge both datasets.
13. Balance the toxic and non-toxic classes.
14. Save the final dataset.

The preprocessing implementation is available in:

```text
src/data_preprocessing.py
```

## 🧠 Model

The project uses **DistilBERT**, a lightweight transformer model based on BERT, for binary text classification.

The model is initialized using:

```text
distilbert-base-uncased
```

The text is tokenized with a maximum sequence length of **128 tokens** and the model is fine-tuned for two classes:

```text
0 → Non-Toxic
1 → Toxic
```

Training uses:

* Batch size: 16
* Epochs: 3
* Weight decay: 0.01
* Train/Test split: 80/20
* Stratified splitting

The model is evaluated using:

* Accuracy
* F1 Score

The training implementation is available in:

```text
src/train_model.py
```

## 🔍 Prediction Pipeline

For a new text input:

```text
User Input
    ↓
DistilBERT Tokenizer
    ↓
PyTorch Model
    ↓
Classification Probabilities
    ↓
Prediction
    ↓
Toxic / Non-Toxic
```

The prediction functionality is implemented in:

```text
src/predict.py
```

## 🖥️ Streamlit Application

The main application provides an interactive interface where users can enter text and analyze it.

The application displays:

* Toxic / Non-Toxic prediction
* Prediction confidence
* Number of detected toxic words
* Detected toxic words
* Severity level
* Toxic vs Non-Toxic probability chart

The application is implemented in:

```text
src/app.py
```

## 💬 Secure Chat Application

The project also includes a simple secure-chat interface.

Before a message is sent, it is passed through the trained model:

```text
User Message
     ↓
DistilBERT Model
     ↓
Toxic?
 ┌───┴────┐
Yes       No
 ↓         ↓
Block     Send
Message   Message
```

Toxic messages are blocked, while non-toxic messages are added to the conversation.

The chat application is located at:

```text
app/chat_app.py
```

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/abhi-30702/Cyber-Bullying.git
cd Cyber-Bullying
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

For Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🏋️ Train the Model

First, prepare the datasets and run:

```bash
python src/data_preprocessing.py
```

This generates:

```text
data/processed/final_dataset.csv
```

Then train the DistilBERT model:

```bash
python src/train_model.py
```

The trained model and tokenizer are saved under:

```text
models/distilbert/
```

> **Note:** Before running the training script, update the dataset path in `train_model.py` to match your local project directory.

## 🚀 Run the Web Application

Start the main Streamlit application:

```bash
streamlit run src/app.py
```

Then open the Streamlit URL displayed in the terminal.

## 💬 Run the Secure Chat

To launch the secure chat application:

```bash
streamlit run app/chat_app.py
```

## 🧪 Test the Model

The repository also contains:

```text
src/test_model.py
```

which can be used for model testing and validation.

## 📈 Example

### Input

```text
You are stupid and completely useless.
```

### Possible Output

```text
🚨 Toxic Content Detected

Confidence: 96.42%
Toxic Words Used: 3

Toxic words detected:
stupid, useless

Severity Level:
High
```

The exact prediction and confidence depend on the trained model.

## 🔐 Applications

This system can be extended for:

* Social media moderation
* Online community platforms
* Chat applications
* Educational platforms
* Gaming communities
* Content moderation systems
* Online safety tools

## 🚧 Future Improvements

* Support for multilingual cyberbullying detection
* Context-aware conversation analysis
* Detection of sarcasm and implicit bullying
* Real-time social media monitoring
* Explainable AI for model predictions
* User reporting and moderation dashboard
* Improved severity classification
* Transformer model comparison
* Deployment using Docker and cloud services
* Integration with social-media moderation APIs

## ⚠️ Limitations

The system is intended as an automated detection aid and should not be treated as a definitive judgment of user intent. Toxicity detection can produce false positives and false negatives, especially for sarcasm, context-dependent language, slang, and ambiguous statements.

The current toxic-word detection component is also rule-based and should be considered supplementary to the DistilBERT prediction.

## 👨‍💻 Author

**Abhishek K**

GitHub:
https://github.com/abhi-30702

Project Repository:
https://github.com/abhi-30702/Cyber-Bullying

## 📄 License

This project is intended for educational and research purposes.
