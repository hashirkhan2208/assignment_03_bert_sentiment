# BERT Twitter Sentiment Analyzer
**NLP Lab — Assignment 03 | Shifa Tameer-e-Millat University**

## Model
- `bert-base-uncased` (Hugging Face Transformers)
- Fine-tuned on TweetEval Sentiment Dataset

## Dataset Source
- **TweetEval** — https://huggingface.co/datasets/cardiffnlp/tweet_eval
- Labels: 0=Negative, 1=Neutral, 2=Positive

## Project Structure
```
assignment_03/
├── train_bert.py        # Training script (run in Colab)
├── app.py               # PyQt5 GUI application
├── requirements.txt
├── README.md
├── dataset/
│   └── twitter_sentiment.csv
├── saved_bert_model/    # Generated after training
│   ├── config.json
│   ├── model files
│   └── tokenizer files
└── screenshots/
```

## How to Run

### Step 1 — Train the model (Google Colab)
```
Open train_bert.py in Google Colab and run all cells.
Model saves to saved_bert_model/ and downloads as zip.
```

### Step 2 — Run the GUI (Local machine)
```bash
pip install -r requirements.txt
python app.py
```

### Step 3 — In the GUI
1. Click **Load Model** → select the `saved_bert_model/` folder
2. Click **Load Dataset** → select `dataset/twitter_sentiment.csv`
3. Click any tweet → prediction appears instantly
4. Or type in the manual input box → click **Predict Sentiment**

## Training Details
| Parameter | Value |
|---|---|
| Model | bert-base-uncased |
| Epochs | 3 |
| Batch Size | 16 |
| Learning Rate | 2e-5 |
| Max Token Length | 128 |
| Train/Val Split | 80/20 |
| Dataset Size | 3000 samples |
