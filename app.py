import sys
import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTableWidget, QTableWidgetItem,
    QLineEdit, QFrame, QHeaderView, QStatusBar, QSplitter
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont

LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
COLOR_MAP  = {"Negative": "#ef4444", "Neutral": "#f59e0b", "Positive": "#22c55e"}

class PredictThread(QThread):
    result = pyqtSignal(str)
    def __init__(self, text, model, tokenizer, device):
        super().__init__()
        self.text = text
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def run(self):
        enc = self.tokenizer(self.text, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            pred = outputs.logits.argmax(dim=1).item()
        self.result.emit(LABEL_MAP[pred])

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.df = None
        self.setWindowTitle("BERT Twitter Sentiment Analyzer")
        self.setMinimumSize(1000, 680)
        self.setup_ui()

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(15, 15, 15, 15)

        title = QLabel("BERT Twitter Sentiment Analyzer")
        title.setFont(QFont("Arial", 18, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #1e293b; padding: 8px;")
        main_layout.addWidget(title)

        subtitle = QLabel("NLP Lab — Assignment 03 | Model: bert-base-uncased | Dataset: TweetEval")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #64748b; font-size: 11px;")
        main_layout.addWidget(subtitle)

        btn_layout = QHBoxLayout()
        self.btn_load_model = QPushButton("Load Model")
        self.btn_load_model.setFixedHeight(38)
        self.btn_load_model.setStyleSheet(self.btn_style("#6366f1"))
        self.btn_load_model.clicked.connect(self.load_model)

        self.btn_load_data = QPushButton("Load Dataset")
        self.btn_load_data.setFixedHeight(38)
        self.btn_load_data.setStyleSheet(self.btn_style("#0ea5e9"))
        self.btn_load_data.clicked.connect(self.load_dataset)

        btn_layout.addWidget(self.btn_load_model)
        btn_layout.addWidget(self.btn_load_data)
        main_layout.addLayout(btn_layout)

        status_layout = QHBoxLayout()
        self.model_status = QLabel("Model: Not Loaded")
        self.model_status.setStyleSheet("background:#fef2f2; color:#ef4444; padding:5px 10px; border-radius:6px; font-weight:bold;")
        self.data_status = QLabel("Dataset: Not Loaded")
        self.data_status.setStyleSheet("background:#fef2f2; color:#ef4444; padding:5px 10px; border-radius:6px; font-weight:bold;")
        status_layout.addWidget(self.model_status)
        status_layout.addWidget(self.data_status)
        main_layout.addLayout(status_layout)

        splitter = QSplitter(Qt.Horizontal)

        table_frame = QFrame()
        table_layout = QVBoxLayout(table_frame)
        table_label = QLabel("Loaded Tweets — Click a row to predict")
        table_label.setFont(QFont("Arial", 10, QFont.Bold))
        table_layout.addWidget(table_label)

        self.table = QTableWidget()
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels(["Tweet / Text", "Label"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.cellClicked.connect(self.on_row_click)
        table_layout.addWidget(self.table)
        splitter.addWidget(table_frame)

        right_frame = QFrame()
        right_layout = QVBoxLayout(right_frame)
        right_layout.setSpacing(12)

        sel_label = QLabel("Selected Tweet:")
        sel_label.setFont(QFont("Arial", 10, QFont.Bold))
        right_layout.addWidget(sel_label)

        self.selected_text = QLabel("(Click a tweet from the table)")
        self.selected_text.setWordWrap(True)
        self.selected_text.setStyleSheet("background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:8px; color:#475569;")
        self.selected_text.setMinimumHeight(70)
        right_layout.addWidget(self.selected_text)

        pred_label = QLabel("Prediction Result:")
        pred_label.setFont(QFont("Arial", 10, QFont.Bold))
        right_layout.addWidget(pred_label)

        self.prediction_box = QLabel("—")
        self.prediction_box.setAlignment(Qt.AlignCenter)
        self.prediction_box.setFont(QFont("Arial", 22, QFont.Bold))
        self.prediction_box.setMinimumHeight(70)
        self.prediction_box.setStyleSheet("background:#f1f5f9; border-radius:10px; color:#1e293b;")
        right_layout.addWidget(self.prediction_box)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #e2e8f0;")
        right_layout.addWidget(line)

        manual_label = QLabel("Manual Input:")
        manual_label.setFont(QFont("Arial", 10, QFont.Bold))
        right_layout.addWidget(manual_label)

        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Type a tweet or sentence here...")
        self.text_input.setFixedHeight(36)
        self.text_input.setStyleSheet("border:1px solid #cbd5e1; border-radius:6px; padding:5px 10px; font-size:12px;")
        right_layout.addWidget(self.text_input)

        self.btn_predict = QPushButton("Predict Sentiment")
        self.btn_predict.setFixedHeight(38)
        self.btn_predict.setStyleSheet(self.btn_style("#10b981"))
        self.btn_predict.clicked.connect(self.predict_manual)
        right_layout.addWidget(self.btn_predict)

        right_layout.addStretch()
        splitter.addWidget(right_frame)
        splitter.setSizes([600, 380])
        main_layout.addWidget(splitter)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready — Load model and dataset to begin.")
        self.setStyleSheet("QMainWindow { background: #f8fafc; }")

    def btn_style(self, color):
        return (f"QPushButton {{ background:{color}; color:white; border-radius:8px; font-weight:bold; font-size:13px; }}"
                f"QPushButton:hover {{ background:{color}cc; }}")

    def load_model(self):
        folder = QFileDialog.getExistingDirectory(self, "Select saved_bert_model folder")
        if not folder:
            return
        try:
            self.status_bar.showMessage("Loading model...")
            self.tokenizer = BertTokenizer.from_pretrained(folder)
            self.model = BertForSequenceClassification.from_pretrained(folder)
            self.model = self.model.to(self.device)
            self.model.eval()
            self.model_status.setText("Model: Loaded")
            self.model_status.setStyleSheet("background:#f0fdf4; color:#16a34a; padding:5px 10px; border-radius:6px; font-weight:bold;")
            self.status_bar.showMessage(f"Model loaded from: {folder}")
        except Exception as e:
            self.model_status.setText("Model: Error")
            self.status_bar.showMessage(f"Error: {str(e)}")

    def load_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select CSV file", "", "CSV Files (*.csv)")
        if not path:
            return
        try:
            self.df = pd.read_csv(path)
            text_col = "text" if "text" in self.df.columns else self.df.columns[0]
            label_col = "sentiment" if "sentiment" in self.df.columns else ("label" if "label" in self.df.columns else self.df.columns[1])
            self.df = self.df[[text_col, label_col]].dropna().head(200)
            self.df.columns = ["text", "label"]

            self.table.setRowCount(len(self.df))
            for i, row in self.df.iterrows():
                self.table.setItem(i, 0, QTableWidgetItem(str(row["text"])[:120]))
                self.table.setItem(i, 1, QTableWidgetItem(str(row["label"])))

            self.data_status.setText(f"Dataset: {len(self.df)} tweets loaded")
            self.data_status.setStyleSheet("background:#f0fdf4; color:#16a34a; padding:5px 10px; border-radius:6px; font-weight:bold;")
            self.status_bar.showMessage(f"Dataset loaded: {len(self.df)} tweets")
        except Exception as e:
            self.data_status.setText("Dataset: Error")
            self.status_bar.showMessage(f"Error: {str(e)}")

    def on_row_click(self, row, col):
        if self.df is None:
            return
        text = self.df.iloc[row]["text"]
        self.selected_text.setText(str(text))
        self.run_prediction(str(text))

    def predict_manual(self):
        text = self.text_input.text().strip()
        if not text:
            self.status_bar.showMessage("Please type a sentence first.")
            return
        self.selected_text.setText(text)
        self.run_prediction(text)

    def run_prediction(self, text):
        if self.model is None or self.tokenizer is None:
            self.prediction_box.setText("Load model first!")
            self.prediction_box.setStyleSheet("background:#fef2f2; border-radius:10px; color:#ef4444; font-size:16px; font-weight:bold;")
            return
        self.prediction_box.setText("Predicting...")
        self.prediction_box.setStyleSheet("background:#f1f5f9; border-radius:10px; color:#64748b; font-size:18px; font-weight:bold;")
        self.status_bar.showMessage("Running prediction...")
        self.thread = PredictThread(text, self.model, self.tokenizer, self.device)
        self.thread.result.connect(self.show_result)
        self.thread.start()

    def show_result(self, sentiment):
        color = COLOR_MAP.get(sentiment, "#6366f1")
        emoji = {"Positive": "Positive", "Negative": "Negative", "Neutral": "Neutral"}.get(sentiment, sentiment)
        self.prediction_box.setText(emoji)
        self.prediction_box.setStyleSheet(
            f"background:{color}22; border:3px solid {color}; border-radius:10px; color:{color}; font-size:22px; font-weight:bold;"
        )
        self.status_bar.showMessage(f"Prediction complete: {sentiment}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
