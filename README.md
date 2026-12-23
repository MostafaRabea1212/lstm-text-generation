# LSTM Text Generation (New York Times Comments)

A 3-layer word-level LSTM language model trained with TensorFlow/Keras on **300,000 mixed short & long sentences** (~5.07 million n-gram sequences) from the [New York Times Comments dataset on Kaggle](https://www.kaggle.com/datasets/aashita/nyt-comments).

Pre-trained weights (`lstm_textgen_3layer.weights.h5`) and the fitted tokenizer (`lstm_tokenizer_3layer.json`) are included in this repository so anyone can clone and generate text immediately — **no dataset download or retraining required**.

## Model Architecture

- **Vocabulary:** `15,000` words (`Tokenizer(num_words=15000)`)
- **Context Window:** `15` input tokens → `1` predicted next token (`SEQ_LEN = 16`)
- **Layers:**
  - `Embedding(15000, 128)`
  - `LSTM(256, return_sequences=True)` + `Dropout(0.2)`
  - `LSTM(256, return_sequences=True)` + `Dropout(0.2)`
  - `LSTM(128)` + `Dropout(0.2)`
  - `Dense(15000, activation='softmax')`
- **Parameters:** `4,971,672` (~19 MB)
- **Training:** `35` epochs, `batch_size = 256`, `Adam(lr=1e-3, clipnorm=1.0)`, `sparse_categorical_crossentropy`, `ModelCheckpoint` + `EarlyStopping` on an NVIDIA RTX 2050 (final loss: `5.1879`).

## Quick Start (Run Pre-Trained Model)

```bash
git clone https://github.com/MostafaRabea1212/lstm-text-generation.git
cd lstm-text-generation
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Option 1: Run from the terminal

```bash
# Run built-in demo prompts
python predict.py

# Or pass your own seed text and number of words to generate
python predict.py "the problem with this country" 8
```

### Option 2: Run the Jupyter Notebook

Open `beginners-guide-to-text-generation-using-lstms.ipynb` and click **Run All**. Because `lstm_textgen_3layer.weights.h5` and `lstm_tokenizer_3layer.json` are already present, the notebook automatically skips dataset loading and training and runs inference directly.

## Sample Outputs

```text
The Problem With This Country Is That The Us Is Not A Democracy
What A Wonderful Story Thank You For Your Service
The Republican Party Has No Idea What They Want To Do
I Have Been Reading The Comments On The Last Paragraph
Thank You For This Article I Am Not Sure That The Author
It Is Time To Go To The White House
```

## Retraining From Scratch (Optional)

1. Download the [New York Times Comments dataset](https://www.kaggle.com/datasets/aashita/nyt-comments) from Kaggle and place the `Comments*.csv` files inside `./DataforLstm/`.
2. Delete `lstm_textgen_3layer.weights.h5` and `lstm_tokenizer_3layer.json`.
3. Run all cells in `beginners-guide-to-text-generation-using-lstms.ipynb`.
