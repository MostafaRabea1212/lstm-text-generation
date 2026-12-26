# Text Generation: 3-Layer LSTM vs 4-Layer Feedforward NN

Word-level text generation comparing **two Deep Learning architectures** — a **3-Layer LSTM** and a **4-Layer Feedforward Neural Network (NN)** — trained on the exact same **300,000 sentences** (~5.07 million n-gram sequences) from the [New York Times Comments dataset on Kaggle](https://www.kaggle.com/datasets/aashita/nyt-comments).

Both models live in a single clean, beginner-friendly notebook (`text_generation_lstm_vs_nn.ipynb`) with shared preprocessing, pre-trained weights, and the shared tokenizer, so anyone can clone and run the comparison immediately — **no dataset download or retraining required**.

## Project Files

- `text_generation_lstm_vs_nn.ipynb` — Unified, simplified notebook containing shared preprocessing, 3-Layer LSTM, 4-Layer NN, and side-by-side comparison
- `lstm_textgen_3layer.weights.h5` — Pre-trained LSTM weights (19 MB)
- `nn_textgen.weights.h5` — Pre-trained NN weights (34 MB)
- `lstm_tokenizer_3layer.json` — Shared tokenizer vocabulary (15,000 words)
- `requirements.txt` — Python dependencies

## Model Comparison

| Model | Architecture | Parameters | Epochs | Best Loss |
| :--- | :--- | ---: | ---: | ---: |
| **3-Layer LSTM** | `Embedding(128)` → `LSTM(256)` → `LSTM(256)` → `LSTM(128)` → `Dense(15000)` | 4,971,672 | 50 | **5.0979** |
| **4-Layer NN** | `Embedding(128)` → `Flatten` → `Dense(1024)` → `Dense(512)` → `Dense(512)` → `Dense(256)` → `Dense(15000)` | 8,660,888 | 35 | **5.6003** |

> **Key Takeaway:** Even with 74% more parameters (`8.66M` vs `4.97M`), the plain Feedforward NN reaches `5.6003` loss while the 3-Layer LSTM achieves `5.0979` loss and generates much more coherent sentences — demonstrating why recurrent memory is crucial for sequential text data.

## Quick Start (Run Pre-Trained Models)

```bash
git clone https://github.com/MostafaRabea1212/lstm-text-generation.git
cd lstm-text-generation
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open `text_generation_lstm_vs_nn.ipynb` in Jupyter / VS Code and click **Run All**. Because the saved weights and tokenizer are already included, the notebook loads both models immediately and prints the side-by-side results without downloading the dataset.

## Sample Outputs (LSTM vs NN)

```text
Seed: the problem with this country
  LSTM: The Problem With This Country Is That The Republicans Are Not The Only
  NN  : The Problem With This Country Is A Good And The President Is A

Seed: what a wonderful
  LSTM: What A Wonderful Story Thank You For Sharing Your
  NN  : What A Wonderful And The Same Thing That Is

Seed: thank you for this
  LSTM: Thank You For This Article I Am Not A Fan Of The
  NN  : Thank You For This Article And The Same Thing That Is A

Seed: it is time to
  LSTM: It Is Time To Start The War On The
  NN  : It Is Time To Be A Good And The

Seed: donald trump
  LSTM: Donald Trump Is A Disgrace To
  NN  : Donald Trump Is A Good Thing
```

## Retraining From Scratch (Optional)

1. Download the [New York Times Comments dataset](https://www.kaggle.com/datasets/aashita/nyt-comments) from Kaggle and place the `Comments*.csv` files inside `./DataforLstm/`.
2. Delete the `.weights.h5` files (and optionally `lstm_tokenizer_3layer.json`).
3. Run all cells in `text_generation_lstm_vs_nn.ipynb`.
