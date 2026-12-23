import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout

VOCAB_SIZE = 15000
SEQ_LEN = 16
WEIGHTS_PATH = "lstm_textgen_3layer.weights.h5"
TOKENIZER_PATH = "lstm_tokenizer_3layer.json"


def load_model_and_tokenizer():
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())

    total_words = min(VOCAB_SIZE, len(tokenizer.word_index) + 1)
    model = Sequential([
        Input(shape=(SEQ_LEN - 1,)),
        Embedding(total_words, 128),
        LSTM(256, return_sequences=True),
        Dropout(0.2),
        LSTM(256, return_sequences=True),
        Dropout(0.2),
        LSTM(128),
        Dropout(0.2),
        Dense(total_words, activation="softmax"),
    ])
    model.load_weights(WEIGHTS_PATH)
    return model, tokenizer


def generate_text(seed_text, next_words, model, tokenizer):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=SEQ_LEN - 1, padding="pre")
        predicted = int(np.argmax(model.predict(token_list, verbose=0), axis=-1)[0])
        output_word = tokenizer.index_word.get(predicted, "")
        if not output_word:
            break
        seed_text += " " + output_word
    return seed_text.title()


if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()

    if len(sys.argv) > 1:
        seed = sys.argv[1]
        n_words = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        print(generate_text(seed, n_words, model, tokenizer))
    else:
        demos = [
            ("the problem with this country", 8),
            ("what a wonderful", 6),
            ("the republican party has", 7),
            ("i have been reading", 6),
            ("thank you for this", 8),
            ("it is time to", 5),
        ]
        for seed, n_words in demos:
            print(generate_text(seed, n_words, model, tokenizer))
