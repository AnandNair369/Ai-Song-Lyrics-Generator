Song Lyrics Generator 🎶




Project Overview

This project is a song lyrics generator that uses deep learning with LSTMs to generate new lyrics based on seed text. The model is trained on the Scraped Lyrics Dataset from Kaggle, covering multiple genres, and learns sequential patterns in lyrics to generate coherent text.

Features

✅ Loads and preprocesses a Kaggle lyrics dataset

✅ Cleans and filters only English songs

✅ Tokenizes and converts lyrics into n-gram sequences

✅ Trains a Bidirectional LSTM for text generation

✅ Uses categorical crossentropy with word embeddings

✅ Allows generation of lyrics based on a custom seed phrase

✅ Saves trained model (song_lyrics_generator.h5) for reuse

Dataset

Dataset: Scraped Lyrics from 6 Genres

Contains lyrics in multiple languages

Project filters only English lyrics

Uses first 700 rows for training (customizable)

Installation

Clone repository

git clone <your-repo-url>
cd song-lyrics-generator


Set up virtual environment (optional)

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / Mac
source venv/bin/activate


Install dependencies

pip install -r requirements.txt


Dependencies include:

Python 3.9+

TensorFlow, Keras

scikit-learn

numpy, pandas, matplotlib, seaborn

Usage

Download dataset from Kaggle

import kagglehub
kagglehub.dataset_download('neisse/scrapped-lyrics-from-6-genres')


Run script

python song_lyrics_generator.py


Train Model

Uses Bidirectional LSTM with EarlyStopping

Runs for 10 epochs by default

Generate Lyrics
Example:

complete_this_song("the sky is blue", 40)
complete_this_song("I am missing you", 80)


Output will be a generated continuation of the given seed phrase.

Save Model

model.save('song_lyrics_generator.h5')

Model Architecture

Embedding Layer: Converts tokens to embeddings (40 dimensions)

Bidirectional LSTM (250 units)

Dropout (0.1) for regularization

Dense Output Layer with softmax across vocabulary size

Results

Model achieves training accuracy visualization over epochs

Lyrics can be generated in various lengths using the seed phrase

Sample Accuracy Plot:

Acknowledgements

Dataset by Neisse on Kaggle

TensorFlow & Keras for deep learning framework
