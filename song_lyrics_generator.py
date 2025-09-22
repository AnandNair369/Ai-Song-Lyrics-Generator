# By Anand Nair
# Date: 20th July 2025
#Song Lyrics generator

# Data source: https://www.kaggle.com/datasets/neisse/scrapped-lyrics-from-6-genres
import kagglehub
neisse_scrapped_lyrics_from_6_genres_path = kagglehub.dataset_download('neisse/scrapped-lyrics-from-6-genres')

print('Data source import complete.')


# Importing libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf

# keras module for building LSTM
from keras.preprocessing.sequence import pad_sequences
from keras.layers import Embedding, Dropout, LSTM, Dense, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from keras.callbacks import EarlyStopping
from keras.models import Sequential

import matplotlib.pyplot as plt
import seaborn as sns

# csv file
df = pd.read_csv('../input/scrapped-lyrics-from-6-genres/lyrics-data.csv')

# first few rows
df.head()


# drop
df.drop(['ALink','SName','SLink'],axis=1,inplace=True)

# shape
df.shape

# value count
df['Idiom'].value_counts()


# take only english songs
df = df[df['Idiom']=='ENGLISH']



# take first 700 rows
df = df[:700]

# shape
df.shape

# Data Visualization

df['Number_of_words'] = df['Lyric'].apply(lambda x:len(str(x).split()))
df.head()

# statistical info
df['Number_of_words'].describe()


### Frequency distribution of number of words


import matplotlib.pyplot as plt
plt.style.use('ggplot')
plt.figure(figsize=(12,6))
sns.distplot(df['Number_of_words'],kde = False,color="red",bins=200)
plt.title("Frequency distribution of number of words for each text extracted", size=20)


# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(df['Lyric'].astype(str).str.lower())

total_words = len(tokenizer.word_index)+1
tokenized_sentences = tokenizer.texts_to_sequences(df['Lyric'].astype(str))
tokenized_sentences[0]

# Slash sequences into n gram sequence
input_sequences = list()
for i in tokenized_sentences:
    for t in range(1, len(i)):
        n_gram_sequence = i[:t+1]
        input_sequences.append(n_gram_sequence)

# Pre padding
max_sequence_len = max([len(x) for x in input_sequences])
input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre'))

input_sequences[:10]


# create predictors and label
X, labels = input_sequences[:,:-1],input_sequences[:,-1]
y = tf.keras.utils.to_categorical(labels, num_classes=total_words)


# create model
model = Sequential()
model.add(Embedding(total_words, 40, input_length=max_sequence_len-1))
model.add(Bidirectional(LSTM(250)))
model.add(Dropout(0.1))
model.add(Dense(total_words, activation='softmax'))
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
earlystop = EarlyStopping(monitor='loss', min_delta=0, patience=3, verbose=0, mode='auto')
history = model.fit(X, y, epochs=10, verbose=1, callbacks=[earlystop])



# plot the accuracy
plt.plot(history.history['accuracy'], label='train acc')
plt.legend()
plt.show()
plt.savefig('AccVal_acc')



def complete_this_song(seed_text, next_words):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
        predicted = model.predict_classes(token_list, verbose=0)

        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break
        seed_text += " " + output_word
    return seed_text


complete_this_song("the sky is blue", 40)

complete_this_song("This is the beginning", 140)

complete_this_song("I am missing you", 80)


# save model
model.save('song_lyrics_generator.h5')

