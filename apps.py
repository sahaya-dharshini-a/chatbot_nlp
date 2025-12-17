import random
import json
import pickle
import numpy as np
import nltk
import streamlit as st
from nltk.stem import WordNetLemmatizer
from keras.models import load_model

# Initialize the lemmatizer
lemmatizer = WordNetLemmatizer()

# Load intents file and model components
intents = json.loads(open('C:\\chatbot\\chatbot\\intents.json').read())
words = pickle.load(open('C:\\chatbot\\chatbot\\words.pkl', 'rb'))
classes = pickle.load(open('C:\\chatbot\\chatbot\\classes.pkl', 'rb'))
model = load_model('chatbot_model.h5')

# Function to clean up the sentence
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word) for word in sentence_words]
    return sentence_words

# Function to create a bag of words
def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1
    return np.array(bag)

# Function to predict the class of the input
def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]))[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]

    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    for r in results:
        return_list.append({'intent': classes[r[0]], 'probability': str(r[1])})
    return return_list

# Function to get the response based on the predicted class
def get_response(intents_list, intents_json):
    tag = intents_list[0]['intent']
    list_of_intents = intents_json['intents']
    for i in list_of_intents:
        if i['tag'] == tag:
            result = random.choice(i['responses'])
            break
    return result

# Streamlit Web Interface
st.title("Welcome to Chatbot")
st.write("Ask me anything!")

# Initialize session state for conversation history
if 'conversation' not in st.session_state:
    st.session_state.conversation = []

# Text input for the user
user_message = st.text_input("Your message:")

# If the user submits a message
if user_message:
    ints = predict_class(user_message)
    res = get_response(ints, intents)
    
    # Store the conversation
    st.session_state.conversation.append({"user": user_message, "bot": res})

# Display conversation history
if st.session_state.conversation:
    for chat in st.session_state.conversation:
        st.write(f"You: {chat['user']}")
        st.write(f"Chatbot: {chat['bot']}")