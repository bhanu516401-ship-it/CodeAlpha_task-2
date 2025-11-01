# CodeAlpha_task-2
import tkinter as tk
from tkinter import scrolledtext
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

# Sample FAQs
faqs = [
    {"question": "What are your opening hours?", "answer": "We are open from 9 AM to 9 PM every day."},
    {"question": "Do you offer vegetarian options?", "answer": "Yes, we have a variety of vegetarian dishes."},
    {"question": "Is there parking available?", "answer": "Yes, we offer free parking for all customers."},
    {"question": "Do you accept reservations?", "answer": "Yes, you can make a reservation online or by calling us."},
    {"question": "What is your address?", "answer": "We are located at 123 Main Street, Cityville."}
]

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stopwords.words('english') and word not in string.punctuation]
    return ' '.join(tokens)

# Preprocess all FAQ questions
preprocessed_faqs = [{'question': preprocess_text(faq['question']), 'answer': faq['answer']} for faq in faqs]

# Function to find the best match for user input
def get_best_match(user_input, faqs):
    faq_questions = [faq['question'] for faq in faqs]
    corpus = faq_questions + [user_input]

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    # Compute cosine similarity
    cosine_similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])

    # Get the index of the best matching FAQ
    best_match_idx = cosine_similarities.argmax()
    
    return faqs[best_match_idx]['answer']

# Tkinter setup
window = tk.Tk()
window.title("FAQ Chatbot")

# Create a scrolled text box to display the conversation
chatbox = scrolledtext.ScrolledText(window, wrap=tk.WORD, width=50, height=15)
chatbox.grid(row=0, column=0, padx=10, pady=10)

# Create an entry box for user input
user_input_box = tk.Entry(window, width=40)
user_input_box.grid(row=1, column=0, padx=10, pady=10)

# Function to handle user input and display bot response
def on_send_button_click():
    user_input = user_input_box.get()
    if user_input.strip():
        # Display user input
        chatbox.insert(tk.END, f"You: {user_input}\n")
        
        # Get the best matching answer
        best_answer = get_best_match(user_input, preprocessed_faqs)
        
        # Display the chatbot response
        chatbox.insert(tk.END, f"Bot: {best_answer}\n")
        
        # Clear the input box
        user_input_box.delete(0, tk.END)
        
        # Auto scroll to the bottom
        chatbox.yview(tk.END)

# Create a send button
send_button = tk.Button(window, text="Send", command=on_send_button_click)
send_button.grid(row=1, column=1, padx=10, pady=10)

# Start the GUI event loop
window.mainloop()
<img width="731" height="491" alt="Screenshot 2025-11-01 141006" src="https://github.com/user-attachments/assets/f03f1a82-03f1-47d8-8f04-1a2bf51f8209" />
<img width="792" height="133" alt="Screenshot 2025-11-01 143725" src="https://github.com/user-attachments/assets/eb0aaf9f-b35d-4015-a9d2-ff3b050991a1" />

