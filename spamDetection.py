import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st 

# Load dataset
data = pd.read_csv("C:\\Users\\acera\\OneDrive\\Pictures\\OneDrive\\Desktop\\SPAM\\spam.csv")

# Preprocess
data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham','spam'],['Not spam','spam'])
mess = data['Message']
cat = data['Category']

# Train-test split
(mess_train, mess_test, cat_train, cat_test) = train_test_split(mess, cat, test_size=0.2, random_state=42)

# Vectorizer
cv = CountVectorizer(stop_words='english')
features = cv.fit_transform(mess_train)

# Model
model = MultinomialNB()
model.fit(features, cat_train)

# Prediction function
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result[0]

# Streamlit UI
st.header('📩 Spam SMS Detection')

input_mess = st.text_input('Enter Message Here')
if st.button('Validate'):
    if input_mess.strip() != "":
        output = predict(input_mess)
        if output == "spam":
            st.error("🚨 This message is **Spam**")
        else:
            st.success("✅ This message is **Not Spam**")
    else:
        st.warning("⚠️ Please enter a message.")
