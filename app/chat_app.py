import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from src.predict import predict_text

st.set_page_config(page_title="Cyberbullying Detection Chat", layout="centered")

st.title(" Secure Chat Application")
st.write("Messages are checked for toxic content before being sent.")

if "chat" not in st.session_state:
    st.session_state.chat = []

user = st.selectbox("Choose User", ["User A", "User B"])
message = st.text_input("Enter your message")

if st.button("Send"):
    if message.strip():
        result = predict_text(message)

        if result == 1:
            st.error(" Toxic message detected! Please rephrase.")
        else:
            st.session_state.chat.append((user, message))

st.markdown("---")
st.subheader("Conversation")

for sender, msg in st.session_state.chat:
    st.markdown(f"**{sender}:** {msg}")
