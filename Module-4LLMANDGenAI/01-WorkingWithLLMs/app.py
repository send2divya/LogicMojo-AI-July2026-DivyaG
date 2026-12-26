### Streamlit app (copy to app.py, then `streamlit run app.py`)

import streamlit as st
# from your_module import chat, call_cost   # or paste the wrapper here
from ipynb.fs.full.assignment import chat, call_cost

st.title('Ask the model')
provider = st.selectbox('Provider', ['echo', 'ollama', 'groq'])
q = st.text_input('Your question')
if st.button('Send') and q:
    out = chat([{'role':'user','content': q}], provider)
    st.write(out['text'])
    st.caption(f"in={out['in_tokens']} out={out['out_tokens']}")