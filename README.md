# PDF Q&A Chatbot

Ask questions about any PDF using a Large Language Model (LLM). Built with Python, Streamlit, Scikit-learn and the Groq API (free tier), called via plain HTTP requests.

## How it works
1. Extract text from the uploaded PDF (pypdf)
2. Split it into overlapping chunks
3. Index chunks with TF-IDF; retrieve the top matches for each question (cosine similarity)
4. Send the question and retrieved chunks to the LLM with a prompt that restricts answers to the document
5. Show the answer plus the source chunks used

## Run locally
```bash
pip install -r requirements.txt
export LLM_API_KEY=your_groq_key      # Windows: set LLM_API_KEY=your_groq_key
streamlit run app.py
```
Get a free key at https://console.groq.com/keys (or paste it into the app sidebar).

## Configuration
- Model: pick it from the sidebar dropdown (the app lists the models your key can use). `LLM_MODEL` sets the preferred default.
- `LLM_BASE_URL` (default Groq). Any OpenAI-compatible API works.

## Limitations / future work
- TF-IDF matches keywords, not meaning. Next step: embeddings + a vector store (e.g., FAISS).
- Scanned PDFs need OCR.

- ![pdf-QA-chatbot Demo](demo.png)
