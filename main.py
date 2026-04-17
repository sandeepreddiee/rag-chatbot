from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from sentence_transformers import SentenceTransformer
import numpy as np

# ── SETUP ──────────────────────────────────────────────────
load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")

# Load the local embedding model (runs on your computer, free)
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Ready!\n")

# ── STEP 1: LOAD ───────────────────────────────────────────
def load_document(filename):
    with open(filename, "r") as file:
        return file.read()

# ── STEP 2: SPLIT ──────────────────────────────────────────
def split_into_chunks(text, chunk_size=100):
    words = text.split()
    chunks = []
    current_chunk = []

    for word in words:
        current_chunk.append(word)
        if len(current_chunk) >= chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

# ── STEP 3: SEARCH by meaning ──────────────────────────────
def find_relevant_chunk(question, chunks, chunk_embeddings):
    question_embedding = embedder.encode(question)
    scores = np.dot(chunk_embeddings, question_embedding)
    best_index = int(np.argmax(scores))
    return chunks[best_index]

# ── STEP 4: ANSWER ─────────────────────────────────────────
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant.
Answer the question using ONLY the context provided.
If the answer is not in the context, say 'I don't have that information.'

Context:
{context}"""),
    ("human", "{question}"),
])

chain = prompt | llm

# ── PREPARE DOCUMENT ───────────────────────────────────────
document = load_document("knowledge.txt")
chunks = split_into_chunks(document)

# Convert all chunks to numbers ONCE at the start
# (we do this once so we don't repeat it on every question)
print("Reading document...")
chunk_embeddings = embedder.encode(chunks)
print(f"Document split into {len(chunks)} chunks. All ready!\n")

# ── IMPROVEMENT 2: MEMORY ──────────────────────────────────
history = []

# ── CHAT LOOP ──────────────────────────────────────────────
print("Document chatbot ready! Ask anything about the document.")
print("Type 'quit' to stop.\n")

while True:
    question = input("You: ")

    if question.lower() == "quit":
        print("Goodbye!")
        break

    # Save question to memory
    history.append(HumanMessage(content=question))

    # Find the most relevant chunk by meaning
    relevant_chunk = find_relevant_chunk(question, chunks, chunk_embeddings)

    # Send to AI with context
    response = chain.invoke({
        "context": relevant_chunk,
        "question": question
    })

    print(f"AI: {response.content}\n")

    # Save AI reply to memory
    history.append(response)