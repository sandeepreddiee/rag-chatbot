from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Load Secret API Keys from .env file
load_dotenv()

# Create the AI model
llm = ChatGroq(model="groq/compound-mini")

# -- Step 1: Open the knowledge file and read everything inside it
with open("knowledge.txt", "r") as file:
    document = file.read()

print("Document loaded successfully.")
print(document)

# -- Step 2: SPLIT -- Chop the document into smalkl chunks 
def split_into_chunks(text, chunk_size=200):
    words = text.split()
    chunks = []
    current_chunk = []
    current_size = 0

    for word in words:
        current_chunk.append(word)
        current_size += 1
        if current_size >= chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_size = 0

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

chunks = split_into_chunks(document)

# -- Step 3 - Search- Find the most relevant chunk to the question
def find_relevant_chunk(question, chunks):
    question_words = set(question.lower().split())
    best_chunk = ""
    best_score = 0

    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        score = len(question_words & chunk_words)
        if score > best_score:
            best_score = score
            best_chunk = chunk

    return best_chunk

# -- Step 4 - Answer - Create the prompt that includes the question and the relevant chunk

prompt = ChatPromptTemplate.from_messages([
    ("system", """ You are a helpful assistant
     Answer the question using ONLY the content below.
     If the answer is not in the content, say I don't have that information.'
     
     Context:
     {context}"""),
     ("human","{question}"),
])

chain = prompt | llm 

# Chat loop
while True:
    question = input("You: ")

    if question.lower() == "quit":
        print("Goodbye!")
        break

    relevant_chunk = find_relevant_chunk(question, chunks)

    response = chain.invoke({
        "context": relevant_chunk,
        "question": question
    })

    print(f"AI: {response.content}\n")
        