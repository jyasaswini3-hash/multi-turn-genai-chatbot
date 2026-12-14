from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_groq import ChatGroq

load_dotenv()  
CHUNK_SIZE = 500      
CHUNK_OVERLAP = 100   
TOP_K = 4             
COLLECTION = "pdf_chunks"
QDRANT_URL = "http://localhost:6333"

model = SentenceTransformer("all-MiniLM-L6-v2")


# the vector store needs these two method names
class MyEmbeddings(Embeddings):
    def embed_documents(self, texts):   # for the chunks
        return model.encode(texts).tolist()

    def embed_query(self, text):        # for the question
        return model.encode(text).tolist()


embeddings = MyEmbeddings()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)


# ---- 2. Load the PDF ----
def load_pdf(path):
    reader = PdfReader(path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append((number, text))
    return pages


# ---- 3. Split into chunks ----
def make_chunks(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = []
    for number, text in pages:
        for piece in splitter.split_text(text):
            chunks.append({"page": number, "text": piece})
    return chunks


# ---- 4. Embed and store in Qdrant ----
def store_chunks(chunks):
    return QdrantVectorStore.from_texts(
        texts=[chunk["text"] for chunk in chunks],
        metadatas=[{"page": chunk["page"]} for chunk in chunks],
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION,
        force_recreate=True,  # deletes the old PDF's data first
    )


# ---- 5. Retrieve the top-k chunks ----
def retrieve(store, question):
    return store.similarity_search_with_score(question, k=TOP_K)


# ---- 6. Generate the answer ----
def generate_answer(question, hits):
    context = "\n\n".join(
        f"[Page {doc.metadata['page']}] {doc.page_content}" for doc, score in hits
    )
    system = (
        "Answer the question using only the context. "
        "Mention the page number. "
        "If the answer is not in the context, answer from your knowledge."
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"
    reply = llm.invoke([("system", system), ("human", user)])
    return reply.content


# ---- 7. Put it all together ----
path = input("Enter the PDF path: ").strip().strip("\"'")

pages = load_pdf(path)
chunks = make_chunks(pages)
if not chunks:
    print("No text found. This PDF is probably scanned images.")


store = store_chunks(chunks)
print(f"Stored {len(chunks)} chunks from {len(pages)} pages.")

while True:
    question = input("\nAsk a question (or type exit): ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue

    hits = retrieve(store, question)

    print("\nRetrieved chunks:")
    for doc, score in hits:
        preview = doc.page_content[:80].replace("\n", " ")
        print(f"  score {score:.2f} | page {doc.metadata['page']} | {preview}")

    print("\nAnswer:", generate_answer(question, hits))