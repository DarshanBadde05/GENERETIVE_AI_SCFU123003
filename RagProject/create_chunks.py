from pypdf import PdfReader
import pickle


def load_pdf(pdf_path, paper_name):
    reader = PdfReader(pdf_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            documents.append({
                "paper": paper_name,
                "page": page_number,
                "text": text.strip()
            })

    return documents


def create_chunks(documents, chunk_size=300, overlap=50):
    chunks = []
    chunk_id = 0

    for document in documents:
        words = document["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_words = words[start:end]

            if chunk_words:
                chunk_text = " ".join(chunk_words)

                chunks.append({
                    "chunk_id": chunk_id,
                    "paper": document["paper"],
                    "page": document["page"],
                    "text": chunk_text
                })

                chunk_id += 1

            start = end - overlap

    return chunks


# -----------------------------
# Load PDFs
# -----------------------------

expenditure = load_pdf(
    "Papers/ExpenditureBudgetIndia.pdf",
    "Expenditure Budget India"
)

langchain = load_pdf(
    "Papers/LangChain - docs.langchain.com.pdf",
    "LangChain Documentation"
)

student_manual = load_pdf(
    "Papers/Student-Manual-2026.pdf",
    "MIT-WPU Student Manual"
)


# Combine all documents

all_documents = expenditure + langchain + student_manual

print("PDF LOADING COMPLETED")
print("Expenditure pages :", len(expenditure))
print("LangChain pages   :", len(langchain))
print("Student Manual    :", len(student_manual))
print("Total pages       :", len(all_documents))


# -----------------------------
# Create chunks
# -----------------------------

all_chunks = create_chunks(
    all_documents,
    chunk_size=300,
    overlap=50
)

print("\nCHUNKING COMPLETED")
print("Total chunks:", len(all_chunks))


# -----------------------------
# Save chunks
# -----------------------------

with open("chunks.pkl", "wb") as f:
    pickle.dump(all_chunks, f)

print("Chunks saved successfully to chunks.pkl")