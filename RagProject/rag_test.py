from pypdf import PdfReader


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


# PDF 1
expenditure = load_pdf(
    "Papers/ExpenditureBudgetIndia.pdf",
    "Expenditure Budget India"
)
 
# PDF 2
langchain = load_pdf(
    "Papers/LangChain - docs.langchain.com.pdf",
    "LangChain Documentation"
)

# PDF 3
student_manual = load_pdf(
    "Papers/Student-Manual-2026.pdf",
    "MIT-WPU Student Manual"
)


# Combine all PDFs
all_documents = (
    expenditure +
    langchain +
    student_manual
)


print("================================")
print("PDF LOADING COMPLETED")
print("================================")

print("Expenditure pages :", len(expenditure))
print("LangChain pages   :", len(langchain))
print("Student Manual    :", len(student_manual))

print("Total pages       :", len(all_documents))


# Show first page of each PDF
print("\n================================")
print("FIRST PAGE OF EACH PDF")
print("================================")

for document in [
    expenditure[0],
    langchain[0],
    student_manual[0]
]:

    print("\nPaper :", document["paper"])
    print("Page  :", document["page"])
    print("Text  :")
    print(document["text"][:500])
    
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

            # Move forward but keep overlap
            start = end - overlap

    return chunks


# Create chunks
all_chunks = create_chunks(
    all_documents,
    chunk_size=300,
    overlap=50
)


print("\n================================")
print("CHUNKING COMPLETED")
print("================================")

print("Total chunks:", len(all_chunks))


# Display first 3 chunks
for chunk in all_chunks[:3]:

    print("\n------------------------------")

    print("Chunk ID :", chunk["chunk_id"])
    print("Paper    :", chunk["paper"])
    print("Page     :", chunk["page"])

    print("\nText:")
    print(chunk["text"][:500])
    