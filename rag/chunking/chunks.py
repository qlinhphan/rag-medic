from langchain_text_splitters import RecursiveCharacterTextSplitter

# file_name = "job.txt"

def load_data(file_name):
    with open(file_name, "r", encoding="utf-8") as f:
        text_data = f.read()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=80,       
            chunk_overlap=30,     
            length_function=len,  
        )

        chunks = text_splitter.split_text(text_data)

        return chunks