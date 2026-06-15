from chunking.chunks import load_data
from dotenv import load_dotenv
load_dotenv()
import os
import faiss

from vectordb.mongodb import mongodb
from embedding.embedder import get_embedding
from vectordb.vector_store import vector_stores
from rechieval.rechieval import rechieval_data
from prompts.prompt_temp import prompt_template
from llm.llm_client import llms


def main(q):
    # connect mg
    mycol = mongodb(address=os.getenv("MONGODB_URI"))

    # read_file and split chunks
    name_file = "ingestion/job.txt"
    chunks = load_data(file_name=name_file)

    data_in_db = list(mycol.find())
    if len(data_in_db) == 0:
        data = []
        for chunk in chunks:
            save = {}
            save["text"] = chunk
            save["vector"] = get_embedding(text=chunk)
            data.append(save)
        mycol.insert_many(data)
        print("saved knowledge into db successfully!!!")
    else:
        print("didn't save knowledge into db")

    # build vector store file: name_file.index
    if not os.path.exists("faiss.index"):
        vector_stores(mycol=mycol)
        print("created vector_stores")
    else:
        print("didn't create vector_store")

    # search
    file_index = faiss.read_index("faiss.index")
    
    q_vector = get_embedding(q)
    response = rechieval_data(
        question_vector=q_vector,
        index_file=file_index,
        top_k=10,
        mycol=mycol,
        min_score=0.75,
        max_contexts=3,
    )

    if not response["enough_context"]:
        print(
            f"Khong tim thay context phu hop de tra loi. "
            f"Best score hien tai: {response['best_score']:.4f}"
        )
        return

    # response
    prompt = prompt_template()
    llm = llms()
    chain = prompt | llm

    context = "\n\n".join(
        [f"[score={item['score']:.4f}] {item['text']}" for item in response["matches"]]
    )
    rs = chain.invoke({"question": q, "context": context})
    return rs.content


if __name__ == "__main__":
    q = "Tóm tắt bài viết làm thế nào trở thành Steve Jobs thứ hai?"
    rs = main(q)
    print(rs)
