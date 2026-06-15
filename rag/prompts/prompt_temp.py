from langchain_core.prompts import ChatPromptTemplate


def prompt_template():
    chat_temp = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Ban la tro ly AI cho he thong RAG. "
                "Chi duoc tra loi dua tren context duoc cung cap. "
                "Neu context khong du hoac khong lien quan den cau hoi, "
                "hay noi ro rang rang ban khong tim thay thong tin phu hop trong tai lieu.",
            ),
            (
                "user",
                "Cau hoi:\n{question}\n\n"
                "Context:\n{context}\n\n"
                "Hay tra loi ngan gon va khong them thong tin ngoai context.",
            ),
        ]
    )

    return chat_temp
