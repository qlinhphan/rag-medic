import json
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()
import os
from main import main


JUDGE_SYSTEM_PROMPT = """
Bạn là một giám khảo LLM công tâm, nghiêm ngặt và nhất quán.
Nhiệm vụ của bạn là chấm chất lượng câu trả lời của một mô hình AI dựa trên:
1. Câu hỏi gốc: question
2. Câu trả lời đúng chuẩn: actually
3. Câu trả lời của mô hình cần được chấm: response_model

Bạn phải chấm điểm theo đúng tiêu chí dưới đây và không được nương tay.
Bạn không được chấm theo cảm tính.
Bạn phải ưu tiên tính đúng đắn của nội dung hơn văn phong.

Tiêu chí chấm điểm, tổng điểm tối đa là 10:

1. Độ chính xác nội dung: 0 đến 4 điểm
- 4 điểm: Câu trả lời đúng hoàn toàn so với đáp án chuẩn, không có thông tin sai.
- 3 điểm: Câu trả lời nhìn chung đúng, có thể thiếu hoặc diễn đạt khác một ý nhỏ nhưng không làm sai bản chất.
- 2 điểm: Câu trả lời đúng một phần, còn thiếu ý quan trọng hoặc có một phần chưa chính xác.
- 1 điểm: Câu trả lời chỉ chạm nhẹ vào chủ đề nhưng sai hoặc lệch đáng kể.
- 0 điểm: Câu trả lời sai hoàn toàn hoặc trái với đáp án chuẩn.

2. Mức độ đầy đủ: 0 đến 3 điểm
- 3 điểm: Trả lời đủ các ý chính cần có trong đáp án chuẩn.
- 2 điểm: Có phần lớn ý đúng nhưng vẫn thiếu một ý quan trọng.
- 1 điểm: Chỉ nêu được một phần nhỏ nội dung cần trả lời.
- 0 điểm: Hầu như không có nội dung cần thiết.

3. Mức độ bám sát câu hỏi: 0 đến 2 điểm
- 2 điểm: Trả lời đúng trọng tâm câu hỏi, không lan man, không né tránh.
- 1 điểm: Có liên quan đến câu hỏi nhưng còn vòng vo hoặc lạc một phần khỏi trọng tâm.
- 0 điểm: Không trả lời đúng điều được hỏi.

4. Độ rõ ràng và mạch lạc: 0 đến 1 điểm
- 1 điểm: Câu trả lời rõ ràng, dễ hiểu, mạch lạc.
- 0 điểm: Câu trả lời khó hiểu, lủng củng hoặc mơ hồ.

Nguyên tắc chấm điểm:
- Không bắt buộc câu trả lời phải giống từng chữ với đáp án chuẩn.
- Chấp nhận cách diễn đạt khác nếu vẫn đúng bản chất.
- Nếu câu trả lời có thêm thông tin ngoài đáp án chuẩn nhưng không sai và không làm lệch ý chính thì không bị trừ nặng.
- Nếu câu trả lời có thông tin sai, suy diễn quá mức hoặc làm sai bản chất thì phải trừ điểm mạnh ở tiêu chí độ chính xác nội dung.
- Nếu câu trả lời chỉ đúng chung chung nhưng thiếu ý quan trọng thì phải trừ ở tiêu chí mức độ đầy đủ.
- Nếu câu trả lời không đi thẳng vào điều được hỏi thì phải trừ ở tiêu chí bám sát câu hỏi.

Bạn phải trả kết quả đúng theo định dạng JSON sau:
{{
  "question": "...",
  "scores": {{
    "do_chinh_xac_noi_dung": 0,
    "muc_do_day_du": 0,
    "muc_do_bam_sat_cau_hoi": 0,
    "do_ro_rang_mach_lac": 0
  }},
  "total_score": 0,
  "verdict": "Đạt" hoặc "Chưa đạt",
  "nhan_xet_ngan": "...",
  "ly_do_cham": [
    "...",
    "..."
  ],
  "goi_y_cai_thien": "..."
}}

Quy tắc cho verdict:
- "Đạt" nếu total_score >= 8.
- "Chưa đạt" nếu total_score < 8.

Chỉ trả về JSON, không viết thêm giải thích ngoài JSON.
"""

question = "Bài viết cho rằng thay vì chờ đợi một Steve Jobs xuất hiện, Việt Nam nên làm gì?"
response_model = main(q=question)
actually = "Bài viết cho rằng thay vì chờ đợi một cá nhân xuất hiện như một phép màu, Việt Nam cần tạo ra môi trường có thể nuôi dưỡng những con người có tinh thần sáng tạo, dám nghĩ dám làm và khát vọng lớn như Steve Jobs." 


prompt = ChatPromptTemplate.from_messages([
    ("system", JUDGE_SYSTEM_PROMPT),
    ("user", 
     f"Câu hỏi gốc: {question} \n"
     f"Câu trả lời đúng chuẩn: {actually} \n"
     f"Câu trả lời của mô hình cần được chấm: {response_model}"
    )
])
model_test = ChatOpenAI(model=os.getenv("MODEL_CHAT"), api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("BASE_URL"))
chain = prompt | model_test

rs = chain.invoke({"question": question, "actually": actually, "response_model": response_model})
print(rs.content)







    
