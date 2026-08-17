import os
import numpy as np
import faiss
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.llms.tongyi import Tongyi
import warnings
warnings.filterwarnings("ignore")

# ===================== 在这里填写你的新 KEY =====================
os.environ["DASHSCOPE_API_KEY"] = "sk-9d9f6248986a4d3897fc9a62ad7ff2eb"
# ===============================================================

llm = Tongyi(
    model_name="qwen-turbo",
    temperature=0.2
)

# 本地向量
class SimpleEmbedding:
    def __init__(self, dim=384):
        self.dim = dim
    def embed_documents(self, texts):
        return [np.random.rand(self.dim).tolist() for _ in texts]
    def embed_query(self, text):
        return np.random.rand(self.dim).tolist()

embeddings = SimpleEmbedding(dim=384)

# 全局变量
index = None
text_db = []

# 每次上传都重置（防止报错）
def init_faiss():
    global index, text_db
    index = faiss.IndexFlatL2(384)
    text_db = []

# 加载PDF
def load_pdf(path):
    loader = PyPDFLoader(path)
    return loader.load()

# 文本分块
def split_text(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=128
    )
    return splitter.split_documents(docs)

# 存入向量库
def insert_to_milvus(chunks):
    init_faiss()
    global index, text_db
    texts = [c.page_content for c in chunks]
    vecs = embeddings.embed_documents(texts)
    arr = np.array(vecs, dtype=np.float32)
    index.add(arr)
    text_db = texts
    print("✅ 知识库构建完成！")

# 检索（防崩溃）
def search(query, top_k=3):
    if not text_db:
        return ["请先上传PDF！"]
    q_vec = embeddings.embed_query(query)
    q_arr = np.array([q_vec], dtype=np.float32)
    _, idx = index.search(q_arr, top_k)
    return [text_db[i] for i in idx[0] if i < len(text_db)]

# RAG + 千问回答（真正AI）
def rag_answer(question):
    context_list = search(question)
    context = " ".join(context_list)  # 这里改掉！

    prompt = f"""请根据参考内容回答问题，不要编造，不要用换行，不要用格式符号，只用干净的文字回答。
参考内容：{context}
用户问题：{question}
回答："""

    return llm.invoke(prompt).strip()