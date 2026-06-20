from fastapi import FastAPI, UploadFile, File
from rag_chain import load_pdf, split_text, insert_to_milvus, rag_answer
import shutil
import os

app = FastAPI(title="RAG文档问答（通义千问版）")

@app.get("/")
def home():
    return {"message": "系统运行正常 ✅"}

# 构建知识库
@app.get("/build")
def build_kb():
    docs = load_pdf("test.pdf")
    chunks = split_text(docs)
    insert_to_milvus(chunks)
    return {"status": "构建成功", "分块数": len(chunks)}

# 提问
@app.get("/ask")
def ask(question: str):
    ans = rag_answer(question)
    return {"问题": question, "回答": ans}

# 上传PDF（自动构建）
@app.post("/upload_pdf")
def upload_pdf(file: UploadFile = File(...)):
    with open("test.pdf", "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    docs = load_pdf("test.pdf")
    chunks = split_text(docs)
    insert_to_milvus(chunks)

    return {"status": "✅ 上传并构建成功", "分块数": len(chunks)}