from rag_chain import load_pdf, split_text, insert_to_milvus, rag_answer

if __name__ == "__main__":
    docs = load_pdf("test.pdf")
    chunks = split_text(docs)
    print("分块数量：", len(chunks))
    insert_to_milvus(chunks)

    question = "文档主要内容是什么"
    res = rag_answer(question)
    print("\n千问模型回答：")
    print(res)