# 原版本README\.md

### RAG智能文档问答系统

#### 一、项目介绍

1. 基于RAG检索增强生成，读取本地私有PDF文档，结合FAISS向量库\+通义千问实现精准问答，解决大模型幻觉、信息滞后问题。

2. 核心流程

PDF解析 → 文本分块 → 本地向量化存储 → 相似度检索 → 大模型生成答案

3. 功能清单

    1. PDF文件上传、自动解析入库

    2. 递归分割长文本，适配向量检索

    3. FAISS轻量化本地向量库，无需额外数据库

    4. 检索匹配文档相关片段

    5. 对接通义千问qwen\-turbo生成回答

    6. FastAPI自带Swagger接口调试页面

#### 二、技术栈

   服务框架：FastAPI、uvicorn

   RAG组件：LangChain、PyPDFLoader、RecursiveCharacterTextSplitter、faiss\-cpu

   大模型：阿里云通义千问dashscope

   工具：numpy、python\-dotenv

#### 三、环境

Python ≥3\.10，使用venv虚拟环境

#### 四、项目结构

```TypeScript
RAG_Faiss/
├── main.py          FastAPI接口服务
├── rag_chain.py   RAG核心逻辑
├── test_rag.py     离线本地测试
└── test.pdf          测试文档
```

#### 五、运行步骤

1. 本地离线测试（先跑这个）

根目录放入test\.pdf，直接运行test\_rag\.py，控制台输出分块数量与AI回答即正常。

2. 浏览器启动Web接口服务

    1、终端执行

    uvicorn main:app \-\-reload

    2、浏览器访问调试页面：http://127\.0\.0\.1:8000/docs

![image\.png](图片和附件/image.png)

    3、使用流程

    1）POST /upload\_pdf：上传PDF自动构建向量知识库

    2）GET /ask：输入问题，获取基于文档的回答

#### 六、注意事项

1. rag\_chain\.py内填入自己的通义千问API Key

2. PDF建议使用英文命名，避免解析报错

3. 更换项目路径后需删除旧venv，重建虚拟环境重装依赖

