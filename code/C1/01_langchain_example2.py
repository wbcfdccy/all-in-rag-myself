"""第一章 LangChain 示例。默认直连 DeepSeek，可设置 RAG_PROVIDER=openai。"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import APIConnectionError, APIStatusError

MARKDOWN = Path(__file__).resolve().parents[2] / "data/C1/markdown/easy-rl-chapter1.md"
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
PROMPT = ChatPromptTemplate.from_template("""请根据下面提供的上下文信息来回答问题。
请确保你的回答完全基于这些上下文。
如果上下文中没有足够的信息来回答问题，请直接告知：“抱歉，我无法根据提供的上下文找到相关信息来回答此问题。”

上下文:
{context}

问题: {question}

回答:""")


def embedding_path():
    # 缓存完整时直接加载本地目录，避免每次启动都去联网检查模型。
    files = [
        "model.safetensors", "config.json", "modules.json", "1_Pooling/config.json",
        "config_sentence_transformers.json", "sentence_bert_config.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
    ]
    try:
        cached = Path(snapshot_download(EMBEDDING_MODEL, local_files_only=True))
        if all((cached / name).is_file() for name in files):
            return str(cached)
    except LocalEntryNotFoundError:
        pass

    print("正在下载缺少的嵌入模型文件，首次下载约 96 MB…", flush=True)
    return snapshot_download(EMBEDDING_MODEL, allow_patterns=files)


def create_llm():
    # 每个服务只读取自己的密钥，避免将密钥发送给其他平台。
    provider = os.getenv("RAG_PROVIDER", "deepseek").strip().lower()
    if provider == "deepseek":
        key_name = "DEEPSEEK_API_KEY"
        base_url = "https://api.deepseek.com"
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
        extra_body = {"thinking": {"type": "disabled"}}
    elif provider == "openai":
        key_name = "OPENAI_API_KEY"
        base_url = "https://api.openai.com/v1"
        model = os.getenv("OPENAI_MODEL", "gpt-5-mini")
        extra_body = None
    else:
        raise SystemExit("RAG_PROVIDER 只支持 deepseek 或 openai。")

    api_key = os.getenv(key_name, "").strip()
    if not api_key:
        raise SystemExit(f"请配置 {key_name}，或使用 --retrieval-only 只运行本地检索。")
    return ChatOpenAI(
        model=model, api_key=api_key, base_url=base_url, extra_body=extra_body,
        max_retries=0, timeout=90,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-only", action="store_true", help="只检索文档，不调用大模型 API")
    args = parser.parse_args()
    load_dotenv()
    llm = None if args.retrieval_only else create_llm()
    question = "文中举了哪些例子？"

    print(f"[1/4] 读取并切分 {MARKDOWN.name}", flush=True)
    docs = UnstructuredMarkdownLoader(str(MARKDOWN)).load()
    chunks = RecursiveCharacterTextSplitter().split_documents(docs)

    print(f"[2/4] 加载中文嵌入模型 {EMBEDDING_MODEL}（CPU）", flush=True)
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_path(),
        model_kwargs={"device": "cpu", "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"[3/4] 为 {len(chunks)} 个文本块建立向量索引并检索", flush=True)
    vectorstore = InMemoryVectorStore(embeddings)
    vectorstore.add_documents(chunks)
    retrieved_docs = vectorstore.similarity_search(question, k=3)
    print(f"问题：{question}", flush=True)
    if llm is None:
        print("[4/4] 本地检索完成，未调用大模型 API。")
        for i, doc in enumerate(retrieved_docs, 1):
            print(f"\n片段 {i}：{doc.page_content[:200]}…")
        return

    print(f"[4/4] 使用 {llm.model_name} 生成回答…", flush=True)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    try:
        answer = llm.invoke(PROMPT.format(question=question, context=context))
    except APIConnectionError:
        raise SystemExit("本地检索成功，但未能连接到模型服务。请检查网络或代理。") from None
    except APIStatusError as exc:
        raise SystemExit(
            f"本地检索成功，模型服务返回 HTTP {exc.status_code}。请检查密钥、余额和模型权限。"
        ) from None
    print(answer.content)


if __name__ == "__main__":
    main()
