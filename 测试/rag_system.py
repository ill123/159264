from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os
import glob
from typing import List, Dict
import shutil


class LiteratureRAGSystem:
    def __init__(self, library_path="literature_library", vectorstore_path="vectorstore"):
        self.library_path = library_path
        self.vectorstore_path = vectorstore_path
        self.vectorstore = None
        self.retriever = None
        self.document_stats = {}
        self.setup_directories()
        self.setup_rag()

    def setup_directories(self):
        """创建必要的目录结构"""
        directories = [
            self.library_path,
            os.path.join(self.library_path, "pdfs"),
            os.path.join(self.library_path, "docs"),
            os.path.join(self.library_path, "texts"),
            self.vectorstore_path
        ]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)

    def scan_literature_library(self) -> Dict[str, List[str]]:
        """扫描文献库，返回文件统计"""
        file_types = {
            'pdfs': '*.pdf',
            'docs': '*.docx',
            'texts': '*.txt'
        }

        file_stats = {
            'total_files': 0,
            'by_type': {},
            'file_list': []
        }

        for file_type, pattern in file_types.items():
            folder_path = os.path.join(self.library_path, file_type)
            files = glob.glob(os.path.join(folder_path, pattern))
            file_stats['by_type'][file_type] = len(files)
            file_stats['total_files'] += len(files)
            file_stats['file_list'].extend(files)

        return file_stats

    def load_document(self, file_path: str):
        """根据文件类型加载单个文档"""
        file_ext = os.path.splitext(file_path)[1].lower()

        try:
            if file_ext == '.pdf':
                loader = PyPDFLoader(file_path)
            elif file_ext == '.docx':
                loader = UnstructuredWordDocumentLoader(file_path)
            elif file_ext == '.txt':
                loader = TextLoader(file_path, encoding='utf-8')
            else:
                print(f"⚠️  不支持的文件格式: {file_ext}")
                return []

            documents = loader.load()
            # 添加元数据
            for doc in documents:
                doc.metadata['source_file'] = os.path.basename(file_path)
                doc.metadata['file_type'] = file_ext[1:]  # 去掉点号

            print(f"✅ 成功加载: {os.path.basename(file_path)} - {len(documents)} 页/段")
            return documents

        except Exception as e:
            print(f"❌ 加载失败 {file_path}: {str(e)}")
            return []

    def load_all_documents(self) -> List:
        """加载文献库中的所有文档"""
        print("📚 开始扫描文献库...")
        file_stats = self.scan_literature_library()

        if file_stats['total_files'] == 0:
            print("⚠️  文献库中没有找到文档")
            return []

        print(f"📊 文献库统计:")
        for file_type, count in file_stats['by_type'].items():
            print(f"   {file_type}: {count} 个文件")

        all_documents = []
        for file_path in file_stats['file_list']:
            documents = self.load_document(file_path)
            all_documents.extend(documents)

        print(f"✅ 总共加载 {len(all_documents)} 个文档片段")
        return all_documents

    def get_bert_model_path(self):
        """获取BERT模型路径 - 根据您的实际文件位置"""
        # 您的模型在 C:\python\测试\bert
        model_paths = [
            r"C:\python\测试\bert",  # 原始路径
            "./bert",  # 相对路径
            "C:/python/测试/bert",  # 正斜杠路径
        ]

        for path in model_paths:
            if os.path.exists(path):
                # 验证关键文件是否存在
                required_files = ['config.json', 'pytorch_model.bin']
                if all(os.path.exists(os.path.join(path, f)) for f in required_files):
                    print(f"✅ 找到BERT模型: {path}")
                    return path

        print("❌ 未找到BERT模型文件")
        return None

    def setup_rag(self, force_rebuild=False):
        """设置RAG系统"""
        print("🔄 初始化RAG系统...")

        if not force_rebuild and self.load_vectorstore():
            print("✅ 使用现有的向量存储")
            return True

        documents = self.load_all_documents()
        if not documents:
            print("❌ 没有可用的文档")
            return False

        print("✂️  分割文本...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(documents)
        print(f"📝 文本分割完成，共 {len(splits)} 个文本块")

        print("🔢 创建向量存储...")

        # 设置离线模式
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['HF_HUB_OFFLINE'] = '1'

        # 使用正确的BERT模型路径
        model_path = self.get_bert_model_path()

        if model_path:
            print(f"🚀 使用本地BERT模型: {model_path}")
            embeddings = HuggingFaceEmbeddings(
                model_name=model_path,
                model_kwargs={
                    'device': 'cuda',
                    'trust_remote_code': True,
                    'local_files_only': True
                },
                encode_kwargs={
                    'batch_size': 16,
                   # 'show_progress_bar': True,
                    'normalize_embeddings': True
                }
            )
        else:
            print("⚠️ 使用备用嵌入模型")
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cuda'}
            )

        self.vectorstore = FAISS.from_documents(splits, embeddings)
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 10}
        )

        self.save_vectorstore()
        self.document_stats = self.scan_literature_library()
        self.document_stats['vector_chunks'] = len(splits)
        print("🎉 RAG系统初始化完成!")
        return True

    def save_vectorstore(self, path=None):
        """保存向量存储"""
        save_path = path or self.vectorstore_path
        if self.vectorstore:
            self.vectorstore.save_local(save_path)
            print(f"💾 向量存储已保存到: {save_path}")

    def load_vectorstore(self, path=None):
        """加载向量存储"""
        load_path = path or self.vectorstore_path
        index_path = os.path.join(load_path, "index.faiss")

        if os.path.exists(index_path):
            try:
                os.environ['TRANSFORMERS_OFFLINE'] = '1'

                model_path = self.get_bert_model_path()
                if model_path:
                    embeddings = HuggingFaceEmbeddings(
                        model_name=model_path,
                        model_kwargs={
                            'device': 'cuda',
                            'trust_remote_code': True,
                            'local_files_only': True
                        }
                    )
                else:
                    embeddings = HuggingFaceEmbeddings(
                        model_name="sentence-transformers/all-MiniLM-L6-v2",
                        model_kwargs={'device': 'cuda'}
                    )

                self.vectorstore = FAISS.load_local(
                    load_path,
                    embeddings,
                    allow_dangerous_deserialization=True
                )
                self.retriever = self.vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 5, "fetch_k": 10}
                )

                self.document_stats = self.scan_literature_library()
                self.document_stats['vector_chunks'] = self.vectorstore.index.ntotal
                print(f"📂 向量存储已加载")
                return True
            except Exception as e:
                print(f"❌ 加载向量存储失败: {e}")
                return False
        return False

    def query_rag(self, question: str) -> str:
        """查询RAG系统"""

        if not self.retriever:
            return "RAG系统未初始化"

        try:
            # 检索相关文档
            docs = self.retriever.invoke(question)

            if not docs:
                return "未找到相关文档"

            # 格式化上下文
            context_parts = []
            for i, doc in enumerate(docs):
                source = doc.metadata.get('source_file', '未知来源')
                content = doc.page_content.strip()
                context_parts.append(f"【文献 {i + 1}】来源: {source}\n内容: {content}")

            context = "\n\n".join(context_parts)
            return context

        except Exception as e:
            return f"检索过程中出现错误: {str(e)}"

    def get_library_stats(self) -> Dict:
        """获取文献库统计信息"""
        stats = self.scan_literature_library()
        if self.vectorstore:
            stats['vector_chunks'] = self.vectorstore.index.ntotal
        else:
            stats['vector_chunks'] = 0
        return stats

    def add_document(self, file_path: str) -> bool:
        """向文献库添加单个文档"""
        try:
            # 根据文件类型决定目标文件夹
            file_ext = os.path.splitext(file_path)[1].lower()
            if file_ext == '.pdf':
                target_dir = os.path.join(self.library_path, "pdfs")
            elif file_ext == '.docx':
                target_dir = os.path.join(self.library_path, "docs")
            elif file_ext == '.txt':
                target_dir = os.path.join(self.library_path, "texts")
            else:
                print(f"❌ 不支持的文件格式: {file_ext}")
                return False

            # 复制文件到文献库
            filename = os.path.basename(file_path)
            target_path = os.path.join(target_dir, filename)

            # 使用shutil复制文件，更可靠
            shutil.copy2(file_path, target_path)

            print(f"✅ 文档已添加到文献库: {filename}")

            # 重新构建向量存储
            self.setup_rag(force_rebuild=True)

            return True

        except Exception as e:
            print(f"❌ 添加文档失败: {str(e)}")
            return False

    def clear_vectorstore(self):
        """清空向量存储"""
        try:
            if os.path.exists(self.vectorstore_path):
                shutil.rmtree(self.vectorstore_path)
                print("🗑️  向量存储已清空")
            self.vectorstore = None
            self.retriever = None
        except Exception as e:
            print(f"❌ 清空向量存储失败: {e}")


# 使用示例
if __name__ == "__main__":
    # 初始化RAG系统
    rag_system = LiteratureRAGSystem()


    # 获取统计信息
    stats = rag_system.get_library_stats()
    print(f"文献库统计: {stats}")