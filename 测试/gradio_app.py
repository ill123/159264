# gradio_app.py
# gradio_app.py
# gradio_app.py
from rag_system import LiteratureRAGSystem
from agent_system import LiteratureAgentSystem
import gradio as gr
import os
import glob
from typing import List, Dict, Tuple

# 全局变量
rag_system = None
agent_system = None
conversation_memory = {}

custom_css = """
:root {
    --primary-color: #2e7d32;
    --secondary-color: #558b2f;
    --accent-color: #7cb342;
    --background-color: #f8f9fa;
    --card-color: #ffffff;
    --text-primary: #2e3a59;
    --text-secondary: #6b7280;
}

body {
    background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
}

.gr-container {
    max-width: 1400px !important;
    margin: 0 auto;
}

.gr-box {
    border-radius: 16px !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08) !important;
    border: 1px solid #e0e0e0 !important;
}

.gr-chatbot {
    min-height: 800px !important;
    height: auto !important;
    background: var(--card-color) !important;
    border-radius: 16px !important;
    padding: 20px !important;
}

.gr-chatbot .wrap {
    min-height: 800px !important;
    height: auto !important;
}

.gr-chatbot .message {
    border-radius: 16px !important;
    margin: 12px 0 !important;
    padding: 16px 20px !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06) !important;
}

.gr-chatbot .message-user {
    background: linear-gradient(135deg, var(--primary-color) 0%, var(--secondary-color) 100%) !important;
    color: white !important;
    margin-left: 80px !important;
}

.gr-chatbot .message-bot {
    background: #f8f9fa !important;
    border: 1px solid #e9ecef !important;
    margin-right: 80px !important;
    color: var(--text-primary) !important;
}

.gr-button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
}

.gr-button-primary {
    background: linear-gradient(135deg, var(--primary-color) 0%, var(--secondary-color) 100%) !important;
    border: none !important;
}

.gr-button-primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(46, 125, 50, 0.3) !important;
}

.gr-button-secondary {
    background: white !important;
    border: 2px solid var(--primary-color) !important;
    color: var(--primary-color) !important;
}

.gr-tabs {
    border-radius: 16px !important;
}

.gr-tab {
    border-radius: 12px 12px 0 0 !important;
    font-weight: 600 !important;
}

.markdown-container {
    background: var(--card-color);
    border-radius: 16px;
    padding: 24px;
    margin: 16px 0;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    border: 1px solid #e0e0e0;
}

.stats-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-radius: 16px;
    padding: 20px;
    margin: 12px 0;
}

.feature-card {
    background: #2e7d32;
    border-radius: 12px;
    padding: 16px;
    margin: 8px 0;
    border-left: 4px solid var(--accent-color);
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}

.upload-area {
    border: 2px dashed var(--accent-color) !important;
    border-radius: 12px !important;
    background: rgba(124, 179, 66, 0.05) !important;
    padding: 20px !important;
    text-align: center !important;
}
"""


class ConversationMemory:
    """对话记忆管理类"""

    def __init__(self, max_history_length: int = 10):
        self.max_history_length = max_history_length
        self.conversations = {}

    def get_conversation_history(self, session_id: str) -> List[Dict]:
        """获取指定会话的历史记录"""
        return self.conversations.get(session_id, [])

    def add_message(self, session_id: str, role: str, content: str):
        """添加消息到会话历史"""
        if session_id not in self.conversations:
            self.conversations[session_id] = []

        self.conversations[session_id].append({"role": role, "content": content})

        # 保持历史记录长度不超过最大值
        if len(self.conversations[session_id]) > self.max_history_length:
            self.conversations[session_id] = self.conversations[session_id][-self.max_history_length:]

    def get_context_summary(self, session_id: str) -> str:
        """生成对话上下文摘要"""
        history = self.get_conversation_history(session_id)
        if not history:
            return ""

        # 只取最近几条消息作为上下文
        recent_history = history[-4:]  # 最近4条消息
        context = "对话上下文：\n"
        for msg in recent_history:
            role = "用户" if msg["role"] == "user" else "助手"
            context += f"{role}: {msg['content']}\n"

        return context

    def clear_history(self, session_id: str):
        """清空指定会话的历史记录"""
        if session_id in self.conversations:
            self.conversations[session_id] = []


# 初始化对话记忆系统
memory_system = ConversationMemory(max_history_length=12)


def initialize_literature_system():
    """初始化文献库系统"""
    global rag_system, agent_system

    try:
        # 初始化RAG系统
        rag_system = LiteratureRAGSystem(
            library_path="literature_library",
            vectorstore_path="vectorstore"
        )

        # 设置RAG系统
        success = rag_system.setup_rag()
        if not success:
            return "❌ 文献库系统初始化失败，请检查文献文件"

        # 初始化Agent系统
        agent_system = LiteratureAgentSystem(rag_system)

        # 获取文献库统计
        stats = rag_system.get_library_stats()
        stats_text = f"""🎉 **文献库系统初始化成功！**

📊 **文献库统计信息：**
• **总文献数量**: {stats['total_files']} 篇
• **PDF文档**: {stats['by_type']['pdfs']} 个
• **Word文档**: {stats['by_type']['docs']} 个  
• **文本文件**: {stats['by_type']['texts']} 个
• **知识单元**: {stats['vector_chunks']} 个

🤖 **AI助手已就绪**，现在可以进行专业学术对话！"""

        return stats_text

    except Exception as e:
        return f"❌ 系统初始化失败: {str(e)}"


def chat_function(message, history, session_id: str = "default"):
    """处理专业对话（带记忆功能）"""
    global agent_system

    if agent_system is None:
        return "⚠️ 系统未初始化，请先点击'初始化系统'按钮。"

    print(f"👤 用户提问: {message}")

    # 添加上下文记忆
    context = memory_system.get_context_summary(session_id)

    try:
        # 如果有对话上下文，将其与当前问题结合
        if context:
            enhanced_query = f"{context}\n\n当前问题：{message}"
        else:
            enhanced_query = message

        response = agent_system.query(enhanced_query)

        # 保存对话到记忆
        memory_system.add_message(session_id, "user", message)
        memory_system.add_message(session_id, "assistant", response)

        print(f"🤖 AI回复: {response[:100]}...")
        return response

    except Exception as e:
        error_msg = f"抱歉，处理您的请求时发生了错误：{str(e)}"
        print(f"❌ 错误: {error_msg}")
        return error_msg


def clear_conversation(session_id: str = "default"):
    """清空对话记忆"""
    memory_system.clear_history(session_id)
    return "🗑️ 对话历史已清空，开始新的对话..."


def upload_to_library(file):
    """上传文件到文献库"""
    global rag_system

    if file is None:
        return "请选择要上传的文件"

    if rag_system is None:
        return "请先初始化系统"

    try:
        success = rag_system.add_document(file.name)
        if success:
            # 获取更新后的统计
            stats = rag_system.get_library_stats()
            return f"✅ **文件上传成功！**\n\n📚 当前文献库共有 **{stats['total_files']}** 篇文献"
        else:
            return "❌ 文件上传失败，请检查文件格式"

    except Exception as e:
        return f"❌ 上传失败: {str(e)}"


def get_library_status():
    """获取文献库状态"""
    global rag_system
    if rag_system is None:
        return "系统未初始化"

    stats = rag_system.get_library_stats()
    return f"""📊 **文献库实时状态**

• **总文献数**: {stats['total_files']} 篇
• **PDF文件**: {stats['by_type']['pdfs']} 个
• **Word文档**: {stats['by_type']['docs']} 个
• **文本文件**: {stats['by_type']['texts']} 个
• **知识单元**: {stats['vector_chunks']} 个

💡 系统运行正常，可随时进行学术问答。"""


# 创建专业界面
with gr.Blocks(
        title="材料科学文献库AI助手",
        theme=gr.themes.Soft(primary_hue="green"),
        css=custom_css
) as demo:
    # 页面标题和介绍
    gr.Markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h1 style="color: #2e7d32; margin-bottom: 10px;">🧪 材料科学文献库AI助手</h1>
        <p style="color: #6b7280; font-size: 18px; max-width: 800px; margin: 0 auto;">
            <strong>基于专业文献库的智能研究助手</strong><br>
            帮助您快速获取科学研究信息，支持多轮对话记忆
        </p>
    </div>
    """)

    # 会话ID（用于多用户支持）
    session_id = gr.State(value="default")

    with gr.Row(equal_height=False):
        # 左侧边栏 - 文献库管理
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("""
            <div class="markdown-container">
                <h2 style="color: #2e7d32; margin-bottom: 20px;">📚 文献库管理</h2>
            """)

            with gr.Group():
                init_btn = gr.Button(
                    "🚀 初始化文献库系统",
                    variant="primary",
                    size="lg",
                    scale=1
                )
                with gr.Row():
                    status_btn = gr.Button(
                        "📊 更新状态",
                        variant="secondary",
                        scale=1
                    )
                    clear_btn = gr.Button(
                        "🗑️ 清空对话",
                        variant="secondary",
                        scale=1
                    )

            status_display = gr.Markdown(
                label="系统状态",
                value="**系统状态**: 等待初始化...\n\n请点击上方按钮初始化文献库系统。"
            )

            gr.Markdown("""
            ### 📤 添加文献到库中
            """)

            upload_btn = gr.UploadButton(
                "📎 上传PDF/Word/Text文件",
                file_types=[".pdf", ".docx", ".txt"],
                file_count="single",
                scale=1
            )

            gr.Markdown("""
            ### 💡 研究助手功能
            <div class="feature-card">
                <strong>• 文献综述</strong><br>快速了解研究现状和发展趋势
            </div>
            <div class="feature-card">
                <strong>• 方法比较</strong><br>对比不同实验方法和工艺
            </div>
            <div class="feature-card">
                <strong>• 数据分析</strong><br>深度解读研究结果和发现
            </div>
            <div class="feature-card">
                <strong>• 趋势预测</strong><br>把握未来研究方向
            </div>
            <div class="feature-card">
                <strong>• 知识发现</strong><br>挖掘文献深层关联
            </div>
            """)

        # 右侧主区域 - 聊天界面
        with gr.Column(scale=2):
            gr.Markdown("""
            <div class="markdown-container">
                <h2 style="color: #2e7d32;">💬 专业研究对话</h2>
                <p style="color: #6b7280;">输入材料科学相关问题，AI将基于文献库内容提供专业回答，并记住对话上下文</p>
            </div>
            """)

            chatbot = gr.ChatInterface(
                fn=lambda message, history: chat_function(message, history, session_id.value),
                title="",
                description="",
                examples=[

                    "请总结一下我们刚才讨论的内容"
                ],
                cache_examples=False
            )

    # 事件处理
    init_btn.click(
        fn=initialize_literature_system,
        outputs=[status_display]
    )

    status_btn.click(
        fn=get_library_status,
        outputs=[status_display]
    )

    upload_btn.upload(
        fn=upload_to_library,
        inputs=[upload_btn],
        outputs=[status_display]
    )

    clear_btn.click(
        fn=clear_conversation,
        inputs=[session_id],
        outputs=[chatbot.chatbot_state]
    )

if __name__ == "__main__":
    print("🚀 启动材料科学文献库AI助手...")
    print("📚 系统将自动扫描 literature_library/ 目录下的文献文件")
    print("💾 对话记忆功能已启用")
    print("🌐 访问: http://localhost:7860")

    # 检查文献库目录
    if os.path.exists("literature_library"):
        print("✅ 发现文献库目录，可以立即使用")
    else:
        print("📁 创建文献库目录结构...")
        os.makedirs("literature_library/pdfs", exist_ok=True)
        os.makedirs("literature_library/docs", exist_ok=True)
        os.makedirs("literature_library/texts", exist_ok=True)
        print("💡 请将文献文件放入对应的文件夹中")

    demo.launch(
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True
    )