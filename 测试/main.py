# main.py
from gradio_app import demo

if __name__ == "__main__":
    print("🚀 启动材料科学AI助手 - RAG系统")
    print("📚 支持PDF文档上传和智能问答")
    print("🌐 访问: http://localhost:7860")

    demo.launch(
        server_port=7860,
        share=False,
        show_error=True
    )
