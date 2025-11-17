# agent_system.py
# agent_system.py
# agent_system.py
from langchain_deepseek import ChatDeepSeek
import os
import re


class LiteratureAgentSystem:
    def __init__(self, rag_system):
        """
        初始化文献库Agent系统
        """
        self.rag_system = rag_system

        # 初始化DeepSeek
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            print("⚠️  警告: 未找到DEEPSEEK_API_KEY环境变量")

        try:
            self.llm = ChatDeepSeek(
                model="deepseek-reasoner",
                temperature=0.7,
                max_tokens=6000,
                timeout=180,
                max_retries=2,
                api_key=api_key,
            )
            print("✅ DeepSeek模型初始化成功")
        except Exception as e:
            print(f"❌ DeepSeek初始化失败: {e}")
            self.llm = None

        print("✅ 文献库Agent系统初始化完成")

    def remove_markdown(self, text):
        """移除Markdown格式 - 最安全版本"""
        if not text:
            return ""

        try:
            # 逐步移除各种Markdown标记
            clean_text = text

            # 移除代码块
            clean_text = re.sub(r'```.*?```', '', clean_text, flags=re.DOTALL)

            # 移除行内格式
            clean_text = re.sub(r'\*\*(.*?)\*\*', r'\1', clean_text)
            clean_text = re.sub(r'\*(.*?)\*', r'\1', clean_text)
            clean_text = re.sub(r'`(.*?)`', r'\1', clean_text)

            # 移除标题和列表标记
            clean_text = re.sub(r'#+\s*', '', clean_text)
            clean_text = re.sub(r'-\s*', '', clean_text)

            return clean_text.strip()

        except Exception as e:
            # 如果处理出错，返回原始文本
            print(f"Markdown清理出错，返回原始文本: {e}")
            return text.strip()
    def should_use_rag(self, question):
        """判断是否应该使用RAG"""
        if not question or not question.strip():
            return False

        question_lower = question.lower().strip()

        # 手动触发模式
        if question_lower.startswith("rag模式"):
            return True
        else:
            return False

    def create_literature_prompt(self, question, context=None):
        """创建文献库专用的提示词"""
        system_prompt = """你是一个专业的科学家，拥有丰富的文献阅读经验和总结拓展能力。请基于文献库内容回答科学研究相关问题。

**专业领域专长：**
- 大模型领域专家
- 大模型微调相关技术
- 模型底层原理
- 材料结构与性能关系
- 先进材料合成方法
- 材料表征技术
- 材料应用开发
- 研究趋势分析

**回答要求：**
1. 基于文献证据提供回答
2. 注明关键发现的文献来源
3. 对比不同文献的观点
4. 指出研究空白和未来方向
5. 提供实用的研究建议"""

        if context and "错误" not in context and "未找到" not in context:
            user_prompt = f"""基于以下文献库内容和你的专业知识回答问题：

文献库检索结果：
{context}

问题：{question}

请按照以下格式组织回答：
1. **主要发现**：总结文献中的关键发现
2. **文献证据**：引用相关文献支持观点
3. **深入研究**：对文中方法和数据做深入的讨论
4. **综合分析**：对比分析不同研究结果
5. **研究建议**：基于文献空白提出建议
6. **应用前景**：讨论实际应用潜力"""
        else:
            user_prompt = f"""问题：{question}

请基于你的专业知识，以科学家的风格提供详细回答，不知道就说不知道，不能生成未经确认的答案：
"""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

    def query(self, question):
        """查询文献库系统"""
        if self.llm is None:
            return "❌ 语言模型未正确初始化，请检查API密钥。"

        try:
            print(f"🔍 处理专业问题: {question}")

            # 专业问题默认使用文献检索
            use_rag = self.should_use_rag(question)
            context = None

            if use_rag:
                    # 删除开头的"RAG模式"5个字
                question = question[5:].strip()
                print("📚 检索文献库中相关研究...")
                context = self.rag_system.query_rag(question)
                print("📚 检索完成")
                if "错误" in context or "未初始化" in context:
                    print("⚠️ 文献检索失败，使用知识库回答")
                    use_rag = False
                else:
                    print(f"✅ 检索到 {len(context.split('【文献')) - 1} 篇相关文献")

            # 创建提示词（统一处理）
            if use_rag and context:
                messages = self.create_literature_prompt(question, context)
                print("🤖 基于文献生成专业回答...")
            else:
                print("✅ 使用通用知识库回答")
                messages = [
                    {"role": "system", "content": "你是一位日常ai助手"},
                    {"role": "user", "content": f"{question}"}
                ]

            print("回答生成中....")
            response = self.llm.invoke(messages)

            if hasattr(response, 'content'):
                clean_response = self.remove_markdown(response.content)
                print(f"✅ 回答生成完成")
                return clean_response
            else:
                return str(response)

        except Exception as e:
            error_msg = f"❌ 文献查询过程中出现错误: {str(e)}"
            print(error_msg)
            return error_msg

    def get_library_info(self):
        """获取文献库信息"""
        return self.rag_system.get_library_stats()