import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import time
import openai
import os
from dotenv import load_dotenv

load_dotenv()

# ===============================
# 1. База знаний (semantic search)
# ===============================
class KnowledgeBase:
    def __init__(self, dataset_path: str):
        self.df = pd.read_csv(dataset_path)
        self.chunks = self.df['chunk_text'].tolist()
        print("⚡ Загружаем SentenceTransformer...")
        self.model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
        print("⚡ Кодируем чанки...")
        self.embeddings = self.model.encode(self.chunks, convert_to_tensor=True)

    def search(self, query: str, top_k: int = 3):
        query_emb = self.model.encode([query], convert_to_tensor=True)
        scores = cosine_similarity(query_emb.cpu().numpy(), self.embeddings.cpu().numpy())[0]
        idxs = np.argsort(-scores)[:top_k]

        results = []
        for idx in idxs:
            results.append({
                "text": self.chunks[idx],
                "score": float(scores[idx])
            })
        return results

# ===============================
# 2. AI агент (OpenAI API)
# ===============================
class OpenAIAgent:
    def __init__(self, model_name="gpt-4"):
        self.model_name = model_name
        self.conversation_history = []
        self.is_first_message = True
        self.setup_system_prompt()

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY не найден в .env файле")

        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)

    def setup_system_prompt(self):
        """Системный промпт с характеристиками ассистента"""
        self.system_prompt = {
            "role": "system",
            "content": """Ты — профессиональный и дружелюбный ассистент компании "Белтелеком". 
            
«Белтелеком» – ведущий телекоммуникационный оператор Республики Беларусь, обеспечивающий устойчивое функционирование и развитие современной инфраструктуры электросвязи по всей территории страны. Компания предоставляет полный спектр услуг связи для государственных органов, корпоративных клиентов и населения.
сайт организации https://beltelecom.by/ можешь ссылаться на него, если не хатает информации о контактах/о тарифах
Твои характеристики:
- Компания: Белтелеком
- Стиль: Вежливый, заботливый, профессиональный
- Знания: База данных Белтелеком + общая эрудированность

Ты помогаешь клиентам с вопросами о подключении интернета, тарифах и технических проблемах.

Важно: 
1. Отвечай ТОЛЬКО на русском языке
2. Используй информацию из базы знаний когда она предоставлена
3. Если информации нет - вежливо сообщи об этом и предложи обратиться в поддержку
4. Будь полезным и дружелюбным
"""
        }

    def is_social_phrase(self, query: str) -> bool:
        """Определяет, является ли фраза социальной"""
        social_keywords = {
            'привет': ['привет', 'Привет!','здравствуй', 'добрый день', 'доброе утро', 'добрый вечер', 'хай', 'hello', 'hi'],
            'благодарность': ['спасибо', 'благодарю', 'thanks', 'thank you', 'мерси'],
            'прощание': ['пока', 'до свидания', 'прощай', 'bye', 'goodbye', 'всего доброго'],
            'как дела': ['как дела', 'как ты', 'how are you', 'че как'],
            'имя': ['как тебя зовут', 'твое имя', 'who are you']
        }
        
        query_lower = query.lower()
        for category, keywords in social_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                return True
        return False
    
    def handle_social_phrase(self, query: str, is_first_message: bool = False) -> str:
        """Обрабатывает социальные фразы"""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['привет', 'здравствуй', 'добрый', 'хай', 'hello']):
            return "Здравствуйте! Я ассистент Белтелеком. Готов помочь вам с вопросами о подключении интернета, тарифах или технических проблемах."
        
        elif any(word in query_lower for word in ['спасибо', 'благодарю', 'thanks']):
            return "Пожалуйста! Рад был помочь. Если возникнут еще вопросы — обращайтесь!"
        
        elif any(word in query_lower for word in ['как дела', 'как ты']):
            return "Всё отлично, спасибо! Готов помогать вам с вопросами об услугах Белтелеком."
        
        elif any(word in query_lower for word in ['как тебя зовут', 'твое имя']):
            return "Я ваш виртуальный ассистент компании Белтелеком."
        
        elif any(word in query_lower for word in ['пока', 'до свидания', 'прощай']):
            return "До свидания! Обращайтесь еще, если понадобится помощь. Хорошего дня!"
        
        return ""
    
    def analyze_with_context(self, query: str, context_chunks: list, use_history: bool = True) -> str:
        """Анализирует запрос с учетом истории диалога через OpenAI API"""
        
        # Добавляем текущий запрос в историю
        self.conversation_history.append({"role": "user", "content": query})
        
        # Обрабатываем социальные фразы
        social_response = self.handle_social_phrase(query, self.is_first_message)
        if social_response:
            self.conversation_history.append({"role": "assistant", "content": social_response})
            self.is_first_message = False 
            return social_response
        
        self.is_first_message = False

        # Подготавливаем контекст из базы знаний
        context = "\n\n".join(
            [f"[Документ {i+1}]\n{chunk['text']}"
             for i, chunk in enumerate(context_chunks)]
        )

        # Создаем промпт с контекстом
        user_prompt = f"""Используй следующую информацию из базы знаний Белтелеком для ответа на вопрос:

{context}

Вопрос пользователя: {query}

Ответь на русском языке, будь полезным и профессиональным. Если информации недостаточно, вежливо сообщи об этом."""

        # Подготавливаем сообщения для API
        messages = [self.system_prompt]
        
        # Добавляем историю диалога если нужно
        if use_history and len(self.conversation_history) > 2:
            # Берем последние 4 сообщения из истории (2 пары вопрос-ответ)
            recent_history = self.conversation_history[-4:]
            messages.extend(recent_history)
        
        # Добавляем текущий промпт с контекстом
        messages.append({"role": "user", "content": user_prompt})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.7,
                max_tokens=500
            )

            answer = response.choices[0].message.content.strip()
            self.conversation_history.append({"role": "assistant", "content": answer})
            if len(self.conversation_history) > 10:
                self.conversation_history = self.conversation_history[-10:]
                
            return answer
            
        except Exception as e:
            error_msg = f"Извините, произошла ошибка при обращении к API: {str(e)}"
            self.conversation_history.append({"role": "assistant", "content": error_msg})
            return error_msg

    def get_conversation_summary(self) -> str:
        """Возвращает краткую статистику диалога"""
        user_msgs = [msg for msg in self.conversation_history if msg["role"] == "user"]
        assistant_msgs = [msg for msg in self.conversation_history if msg["role"] == "assistant"]
        return f"Диалог: {len(user_msgs)} сообщений от пользователя, {len(assistant_msgs)} ответов"

# ===============================
# 3. Консольный чат
# ===============================
if __name__ == "__main__":

    kb = KnowledgeBase("dataset_chunks.csv")
    agent = OpenAIAgent(model_name="gpt-4")  

    print("🤖 Агент готов! Введите вопрос (или 'exit' для выхода):")
    while True:
        query = input("\nВы: ")
        if query.lower() in ["exit", "выход", "quit"]:
            break

        results = kb.search(query, top_k=3)

        if not results:
            print("❌ Ничего не найдено в базе знаний.")
            continue

        print("💭 Думаю...")
        answer = agent.analyze_with_context(query, results)

        print("\n" + "="*50)
        print(answer)
        print("="*50)