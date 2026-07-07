import os
from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex, get_response_synthesizer
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone
import gradio as gr

# 1. טעינת סביבה ומפתחות
load_dotenv()
cohere_key = os.getenv("COHERE_API_KEY")
pinecone_key = os.getenv("PINECONE_API_KEY")

embed_model = CohereEmbedding(api_key=cohere_key, model_name="embed-multilingual-v3.0")
llm = Cohere(api_key=cohere_key, model="command-a-03-2025")

Settings.embed_model = embed_model
Settings.llm = llm

# 3. התחברות למסד הנתונים הוקטורי (Pinecone)
print("מתחבר לאינדקס הקיים ב-Pinecone...")
pc = Pinecone(api_key=pinecone_key)
index_name = "rag-project-index"
pinecone_index = pc.Index(index_name)
vector_store = PineconeVectorStore(pinecone_index=pinecone_index)

# 4. טעינת האינדקס מהווקטורים בענן
index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

# 5. הגדרת כלי ה-RAG - שלבים מובנים
# שלב א': כלי האיתור (Retriever)
retriever = index.as_retriever(similarity_top_k=3)
# שלב ב': כלי עיבוד התשובה (Synthesizer)
synthesizer = get_response_synthesizer(response_mode="compact")
# שלב ג': כלי הסינון (Postprocessor)
processor = SimilarityPostprocessor(similarity_cutoff=0.5)
# 6. פונקציית צ'אט מופרדת שלבים
def chat_with_rag(message, history):
    try:
        print(f"\n--- תחילת תהליך עבור: '{message}' ---")
        
        # שלב 1: Retrieve - שולפים רק את המקטעים הרלוונטיים
        nodes = retriever.retrieve(message)
        print(f"נמצאו {len(nodes)} מקטעים פוטנציאליים.")
        
        # הדפסת המקטעים לצורכי מעקב (Debug)
        for i, node in enumerate(nodes):
            print(f"מקטע {i+1} (ציון התאמה: {node.score:.4f}):")
            # שימוש ב-get_text() לשליפת התוכן
            print(f"תוכן: {node.get_text()[:100]}...\n")
            
        if not nodes:
            return "המערכת לא מצאה מידע רלוונטי בקבצים שנסרקו."

       # שלב 2: Postprocessing - סינון מקטעים לא רלוונטיים
        nodes = processor.postprocess_nodes(nodes)
        
        # נוסיף בדיקה קטנה: אם אחרי הסינון לא נשארו מקטעים בכלל
        if not nodes:
            return "המערכת חיפשה, אבל המידע שנמצא לא מספיק קשור לשאלה שלך."

        # שלב 3: Synthesizing - שליחת השאלה והמקטעים ל-LLM לניסוח תשובה סופית
        print("שולח את המידע ל-LLM לניסוח תשובה...")
        response = synthesizer.synthesize(message, nodes=nodes)
        
        response_text = str(response).strip()
        if not response_text or "Empty Response" in response_text:
            return "ה-LLM קיבל את המידע מהמסמכים, אבל החליט שאין לו תשובה מספקת לשאלה."

        return response_text

    except Exception as e:
        print(f"שגיאה קריטית תפסה: {e}")
        return f"קרתה שגיאה בתהליך: {e}"

# 7. הרצת הממשק הגרפי
demo = gr.ChatInterface(
    fn=chat_with_rag, 
    title="RAG Agent - MVP 🛠️",
    description="מערכת תשאול מעל קבצי התיעוד של פרויקט הקידוד."
)

if __name__ == "__main__":
    demo.launch()