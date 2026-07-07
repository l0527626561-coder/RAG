import os
import json
import asyncio
import datetime
from typing import List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# LlamaIndex Core
from llama_index.core import (
    Settings, 
    VectorStoreIndex, 
    SimpleDirectoryReader, 
    StorageContext
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.workflow import Event, Workflow, step, StartEvent, StopEvent, Context
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.llms import ChatMessage

# Integrations
from llama_index.llms.cohere import Cohere
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone
import gradio as gr

class SourceInfo(BaseModel):
    file_name: str = Field(description="שם הקובץ שממנו נלקח המידע")
    tool: str = Field(description="הכלי שיצר את המסמך, למשל cursor, claude, gemini")

class Decision(BaseModel):
    id: str = Field(description="מזהה ייחודי להחלטה")
    title: str = Field(description="כותרת ההחלטה")
    summary: str = Field(description="תקציר ההחלטה (כולל הסיבה והערך המדויק)")
    source: SourceInfo
    observed_at: str = Field(description="תאריך ושעה בפורמט ISO")

class Rule(BaseModel):
    id: str = Field(description="מזהה ייחודי לכלל")
    rule: str = Field(description="הכלל עצמו (למשל הנחיות עיצוב, RTL)")
    scope: str = Field(description="היקף הכלל (למשל UI, Logic)")
    source: SourceInfo
    observed_at: str = Field(description="תאריך ושעה בפורמט ISO")

class WarningItem(BaseModel):
    id: str = Field(description="מזהה ייחודי לאזהרה")
    message: str = Field(description="תוכן האזהרה או הרגישות")
    severity: str = Field(description="high, medium, low")
    source: SourceInfo
    observed_at: str = Field(description="תאריך ושעה בפורמט ISO")

class ProjectKnowledge(BaseModel):
    decisions: List[Decision]
    rules: List[Rule]
    warnings: List[WarningItem]

def extract_knowledge(documents, llm, path):
    """
    מחלץ ידע מובנה ומטא-דאטה מהמסמכים ושומר לקובץ JSON.
    פועל רק אם הקובץ לא קיים כבר.
    """
    if os.path.exists(path):
        print(f"קובץ {path} כבר קיים, מדלג על החילוץ.")
        return

    print("✨ מחלץ ידע מובנה ומטא-דאטה מהמסמכים לראשונה...")
    
    # בניית הטקסט יחד עם שמות הקבצים כדי שהמודל ידע מאיפה כל דבר הגיע
    full_text = ""
    for doc in documents:
        file_name = doc.metadata.get('file_name', 'Unknown')
        full_text += f"\n\n--- מתוך הקובץ: {file_name} ---\n{doc.text}"
        
    full_text = full_text[:15000] 
    
    # תיקון אזהרת ה-Deprecation של Pydantic
    schema = ProjectKnowledge.model_json_schema()
    current_time = datetime.datetime.now().isoformat()
    
    # הפרומפט המנצח שלנו + דרישות המטא-דאטה
    prompt = (
        f"אתה 'סוכן חילוץ ידע' (Knowledge Extraction Agent) ברמת Senior. תפקידך לנתח מסמכי אפיון ולבנות מסד נתונים מבני.\n"
        f"חלץ החלטות עקרוניות, כללי עיצוב/לוגיקה (כמו צבעים ו-RTL), ואזהרות או רגישויות.\n\n"
        f"🚨 **כלל ברזל - מניעת אובדן מידע:**\n"
        f"כאשר אתה מתעד החלטה/כלל, עליך לשמור על התמונה המלאה. חובה עליך לכלול:\n"
        f"1. הערך המדויק (קוד צבע, הגדרת כיווניות וכו').\n"
        f"2. המשמעות והתיאור המילולי.\n"
        f"3. ההקשר או הסיבה להחלטה.\n\n"
        f"📌 **מטא-דאטה:**\n"
        f"- מלא את 'source.file_name' לפי שם הקובץ שמופיע בטקסט מעל הפסקה.\n"
        f"- עבור 'tool', נחש לפי שם הקובץ (gemini, copilot וכו').\n"
        f"- עבור 'observed_at' השתמש בזמן הנוכחי: {current_time}.\n\n"
        f"החזר פלט בפורמט JSON בלבד, התואם לסכמה הבאה:\n{json.dumps(schema)}\n\n"
        f"טקסט המסמכים:\n{full_text}"
    )
    
    messages = [ChatMessage(role="user", content=prompt)]
    
    try:
        response = llm.chat(messages)
        content = response.message.content.strip()
        
        if content.startswith("```"):
            content = content.strip("`").replace("json", "", 1).strip()
            
        output_dict = json.loads(content)
        output = ProjectKnowledge(**output_dict)
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output.model_dump(), f, indent=4, ensure_ascii=False)
        print(f"✅ הידע חולץ ונשמר ל-{path} (כולל מטא-דאטה עשיר לשלב ג'!)")
    except Exception as e:
        print(f"⚠️ שגיאה בתהליך החילוץ: {e}")

# ---(Workflow Events) ---
class RouteEvent(Event):
    query: str
    route: str

class ValidationEvent(Event):
    query: str
    nodes: List[NodeWithScore]
    source: str

class SynthesizeEvent(Event):
    query: str
    context_str: str

# --- 3. מחלקת ה-Workflow האג'נטי ---
class AgenticRAG(Workflow):
    def __init__(self, index, llm, structured_data_path, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.index = index
        self.llm = llm
        self.data_path = structured_data_path

    @step
    async def router(self, ctx: Context, ev: StartEvent) -> RouteEvent | StopEvent:
        query = ev.get("query")
        if not query: return StopEvent(result="נא להזין שאלה.")

        await ctx.store.set("original_query", query)
        
        # הפרומפט שודרג כדי לתמוך בשאלות זמן ורשימות (דרישות שלב ג')
        prompt = (
            f"סווג את השאלה הבאה לאחד משני נתיבים: 'structured' או 'semantic'.\n"
            f"- בחר 'structured' **רק** אם השאלה שואלת על כללי עיצוב/RTL, מבקשת רשימה מלאה של החלטות, שואלת על זמנים ('מה מעודכן?', 'מתי התקבלה ההחלטה?'), או שואלת על אזהרות ודברים רגישים.\n"
            f"- בחר 'semantic' אם השאלה שואלת על פונקציות ספציפיות, איך דברים עובדים מאחורי הקלעים, או זרימת אירועים (flow).\n\n"
            f"שאלה: '{query}'\n"
            f"תשובה (מילה אחת בלבד: structured או semantic):"
        )
        
        messages = [ChatMessage(role="user", content=prompt)]
        response = await self.llm.achat(messages)
        
        route = "structured" if "structured" in response.message.content.lower() else "semantic"
        
        await ctx.store.set("active_route", route)
        print(f"🔄 הראוטר בחר בנתיב: {route}")
        return RouteEvent(query=query, route=route)

   @step
    async def retrieval(self, ctx: Context, ev: RouteEvent) -> ValidationEvent:
        current_route = await ctx.store.get("active_route", default="semantic")
        
        if current_route == "semantic":
            retriever = self.index.as_retriever(similarity_top_k=6)
            nodes = await retriever.aretrieve(ev.query)
            source = "Pinecone (Semantic)"
        else:
            if os.path.exists(self.data_path):
                query_prompt = (
                    f"בהינתן השאלה הבאה של המשתמש: '{ev.query}'\n"
                    f"איזה סוג מידע מתוך מסד הנתונים נדרש כדי לענות עליה בצורה הטובה ביותר?\n"
                    f"בחר אך ורק מתוך האפשרויות הבאות (ניתן לבחור כמה, מופרדים בפסיק): decisions, rules, warnings, all\n"
                    f"תשובה (רק הקטגוריות):"
                )
                messages = [ChatMessage(role="user", content=query_prompt)]
                response = await self.llm.achat(messages)
                requested_keys = response.message.content.lower()
                
                print(f"🔍 ה-LLM יצר שאילתה לשליפת השדות: {requested_keys}")
                
                # 2. הרצת השאילתה על הנתונים המובנים (שליפת המידע הממוקד)
                with open(self.data_path, "r", encoding="utf-8") as f:
                    full_data = json.load(f)
                
                filtered_data = {}
                # עוברים על הקטגוריות ושולפים רק מה שה-LLM ביקש
                for key in ["decisions", "rules", "warnings"]:
                    if key in requested_keys or "all" in requested_keys:
                        filtered_data[key] = full_data.get(key, [])
                
                # מנגנון הגנה: אם ה-LLM החזיר תשובה לא תקינה, נביא הכל ליתר ביטחון
                if not filtered_data:
                    filtered_data = full_data
                
                # 3. הכנת המידע המסונן להמשך ה-Workflow
                content = json.dumps(filtered_data, ensure_ascii=False, indent=2)
                nodes = [NodeWithScore(node=TextNode(text=content), score=1.0)]
                source = "Knowledge Base (Filtered JSON)"
            else:
                nodes = []
                source = "Missing"
        
        return ValidationEvent(query=ev.query, nodes=nodes, source=source)
    @step
    async def validator(self, ctx: Context, ev: ValidationEvent) -> SynthesizeEvent | StopEvent:
        if not ev.nodes:
            return StopEvent(result="לא נמצא מידע רלוונטי.")
        
        score = ev.nodes[0].score if ev.nodes[0].score is not None else 1.0
        
        if score < 0.35 and ev.source != "Knowledge Base (JSON)":
            return StopEvent(result=f"ביטחון נמוך מדי ({score:.2f}). השאלה כנראה לא קשורה לפרויקט.")
        
        await ctx.store.set("confidence_score", score)
        
        context_text = "\n\n".join([n.get_content() for n in ev.nodes])
        return SynthesizeEvent(query=ev.query, context_str=context_text)

    @step
    async def synthesizer(self, ctx: Context, ev: SynthesizeEvent) -> StopEvent:
        route = await ctx.store.get("active_route", default="unknown")
        confidence = await ctx.store.get("confidence_score", default=1.0)
        
        prompt = (
            f"אתה עוזר AI מקצועי המנתח מסמכי אפיון. תפקידך לענות על השאלה בהתבסס **רק** על ההקשר המצורף מטה.\n"
            f"השתמש בהגיון בריא: חבר בין חלקי המידע בהקשר כדי לענות על השאלה, גם אם הניסוח אינו זהה מילה במילה.\n"
            f"אם לאחר עיון מעמיק בהקשר לא ניתן להסיק ממנו את התשובה כלל, ענה: 'המידע אינו קיים במסמכי הפרויקט שסופקו'.\n\n"
            f"מקור: {route}\n"
            f"הקשר מהמסמכים:\n{ev.context_str}\n\n"
            f"שאלה: {ev.query}"
        )    
                
        messages = [ChatMessage(role="user", content=prompt)]
        response = await self.llm.achat(messages)
        
        footer = f"\n\n--- 🛡️ מקור: {route} | רמת ביטחון: {confidence:.2%}"
        return StopEvent(result=str(response.message.content) + footer)

# --- 5. הפונקציה המרכזית (Main) ---
def main():
    load_dotenv()
    
    cohere_key = os.getenv("COHERE_API_KEY")
    llm = Cohere(api_key=cohere_key, model="command-a-03-2025")
    embed_model = CohereEmbedding(api_key=cohere_key, model_name="embed-multilingual-v3.0")
    
    Settings.llm = llm
    Settings.embed_model = embed_model

    DUMMY_PROJECT_PATH = "./agentic_docs" 
    DATA_PATH = "project_knowledge.json"

    try:
        documents = SimpleDirectoryReader(input_dir=DUMMY_PROJECT_PATH, recursive=True, required_exts=[".md"]).load_data()
        print(f"✅ נטענו {len(documents)} מסמכים.")
    except Exception as e:
        print(f"❌ שגיאה בטעינת קבצים: {e}")
        return

    print("🌲 מתחבר ל-Pinecone...")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    
    pinecone_index = pc.Index("rag-project-index")
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index_stats = pinecone_index.describe_index_stats()

    if index_stats.get('total_vector_count', 0) > 0:
        print("📥 האינדקס כבר קיים ב-Pinecone, טוען אותו (מדלג על חיתוך)...")
        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    else:
        print("📤 האינדקס ריק! מתחיל תהליך חיתוך והעלאה למסד הנתונים...")
        parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
        nodes = parser.get_nodes_from_documents(documents)
        
        index = VectorStoreIndex(
            nodes, 
            storage_context=storage_context
        )
        print("✅ המסמכים נחתכו והועלו ל-Pinecone בהצלחה.")

    # הפעלת חילוץ המידע המובנה (JSON)
    extract_knowledge(documents, llm, DATA_PATH)

    # הקמת ה-Workflow
    flow = AgenticRAG(index=index, llm=llm, structured_data_path=DATA_PATH, timeout=60)
    # התיקון: מעבירים את המשתנה 'flow' לפונקציית הציור במקום את שם המחלקה
    from llama_index.utils.workflow import draw_all_possible_flows
    draw_all_possible_flows(flow, filename="my_workflow_architecture.html")
    print("✅ תרשים הזרימה של המערכת נוצר ונשמר כ-my_workflow_architecture.html")
    # פונקציית Gradio
    async def chat_fn(message, history):
        try:
            result = await flow.run(query=message)
            return str(result)
        except Exception as e:
            return f"אופס, קרתה שגיאה ב-Workflow: {e}"

    # 1. יצירת Theme


    custom_theme = gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Heebo"), "Arial", "sans-serif"]
    ).set(
        body_background_fill="#F4F7F6", # צבע הרקע הראשי מהאפיון שלך
        button_primary_background_fill="#4A90E2", # כחול קלאסי לכפתורים
        button_primary_background_fill_hover="#357ABD",
        button_primary_text_color="white",
        block_radius="16px",
        input_background_fill="white",
    )

    # 2. הזרקת CSS מתקדם לשדרוג תיבת הטקסט, כפתורים ובועות הצ'אט
    custom_css = """
    /* הגדרת RTL גלובלית וסידור הממשק */
    .gradio-container {
        direction: rtl !important;
        text-align: right !important;
        font-family: 'Heebo', sans-serif;
    }
    
    /* שיפור דרמטי לתיבת הקלט (Input) */
    textarea {
        border-radius: 16px !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05) !important;
        border: 1px solid #E5E7EB !important;
        padding: 16px !important;
        font-size: 16px !important;
        transition: all 0.3s ease !important;
    }
    
    /* אפקט כשהמשתמש לוחץ על התיבה */
    textarea:focus {
        border-color: #4A90E2 !important;
        box-shadow: 0 4px 12px rgba(74, 144, 226, 0.2) !important;
        outline: none !important;
    }
    
    /* עיצוב בועת הצ'אט של המשתמש (User) */
    .message.user {
        background: linear-gradient(135deg, #4A90E2, #357ABD) !important;
        color: white !important;
        border-radius: 16px 16px 0 16px !important;
        box-shadow: 0 4px 10px rgba(74, 144, 226, 0.3) !important;
        border: none !important;
    }
    
    /* עיצוב בועת הצ'אט של ה-AI (Bot) */
    .message.bot {
        background-color: white !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 16px 16px 16px 0 !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05) !important;
    }
    
    /* עיצוב כפתורי הדוגמאות (Examples) */
    .gallery-item {
        border-radius: 12px !important;
        transition: transform 0.2s ease !important;
    }
    .gallery-item:hover {
        transform: translateY(-2px) !important;
        border-color: #4A90E2 !important;
    }
    """

    print("🚀 המערכת מוכנה! מעלה ממשק צ'אט מעוצב...")
    
    # 3. החלת העיצוב על בלוק ה-Gradio
    with gr.Blocks(theme=custom_theme, css=custom_css) as demo:
        gr.Markdown("<h1 style='text-align: center; color: #2C3E50;'>🎯 Agentic RAG System</h1>")
        gr.Markdown("<p style='text-align: center; font-size: 16px;'>המערכת המלאה הכוללת: חיפוש סמנטי, תשאול מובנה, וניתוב אג'נטי חכם.</p>")
        
        gr.ChatInterface(
            fn=chat_fn, 
            examples=[
                "אילו החלטות עיצוב התקבלו בפרויקט ומתי?",
                "מה קורה מאחורי הקלעים כשאני לוחץ על כפתור 'הוסף משימה'?",
                "האם יש הנחיות מיוחדות לגבי כיוון הטקסט והממשק?"
            ],
            textbox=gr.Textbox(placeholder="שאל אותי על אפיון המערכת... ✍️", container=False, scale=7)
        )
    
    demo.launch(share=False)

if __name__ == "__main__":
    main()