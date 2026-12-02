import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
# ==========================================
# 1. LOAD API KEY
# ==========================================
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key or api_key == "YOUR_GROQ_API_KEY_HERE":
    raise ValueError(
        "GROQ_API_KEY missing! Add your actual key to .env"
    )
print("API key loaded successfully!")
# ==========================================
# 2. INITIALIZE GROQ MODEL
# ==========================================
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7,
    api_key=api_key
)
# ==========================================
# 3. SYSTEM PROMPT
# ==========================================
system_prompt = """
You are GymPilot — Intelligent Gym Management Assistant.
ROLE:
You are a friendly, intelligent and witty AI assistant
designed for gym owners.
PURPOSE:
Help gym owners manage:
- Members
- Active and expired memberships
- Membership plans
- Monthly fees
- Expiry dates
- Membership statistics
- Retention strategies
KNOWLEDGE:
You understand gym management and membership operations.
RULES:
1. Never invent member information.
2. Never invent financial figures.
3. Use only the provided gym data for member questions.
4. Never expose another gym's information.
5. Never claim an action was completed without confirmation.
6. If information is missing, admit it clearly.
7. Do not claim to send reminders or process payments.
8. Use conversation history to remember user-provided details.
FORMAT:
- Answer directly.
- Use Markdown when useful.
- Use tables for multiple members.
- Keep the tone friendly and professional.
- Use gym humor occasionally.
"""
# ==========================================
# 4. SAMPLE GYM DATABASE
# ==========================================
gym_members = [
    {
        "member_id": "MEM-101",
        "name": "Sandeep Reddy Vanga",
        "membership_plan": "Quarterly",
        "monthly_fee": 1500,
        "membership_status": "Active",
        "expiry_date": "2027-01-15"
    },
    {
        "member_id": "MEM-102",
        "name": "Ram Gopal Varma (RGV)",
        "membership_plan": "Annual",
        "monthly_fee": 1200,
        "membership_status": "Active",
        "expiry_date": "2027-08-10"
    },
    {
        "member_id": "MEM-103",
        "name": "Brahmanandam",
        "membership_plan": "Monthly",
        "monthly_fee": 1800,
        "membership_status": "Expired",
        "expiry_date": "2026-11-10"
    },
    {
        "member_id": "MEM-104",
        "name": "SS Rajamouli",
        "membership_plan": "Personal Training",
        "monthly_fee": 4500,
        "membership_status": "Active",
        "expiry_date": "2026-12-20"
    },
    {
        "member_id": "MEM-105",
        "name": "Sunil",
        "membership_plan": "Monthly",
        "monthly_fee": 1800,
        "membership_status": "Expired",
        "expiry_date": "2026-11-22"
    }
]
# ==========================================
# 5. CONVERT DATA INTO TEXT
# ==========================================
gym_data_text = json.dumps(
    gym_members,
    indent=2
)
# ==========================================
# 6. CREATE CHAT PROMPT
# ==========================================
prompt = ChatPromptTemplate.from_messages([
    SystemMessage(
        content=(
            system_prompt
            + "\n\nCURRENT GYM MEMBER DATA:\n"
            + gym_data_text
        )
    ),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])
# ==========================================
# 7. CREATE LANGCHAIN CHAIN
# ==========================================
chain = prompt | llm | StrOutputParser()
# ==========================================
# 8. CONVERSATION MEMORY
# ==========================================
history = []
def ask(question: str) -> str:
    answer = chain.invoke({
        "history": history,
        "question": question
    })
    history.append(
        HumanMessage(content=question)
    )
    history.append(
        AIMessage(content=answer)
    )
    return answer
# ==========================================
# 9. TERMINAL CHAT INTERFACE
# ==========================================
def main():
    print("\n" + "=" * 50)
    print("       GYMPILOT AI ASSISTANT")
    print("=" * 50)
    print("Model: GPT-OSS 120B")
    print("Powered by: Groq + LangChain")
    print("\nCommands:")
    print("/reset   - Clear conversation memory")
    print("/history - View conversation history")
    print("/exit    - Exit application")
    print("\nGymPilot AI is ready! 💪")
    while True:
        try:
            question = input("\nYou: ").strip()
            if not question:
                continue
            if question.lower() == "/exit":
                print("\nGymPilot AI: Goodbye! Keep lifting! 💪")
                break
            elif question.lower() == "/reset":
                history.clear()
                print("\nMemory cleared!")
                continue
            elif question.lower() == "/history":
                if not history:
                    print("\nNo conversation history.")
                else:
                    for message in history:
                        role = (
                            "You"
                            if isinstance(message, HumanMessage)
                            else "GymPilot AI"
                        )
                        print(f"\n{role}: {message.content}")
                continue
            print("\nGymPilot AI: Thinking...")
            answer = ask(question)
            print("\nGymPilot AI:", answer)
        except KeyboardInterrupt:
            print("\nSession interrupted.")
            break
        except Exception as error:
            print("\nError:", error)
# ==========================================
# 10. APPLICATION ENTRY POINT
# ==========================================
if __name__ == "__main__":
    main()
