
import os
import json
import re
from datetime import datetime

from dotenv import load_dotenv
import streamlit as st

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.messages import ModelClientStreamingChunkEvent

from autogen_core.memory import (
    ListMemory,
    MemoryContent,
    MemoryMimeType
)

from autogen_ext.models.openai import OpenAIChatCompletionClient


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv(override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found. Please check your .env file."
    )

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATE_FILE = os.path.join(BASE_DIR, "state.json")
TEMP_STATE_FILE = os.path.join(BASE_DIR, "state_temp.json")

CHAT_HISTORY_FILE = os.path.join(BASE_DIR, "chat_history.json")
ACTION_TRACKER_FILE = os.path.join(BASE_DIR, "action_tracker.json")


# ==========================================
# JSON FILE HELPERS
# ==========================================

def load_json_file(file_path, default_value):

    if not os.path.exists(file_path):
        return default_value

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return default_value


def save_json_file(file_path, data):

    temp_file = file_path + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    os.replace(temp_file, file_path)


# ==========================================
# TEAM STATE MANAGEMENT
# ==========================================

def save_team_state(state):

    save_json_file(TEMP_STATE_FILE, state)
    os.replace(TEMP_STATE_FILE, STATE_FILE)


def load_team_state():

    return load_json_file(STATE_FILE, None)


# ==========================================
# CHAT HISTORY MANAGEMENT
# ==========================================

def load_chat_history():

    history = load_json_file(CHAT_HISTORY_FILE, [])

    if not isinstance(history, list):
        return []

    return history


def save_chat_history(messages):

    save_json_file(CHAT_HISTORY_FILE, messages)


# ==========================================
# ACTION TRACKER MANAGEMENT
# ==========================================

def load_action_tracker():

    default_tracker = {
        "suggested_actions": [],
        "confirmed_actions": []
    }

    tracker = load_json_file(
        ACTION_TRACKER_FILE,
        default_tracker
    )

    if not isinstance(tracker, dict):
        return default_tracker

    tracker.setdefault("suggested_actions", [])
    tracker.setdefault("confirmed_actions", [])

    return tracker


def save_action_tracker(tracker):

    save_json_file(ACTION_TRACKER_FILE, tracker)


# ==========================================
# ACTION TEXT NORMALIZATION
# ==========================================

STOP_WORDS = {
    "i", "a", "an", "the", "is", "it", "to", "and",
    "or", "of", "for", "on", "in", "my", "me", "you",
    "your", "please", "already", "have", "has", "had",
    "was", "were", "be", "been", "am", "do", "did",
    "does", "this", "that", "with", "by", "from",
    "can", "could", "would", "should", "will",
    "try", "tried", "trying", "check", "checking",
    "make", "sure", "whether", "if", "when"
}


def normalize_words(text):

    words = re.findall(r"[a-z]+", text.lower())

    normalized = []

    for word in words:

        if word.endswith("ing") and len(word) > 5:
            word = word[:-3]

        elif word.endswith("ed") and len(word) > 4:
            word = word[:-2]

        elif word.endswith("s") and len(word) > 4:
            word = word[:-1]

        if word not in STOP_WORDS:
            normalized.append(word)

    return set(normalized)


# ==========================================
# FIND POSSIBLE EMPLOYEE CONFIRMATIONS
# ==========================================

CONFIRMATION_PHRASES = [
    "i tried",
    "i have tried",
    "i already tried",
    "i did",
    "i have done",
    "i already did",
    "i completed",
    "i have completed",
    "i already completed",
    "i restarted",
    "i have restarted",
    "i already restarted",
    "i checked",
    "i have checked",
    "i already checked",
    "done",
    "completed",
    "it is done",
    "i enabled",
    "i have enabled",
    "i disabled",
    "i have disabled",
    "i submitted",
    "i have submitted",
    "i contacted"
]

NEGATIVE_CONFIRMATION_PHRASES = [
    "i have not",
    "i haven't",
    "i did not",
    "i didn't",
    "not yet",
    "unable to",
    "cannot",
    "can't",
    "couldn't",
    "have not tried",
    "haven't tried"
]


def is_explicit_confirmation(message):

    text = message.lower().strip()

    # Avoid treating negative statements as confirmations.

    for phrase in NEGATIVE_CONFIRMATION_PHRASES:

        if phrase in text:
            return False

    return any(
        phrase in text
        for phrase in CONFIRMATION_PHRASES
    )


# ==========================================
# EXTRACT ACTION SENTENCES FROM RESPONSES
# ==========================================

ACTION_VERBS = (
    "try", "restart", "reboot", "check", "enable",
    "disable", "open", "close", "select", "click",
    "connect", "disconnect", "forget", "remove",
    "update", "install", "uninstall", "submit",
    "contact", "verify", "clear", "reset", "submit",
    "visit", "download", "upload", "review", "confirm"
)


def extract_suggested_actions(response):

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        response
    )

    extracted = []

    for sentence in sentences:

        sentence = sentence.strip()

        if len(sentence) < 12:
            continue

        lower_sentence = sentence.lower()

        if any(
            verb in lower_sentence
            for verb in ACTION_VERBS
        ):

            extracted.append(sentence)

    return extracted


# ==========================================
# RECORD EMPLOYEE-CONFIRMED ACTIONS
# ==========================================

def update_confirmed_actions(employee_message, tracker):

    if not is_explicit_confirmation(employee_message):
        return

    employee_words = normalize_words(employee_message)

    if len(employee_words) < 2:
        return

    for action in tracker["suggested_actions"]:

        action_text = action["action"]

        action_words = normalize_words(action_text)

        if len(action_words) < 2:
            continue

        matching_words = employee_words.intersection(
            action_words
        )

        # Conservative matching:
        # Require at least two meaningful matching words.

        if len(matching_words) >= 2:

            already_recorded = any(
                item["action"].lower() == action_text.lower()
                for item in tracker["confirmed_actions"]
            )

            if not already_recorded:

                tracker["confirmed_actions"].append({
                    "action": action_text,
                    "confirmed_by_employee": True,
                    "confirmed_message": employee_message,
                    "confirmed_at": datetime.now().isoformat()
                })


# ==========================================
# RECORD NEW SUGGESTIONS
# ==========================================

def record_suggested_actions(response, agent_name, tracker):

    actions = extract_suggested_actions(response)

    for action in actions:

        already_recorded = any(
            item["action"].lower() == action.lower()
            for item in tracker["suggested_actions"]
        )

        if not already_recorded:

            tracker["suggested_actions"].append({
                "action": action,
                "agent": agent_name,
                "suggested_at": datetime.now().isoformat()
            })


# ==========================================
# BUILD ACTION TRACKING CONTEXT
# ==========================================

def build_action_context(tracker):

    suggested = tracker["suggested_actions"]
    confirmed = tracker["confirmed_actions"]

    suggested_text = "\n".join(
        f"- {item['action']} (Suggested by: {item['agent']})"
        for item in suggested
    )

    confirmed_text = "\n".join(
        f"- {item['action']} "
        f"(Employee explicitly confirmed: {item['confirmed_message']})"
        for item in confirmed
    )

    if not suggested_text:
        suggested_text = "No previous suggestions recorded."

    if not confirmed_text:
        confirmed_text = "No actions have been confirmed by the employee."

    return f"""
PREVIOUSLY SUGGESTED ACTIONS:
{suggested_text}

ACTIONS EXPLICITLY CONFIRMED BY THE EMPLOYEE:
{confirmed_text}

IMPORTANT ACTION TRACKING RULES:

1. A suggested action is NOT proof that the employee attempted it.

2. Only actions in the confirmed list may be treated as
   employee-confirmed attempts.

3. Never say that the employee completed or checked an action
   merely because an assistant suggested it.

4. If an action was suggested but not confirmed, ask the
   employee whether they tried it when relevant.

5. If the employee reports a failed attempt, do not repeat
   the same action.

6. If the confirmation is ambiguous, ask for clarification.

7. Do not invent an outcome for any troubleshooting action.
"""


# ==========================================
# COMMON SPECIALIST GUIDELINES
# ==========================================

COMMON_GUIDELINES = """
CONVERSATION MANAGEMENT RULES:

1. Read the complete conversation context supplied.

2. Maintain continuity with the existing issue.

3. Distinguish between suggested actions and employee-confirmed
   actions.

4. Never assume an employee performed an action just because
   an assistant previously recommended it.

5. Never claim an action succeeded unless the employee
   explicitly reports success.

6. Never repeat a previously suggested troubleshooting action.

7. Never recommend an action that the employee confirmed
   trying unsuccessfully.

8. If the result of a suggested action is unknown, ask about
   its outcome instead of assuming.

9. Recommend a genuinely different and relevant next step.

10. If no safe new action is available, recommend contacting
    the responsible department.

11. Never claim a ticket was created, a department contacted,
    or an issue escalated unless a connected system confirms it.

12. Never invent company policies, employee records,
    payment details, leave balances or procedures.

13. Ask one clear follow-up question when information is missing.

14. Be professional, concise and helpful.
"""


# ==========================================
# CREATE SPECIALIST AGENTS
# ==========================================

async def create_support_agents():

    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-mini",
        api_key=OPENAI_API_KEY
    )

    # IT MEMORY

    it_memory = ListMemory()

    await it_memory.add(
        MemoryContent(
            content=(
                "IT handles laptop, desktop, software, internet, "
                "Wi-Fi, email, VPN, passwords and login issues. "
                "Employees should contact the IT helpdesk for "
                "unresolved technical problems."
            ),
            mime_type=MemoryMimeType.TEXT
        )
    )

    # ADMIN MEMORY

    admin_memory = ListMemory()

    await admin_memory.add(
        MemoryContent(
            content=(
                "Admin handles employee ID cards, access cards, "
                "transport, facilities, stationery, meeting rooms "
                "and workplace maintenance."
            ),
            mime_type=MemoryMimeType.TEXT
        )
    )

    # HR MEMORY

    hr_memory = ListMemory()

    await hr_memory.add(
        MemoryContent(
            content=(
                "HR handles leave, attendance, holidays, benefits, "
                "onboarding, policies and employment documentation. "
                "Company-specific balances and policies must be "
                "verified with HR."
            ),
            mime_type=MemoryMimeType.TEXT
        )
    )

    # ACCOUNTS MEMORY

    accounts_memory = ListMemory()

    await accounts_memory.add(
        MemoryContent(
            content=(
                "Accounts handles salary, reimbursements, travel "
                "claims, invoices, tax documents and payment status. "
                "Financial records must be verified with Accounts."
            ),
            mime_type=MemoryMimeType.TEXT
        )
    )

    # IT AGENT

    it_agent = AssistantAgent(
        name="IT_Support_Agent",
        description=(
            "Handles laptop, desktop, software, Wi-Fi, internet, "
            "VPN, email, passwords and technical support."
        ),
        model_client=model_client,
        memory=[it_memory],
        model_client_stream=True,
        reflect_on_tool_use=True,
        system_message="""
You are the IT Support Specialist.

Responsibilities:
- Laptop and desktop troubleshooting.
- Office Wi-Fi and internet connectivity.
- Software and application issues.
- Email and VPN problems.
- Password and login support.

Understand the exact issue.
Use the action tracker carefully.
Never confuse a suggested action with a completed action.
Do not repeat earlier troubleshooting steps.
Refer unresolved issues to the IT helpdesk.

""" + COMMON_GUIDELINES
    )

    # ADMIN AGENT

    admin_agent = AssistantAgent(
        name="Admin_Support_Agent",
        description=(
            "Handles employee ID cards, office access cards, "
            "transport, facilities, stationery and meeting rooms."
        ),
        model_client=model_client,
        memory=[admin_memory],
        model_client_stream=True,
        reflect_on_tool_use=True,
        system_message="""
You are the Admin Support Specialist.

Responsibilities:
- Employee ID cards and replacements.
- Office access cards.
- Office transport.
- Workplace facilities and maintenance.
- Stationery and meeting rooms.

Provide clear administrative guidance.
Ask for missing information.
Avoid inventing internal procedures or timelines.

""" + COMMON_GUIDELINES
    )

    # HR AGENT

    hr_agent = AssistantAgent(
        name="HR_Support_Agent",
        description=(
            "Handles leave, attendance, holidays, benefits, "
            "onboarding and HR policies."
        ),
        model_client=model_client,
        memory=[hr_memory],
        model_client_stream=True,
        reflect_on_tool_use=True,
        system_message="""
You are the HR Support Specialist.

Responsibilities:
- Leave applications and balances.
- Attendance and timesheets.
- Holiday information.
- Employee benefits.
- Onboarding and HR policies.
- Employment documentation.

Explain general HR processes clearly.
Do not invent leave balances, policies or approval status.
Direct employees to HR for personal record verification.

""" + COMMON_GUIDELINES
    )

    # ACCOUNTS AGENT

    accounts_agent = AssistantAgent(
        name="Accounts_Support_Agent",
        description=(
            "Handles salary, reimbursements, travel claims, "
            "invoices, tax documents and payment status."
        ),
        model_client=model_client,
        memory=[accounts_memory],
        model_client_stream=True,
        reflect_on_tool_use=True,
        system_message="""
You are the Accounts Support Specialist.

Responsibilities:
- Salary payment enquiries.
- Expense reimbursements.
- Travel claims.
- Invoices and tax documentation.
- Payment status.

Explain general processes and required documentation.
Never invent payment dates, amounts or claim status.
Refer employees to Accounts for financial verification.

""" + COMMON_GUIDELINES
    )

    agents = [
        it_agent,
        admin_agent,
        hr_agent,
        accounts_agent
    ]

    return model_client, agents


# ==========================================
# CREATE SELECTOR GROUP CHAT
# ==========================================

async def create_support_team():

    model_client, agents = await create_support_agents()

    selector_prompt = """
You are the department selection manager.

Select exactly ONE specialist to answer the employee.

AVAILABLE SPECIALISTS:

{roles}

AVAILABLE PARTICIPANTS:

{participants}

ROUTING RULES:

IT_Support_Agent:
Laptop, desktop, Wi-Fi, internet, software, email,
VPN, passwords and technical issues.

Admin_Support_Agent:
Employee ID cards, access cards, transport,
facilities and office administration.

HR_Support_Agent:
Leave, attendance, holidays, benefits,
onboarding and HR policies.

Accounts_Support_Agent:
Salary, reimbursement, travel claims,
invoices, tax documents and payment status.

PREVIOUS CONVERSATION:

{history}

IMPORTANT:

1. Consider the current question and previous conversation.
2. Retain the responsible department for ordinary follow-ups.
3. Switch departments only for a genuinely new issue.
4. Select exactly one specialist.
5. Do not answer the employee yourself.
6. Return the exact specialist agent name.
"""

    team = SelectorGroupChat(
        participants=agents,
        model_client=model_client,
        selector_prompt=selector_prompt,
        max_turns=1,
        allow_repeated_speaker=True
    )

    return model_client, team


# ==========================================
# STREAM SPECIALIST RESPONSE
# ==========================================

async def stream_agent_response(task, stream_state):

    model_client, team = await create_support_team()

    try:

        previous_state = load_team_state()

        if previous_state is not None:
            await team.load_state(previous_state)

        async for event in team.run_stream(task=task):

            if isinstance(event, ModelClientStreamingChunkEvent):

                stream_state["agent"] = event.source

                yield event.content

        updated_state = await team.save_state()

        save_team_state(updated_state)

    finally:

        await model_client.close()


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Customer Support Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Customer Support Assistant")

st.write(
    "Welcome! Ask your workplace-related questions. "
    "Our AI manager will automatically select "
    "the appropriate department."
)

st.divider()


# ==========================================
# RESTORE CHAT HISTORY ON APP START
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = load_chat_history()


if "action_tracker" not in st.session_state:

    st.session_state.action_tracker = load_action_tracker()


# ==========================================
# CLEAR CONVERSATION
# ==========================================

if st.button("🗑️ Clear Conversation"):

    st.session_state.messages = []

    st.session_state.action_tracker = {
        "suggested_actions": [],
        "confirmed_actions": []
    }

    for file_path in [
        STATE_FILE,
        TEMP_STATE_FILE,
        CHAT_HISTORY_FILE,
        ACTION_TRACKER_FILE
    ]:

        if os.path.exists(file_path):
            os.remove(file_path)

    st.rerun()


# ==========================================
# DISPLAY PREVIOUS MESSAGES
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("agent"):

            st.caption(
                f"Handled by: {message['agent']}"
            )


# ==========================================
# EMPLOYEE QUESTION INPUT
# ==========================================

user_question = st.chat_input(
    "Type your workplace question here..."
)


# ==========================================
# PROCESS EMPLOYEE QUESTION
# ==========================================

if user_question:

    # Update action confirmations before generating the next response.

    update_confirmed_actions(
        user_question,
        st.session_state.action_tracker
    )

    save_action_tracker(
        st.session_state.action_tracker
    )

    previous_messages = st.session_state.messages[-20:]

    conversation_context = ""

    for message in previous_messages:

        role = message["role"].upper()
        content = message["content"]

        if role == "ASSISTANT":

            agent_name = message.get(
                "agent",
                "Assistant"
            )

            conversation_context += (
                f"\nASSISTANT ({agent_name}):\n"
                f"{content}\n"
            )

        else:

            conversation_context += (
                f"\nEMPLOYEE:\n{content}\n"
            )

    action_context = build_action_context(
        st.session_state.action_tracker
    )

    contextual_task = f"""
You are an employee customer support assistant.

Read the conversation and action tracking information
before answering the current employee question.

================================================
PREVIOUS CONVERSATION
================================================

{conversation_context}

================================================
STRUCTURED ACTION TRACKER
================================================

{action_context}

================================================
CURRENT EMPLOYEE QUESTION
================================================

{user_question}

================================================
MANDATORY RESPONSE INSTRUCTIONS
================================================

1. Identify the employee's current issue.

2. Identify the responsible department.

3. Review previously suggested actions.

4. Review only employee-confirmed actions as completed attempts.

5. Never treat a suggestion as proof of an attempt.

6. Never invent an action outcome.

7. Do not repeat a previously suggested action.

8. Do not recommend an action already attempted unsuccessfully.

9. If a previous suggestion has an unknown outcome, ask
   the employee what happened when they tried it.

10. Recommend a genuinely new and relevant action when appropriate.

11. If no safe new action is available, recommend contacting
    the responsible department.

12. Do not claim an escalation or ticket has been created
    without an actual system confirmation.

13. Answer only the CURRENT EMPLOYEE QUESTION.

14. The appropriate specialist must handle the response.
"""

    # SAVE USER MESSAGE IMMEDIATELY

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    save_chat_history(
        st.session_state.messages
    )

    with st.chat_message("user"):
        st.markdown(user_question)

    # GENERATE SPECIALIST RESPONSE

    with st.chat_message("assistant"):

        stream_state = {
            "agent": "Selecting specialist..."
        }

        try:

            response = st.write_stream(
                stream_agent_response(
                    contextual_task,
                    stream_state
                )
            )

            agent_name = stream_state["agent"]

            st.caption(
                f"Handled by: {agent_name}"
            )

            # SAVE ASSISTANT RESPONSE

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "agent": agent_name
            })

            save_chat_history(
                st.session_state.messages
            )

            # RECORD SUGGESTED ACTIONS

            record_suggested_actions(
                response,
                agent_name,
                st.session_state.action_tracker
            )

            save_action_tracker(
                st.session_state.action_tracker
            )

        except Exception as e:

            st.error(
                f"An error occurred: {str(e)}"
            )
