# --- Python Path Setup ---
import sys
import os

project_root = os.path.abspath(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
# --- End Path Setup ---

import streamlit as st
import requests
import asyncio
import json
from datetime import datetime
from typing import List, Dict, Optional
import time
import re
import random

from backend.api_client import AlooPotatoClient

st.set_page_config(
    page_title="Aloo Sahayak 🥔",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================== AUTH SESSION ==================== #

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "access_token" not in st.session_state:
    st.session_state.access_token = None

if "user_email" not in st.session_state:
    st.session_state.user_email = None

if "otp_verified" not in st.session_state:
    st.session_state.otp_verified = False

if "otp_sent" not in st.session_state:
    st.session_state.otp_sent = False

st.session_state.setdefault(
    "generated_otp",
    None
)


st.markdown("""
<style>
.stApp {
    background-color: #050816;
    color: #ffffff;
}

.stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
    font-size: 1rem;
    font-weight: 500;
}

.chat-message {
    padding: 1rem;
    border-radius: 12px;
    margin-bottom: 1rem;
    color: #111111 !important;
    font-size: 16px;
    line-height: 1.6;
    box-shadow: 0 2px 8px rgba(0,0,0,0.15);
}

.user-message {
    background-color: #dbeafe !important;
    border-left: 5px solid #2196f3;
    color: #111111 !important;
}

.assistant-message {
    background-color: #ecfccb !important;
    border-left: 5px solid #4caf50;
    color: #111111 !important;
}

.user-message * {
    color: #111111 !important;
}

.assistant-message * {
    color: #111111 !important;
}

.chat-message small {
    color: #444444 !important;
}

section[data-testid="stSidebar"] {
    background-color: #1e1e2f;
}

.stButton button {
    border-radius: 10px;
    font-weight: 600;
}

.streamlit-expanderHeader {
    font-weight: 600;
}

.stChatInputContainer {
    border-top: 1px solid #333;
}

p, li, span {
    font-size: 15px;
}
</style>
""", unsafe_allow_html=True)

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)


# ================= JWT AUTH HEADERS ================= #

def get_auth_headers():
    token = st.session_state.get(
        "access_token"
    )

    if not token:
        return {}

    return {
        "Authorization": f"Bearer {token}"
    }


def attach_token_to_api_client(client):
    token = st.session_state.get(
        "access_token"
    )

    if not token:
        return client

    auth_header = {
        "Authorization": f"Bearer {token}"
    }

    if hasattr(client, "session") and hasattr(client.session, "headers"):
        client.session.headers.update(auth_header)

    if hasattr(client, "headers") and isinstance(client.headers, dict):
        client.headers.update(auth_header)

    return client


def clear_auth_keys():
    keys_to_clear = [
        "logged_in",
        "authenticated",
        "access_token",
        "refresh_token",
        "user_email",
        "generated_otp",
        "otp_sent",
        "otp_verified",
        "pending_signup_email",
        "captcha_question",
        "captcha_answer",
        "login_captcha_question",
        "login_captcha_answer",
        "signup_captcha_question",
        "signup_captcha_answer",
    ]

    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]


def handle_auth_error(error):
    error_text = str(error)

    if (
        "401" in error_text
        or "Unauthorized" in error_text
    ):
        st.warning(
            "Session expired. Please login again."
        )

        clear_auth_keys()
        st.rerun()


@st.cache_resource
def get_api_client():
    return AlooPotatoClient(API_BASE_URL)


api_client = get_api_client()
api_client = attach_token_to_api_client(api_client)


def validate_password(password):
    if len(password) < 8:
        return False, (
            "Password must be at least 8 characters"
        )

    if not re.search(r"[A-Z]", password):
        return False, (
            "Must contain uppercase letter"
        )

    if not re.search(r"[a-z]", password):
        return False, (
            "Must contain lowercase letter"
        )

    if not re.search(r"[0-9]", password):
        return False, (
            "Must contain number"
        )

    if not re.search(
        r"[!@#$%^&*(),.?\":{}|<>]",
        password
    ):
        return False, (
            "Must contain special character"
        )

    return True, "Valid Password"


def login_user(email, password):
    try:
        response = requests.post(
            f"{API_BASE_URL}/login",
            json={
                "email": email.strip(),
                "password": password
            },
            timeout=30
        )

        if response.status_code == 200:
            data = response.json()

            access_token = data.get("access_token")
            refresh_token = data.get("refresh_token")

            if not access_token or not refresh_token:
                st.error("Login failed: tokens missing from server response")
                return False

            st.session_state["logged_in"] = True
            st.session_state["authenticated"] = True
            st.session_state["access_token"] = access_token
            st.session_state["refresh_token"] = refresh_token
            st.session_state["user_email"] = email.strip()

            attach_token_to_api_client(api_client)

            return True

        try:
            error_message = response.json().get(
                "detail",
                "Invalid Credentials"
            )
        except Exception:
            error_message = "Invalid Credentials"

        st.error(error_message)
        return False

    except Exception as e:
        handle_auth_error(e)
        st.error(f"Login Error: {e}")
        return False
    
def refresh_access_token():
    refresh_token = st.session_state.get("refresh_token")

    if not refresh_token:
        return False

    try:
        response = requests.post(
            f"{API_BASE_URL}/refresh-token",
            json={
                "refresh_token": refresh_token
            },
            timeout=30
        )

        if response.status_code != 200:
            clear_auth_keys()
            return False

        data = response.json()

        st.session_state["access_token"] = data.get("access_token")

        attach_token_to_api_client(api_client)

        return True

    except Exception:
        clear_auth_keys()
        return False


def signup_user(username, email, password):
    try:
        clean_username = username.strip()
        clean_email = email.strip().lower()

        print("=" * 50)
        print("CALLING SIGNUP USER")
        print("USERNAME:", clean_username)
        print("EMAIL:", clean_email)
        print("=" * 50)

        response = requests.post(
            f"{API_BASE_URL}/signup",
            json={
                "username": clean_username,
                "email": clean_email,
                "password": password
            },
            timeout=30
        )

        print("SIGNUP STATUS CODE:", response.status_code)
        print("SIGNUP RESPONSE:", response.text)

        if response.status_code == 200:
            st.session_state["pending_signup_email"] = clean_email
            st.session_state["otp_sent"] = True

            st.success(
                "OTP sent to your email. Please check your inbox."
            )

            return True

        try:
            error_message = response.json().get(
                "detail",
                "Signup Failed"
            )
        except Exception:
            error_message = "Signup Failed"

        st.error(error_message)
        return False

    except Exception as e:
        print("SIGNUP ERROR:", str(e))
        handle_auth_error(e)
        st.error(f"Signup Error: {e}")
        return False
    
def verify_signup_otp(email, otp):
    try:
        clean_email = email.strip().lower()
        clean_otp = otp.strip()

        print("=" * 50)
        print("CALLING VERIFY SIGNUP OTP")
        print("EMAIL:", clean_email)
        print("OTP:", clean_otp)
        print("=" * 50)

        response = requests.post(
            f"{API_BASE_URL}/verify-signup-otp",
            json={
                "email": clean_email,
                "otp": clean_otp
            },
            timeout=30
        )

        print("VERIFY OTP STATUS CODE:", response.status_code)
        print("VERIFY OTP RESPONSE:", response.text)

        if response.status_code == 200:
            st.success(
                "Signup completed successfully. You can login now."
            )
            return True

        try:
            error_message = response.json().get(
                "detail",
                "OTP verification failed"
            )
        except Exception:
            error_message = "OTP verification failed"

        st.error(error_message)
        return False

    except Exception as e:
        handle_auth_error(e)
        st.error(f"OTP Verification Error: {e}")
        return False
    



def generate_login_captcha():
    if "login_captcha_question" not in st.session_state:
        num1 = random.randint(1, 10)
        num2 = random.randint(1, 10)

        st.session_state.login_captcha_question = (
            f"{num1} + {num2}"
        )

        st.session_state.login_captcha_answer = (
            num1 + num2
        )

    return st.session_state.login_captcha_question


def generate_signup_captcha():
    if "signup_captcha_question" not in st.session_state:
        num1 = random.randint(1, 10)
        num2 = random.randint(1, 10)

        st.session_state.signup_captcha_question = (
            f"{num1} + {num2}"
        )

        st.session_state.signup_captcha_answer = (
            num1 + num2
        )

    return st.session_state.signup_captcha_question


def clear_login_captcha():
    st.session_state.pop(
        "login_captcha_question",
        None
    )
    st.session_state.pop(
        "login_captcha_answer",
        None
    )


def clear_signup_captcha():
    st.session_state.pop(
        "signup_captcha_question",
        None
    )
    st.session_state.pop(
        "signup_captcha_answer",
        None
    )


def generate_otp():
    otp = random.randint(100000, 999999)
    st.session_state.generated_otp = otp
    return otp


def call_diagnosis_start(
    chat_id: str,
    initial_observation: Optional[str] = None,
    use_llm: bool = True
) -> Dict:
    attach_token_to_api_client(api_client)

    if hasattr(api_client, "diagnosis_start"):
        return api_client.diagnosis_start(
            chat_id,
            initial_observation=initial_observation,
            use_llm=use_llm
        )

    response = requests.post(
        f"{API_BASE_URL}/api/chats/{chat_id}/diagnosis/start",
        json={
            "initial_observation": initial_observation,
            "use_llm": use_llm,
        },
        headers=get_auth_headers(),
        timeout=60,
    )
    response.raise_for_status()

    return response.json()


def call_diagnosis_answer(
    chat_id: str,
    answer: str,
    use_llm: bool = True
) -> Dict:
    attach_token_to_api_client(api_client)

    if hasattr(api_client, "diagnosis_answer"):
        return api_client.diagnosis_answer(
            chat_id,
            answer=answer,
            use_llm=use_llm
        )

    response = requests.post(
        f"{API_BASE_URL}/api/chats/{chat_id}/diagnosis/answer",
        json={
            "answer": answer,
            "use_llm": use_llm,
        },
        headers=get_auth_headers(),
        timeout=60,
    )
    response.raise_for_status()

    return response.json()


def call_diagnosis_state(chat_id: str) -> Dict:
    attach_token_to_api_client(api_client)

    if hasattr(api_client, "diagnosis_state"):
        return api_client.diagnosis_state(chat_id)

    response = requests.get(
        f"{API_BASE_URL}/api/chats/{chat_id}/diagnosis/state",
        headers=get_auth_headers(),
        timeout=30,
    )
    response.raise_for_status()

    return response.json()


# ==================== PAGE SETUP ====================

st.title("💬 Aloo Sahayak: Your Potato Disease Assistant")
st.caption("Powered by FastAPI Backend 🚀")


# ==================== AUTH UI ==================== #

if (
    not st.session_state.get("logged_in")
    or not st.session_state.get("authenticated")
    or not st.session_state.get("access_token")
):
    st.title("🔐 Aloo Sahayak Authentication")

    auth_tab1, auth_tab2 = st.tabs(
        ["Login", "Signup"]
    )

    with auth_tab1:
        st.subheader("Login")

        login_email = st.text_input(
            "Email",
            key="login_email"
        )

        login_password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        captcha_question = generate_login_captcha()

        captcha_input = st.text_input(
            f"Solve CAPTCHA: {captcha_question}",
            key="login_captcha_input"
        )

        if st.button(
            "Login",
            key="login_button"
        ):
            if not captcha_input.isdigit():
                st.error("CAPTCHA must be numeric")

            elif (
                int(captcha_input)
                != st.session_state.login_captcha_answer
            ):
                st.error("Invalid CAPTCHA")

            else:
                login_success = login_user(
                    login_email,
                    login_password
                )

                if login_success:
                    clear_login_captcha()

                    st.success(
                        "Login Successful!"
                    )

                    st.rerun()

        st.divider()

        if st.button(
            "🔵 Continue with Google",
            key="login_google_button"
        ):
            st.info(
                "Google OAuth Integration "
                "Coming Soon"
            )

    with auth_tab2:
        st.subheader("Signup")

        signup_username = st.text_input(
            "Username",
            key="signup_username"
        )

        signup_email = st.text_input(
            "Email",
            key="signup_email"
        )

        signup_password = st.text_input(
            "Password",
            type="password",
            key="signup_password"
        )

        st.caption("""
Password Rules:

✅ 8+ characters  
✅ 1 uppercase  
✅ 1 lowercase  
✅ 1 number  
✅ 1 special character
        """)

        valid, message = validate_password(signup_password)

        if signup_password:
            if valid:
                st.success(message)
            else:
                st.error(message)

        signup_captcha = generate_signup_captcha()

        signup_captcha_input = st.text_input(
            f"Solve CAPTCHA: {signup_captcha}",
            key="signup_captcha_input"
        )

        # ================= SEND OTP =================

        if not st.session_state.get("otp_sent", False):

            if st.button(
                "Send OTP",
                key="generate_otp_button"
            ):

                print("SEND OTP BUTTON CLICKED")
                print("USERNAME ENTERED:", signup_username)
                print("EMAIL ENTERED:", signup_email)

                if not signup_username.strip():
                    st.error("Please enter username")

                elif not signup_email.strip():
                    st.error("Please enter email")

                elif not signup_captcha_input.isdigit():
                    st.error("CAPTCHA must be numeric")

                elif (
                    int(signup_captcha_input)
                    != st.session_state.signup_captcha_answer
                ):
                    st.error("Invalid CAPTCHA")

                elif not valid:
                    st.error(message)

                else:
                    signup_user(
                        signup_username.strip(),
                        signup_email.strip().lower(),
                        signup_password
                    )

        # ================= VERIFY OTP =================

        if st.session_state.get("otp_sent", False):

            otp_input = st.text_input(
                "Enter OTP sent to email",
                key="signup_otp_input"
            )

            if st.button(
                "Verify OTP & Signup",
                key="verify_otp_signup_button"
            ):

                if not otp_input.strip():
                    st.error("Please enter OTP")

                else:
                    signup_success = verify_signup_otp(
                        st.session_state["pending_signup_email"],
                        otp_input.strip()
                    )

                    if signup_success:
                        st.session_state.otp_sent = False
                        st.session_state.generated_otp = None

                        st.session_state.pop(
                            "pending_signup_email",
                            None
                        )

                        clear_signup_captcha()

                        st.success(
                            "Signup Successful. Please Login."
                        )

                        st.rerun()

                
    st.stop()


api_client = attach_token_to_api_client(api_client)


# ==================== SESSION STATE INITIALIZATION ====================

if "chat_modes" not in st.session_state:
    st.session_state.chat_modes = {}

if "chats" not in st.session_state:
    try:
        attach_token_to_api_client(api_client)

        chats_data = api_client.list_chats()
        st.session_state.chats = {}

        for chat in chats_data:
            chat_id = chat["id"]
            st.session_state.chats[chat_id] = {
                "id": chat_id,
                "name": chat["name"],
                "created_at": chat["created_at"],
                "message_count": chat.get("message_count", 0)
            }
            st.session_state.chat_modes[chat_id] = st.session_state.chat_modes.get(
                chat_id,
                "search"
            )

        if st.session_state.chats:
            st.session_state.active_chat_id = list(
                st.session_state.chats.keys()
            )[0]
        else:
            st.session_state.active_chat_id = None

    except Exception as e:
        handle_auth_error(e)
        st.error(f"Failed to load chats: {str(e)}")
        st.session_state.chats = {}

if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = (
        list(st.session_state.chats.keys())[0]
        if st.session_state.chats
        else None
    )

for _chat_id in st.session_state.chats.keys():
    if _chat_id not in st.session_state.chat_modes:
        st.session_state.chat_modes[_chat_id] = "search"

if "response_language" not in st.session_state:
    st.session_state.response_language = "English"

if "api_error" not in st.session_state:
    st.session_state.api_error = None

if "pending_sources" not in st.session_state:
    st.session_state.pending_sources = []

if "pending_sources_chat" not in st.session_state:
    st.session_state.pending_sources_chat = None

if "image_analysis_result" not in st.session_state:
    st.session_state.image_analysis_result = None

if "image_analysis_chat" not in st.session_state:
    st.session_state.image_analysis_chat = None

if "image_analysis_uploaded_bytes" not in st.session_state:
    st.session_state.image_analysis_uploaded_bytes = None

if "image_analysis_uploaded_name" not in st.session_state:
    st.session_state.image_analysis_uploaded_name = None

if "upload_key_counter" not in st.session_state:
    st.session_state.upload_key_counter = 0

if "refresh_token" not in st.session_state:
    st.session_state.refresh_token = None

# ==================== SIDEBAR ====================

with st.sidebar:
    st.success(
        f"Logged in as: "
        f"{st.session_state.user_email}"
    )

    if st.button(
        "🚪 Logout",
        key="logout_button"
    ):
        clear_auth_keys()

        if hasattr(api_client, "session") and hasattr(api_client.session, "headers"):
            api_client.session.headers.pop(
                "Authorization",
                None
            )

        st.rerun()

    st.header("💬 Conversations")

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "➕ New Chat",
            use_container_width=True,
            type="primary",
            key="new_chat_button"
        ):
            try:
                attach_token_to_api_client(api_client)

                new_chat = api_client.create_chat("New Chat")
                chat_id = new_chat["id"]

                st.session_state.chats[chat_id] = {
                    "id": chat_id,
                    "name": new_chat["name"],
                    "created_at": new_chat["created_at"],
                    "message_count": 0
                }
                st.session_state.chat_modes[chat_id] = "search"
                st.session_state.active_chat_id = chat_id

                st.success("✅ New chat created!")
                st.rerun()

            except Exception as e:
                handle_auth_error(e)
                st.error(f"Failed to create chat: {str(e)}")

    with col2:
        if st.button(
            "🔄 Refresh",
            use_container_width=True,
            key="refresh_chats_button"
        ):
            try:
                attach_token_to_api_client(api_client)

                chats_data = api_client.list_chats()
                st.session_state.chats = {}

                for chat in chats_data:
                    chat_id = chat["id"]
                    st.session_state.chats[chat_id] = {
                        "id": chat_id,
                        "name": chat["name"],
                        "created_at": chat["created_at"],
                        "message_count": chat.get("message_count", 0)
                    }

                    if chat_id not in st.session_state.chat_modes:
                        st.session_state.chat_modes[chat_id] = "search"

                if st.session_state.chats:
                    if st.session_state.active_chat_id not in st.session_state.chats:
                        st.session_state.active_chat_id = list(
                            st.session_state.chats.keys()
                        )[0]
                else:
                    st.session_state.active_chat_id = None

                st.success("✅ Chats refreshed!")
                st.rerun()

            except Exception as e:
                handle_auth_error(e)
                st.error(f"Failed to refresh chats: {str(e)}")

    st.divider()

    st.subheader("📋 Chat History")

    if st.session_state.chats:
        sorted_chats = sorted(
            st.session_state.chats.items(),
            key=lambda x: x[1]["created_at"],
            reverse=True
        )

        for chat_id, chat_data in sorted_chats:
            col1, col2 = st.columns([5, 1])

            with col1:
                is_active = chat_id == st.session_state.active_chat_id
                chat_label = f"{'🟢 ' if is_active else '⚪ '}{chat_data['name']}"

                if chat_data.get("message_count", 0) > 0:
                    chat_label += f" ({chat_data['message_count']})"

                if st.button(
                    chat_label,
                    key=f"chat_{chat_id}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary"
                ):
                    st.session_state.active_chat_id = chat_id
                    st.rerun()

            with col2:
                with st.popover("⋮", use_container_width=True):
                    st.markdown(f"**{chat_data['name'][:25]}...**")
                    st.divider()

                    new_name = st.text_input(
                        "Rename",
                        value=chat_data["name"],
                        key=f"rename_input_{chat_id}",
                        label_visibility="collapsed"
                    )

                    col_a, col_b = st.columns(2)

                    with col_a:
                        if st.button(
                            "✏️ Rename",
                            key=f"rename_{chat_id}",
                            use_container_width=True
                        ):
                            try:
                                attach_token_to_api_client(api_client)

                                if new_name and new_name != chat_data["name"]:
                                    api_client.rename_chat(chat_id, new_name)
                                    st.session_state.chats[chat_id]["name"] = new_name

                                    st.success("✅ Chat renamed!")
                                    st.rerun()

                            except Exception as e:
                                handle_auth_error(e)
                                st.error(f"Failed to rename: {str(e)}")

                    if len(st.session_state.chats) > 1:
                        st.divider()

                        if st.button(
                            "🗑️ Delete",
                            key=f"delete_{chat_id}",
                            use_container_width=True,
                            type="secondary"
                        ):
                            try:
                                attach_token_to_api_client(api_client)

                                api_client.delete_chat(chat_id)
                                del st.session_state.chats[chat_id]

                                if chat_id in st.session_state.chat_modes:
                                    del st.session_state.chat_modes[chat_id]

                                if st.session_state.active_chat_id == chat_id:
                                    st.session_state.active_chat_id = list(
                                        st.session_state.chats.keys()
                                    )[0]

                                st.success("✅ Chat deleted!")
                                st.rerun()

                            except Exception as e:
                                handle_auth_error(e)
                                st.error(f"Failed to delete: {str(e)}")
                    else:
                        st.divider()
                        st.caption("⚠️ Cannot delete last chat")
    else:
        st.info("No chats yet. Create one to start!")

    st.divider()

    st.subheader("🌐 Response Language")

    col_lang1, col_lang2 = st.columns(2)

    with col_lang1:
        if st.button(
            "🇬🇧 English",
            key="lang_en",
            use_container_width=True,
            type="primary"
            if st.session_state.response_language == "English"
            else "secondary"
        ):
            st.session_state.response_language = "English"
            st.rerun()

    with col_lang2:
        if st.button(
            "🇮🇳 हिंदी",
            key="lang_hi",
            use_container_width=True,
            type="primary"
            if st.session_state.response_language == "Hindi"
            else "secondary"
        ):
            st.session_state.response_language = "Hindi"
            st.rerun()

    st.caption(f"💬 **{st.session_state.response_language}**")

    st.divider()

    st.subheader("📊 System Status")

    try:
        attach_token_to_api_client(api_client)

        health = api_client.health_check()
        st.success("✅ API Running")
        st.caption(f"Database: {health['database']}")
    except Exception as e:
        handle_auth_error(e)
        st.error("❌ API Offline")
        st.caption("Cannot reach backend")

    st.divider()

    st.subheader("⚙️ API Settings")
    st.caption(f"Backend: {API_BASE_URL}")

    if st.button(
        "🔌 Test Connection",
        use_container_width=True,
        key="test_connection_button"
    ):
        try:
            attach_token_to_api_client(api_client)

            health = api_client.health_check()
            st.success(f"✅ Connected! Status: {health['status']}")
        except Exception as e:
            handle_auth_error(e)
            st.error(f"❌ Connection failed: {str(e)}")


# ==================== MAIN CHAT AREA ====================

def is_diagnosis_message(msg: Dict) -> bool:
    meta = msg.get("metadata") or {}

    if isinstance(meta, dict) and (
        meta.get("phase_diagnosis")
        or isinstance(meta.get("phase_diagnosis_state"), dict)
    ):
        return True

    content = (msg.get("content") or "").strip().lower()

    return content.startswith("[diagnosis]")


def strip_diagnosis_prefix(text: str) -> str:
    raw = text or ""

    if raw.lower().startswith("[diagnosis]"):
        return raw[len("[diagnosis]"):].strip()

    return raw


if st.session_state.active_chat_id:
    active_chat_id = st.session_state.active_chat_id
    active_chat_name = st.session_state.chats[active_chat_id]["name"]

    if active_chat_id not in st.session_state.chat_modes:
        st.session_state.chat_modes[active_chat_id] = "search"

    mode_labels = {
        "search": "🔎 Search Mode (Standard RAG)",
        "diagnosis": "🧠 Diagnosis Mode (COT)"
    }
    mode_values = ["search", "diagnosis"]
    current_mode = st.session_state.chat_modes.get(active_chat_id, "search")
    current_index = 0 if current_mode == "search" else 1

    st.subheader(f"📝 {active_chat_name}")

    chosen_mode = st.radio(
        "Select solution mode for this chat",
        options=mode_values,
        index=current_index,
        format_func=lambda x: mode_labels[x],
        horizontal=True,
        key=f"chat_mode_selector_{active_chat_id}",
    )

    st.session_state.chat_modes[active_chat_id] = chosen_mode

    if chosen_mode == "search":
        st.caption("Knowledge-base Q&A with standard RAG retrieval and citations.")
    else:
        st.caption("Structured 8-step COT diagnosis flow with candidate narrowing and final decision.")

    diagnosis_state_data = None
    diagnosis_session_exists = False

    try:
        attach_token_to_api_client(api_client)

        all_messages = api_client.get_messages(active_chat_id)

        if chosen_mode == "search":
            messages = [
                m for m in all_messages
                if not is_diagnosis_message(m)
            ]

        else:
            messages = [
                m for m in all_messages
                if is_diagnosis_message(m)
            ]

            try:
                diagnosis_state_data = call_diagnosis_state(active_chat_id)
                diagnosis_session_exists = True

                progress = diagnosis_state_data.get("progress", {})
                step_done = progress.get("completed_steps", 0)
                step_total = progress.get("total_steps", 8)
                percent = progress.get("percent", 0)

                st.info(f"Diagnosis Progress: {step_done}/{step_total} ({percent}%)")

                if diagnosis_state_data.get("next_question"):
                    st.markdown(
                        f"**Next Diagnostic Question:** "
                        f"{diagnosis_state_data.get('next_question')}"
                    )

                elif diagnosis_state_data.get("completed"):
                    phase4 = diagnosis_state_data.get("phase4", {}) or {}
                    disease = phase4.get("selected_disease_name") or "N/A"
                    conf = phase4.get("confidence", 0.0)

                    st.success(
                        f"Final Diagnosis: {disease} "
                        f"(confidence {conf:.0%})"
                    )

            except Exception as e:
                handle_auth_error(e)
                st.warning(
                    "Diagnosis session not started yet. "
                    "Type your first field observation to begin."
                )

        if messages:
            for msg in messages:
                sender = msg["sender"]
                content = msg["content"]
                timestamp = msg["timestamp"]
                display_content = (
                    strip_diagnosis_prefix(content)
                    if chosen_mode == "diagnosis"
                    else content
                )

                if sender == "user":
                    msg_meta = msg.get("metadata") or {}

                    if isinstance(msg_meta, dict) and msg_meta.get("image_analysis"):
                        import base64 as _b64

                        with st.chat_message("user"):
                            image_b64 = msg_meta.get("image_b64")

                            if image_b64:
                                try:
                                    img_data = _b64.b64decode(image_b64)
                                    st.image(
                                        img_data,
                                        caption=(
                                            f"Uploaded: "
                                            f"{msg_meta.get('image_filename', 'image')}"
                                        ),
                                        width=300
                                    )
                                except Exception:
                                    pass

                            st.markdown(display_content)
                            st.caption(timestamp)

                    else:
                        st.markdown(f"""
                        <div class="chat-message user-message">
                            <strong>👤 You:</strong><br/>
                            {display_content}
                            <br/><small style="color:gray;">{timestamp}</small>
                        </div>
                        """, unsafe_allow_html=True)

                else:
                    a_meta = msg.get("metadata") or {}
                    is_img_analysis = (
                        isinstance(a_meta, dict)
                        and a_meta.get("image_analysis")
                    )

                    if is_img_analysis:
                        with st.chat_message("assistant"):
                            st.markdown("## 🔬 Disease Analysis Results")

                            conf = a_meta.get("confidence", 0)
                            pred = a_meta.get("prediction", "Unknown")

                            if conf > 1:
                                confidence_percent = round(conf)
                                confidence_decimal = conf / 100
                            else:
                                confidence_percent = round(conf * 100)
                                confidence_decimal = conf

                            if confidence_decimal >= 0.75:
                                conf_emoji = "🟢"
                                confidence_label = "High Confidence"
                            elif confidence_decimal >= 0.45:
                                conf_emoji = "🟡"
                                confidence_label = "Moderate Confidence"
                            else:
                                conf_emoji = "🔴"
                                confidence_label = "Low Confidence"

                            st.success(
                                f"🩺 Predicted Disease: {pred}"
                            )

                            st.progress(
                                min(confidence_decimal, 1.0)
                            )

                            st.markdown(
                                f"""
### {conf_emoji} Confidence Score: `{confidence_percent}%`

**Assessment:** {confidence_label}
"""
                            )

                            with st.expander(
                                "🏥 All Candidate Predictions",
                                expanded=False
                            ):
                                for idx, c in enumerate(
                                    a_meta.get("top_candidates", []),
                                    start=1
                                ):
                                    score = c.get("score", 0)

                                    if score > 1:
                                        pct = round(score)
                                        score_decimal = score / 100
                                    else:
                                        pct = round(score * 100)
                                        score_decimal = score

                                    name = c.get(
                                        "display_name",
                                        c.get("disease", "Unknown")
                                    )

                                    st.markdown(
                                        f"""
**{idx}. {name}**

Confidence: `{pct}%`
"""
                                    )

                                    st.progress(
                                        min(score_decimal, 1.0)
                                    )

                                    st.markdown("---")

                            ref_imgs = a_meta.get(
                                "matched_ref_images",
                                []
                            )

                            if ref_imgs:
                                with st.expander(
                                    f"📸 Similar Reference Images ({len(ref_imgs)} found)",
                                    expanded=False
                                ):
                                    for ri in ref_imgs:
                                        img_path = ri.get(
                                            "image_path",
                                            ""
                                        )

                                        similarity = ri.get(
                                            "similarity_score",
                                            0
                                        )

                                        disease_name = ri.get(
                                            "disease",
                                            "Unknown"
                                        )

                                        if os.path.exists(img_path):
                                            st.image(
                                                img_path,
                                                caption=(
                                                    f"{disease_name} • "
                                                    f"Similarity: {similarity:.2f}"
                                                ),
                                                use_container_width=True
                                            )

                                        else:
                                            st.caption(
                                                f"🖼️ {disease_name} • "
                                                f"Similarity: {similarity:.2f}"
                                            )

                            st.markdown(
                                "## 📖 Detailed Explanation"
                            )

                            st.markdown(display_content)

                            source_documents = a_meta.get(
                                "source_documents",
                                []
                            )

                            if source_documents:
                                with st.expander(
                                    f"📚 View Sources ({len(source_documents)} found)"
                                ):
                                    for i, doc in enumerate(
                                        source_documents
                                    ):
                                        source_name = (
                                            doc.get("source")
                                            or (
                                                doc.get("metadata", {}).get("source")
                                                if doc.get("metadata")
                                                else None
                                            )
                                            or f"Source {i + 1}"
                                        )

                                        st.markdown(
                                            f"### 📄 Source {i + 1}: {source_name}"
                                        )

                                        content_preview = (
                                            doc.get("page_content") or ""
                                        )[:300].replace("\n", " ")

                                        if len(
                                            doc.get(
                                                "page_content",
                                                ""
                                            )
                                        ) > 300:
                                            content_preview += "..."

                                        st.info(content_preview)

                                        if i < len(source_documents) - 1:
                                            st.divider()

                            st.caption(
                                f"💡 Ask follow-up questions below • {timestamp}"
                            )

                    else:
                        st.markdown(f"""
                        <div class="chat-message assistant-message">
                            <strong>🥔 Aloo Sahayak:</strong><br/>
                            {display_content}
                            <br/><small style="color:gray;">{timestamp}</small>
                        </div>
                        """, unsafe_allow_html=True)

                        try:
                            source_documents = (
                                a_meta.get("source_documents", [])
                                if isinstance(a_meta, dict)
                                and chosen_mode == "search"
                                else []
                            )

                            if source_documents:
                                st.markdown("---")

                                with st.expander(
                                    f"📚 View Sources ({len(source_documents)} found)"
                                ):
                                    for i, doc in enumerate(source_documents):
                                        source_name = None

                                        try:
                                            source_name = (
                                                doc.get("source")
                                                or (
                                                    doc.get("metadata", {}).get("source")
                                                    if doc.get("metadata")
                                                    else None
                                                )
                                            )
                                        except Exception:
                                            source_name = None

                                        if not source_name:
                                            source_name = f"Source {i + 1}"

                                        st.markdown(
                                            f"**Source {i + 1}:** {source_name}"
                                        )

                                        content_preview = (
                                            doc.get("page_content") or ""
                                        )[:300].replace("\n", " ")

                                        if len(doc.get("page_content", "")) > 300:
                                            content_preview += "..."

                                        st.markdown(f"> {content_preview}")

                                        if i < len(source_documents) - 1:
                                            st.divider()

                        except Exception:
                            pass

        else:
            if chosen_mode == "search":
                st.info(
                    "💬 No Search Mode messages yet. "
                    "Ask a knowledge-base question!"
                )
            else:
                st.info(
                    "🧠 No Diagnosis Mode messages yet. "
                    "Start a diagnosis session below."
                )

    except Exception as e:
        handle_auth_error(e)
        st.error(f"Failed to load messages: {str(e)}")

    st.divider()

    if chosen_mode == "search":
        uploaded_image = st.file_uploader(
            "📷 Attach a potato image for disease analysis",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            key=(
                f"inline_image_{active_chat_id}_"
                f"{st.session_state.upload_key_counter}"
            ),
        )

        if uploaded_image is not None:
            img_cols = st.columns([1, 3])

            with img_cols[0]:
                st.image(uploaded_image, width=150)

            with img_cols[1]:
                st.caption(f"📄 {uploaded_image.name}")

                if st.button(
                    "🔬 Analyze Disease",
                    type="primary",
                    use_container_width=True,
                    key=f"analyze_disease_button_{active_chat_id}_{st.session_state.upload_key_counter}"
                ):
                    with st.spinner("Analyzing with CLIP + RAG..."):
                        try:
                            attach_token_to_api_client(api_client)

                            image_bytes = uploaded_image.getvalue()

                            result = api_client.analyze_image(
                                image_bytes=image_bytes,
                                filename=uploaded_image.name,
                                chat_id=active_chat_id,
                                language=st.session_state.response_language,
                                trigger_rag=True,
                            )

                            st.session_state.image_analysis_result = result
                            st.session_state.image_analysis_chat = active_chat_id
                            st.session_state.image_analysis_uploaded_bytes = image_bytes
                            st.session_state.image_analysis_uploaded_name = uploaded_image.name
                            st.session_state.upload_key_counter += 1

                            st.rerun()

                        except Exception as e:
                            handle_auth_error(e)
                            st.error(f"Analysis failed: {str(e)}")

    else:
        st.caption(
            "Diagnosis mode starts automatically from your first symptom message."
        )

    if chosen_mode == "search":
        col1, col2 = st.columns([5, 1])

        with col1:
            typed_query = st.chat_input(
                "Ask about potato diseases, fertilizers, cultivation...",
                key=f"chat_input_search_{active_chat_id}"
            )
            user_query = typed_query

        with col2:
            stream_toggle = st.checkbox(
                "🌊 Stream",
                value=True,
                help="Enable real-time streaming",
                key=f"stream_toggle_{active_chat_id}"
            )

    else:
        user_query = st.chat_input(
            "Describe your first field observation, then answer follow-up diagnostic questions...",
            key=f"chat_input_diag_{active_chat_id}"
        )
        stream_toggle = False

    if user_query:
        with st.chat_message("user"):
            st.markdown(user_query)

        st.session_state.pending_sources = []
        st.session_state.pending_sources_chat = active_chat_id

        with st.chat_message("assistant"):
            st.write("Thinking...")
            response_placeholder = st.empty()
            status_placeholder = st.empty()

            try:
                attach_token_to_api_client(api_client)

                if chosen_mode == "diagnosis":
                    if diagnosis_session_exists and not (
                        diagnosis_state_data or {}
                    ).get("completed", False):
                        result = call_diagnosis_answer(
                            active_chat_id,
                            user_query,
                            use_llm=True
                        )
                    else:
                        result = call_diagnosis_start(
                            active_chat_id,
                            initial_observation=user_query,
                            use_llm=True
                        )

                    response_placeholder.markdown(
                        result.get("message", "Answer recorded.")
                    )

                    next_question = result.get("next_question")

                    if next_question:
                        st.markdown(f"**Next Question:** {next_question}")

                    if result.get("completed"):
                        phase4 = result.get("phase4", {}) or {}
                        disease = phase4.get("selected_disease_name") or "N/A"
                        conf = phase4.get("confidence", 0.0)

                        status_placeholder.success(
                            f"✅ Diagnosis completed: {disease} ({conf:.0%})"
                        )
                    else:
                        progress = result.get("progress", {})

                        status_placeholder.success(
                            f"✅ Answer recorded "
                            f"({progress.get('completed_steps', 0)}/"
                            f"{progress.get('total_steps', 8)} steps)"
                        )

                elif stream_toggle:
                    response_placeholder.empty()
                    displayed_text = ""

                    for chunk in api_client.stream_message_sync(
                        active_chat_id,
                        user_query,
                        language=st.session_state.response_language,
                    ):
                        if chunk.get("type") == "chunk":
                            displayed_text += chunk.get("content", "")
                            response_placeholder.markdown(displayed_text + "▌")

                        elif chunk.get("type") == "complete":
                            ai_response = chunk.get("content", "")
                            sources_count = chunk.get("sources_count", 0)

                            response_placeholder.markdown(ai_response)

                            source_documents = chunk.get("source_documents", [])

                            if source_documents:
                                st.session_state.pending_sources = source_documents
                                st.session_state.pending_sources_chat = active_chat_id

                            status_placeholder.success(
                                f"✅ Response generated ({sources_count} sources)"
                            )
                            break

                        elif chunk.get("type") == "error":
                            error_text = chunk.get("error", "")
                            handle_auth_error(error_text)
                            response_placeholder.error(error_text)
                            status_placeholder.error("Failed to get response")
                            break

                else:
                    response = api_client.send_message(
                        active_chat_id,
                        user_query,
                        language=st.session_state.response_language,
                    )

                    ai_response = response["ai_response"]
                    sources_count = response.get("sources_count", 0)

                    response_placeholder.markdown(ai_response)

                    source_documents = response.get("source_documents", [])

                    if source_documents:
                        st.session_state.pending_sources = source_documents
                        st.session_state.pending_sources_chat = active_chat_id

                    status_placeholder.success(
                        f"✅ Response generated ({sources_count} sources)"
                    )

                time.sleep(1)
                st.rerun()

            except Exception as e:
                handle_auth_error(e)
                response_placeholder.error(f"Error: {str(e)}")
                status_placeholder.error("Failed to get response")

else:
    st.info("👈 Create a new chat from the sidebar to start!")


# ==================== FOOTER ====================

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.info(
        "💡 **Tip**: Use specific disease names "
        "(e.g., 'late blight', 'early blight')"
    )

with col2:
    st.info(
        "🌐 **Languages**: Ask in English, "
        "get responses in English or Hindi"
    )

with col3:
    st.info(
        "📚 **Sources**: Each response includes "
        "relevant sources from knowledge base"
    )