import os
import re
import streamlit as st
from streamlit_float import *
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# Load API Key from .env
load_dotenv()


def _answer_from_dataset(query, df):
    """Answer Gurgaon property queries locally from the dataset when the LLM API is unavailable."""
    q = query.strip().lower()

    if re.search(r"\b(hi|hello|hey|help)\b", q) and len(q.split()) <= 4:
        return (
            f"Hello! I can help you explore **{len(df):,} Gurgaon properties** across "
            f"**{df['sector'].nunique()} sectors**.\n\n"
            "Try asking about:\n"
            "- A specific sector (e.g. `sector 56`, `manesar`, `gwal pahari`)\n"
            "- `top sectors` or `cheapest sectors` by price/sqft\n"
            "- `average price` for flats or houses\n\n"
            "You can also use the sidebar pages for **Price Predector**, **Analysis app**, and **Recommanded appartments**."
        )

    # Check if user mentioned a sector present in df (word-boundary match avoids matching e.g. "sector 5" in "sector 56")
    sectors = sorted(df["sector"].dropna().astype(str).unique(), key=len, reverse=True)
    matched_sectors = [
        s for s in sectors
        if re.search(rf"(?<!\w){re.escape(s.lower())}(?!\w)", q)
    ]
    if matched_sectors:
        lines = []
        for sec in matched_sectors[:3]:
            sub = df[df["sector"].str.lower() == sec.lower()]
            avg_price = sub["price"].mean()
            avg_ppsf = sub["price_per_sqft"].mean()
            avg_area = sub["built_up_area"].mean()
            lines.append(
                f"**{sec.title()}** ({len(sub)} listings): "
                f"Avg price **₹{avg_price:.2f} Cr**, "
                f"Avg price/sqft **₹{avg_ppsf:,.0f}**, "
                f"Avg built-up area **{avg_area:,.0f} sq.ft.**"
            )
        return "\n\n".join(lines)

    if any(w in q for w in ("cheap", "affordable", "lowest", "budget")):
        low_sec = df.groupby("sector")["price_per_sqft"].mean().nsmallest(5)
        items = "\n".join(f"- **{s.title()}**: ₹{v:,.0f}/sq.ft." for s, v in low_sec.items())
        return f"Most affordable Gurgaon sectors (avg price/sq.ft.):\n{items}"

    if any(w in q for w in ("expensive", "costly", "top", "luxury", "highest")):
        top_sec = df.groupby("sector")["price_per_sqft"].mean().nlargest(5)
        items = "\n".join(f"- **{s.title()}**: ₹{v:,.0f}/sq.ft." for s, v in top_sec.items())
        return f"Top Gurgaon sectors by average price/sq.ft.:\n{items}"

    avg_flat = df[df["property_type"] == "flat"]["price"].mean()
    avg_house = df[df["property_type"] == "house"]["price"].mean()
    overall_ppsf = df["price_per_sqft"].mean()
    return (
        f"Here is a quick Gurgaon market snapshot from **{len(df):,} listings**:\n"
        f"- **Average Flat Price:** ₹{avg_flat:.2f} Cr\n"
        f"- **Average House Price:** ₹{avg_house:.2f} Cr\n"
        f"- **Overall Avg Price/Sqft:** ₹{overall_ppsf:,.0f}\n\n"
        "Ask about any specific sector (e.g. `sector 49`) or `cheapest` / `top` sectors for details."
    )

def property_chatbot(df):
    float_init()
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_open" not in st.session_state:
        st.session_state.chat_open = False

    def toggle_chat():
        st.session_state.chat_open = not st.session_state.chat_open

    # 1. Setup the LLM (optional if HF token/credits are available)
    chat_model = None
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if hf_token:
        try:
            llm = HuggingFaceEndpoint(
                repo_id="meta-llama/Llama-3.1-8B-Instruct",
                task="conversational",
                max_new_tokens=512,
                huggingfacehub_api_token=hf_token
            )
            chat_model = ChatHuggingFace(llm=llm)
        except Exception:
            chat_model = None

    # 2. UI Floating Button
    button_container = st.container()
    with button_container:
        st.button("💬 Chat Guide", on_click=toggle_chat, key="chat_toggle_btn")
    
    button_container.float("position:fixed; bottom: 30px; right: 30px; z-index:10000;")

    # 3. Sidebar Chat Interface
    if st.session_state.chat_open:
        with st.sidebar:
            st.title("Gurgaon Property AI 🤖")
            if st.button("Clear Chat"):
                st.session_state.messages = []
                st.rerun()
            
            st.divider()

            # Display Chat History (SAFE RENDERING)
            for message in st.session_state.messages:
                role = "user" if isinstance(message, HumanMessage) else "assistant"
                with st.chat_message(role):
                    content = message.content if hasattr(message, 'content') else str(message)
                    st.markdown(content)

            # User Input
            if user_input := st.chat_input("Ask about Gurgaon sectors..."):
                # Add user message to history
                st.session_state.messages.append(HumanMessage(content=user_input))
                with st.chat_message("user"):
                    st.markdown(user_input)

                # Generate AI Response
                with st.spinner("Analyzing market data..."):
                    bot_text = None
                    if chat_model is not None:
                        try:
                            # --- STRICT ALTERNATION LOGIC ---
                            # 1. Start with System Message
                            system_msg = SystemMessage(content="You are a Gurgaon Real Estate expert. Assist the user with sector and pricing queries.")

                            # 2. Filter history to ensure it's User -> AI -> User
                            valid_history = [system_msg]
                            for msg in st.session_state.messages:
                                if isinstance(msg, (HumanMessage, AIMessage)):
                                    # Only add if it's different from the last role added
                                    last_role = type(valid_history[-1])
                                    if type(msg) != last_role:
                                        valid_history.append(msg)

                            # Invoke LLM
                            response = chat_model.invoke(valid_history)
                            bot_text = response.content if hasattr(response, 'content') else str(response)
                        except Exception:
                            bot_text = None

                    if not bot_text:
                        bot_text = _answer_from_dataset(user_input, df)

                    # Add assistant message to history
                    st.session_state.messages.append(AIMessage(content=bot_text))

                    with st.chat_message("assistant"):
                        st.markdown(bot_text)