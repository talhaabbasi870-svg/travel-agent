import os
import streamlit as st
from openai import OpenAI

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"

st.set_page_config(page_title="AI Travel Agent", page_icon="🧭", layout="wide")
st.title("AI Travel Agent")
st.caption(
    "Plan multi-day trips with weather guidance, budget splits, and tour details "
    "using `openai/gpt-oss-120b`."
)

with st.sidebar:
    st.header("API & Model Settings")
    api_key = (
        os.getenv("GROQ_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or st.text_input(
            "API Key (`GROQ_API_KEY`)",
            type="password",
            help="Set GROQ_API_KEY in your environment or paste a key from Groq Console.",
        )
    )
    base_url = st.text_input(
        "Base URL",
        value=os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL,
        help="OpenAI-compatible endpoint URL.",
    )
    model_name = st.text_input(
        "Model",
        value=os.getenv("LLM_MODEL") or DEFAULT_MODEL,
        help="Defaults to openai/gpt-oss-120b.",
    )

col1, col2 = st.columns(2)
with col1:
    starting_from = st.text_input(
        "Starting From",
        placeholder="e.g., Islamabad, Pakistan",
    )
    days = st.number_input(
        "Number of Days",
        min_value=1,
        max_value=30,
        value=5,
        step=1,
    )
    budget = st.text_input(
        "Budget",
        placeholder="e.g., PKR 150,000 or $800 total",
    )

with col2:
    destination = st.text_input(
        "Destination",
        placeholder="e.g., Hunza Valley, Pakistan",
    )
    travel_month = st.selectbox(
        "Travel Month / Season",
        [
            "Not specified",
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ],
    )
    preferences = st.text_area(
        "Preferences",
        placeholder="e.g., Scenic viewpoints, local food, moderate hiking, family-friendly, avoid long night drives",
        height=100,
    )


def build_prompt(
    origin: str,
    dest: str,
    num_days: int,
    trip_budget: str,
    month: str,
    prefs: str,
) -> str:
    return f"""Create a complete, practical tour plan with the following details:
- Starting From: {origin}
- Destination: {dest}
- Duration: {num_days} days
- Budget: {trip_budget}
- Travel Month/Season: {month}
- Preferences: {prefs or "General sightseeing and local food"}

Structure the response with clear Markdown headings:
1. **Trip Overview & Route Summary** (how to get from origin to destination, travel time notes)
2. **Weather Conditions & What to Expect** (expected temperature range, precipitation, road/season advisories; clearly note that live forecasts should be checked before departure)
3. **Estimated Budget Breakdown** (transport, accommodation, food, activities, buffer vs. stated budget)
4. **Day-by-Day Tour Plan** (Day 1 to Day {num_days} with morning, afternoon, evening, and estimated daily spend)
5. **Accommodation & Dining Recommendations** (options aligned with the budget and preferences)
6. **Tour Logistics, Packing & Safety Checklist** (documents, gear, connectivity, local tips)
"""


if st.button("Generate Travel Plan", type="primary"):
    if not api_key:
        st.error("Please provide an API key in the sidebar or via GROQ_API_KEY.")
    elif not starting_from.strip() or not destination.strip():
        st.error("Please enter both Starting From and Destination.")
    elif not budget.strip():
        st.error("Please enter a budget.")
    elif not model_name.strip():
        st.error("Please enter a model identifier.")
    else:
        try:
            client = OpenAI(
                api_key=api_key.strip(),
                base_url=base_url.strip(),
            )
            prompt = build_prompt(
                origin=starting_from.strip(),
                dest=destination.strip(),
                num_days=int(days),
                trip_budget=budget.strip(),
                month=travel_month,
                prefs=preferences.strip(),
            )

            st.divider()
            with st.spinner("Building your itinerary..."):
                stream = client.chat.completions.create(
                    model=model_name.strip(),
                    temperature=0.5,
                    stream=True,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an experienced AI Travel Agent. Provide accurate, "
                                "realistic, well-structured tour plans without inventing "
                                "guaranteed live prices or real-time weather."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                )

                chunks = []
                placeholder = st.empty()
                for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        chunks.append(delta)
                        placeholder.markdown("".join(chunks))

                st.session_state["travel_plan"] = "".join(chunks)
                st.session_state["plan_dest"] = destination.strip()
        except Exception as exc:
            st.error(f"Failed to generate travel plan: {exc}")

plan_text = st.session_state.get("travel_plan")
if plan_text:
    safe_name = (st.session_state.get("plan_dest") or "trip").lower().replace(" ", "_")
    st.download_button(
        label="Download Itinerary (.md)",
        data=plan_text,
        file_name=f"{safe_name}_travel_plan.md",
        mime="text/markdown",
    )