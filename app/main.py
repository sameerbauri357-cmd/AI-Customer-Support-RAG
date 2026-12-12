
import streamlit as st
import ollama
import uuid
import sqlite3
import json
import csv
import io
from datetime import datetime

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# DATABASE FUNCTION

def save_complaint(
    complaint_id,
    customer_message,
    category,
    priority,
    sentiment,
    ai_response
):

    connection = sqlite3.connect("complaints.db")
    cursor = connection.cursor()

    cursor.execute("""
    INSERT INTO complaints
    (complaint_id, customer_message, category,
     priority, sentiment, ai_response)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (
        complaint_id,
        customer_message,
        category,
        priority,
        sentiment,
        ai_response
    ))

    connection.commit()
    connection.close()


# FETCH COMPLAINTS

def get_complaints():

    connection = sqlite3.connect("complaints.db")
    cursor = connection.cursor()

    cursor.execute("""
    SELECT complaint_id, customer_message, category,
           priority, sentiment, ai_response, created_at
    FROM complaints
    ORDER BY id DESC
    """)

    complaints = cursor.fetchall()

    connection.close()

    return complaints


# CREATE CSV FILE

def create_csv(complaints):

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Complaint ID",
        "Customer Message",
        "Category",
        "Priority",
        "Sentiment",
        "AI Response",
        "Created At"
    ])

    for complaint in complaints:
        writer.writerow(complaint)

    return output.getvalue().encode("utf-8-sig")


# LOAD MODELS

@st.cache_resource
def load_models():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        persist_directory="vector_db",
        embedding_function=embeddings,
        collection_name="customer_support"
    )

    return vector_store


# PAGE CONFIGURATION

st.set_page_config(
    page_title="AI Customer Support",
    page_icon="🤖",
    layout="wide"
)

st.title("AI Customer Support & Complaint Resolution")

tab1, tab2 = st.tabs([
    "Submit Complaint",
    "Complaint History"
])

vector_store = load_models()


# TAB 1: SUBMIT COMPLAINT

with tab1:

    st.subheader("Submit Customer Complaint")

    question = st.text_area(
        "Enter your question or complaint"
    )

    if st.button("Analyze") and question.strip():

        complaint_id = (
            "COMP-"
            + datetime.now().strftime("%Y%m%d")
            + "-"
            + str(uuid.uuid4())[:8].upper()
        )

        results = vector_store.similarity_search(
            question,
            k=2
        )

        context = ""

        for document in results:
            context += document.page_content + "\n"

        prompt = f"""
You are a professional AI customer support assistant.

COMPANY INFORMATION:
{context}

CUSTOMER MESSAGE:
{question}

CATEGORY:
- Product Replacement: Replacement or exchange request.
- Product Warranty: Warranty coverage question.
- Refund: Money back request.
- Delivery: Delivery or tracking question.
- General Inquiry: Other questions.

PRIORITY:
- High: Damaged product, defective product or serious complaint.
- Medium: Refund delay or delivery delay.
- Low: General information request.

SENTIMENT:
- Negative: Complaint or dissatisfaction.
- Positive: Happiness or appreciation.
- Neutral: General question without emotion.

STRICT POLICY RULES:

1. Never invent company policies.
2. Physical damage is not covered under warranty.
3. Manufacturing defects are covered under warranty.
4. Defective products can be replaced after inspection.
5. Replacement requests must be made within 7 days of delivery.
6. Products must be unused and in original packaging.
7. The 7-day period is the request window, NOT replacement delivery time.
8. Never promise replacement within 7 days.
9. Never assume damage is a manufacturing defect.
10. Never guarantee replacement eligibility without inspection.
11. Never promise unsupported actions or timelines.
12. Never leave any JSON field blank.

CUSTOMER RESPONSE:
- Be polite and professional.
- Acknowledge the problem.
- Ask for order details when necessary.
- For damaged products, request photos and delivery date.
- Check the 7-day replacement request window.
- Do not guarantee replacement eligibility.

Return valid JSON only.
Do not use Markdown.

Use exactly these six keys:
{{
    "category": "Product Replacement",
    "priority": "High",
    "sentiment": "Negative",
    "suggested_resolution": "Your suggested resolution",
    "customer_response": "Your customer response",
    "summary": "Short complaint summary"
}}
"""

        with st.spinner("Analyzing complaint..."):

            response = ollama.chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                format="json",
                options={"temperature": 0}
            )

        analysis = json.loads(
            response["message"]["content"]
        )

        category = analysis["category"]
        priority = analysis["priority"]
        sentiment = analysis["sentiment"]

        suggested_resolution = analysis["suggested_resolution"]
        customer_response = analysis["customer_response"]
        summary = analysis["summary"]

        ai_response = f"""
Summary:
{summary}

Suggested Resolution:
{suggested_resolution}

Customer Response:
{customer_response}
"""

        save_complaint(
            complaint_id,
            question,
            category,
            priority,
            sentiment,
            ai_response
        )

        st.success("Complaint ID: " + complaint_id)

        st.subheader("Complaint Analysis")

        st.write("**Summary:**", summary)
        st.write("**Category:**", category)
        st.write("**Priority:**", priority)
        st.write("**Sentiment:**", sentiment)

        st.subheader("Suggested Resolution")
        st.write(suggested_resolution)

        st.subheader("Customer Response")
        st.write(customer_response)

        st.success("Complaint saved successfully!")

        with st.expander("Retrieved Company Information"):

            for document in results:
                st.write(document.page_content)
                st.write("---")


# TAB 2: COMPLAINT HISTORY

with tab2:

    st.subheader("Complaint History Dashboard")

    complaints = get_complaints()

    # VALID COMPLAINTS

    valid_complaints = [
        c for c in complaints
        if c[2] != "See AI Analysis"
        and c[3] in ["High", "Medium", "Low"]
        and c[4] in ["Positive", "Negative", "Neutral"]
    ]

    total = len(valid_complaints)

    high = sum(1 for c in valid_complaints if c[3] == "High")
    medium = sum(1 for c in valid_complaints if c[3] == "Medium")
    low = sum(1 for c in valid_complaints if c[3] == "Low")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Valid Complaints", total)
    col2.metric("High Priority", high)
    col3.metric("Medium Priority", medium)
    col4.metric("Low Priority", low)

    st.divider()

    # SEARCH

    search = st.text_input("Search by Complaint ID")

    # FILTERS

    col1, col2, col3 = st.columns(3)

    with col1:
        priority_filter = st.selectbox(
            "Filter by Priority",
            ["All", "High", "Medium", "Low"]
        )

    with col2:
        category_filter = st.selectbox(
            "Filter by Category",
            [
                "All",
                "Product Replacement",
                "Product Warranty",
                "Refund",
                "Delivery",
                "General Inquiry"
            ]
        )

    with col3:
        sentiment_filter = st.selectbox(
            "Filter by Sentiment",
            ["All", "Negative", "Neutral", "Positive"]
        )

    # APPLY FILTERS

    filtered = complaints

    if search.strip():
        filtered = [
            c for c in filtered
            if search.lower() in c[0].lower()
        ]

    if priority_filter != "All":
        filtered = [
            c for c in filtered
            if c[3] == priority_filter
        ]

    if category_filter != "All":
        filtered = [
            c for c in filtered
            if c[2] == category_filter
        ]

    if sentiment_filter != "All":
        filtered = [
            c for c in filtered
            if c[4] == sentiment_filter
        ]

    st.write("Matching Complaints:", len(filtered))

    # CSV DOWNLOAD

    st.subheader("Export Complaint Reports")

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="Download All Complaints CSV",
            data=create_csv(complaints),
            file_name="all_complaints.csv",
            mime="text/csv"
        )

    with col2:

        st.download_button(
            label="Download Filtered Complaints CSV",
            data=create_csv(filtered),
            file_name="filtered_complaints.csv",
            mime="text/csv"
        )

    # DISPLAY HISTORY

    for complaint in filtered:

        with st.expander(
            complaint[0] + " | " + complaint[3]
        ):

            st.write("**Customer Message:**", complaint[1])
            st.write("**Category:**", complaint[2])
            st.write("**Priority:**", complaint[3])
            st.write("**Sentiment:**", complaint[4])
            st.write("**Date:**", complaint[6])

            st.write("**AI Response:**")
            st.write(complaint[5])
