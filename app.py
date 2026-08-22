import streamlit as st
import spacy
import pandas as pd
from collections import Counter
from spacy import displacy
from streamlit.components.v1 import html as display_html

ENTITY_DESCRIPTIONS = {
    "PERSON": "People, including fictional people",
    "ORG": "Companies, agencies, institutions and organizations",
    "GPE": "Countries, cities, states",
    "LOC": "Non-GPE locations such as mountains, bodies of water",
    "DATE": "Absolute or relative dates or periods",
    "TIME": "Times smaller than a day",
    "MONEY": "Monetary values",
    "EVENT": "Named events",
    "PRODUCT": "Objects, vehicles, foods and other products",
    "NORP": "Nationalities, religious or political groups",
    "FAC": "Buildings, airports, highways, bridges and other facilities",
    "LAW": "Named documents made into laws",
    "LANGUAGE": "Any named language",
    "QUANTITY": "Measurements such as weight or distance",
    "PERCENT": "Percentage values",
    "CARDINAL": "Numerals that do not fall under another type",
    "ORDINAL": "Ordinal numbers such as first, second or third",
}

POS_DESCRIPTIONS = {
    "ADJ": "Adjective",
    "ADP": "Adposition",
    "ADV": "Adverb",
    "AUX": "Auxiliary verb",
    "CCONJ": "Coordinating conjunction",
    "DET": "Determiner",
    "INTJ": "Interjection",
    "NOUN": "Noun",
    "NUM": "Numeral",
    "PART": "Particle",
    "PRON": "Pronoun",
    "PROPN": "Proper noun",
    "PUNCT": "Punctuation",
    "SCONJ": "Subordinating conjunction",
    "SYM": "Symbol",
    "VERB": "Verb",
    "X": "Other",
}

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="News Entity Extraction System",
    page_icon="📰",
    layout="wide"
)


# ---------------------------------------------------------
# LOAD NLP MODEL
# ---------------------------------------------------------

@st.cache_resource
def load_nlp_model():
    return spacy.load("en_core_web_sm")


nlp = load_nlp_model()


# ---------------------------------------------------------
# SAMPLE NEWS ARTICLE
# ---------------------------------------------------------

SAMPLE_ARTICLE = """
Microsoft announced a new artificial intelligence research initiative
in Bengaluru on August 20, 2026. CEO Satya Nadella said the company
plans to expand its research and development operations in India.

The announcement was made during a technology conference attended by
representatives from Microsoft, Google, Amazon, and several Indian
technology organizations. The company said that the new initiative
would create more opportunities for researchers and software engineers.

The project is expected to receive an investment of $500 million over
the next three years. Officials from the Government of Karnataka also
welcomed the announcement and said that Bengaluru would continue to
develop as a major technology hub.
"""


# ---------------------------------------------------------
# ENTITY COLORS
# ---------------------------------------------------------

ENTITY_COLORS = {
    "PERSON": "#FFD6D6",
    "ORG": "#D6E8FF",
    "GPE": "#D6FFD6",
    "LOC": "#E8D6FF",
    "DATE": "#FFF0B3",
    "TIME": "#FFE0B3",
    "MONEY": "#CFF5E7",
    "EVENT": "#F5D0FE",
    "PRODUCT": "#DDEBF7",
    "NORP": "#FADBD8",
    "FAC": "#E8DAEF",
    "LAW": "#FCF3CF",
    "LANGUAGE": "#D5F5E3",
    "QUANTITY": "#D6DBDF",
    "PERCENT": "#F9E79F",
    "CARDINAL": "#EAECEE",
    "ORDINAL": "#E8DAEF",
}


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.title("⚙️ Project Controls")

st.sidebar.markdown(
    """
    ### NLP Pipeline

    1. Text Input
    2. Tokenization
    3. POS Tagging
    4. Named Entity Recognition
    5. Entity Analysis
    6. Visualization
    7. CSV Export
    """
)

st.sidebar.divider()

st.sidebar.info(
    "This application uses spaCy's pretrained English NLP model "
    "for tokenization, POS tagging and Named Entity Recognition."
)


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.title("📰 NLP-Based Automated News Entity Extraction System")

st.markdown(
    """
    Extract **people, organizations, locations, dates, events, money,
    and other named entities** from news articles using Natural Language
    Processing.
    """
)

st.divider()


# ---------------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------------

st.subheader("📄 News Article Input")

input_method = st.radio(
    "Choose input method:",
    ["Enter / Paste Article", "Use Sample Article"],
    horizontal=True
)


if input_method == "Enter / Paste Article":

    article_text = st.text_area(
        "Paste your news article below:",
        height=300,
        placeholder="Paste a news article here..."
    )

else:

    article_text = st.text_area(
        "Sample news article:",
        value=SAMPLE_ARTICLE.strip(),
        height=300
    )


# ---------------------------------------------------------
# PROCESS BUTTON
# ---------------------------------------------------------

process_button = st.button(
    "🔍 Extract Entities",
    type="primary",
    use_container_width=True
)


# ---------------------------------------------------------
# PROCESS ARTICLE
# ---------------------------------------------------------

if process_button:

    if not article_text.strip():

        st.warning("Please enter or paste a news article first.")

        st.stop()

    # Process text with spaCy
    doc = nlp(article_text)


    # -----------------------------------------------------
    # BASIC STATISTICS
    # -----------------------------------------------------

    tokens = [
        token for token in doc
        if not token.is_space
    ]

    words = [
        token for token in doc
        if not token.is_space and not token.is_punct
    ]

    sentences = list(doc.sents)

    entities = list(doc.ents)


    # -----------------------------------------------------
    # TOP STATISTICS
    # -----------------------------------------------------

    st.subheader("📊 Article Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Tokens",
            len(tokens)
        )

    with col2:
        st.metric(
            "Words",
            len(words)
        )

    with col3:
        st.metric(
            "Sentences",
            len(sentences)
        )

    with col4:
        st.metric(
            "Entities Found",
            len(entities)
        )


    st.divider()


    # -----------------------------------------------------
    # ENTITY EXTRACTION
    # -----------------------------------------------------

    st.subheader("🏷️ Extracted Named Entities")

    if entities:

        entity_data = []

        for entity in entities:

            entity_data.append(
                {
                    "Entity": entity.text,
                    "Entity Type": entity.label_,
                    "Description": ENTITY_DESCRIPTIONS.get(
                        entity.label_,
                        "Other entity type"
                    ),
                    "Start Position": entity.start_char,
                    "End Position": entity.end_char,
                }
            )

        entity_df = pd.DataFrame(entity_data)

        st.dataframe(
            entity_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No named entities were detected in the provided article."
        )


    st.divider()


    # -----------------------------------------------------
    # ENTITY COUNTS
    # -----------------------------------------------------

    st.subheader("📈 Entity Type Distribution")

    if entities:

        entity_counts = Counter(
            entity.label_
            for entity in entities
        )

        count_data = []

        for label, count in entity_counts.items():

            count_data.append(
                {
                    "Entity Type": label,
                    "Description": ENTITY_DESCRIPTIONS.get(
                        label,
                        "Other entity type"
                    ),
                    "Count": count,
                }
            )

        count_df = pd.DataFrame(count_data)

        count_df = count_df.sort_values(
            by="Count",
            ascending=False
        )

        st.dataframe(
            count_df,
            use_container_width=True,
            hide_index=True
        )


    st.divider()


    # -----------------------------------------------------
    # HIGHLIGHTED ARTICLE
    # -----------------------------------------------------

    st.subheader("🎨 Entity Visualization")

    if entities:

        entity_html = displacy.render(
            doc,
            style="ent",
            page=False
        )

        display_html(
            entity_html,
            height=400,
            scrolling=True
        )

    else:

        st.info(
            "There are no entities available for visualization."
        )


    st.divider()


    # -----------------------------------------------------
    # TOKENIZATION
    # -----------------------------------------------------

    st.subheader("🔤 Tokenization")

    token_data = []

    for token in doc:

        if not token.is_space:

            token_data.append(
                {
                    "Token": token.text,
                    "Lemma": token.lemma_,
                    "Part of Speech": token.pos_,
                    "Detailed POS": token.tag_,
                    "Is Stop Word": token.is_stop,
                    "Is Punctuation": token.is_punct,
                }
            )

    token_df = pd.DataFrame(token_data)

    st.dataframe(
        token_df,
        use_container_width=True,
        hide_index=True
    )


    st.divider()


    # -----------------------------------------------------
    # POS TAGGING
    # -----------------------------------------------------

    st.subheader("🔤 Part-of-Speech Analysis")

    pos_data = []

    for token in words:

        pos_data.append(
            {
                "Token": token.text,
                "POS": token.pos_,
                "Description": POS_DESCRIPTIONS.get(
                    token.pos_,
                    "Other"
                ),
            }
        )

    pos_df = pd.DataFrame(pos_data)

    st.dataframe(
        pos_df,
        use_container_width=True,
        hide_index=True
    )


    st.divider()


    # -----------------------------------------------------
    # ENTITY FILTER
    # -----------------------------------------------------

    st.subheader("🔎 Filter Entities")

    if entities:

        available_labels = sorted(
            set(entity.label_ for entity in entities)
        )

        selected_label = st.selectbox(
            "Select an entity type:",
            ["All"] + available_labels
        )

        if selected_label == "All":

            filtered_entities = entities

        else:

            filtered_entities = [
                entity
                for entity in entities
                if entity.label_ == selected_label
            ]

        filtered_data = []

        for entity in filtered_entities:

            filtered_data.append(
                {
                    "Entity": entity.text,
                    "Type": entity.label_,
                    "Description": ENTITY_DESCRIPTIONS.get(
                        entity.label_,
                        "Other entity type"
                    ) or "Unknown"
                }
            )

        filtered_df = pd.DataFrame(filtered_data)

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )


    st.divider()


    # -----------------------------------------------------
    # CSV DOWNLOAD
    # -----------------------------------------------------

    st.subheader("⬇️ Export Results")

    if entities:

        csv_data = entity_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Entities as CSV",
            data=csv_data,
            file_name="news_entities.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        st.info(
            "There are no entities to export."
        )


    st.success(
        "NLP processing completed successfully!"
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "NLP-Based Automated News Entity Extraction System | "
    "Python + spaCy + Streamlit"
)