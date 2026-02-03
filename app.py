import streamlit as st
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
import time


# export
DATAFRAME_PATH  = "clean_df.pkl"
EMBEDDINGS_PATH = "corpus_embeddings_fast.pt"

# Model identifiers
SBERT_MODEL_NAME      = "all-mpnet-base-v2"
SUMMARIZER_MODEL_NAME = "sshleifer/distilbart-cnn-12-6"   # Ringan vs bart-large-cnn

# Hyperparameter retrieval
TOP_K               = 5
SIMILARITY_THRESHOLD = 0.25


@st.cache_data(show_spinner="📂 Memuat dataset...")
def load_dataframe() -> pd.DataFrame:
    """Load DataFrame yang sudah dibersihkan dari file pickle."""
    return pd.read_pickle(DATAFRAME_PATH)


@st.cache_resource(show_spinner="🔋 Memuat embedding corpus...")
def load_embeddings() -> torch.Tensor:
    """
    Load tensor embedding dari file .pt.
    map_location='cpu' memastikan tensor bisa dibaca meskipun
    file asalnya di-save dari mesin dengan GPU.
    """
    embeddings = torch.load(EMBEDDINGS_PATH, map_location="cpu")
    return embeddings.cpu() if embeddings.is_cuda else embeddings


@st.cache_resource(show_spinner="🤖 Memuat model SBERT...")
def load_sbert_model() -> SentenceTransformer:
    """Load model sentence-transformers untuk encoding query."""
    return SentenceTransformer(SBERT_MODEL_NAME)


@st.cache_resource(show_spinner="📝 Memuat model Summarizer...")
def load_summarizer() -> pipeline:
    """Load HuggingFace summarization pipeline (distilbart)."""
    return pipeline("summarization", model=SUMMARIZER_MODEL_NAME)


def retrieve_documents(
    query: str,
    sbert_model: SentenceTransformer,
    corpus_embeddings: torch.Tensor,
    df: pd.DataFrame,
    top_k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[dict]:
    """
    Tahap RETRIEVAL: Encode query → Cosine Similarity → Filter threshold.

    Returns:
        List of dict, setiap item berisi:
            - rank (int)
            - score (float)
            - title, description, pubDate, link (str)
        Kosong jika tidak ada dokumen yang melewati threshold.
    """

    query_vector = sbert_model.encode(query, convert_to_tensor=True).to(torch.float16).cpu()
    
    similarity_scores = util.cos_sim(query_vector, corpus_embeddings.cpu())[0]

    top_results = torch.topk(similarity_scores, k=top_k)

    retrieved = []
    rank = 1

    for score_tensor, idx_tensor in zip(top_results[0], top_results[1]):
        score = score_tensor.item()
        idx   = idx_tensor.item()

        if score < threshold:
            continue

        row = df.iloc[idx]
        retrieved.append({
            "rank":        rank,
            "score":       round(score, 4),
            "title":       row["title"],
            "description": row["description"],
            "pubDate":     str(row["pubDate"]),
            "link":        row["link"],
        })
        rank += 1

    return retrieved


def generate_summary(
    documents: list[dict],
    summarizer_pipeline: pipeline,
) -> str:
    """
    Tahap GENERATION: Gabungkan deskripsi dokumen → Ringkas dengan BART.

    Logika dynamic min/max length identik dengan notebook Colab Anda:
      - max_length = 60% dari total kata input (min 30)
      - min_length = 20% dari total kata input (min 10)
      - Pastikan max > min, jika tidak: max = min + 10

    Returns:
        String ringkasan. Kosong jika summarizer gagal.
    """

    combined_text = " ".join(doc["description"] for doc in documents)
    input_word_count = len(combined_text.split())

    dynamic_max = int(input_word_count * 0.6)
    dynamic_min = int(input_word_count * 0.2)

    if dynamic_max < 30:
        dynamic_max = 30
    if dynamic_min < 10:
        dynamic_min = 10
    if dynamic_max <= dynamic_min:
        dynamic_max = dynamic_min + 10

    try:
        output = summarizer_pipeline(
            combined_text,
            max_length=dynamic_max,
            min_length=dynamic_min,
            do_sample=False,         
        )
        return output[0]["summary_text"]

    except Exception as e:
        st.warning(f"⚠️ Summarization gagal ({e}). Tampilkan konteks asli sebagai fallback.")
        fallback = combined_text[:800]
        return fallback + "..." if len(combined_text) > 800 else fallback


def render_header():
    """Render bagian header aplikasi."""
    st.markdown(
        """
        <style>
            /* --- Font Google Import --- */
            @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=Inter:wght@300;400;500;600&display=swap');

            /* --- Global Reset & Background --- */
            .stApp {
                background: #f0efe8;
                font-family: 'Inter', sans-serif;
            }

            /* --- Header Block --- */
            .rag-header {
                background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
                padding: 48px 32px 40px;
                border-radius: 0 0 24px 24px;
                margin: -16px -16px 32px;
                text-align: center;
                position: relative;
                overflow: hidden;
            }
            .rag-header::before {
                content: '';
                position: absolute;
                top: -60px; right: -60px;
                width: 220px; height: 220px;
                border-radius: 50%;
                background: rgba(229, 160, 60, 0.12);
            }
            .rag-header::after {
                content: '';
                position: absolute;
                bottom: -40px; left: -40px;
                width: 160px; height: 160px;
                border-radius: 50%;
                background: rgba(229, 160, 60, 0.08);
            }
            .rag-header h1 {
                font-family: 'DM Serif Display', serif;
                font-size: 2.6rem;
                color: #ffffff;
                margin: 0 0 4px;
                font-weight: 400;
                position: relative; z-index: 1;
            }
            .rag-header h1 span {
                color: #e5a03c;
            }
            .rag-header p {
                color: #8a9bb5;
                font-size: 0.95rem;
                margin: 0;
                font-weight: 300;
                letter-spacing: 0.3px;
                position: relative; z-index: 1;
            }

            /* --- Search Bar Wrapper --- */
            .search-wrapper {
                max-width: 720px;
                margin: 0 auto 8px;
            }
            .search-wrapper .stTextInput label {
                font-size: 0.82rem;
                font-weight: 600;
                color: #4a4a4a;
                text-transform: uppercase;
                letter-spacing: 1px;
                margin-bottom: 6px;
            }
            .search-wrapper input {
                border: 2px solid #d9d5c8 !important;
                border-radius: 12px !important;
                padding: 14px 18px !important;
                font-size: 1.05rem !important;
                background: #fff !important;
                transition: border-color 0.2s;
            }
            .search-wrapper input:focus {
                border-color: #e5a03c !important;
                box-shadow: 0 0 0 3px rgba(229,160,60,0.15) !important;
            }

            /* --- Button --- */
            .stButton button {
                background: linear-gradient(135deg, #1a1a2e, #0f3460) !important;
                color: #fff !important;
                border: none !important;
                border-radius: 10px !important;
                padding: 12px 28px !important;
                font-size: 0.95rem !important;
                font-weight: 600 !important;
                cursor: pointer;
                transition: transform 0.15s, box-shadow 0.2s;
            }
            .stButton button:hover {
                transform: translateY(-1px);
                box-shadow: 0 4px 14px rgba(26,26,46,0.35) !important;
            }
            .stButton button:active {
                transform: translateY(0px);
            }

            /* --- Section Labels --- */
            .section-label {
                font-size: 0.78rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 1.5px;
                color: #e5a03c;
                margin-bottom: 10px;
                display: flex;
                align-items: center; gap: 8px;
            }
            .section-label::after {
                content: '';
                flex: 1;
                height: 1px;
                background: #ddd9d0;
            }

            /* --- Summary Card --- */
            .summary-card {
                background: #fff;
                border-radius: 16px;
                padding: 24px 22px;
                box-shadow: 0 2px 12px rgba(0,0,0,0.06);
                border: 1px solid #ebe8e0;
                position: relative;
            }
            .summary-card .quote-mark {
                font-family: 'DM Serif Display', serif;
                font-size: 3rem;
                color: #e5a03c;
                line-height: 1;
                margin-bottom: -12px;
                opacity: 0.7;
            }
            .summary-card p {
                font-size: 1rem;
                line-height: 1.7;
                color: #2d2d2d;
                margin: 0;
            }
            .summary-card .source-count {
                margin-top: 16px;
                padding-top: 12px;
                border-top: 1px solid #ebe8e0;
                font-size: 0.8rem;
                color: #7a7a7a;
            }

            /* --- Score Badge --- */
            .score-badge {
                display: inline-block;
                background: #f5f0e8;
                color: #8a6d2b;
                font-size: 0.75rem;
                font-weight: 600;
                padding: 3px 10px;
                border-radius: 20px;
                margin-left: 8px;
            }

            /* --- Expander Styling --- */
            .stExpander {
                border: 1px solid #e2ddd4 !important;
                border-radius: 10px !important;
                margin-bottom: 8px !important;
                background: #fff !important;
            }
            .stExpander summary {
                font-weight: 600 !important;
                color: #1a1a2e !important;
                font-size: 0.93rem !important;
            }
            .stExpander p {
                font-size: 0.9rem;
                color: #4a4a4a;
                line-height: 1.6;
            }

            /* --- Empty State --- */
            .empty-state {
                text-align: center;
                padding: 56px 24px;
                background: #fff;
                border-radius: 16px;
                border: 2px dashed #d9d5c8;
            }
            .empty-state .icon { font-size: 2.8rem; margin-bottom: 12px; }
            .empty-state h3 {
                font-family: 'DM Serif Display', serif;
                font-size: 1.3rem; color: #1a1a2e;
                margin: 0 0 6px; font-weight: 400;
            }
            .empty-state p {
                color: #7a7a7a; font-size: 0.88rem;
                margin: 0; max-width: 340px; margin: 0 auto;
            }

            /* --- No Result Warning --- */
            .no-result-box {
                background: #fef3cd;
                border: 1px solid #ffc107;
                border-radius: 12px;
                padding: 18px 20px;
                margin-top: 8px;
            }
            .no-result-box h4 { color: #856404; margin: 0 0 4px; font-size: 0.95rem; }
            .no-result-box p  { color: #856404; margin: 0; font-size: 0.85rem; }

            /* --- Tip Box --- */
            .tip-box {
                background: #eef2ff;
                border: 1px solid #c7d2fe;
                border-radius: 10px;
                padding: 12px 16px;
                margin-top: 12px;
            }
            .tip-box p { color: #4338ca; font-size: 0.82rem; margin: 0; line-height: 1.5; }

            /* --- Hide default Streamlit footer --- */
            .reportview-container .main footer { visibility: hidden; }
            #MainMenu { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="rag-header">
            <h1>📰 BBC News <span>RAG</span> Search</h1>
            <p>Retrieval-Augmented Generation · Powered by SBERT + DistilBART</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state_left():
    """State kosong untuk kolom kiri sebelum pencarian dilakukan."""
    st.markdown(
        """
        <div class="empty-state">
            <div class="icon">🤖</div>
            <h3>Ringkasan AI</h3>
            <p>Ringkasan akan muncul di sini setelah Anda melakukan pencarian.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state_right():
    """State kosong untuk kolom kanan sebelum pencarian dilakukan."""
    st.markdown(
        """
        <div class="empty-state">
            <div class="icon">📄</div>
            <h3>Referensi Artikel</h3>
            <p>Artikel sumber akan ditampilkan di sini.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

def main():
    st.set_page_config(
        page_title="BBC News RAG Search",
        page_icon="📰",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    render_header()

    df              = load_dataframe()
    embeddings      = load_embeddings()
    sbert_model     = load_sbert_model()
    summarizer      = load_summarizer()

    st.markdown('<div class="search-wrapper">', unsafe_allow_html=True)
    query = st.text_input(
        "Cari topik berita",
        placeholder="Contoh: Arsenal Premier League, Iraq war, ekonomi Indonesia ...",
        max_chars=200,
        label_visibility="visible",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    col_btn = st.columns([3, 2, 3])
    with col_btn[1]:
        search_clicked = st.button("🔍  Cari Berita", use_container_width=True)

    st.markdown('<div style="text-align:center; margin-top:2px;">', unsafe_allow_html=True)
    example_queries = ["Arsenal Premier League", "Iraq War", "Technology Trends", "Tony Blair Politics"]
    cols_ex = st.columns(len(example_queries))
    for col, ex in zip(cols_ex, example_queries):
        if col.button(ex, use_container_width=True, key=f"ex_{ex}"):
            st.session_state["quick_query"] = ex
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    if "quick_query" in st.session_state:
        query = st.session_state.pop("quick_query")
        search_clicked = True   

    st.markdown('<hr style="border:none; border-top:1px solid #ddd9d0; margin:20px 0 24px;">', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.05, 0.95], gap="large")

    if not search_clicked or not query.strip():
        with col_left:
            render_empty_state_left()
        with col_right:
            render_empty_state_right()
        return                         

    with st.spinner("⏳ Mencari & meringkas berita ..."):
        t_start = time.time()

        results = retrieve_documents(
            query=query.strip(),
            sbert_model=sbert_model,
            corpus_embeddings=embeddings,
            df=df,
            top_k=TOP_K,
            threshold=SIMILARITY_THRESHOLD,
        )

        summary_text = ""
        if results:
            summary_text = generate_summary(results, summarizer)

        elapsed = time.time() - t_start  

    if not results:
        with col_left:
            st.markdown(
                """
                <div class="no-result-box">
                    <h4>⚠️ Tidak Ditemukan Hasil</h4>
                    <p>Tidak ada artikel yang memiliki relevansi di atas threshold (0.25)
                       untuk query Anda. Coba gunakan kata kunci yang lebih umum atau
                       topik yang ada di dataset BBC News.</p>
                </div>
                <div class="tip-box">
                    <p><strong>💡 Tips:</strong> Dataset ini mencakup berita BBC dari 2004–2005.
                    Topik yang tersedia meliputi <em>bisnis, teknologi, hiburan, politik,
                    dan olahraga</em>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_right:
            render_empty_state_right()
        return

    with col_left:
        st.markdown(
            '<div class="section-label">✨ Ringkasan AI</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="summary-card">
                <div class="quote-mark">"</div>
                <p>{summary_text}</p>
                <div class="source-count">
                    📎 Ringkasan dari <strong>{len(results)}</strong> artikel
                    &nbsp;|&nbsp; ⚡ Waktu pencarian: <strong>{elapsed:.2f}s</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="tip-box" style="margin-top:14px;">
                <p><strong>📌 Catatan:</strong> Ringkasan ini dihasilkan <em>murni</em>
                dari konten artikel yang ditemukan (grounded). Model tidak menambahkan
                informasi dari luar sumber.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            '<div class="section-label">📰 Referensi Artikel Sumber</div>',
            unsafe_allow_html=True,
        )

        for doc in results:
            expander_label = f"#{doc['rank']}  {doc['title']}"

            with st.expander(expander_label, expanded=(doc["rank"] == 1)):
                st.markdown(
                    f'<span class="score-badge">Relevansi: {doc["score"]:.4f}</span>',
                    unsafe_allow_html=True,
                )

                st.markdown(f"<p>{doc['description']}</p>", unsafe_allow_html=True)

                st.markdown(
                    f"""
                    <div style="margin-top:8px; font-size:0.8rem; color:#7a7a7a;">
                        📅 Publikasi: {doc['pubDate'][:10]}
                        &nbsp;&nbsp;|&nbsp;&nbsp;
                        🔗 <a href="{doc['link']}" target="_blank" style="color:#0f3460; font-weight:600;">
                            Baca artikel asli
                        </a>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
