import pandas as pd
import torch
import re
import html
from sentence_transformers import SentenceTransformer

import kagglehub

path = kagglehub.dataset_download("gpreda/bbc-news")
print(f"[OK] Dataset berhasil didownload ke: {path}")

df = pd.read_csv(path + "/bbc_news.csv")
print(f"[INFO] Shape raw data: {df.shape}")
print(f"[INFO] Kolom: {df.columns.tolist()}")


def clean_text_pipeline(text: str) -> str:
    """
    Membersihkan satu string teks melalui serangkaian langkah:
      A. Dekoding HTML entities (misal &amp; -> &)
      B. Menghapus URL (http/https)
      C. Menghapus tag HTML sisa (<br>, <p>, dsb.)
      D. Normalisasi whitespace
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)                      
    text = re.sub(r'http\S+', '', text)             
    text = re.sub(r'<[^>]+>', ' ', text)            
    text = re.sub(r'\s+', ' ', text).strip()        
    return text


df_clean = df.sort_values(by='pubDate', ascending=False).copy()
df_clean['pubDate'] = pd.to_datetime(df_clean['pubDate'], format='mixed', utc=True)

df_clean = df_clean.drop_duplicates(subset=['title'], keep='first')
df_clean = df_clean.drop_duplicates(subset=['description'], keep='first')

df_clean['clean_title'] = df_clean['title'].apply(clean_text_pipeline)
df_clean['clean_desc'] = df_clean['description'].apply(clean_text_pipeline)

MIN_WORDS = 5
df_clean['desc_word_count'] = df_clean['clean_desc'].apply(lambda x: len(x.split()))
df_clean = df_clean[df_clean['desc_word_count'] >= MIN_WORDS]

df_clean = df_clean.reset_index(drop=True)

print(f"\n[OK] Cleaning selesai.")
print(f"     Total baris setelah cleaning : {len(df_clean)}")
print(f"     Sisa duplikat title         : {df_clean['title'].duplicated().sum()}")
print(f"     Sisa duplikat description   : {df_clean['description'].duplicated().sum()}")

df_clean['search_context'] = df_clean['clean_title'] + ". " + df_clean['clean_desc']
print(f"\n[SAMPLE] search_context[0]:\n  {df_clean['search_context'].iloc[0][:150]}...")

print("\n[PROSES] Memulai encoding corpus — ini mungkin membutuhkan beberapa menit...")

MODEL_NAME = "all-mpnet-base-v2"
sbert_model = SentenceTransformer(MODEL_NAME)

corpus_embeddings = sbert_model.encode(
    df_clean['search_context'].tolist(),
    convert_to_tensor=True,
    show_progress_bar=True         
)

print(f"[OK] Embedding selesai. Shape: {corpus_embeddings.shape}")

DATAFRAME_PATH = "clean_df.pkl"
df_clean.to_pickle(DATAFRAME_PATH)
print(f"[OK] DataFrame disimpan ke '{DATAFRAME_PATH}' ({len(df_clean)} baris)")

EMBEDDINGS_PATH = "corpus_embeddings.pt"
torch.save(corpus_embeddings.cpu(), EMBEDDINGS_PATH)
print(f"[OK] Embeddings disimpan ke '{EMBEDDINGS_PATH}' (shape: {corpus_embeddings.shape})")

print("\n--- Validasi Ulang ---")

df_check = pd.read_pickle(DATAFRAME_PATH)
emb_check = torch.load(EMBEDDINGS_PATH, map_location="cpu")

assert len(df_check) == emb_check.shape[0], (
    f"[ERROR] Mismatch! DataFrame: {len(df_check)} baris, "
    f"Embeddings: {emb_check.shape[0]} vektor"
)

print(f"  DataFrame   : {df_check.shape}  | Kolom: {df_check.columns.tolist()}")
print(f"  Embeddings  : {emb_check.shape}")
print(f"\n[SUKSES] Kedua file siap untuk di-upload ke repo GitHub.")
print("         Selanjutnya: download 'clean_df.pkl' & 'corpus_embeddings.pt'")
print("         dari panel Files di sidebar Colab.")
