import streamlit as st
import joblib
import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from underthesea import word_tokenize

# --- CẤU HÌNH GIAO DIỆN ---
st.set_page_config(page_title="NLP POS Tagging Fix", layout="wide")

@st.cache_resource
def load_assets():
    try:
        model = joblib.load('/Users/macbook/Documents/stream/model.pkl')
        w2v_model = Word2Vec.load('/Users/macbook/Documents/stream/word2vec_model.bin')
        return model, w2v_model
    except Exception as e:
        st.error(f"Lỗi: {e}")
        return None, None

model, w2v_model = load_assets()

# --- BẢNG ÁNH XẠ CHUẨN (Khớp với thứ tự bảng chữ cái của nhãn XML) ---
# Mô hình của bạn có Classes: [0 1 2 3 4 5 6 7]
# Tương ứng: Adj (0), C (1), E (2), M (3), N (4), P (5), R (6), V (7)
tag_map = {
    0: {"id": "Adj", "name": "Tính từ", "color": "#00FF00"},
    1: {"id": "C",   "name": "Liên từ", "color": "#808000"},
    2: {"id": "E",   "name": "Giới từ", "color": "#008080"},
    3: {"id": "M",   "name": "Số từ",   "color": "#A52A2A"},
    4: {"id": "N",   "name": "Danh từ", "color": "#FF0000"},
    5: {"id": "P",   "name": "Đại từ", "color": "#FFA500"},
    6: {"id": "R",   "name": "Phụ từ", "color": "#800080"},
    7: {"id": "V",   "name": "Động từ", "color": "#0000FF"}
}

st.title("🏷️ Hệ thống POS")

user_input = st.text_area("Nhập văn bản:")

if st.button("Phân tích"):
    if user_input.strip() and model:
        # Tách từ (bao gồm từ ghép)
        tokens = word_tokenize(user_input)
        
        results = []
        html_output = ""

        for token in tokens:
            # Word2Vec thường lưu 'sinh viên' là 'sinh_viên'
            clean_token = token.lower().replace(" ", "_")
            
            if clean_token in w2v_model.wv:
                vector = w2v_model.wv[clean_token].reshape(1, -1)
                raw_id = model.predict(vector)[0] # Trả về số 0-7
                
                # Lấy thông tin từ mapping
                info = tag_map.get(raw_id, {"id": "?", "name": "Không xác định", "color": "#808495"})
                
                results.append({
                    "Từ": token,
                    "Mã số gốc": raw_id,
                    "Ký hiệu": info["id"],
                    "Loại từ": info["name"]
                })
                
                html_output += f'<span style="background-color:{info["color"]}; color:white; padding:5px 12px; border-radius:20px; margin:5px; display:inline-block; font-weight:bold;">{token} <small>({info["id"]})</small></span>'
            else:
                results.append({"Từ": token, "Mã số gốc": "N/A", "Ký hiệu": "OOV", "Loại từ": "Từ mới"})
                html_output += f'<span style="border:1px solid #ccc; padding:5px 12px; border-radius:20px; margin:5px; display:inline-block;">{token}</span>'

        st.subheader("Kết quả trực quan:")
        st.markdown(f'<div style="line-height:3;">{html_output}</div>', unsafe_allow_html=True)
        
        st.subheader("Bảng chi tiết (Dùng để kiểm tra lỗi):")
        st.table(pd.DataFrame(results))