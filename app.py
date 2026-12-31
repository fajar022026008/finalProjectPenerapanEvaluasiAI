import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ---------------------------------------------------------
# KONFIGURASI HALAMAN
# ---------------------------------------------------------
st.set_page_config(
    page_title="Early Warning System — Deteksi Dropout Mahasiswa",
    page_icon="🎓",
    layout="wide",
)

ARTIFACTS_DIR = "audit_artifacts"

# ---------------------------------------------------------
# FUNGSI HELPER LOAD ARTEFAK
# ---------------------------------------------------------
@st.cache_resource
def load_model_and_meta():
    model_path = os.path.join(ARTIFACTS_DIR, "dropout_model.joblib")
    meta_path = os.path.join(ARTIFACTS_DIR, "model_metadata.json")
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        return None, None
    model = joblib.load(model_path)
    with open(meta_path, "r") as f:
        meta = json.load(f)
    return model, meta


def load_csv_if_exists(filename):
    path = os.path.join(ARTIFACTS_DIR, filename)
    return pd.read_csv(path) if os.path.exists(path) else None


def load_json_if_exists(filename):
    path = os.path.join(ARTIFACTS_DIR, filename)
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def render_html_report(filename, height=650):
    path = os.path.join(ARTIFACTS_DIR, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            html_content = f.read()
        components.html(html_content, height=height, scrolling=True)
    else:
        st.warning(f"File laporan `{filename}` belum ditemukan di folder `{ARTIFACTS_DIR}/`.")


def find_col(columns, keyword):
    kw = keyword.lower()
    matches = [c for c in columns if kw in c.lower()]
    return matches[0] if matches else None


def classify_risk(prob, threshold):
    if prob >= threshold:
        return "Tinggi (Prioritas Konseling)", "🔴"
    elif prob >= max(0.20, threshold * 0.65):
        return "Sedang (Pemantauan Rutin)", "🟠"
    return "Rendah (Normal)", "🟢"


def generate_recommendations(row_dict, cols_map, prob, threshold):
    triggers = []
    actions = []

    c_sem1_app = cols_map.get("sem1_app")
    c_sem2_app = cols_map.get("sem2_app")
    c_sem1_grd = cols_map.get("sem1_grd")
    c_sem2_grd = cols_map.get("sem2_grd")
    c_tuition = cols_map.get("tuition")
    c_debtor = cols_map.get("debtor")

    if c_sem1_app and row_dict[c_sem1_app] <= 3:
        triggers.append(f"Jumlah mata kuliah lulus Semester 1 rendah ({row_dict[c_sem1_app]:.0f})")
        actions.append("Evaluasi beban SKS dan jadwalkan pendampingan belajar dengan dosen wali.")
    if c_sem2_app and row_dict[c_sem2_app] <= 3:
        triggers.append(f"Jumlah mata kuliah lulus Semester 2 rendah ({row_dict[c_sem2_app]:.0f})")
        actions.append("Tinjau kendala akademik semester berjalan dan tawarkan program mentoring.")
    if c_sem2_grd and row_dict[c_sem2_grd] < 10.5:
        triggers.append(f"Rata-rata nilai Semester 2 di bawah ambang aman ({row_dict[c_sem2_grd]:.1f})")
    if c_tuition and row_dict[c_tuition] == 0:
        triggers.append("Status pembayaran UKT/SPP tercatat belum lunas")
        actions.append("Hubungkan mahasiswa dengan bagian keuangan/beasiswa untuk opsi cicilan atau bantuan UKT.")
    if c_debtor and row_dict[c_debtor] == 1:
        triggers.append("Tercatat memiliki tunggakan biaya (Debtor = Ya)")
        actions.append("Verifikasi status finansial secara empatik tanpa stigma sebelum mengambil langkah akademik.")

    if not triggers:
        if prob >= threshold:
            triggers.append("Kombinasi multi-faktor akademik & demografis mendorong probabilitas risiko.")
            actions.append("Lakukan sesi konsultasi 1-on-1 untuk menggali kendala non-akademik/pribadi.")
        else:
            triggers.append("Tidak ada indikator risiko kritis yang menonjol.")
            actions.append("Lanjutkan pemantauan akademik standar per semester.")

    return triggers, actions


# ---------------------------------------------------------
# LOAD MODEL & METADATA
# ---------------------------------------------------------
model, meta = load_model_and_meta()

st.title("🎓 University Student Dropout Early Warning System")
st.caption(
    "Prototipe Low-Code AI & Portofolio Audit Tiga Lapis (Mökander et al., 2023) | "
    "Dataset Publik Anonim UCI ID 697 | Monitoring: Evidently 0.7"
)

st.info(
    "**Prinsip Tata Kelola (Human-in-the-Loop):** Sistem ini dirancang **hanya sebagai alat bantu pendukung keputusan** "
    "bagi dosen wali dan konselor untuk menawarkan dukungan akademik/finansial lebih dini. "
    "Skor risiko **dilarang** digunakan untuk sanksi otomatis, DO otomatis, atau pencabutan beasiswa."
)

if model is None or meta is None:
    st.error(
        f"File `dropout_model.joblib` atau `model_metadata.json` tidak ditemukan di folder `{ARTIFACTS_DIR}/`. "
        "Pastikan Anda sudah menjalankan notebook Google Colab dan mengekstrak `capstone_audit_artifacts.zip` "
        "ke dalam folder `audit_artifacts/`."
    )
    st.stop()

FEATS = meta["feature_columns"]
MEDIANS = meta["feature_medians"]
CHOSEN_THR = float(meta["chosen_threshold"])
TEST_METRICS = meta.get("test_metrics", {})
REF_METRICS = meta.get("reference_metrics", {})

# Pemetaan kolom utama untuk form interaktif & catatan rekomendasi
COLS_MAP = {
    "sem1_enr": find_col(FEATS, "1st sem (enrolled)"),
    "sem1_app": find_col(FEATS, "1st sem (approved)"),
    "sem1_grd": find_col(FEATS, "1st sem (grade)"),
    "sem2_enr": find_col(FEATS, "2nd sem (enrolled)"),
    "sem2_app": find_col(FEATS, "2nd sem (approved)"),
    "sem2_grd": find_col(FEATS, "2nd sem (grade)"),
    "tuition": find_col(FEATS, "tuition"),
    "debtor": find_col(FEATS, "debtor"),
    "scholarship": find_col(FEATS, "scholarship"),
    "age": find_col(FEATS, "age at enrollment"),
    "gender": find_col(FEATS, "gender"),
    "adm_grade": find_col(FEATS, "admission grade"),
}

# Sidebar ringkasan status sistem
with st.sidebar:
    st.header("Ringkasan Sistem")
    st.metric("Model Aktif", meta.get("model_name", "HGB_All"))
    # Ganti st.metric Threshold menjadi slider interaktif:
    CHOSEN_THR = st.slider(
        "Threshold Risiko Tinggi (Simulasi Live)",
        min_value=0.10, max_value=0.90,
        value=float(meta["chosen_threshold"]), step=0.05
    )
    if TEST_METRICS:
        st.metric("Test Recall (Dropout)", f"{TEST_METRICS.get('recall_dropout', 0):.1%}")
        st.metric("Test ROC-AUC", f"{TEST_METRICS.get('roc_auc', 0):.3f}")
    st.divider()
    st.markdown(
        "**Putusan Audit:**\n"
        "🟡 **Deploy with Conditions**\n\n"
        "Pilot terbatas 1 semester dengan pengawasan dosen wali dan monitoring drift Evidently 0.7."
    )

# ---------------------------------------------------------
# 4 TAB UTAMA
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Simulasi Individual (Live)",
    "2. Batch Upload CSV",
    "3. Audit 3 Lapis & Evidently 0.7",
    "4. Putusan Audit (Defense)",
])

# =========================================================
# TAB 1: PREDIKSI INDIVIDUAL (LIVE TASK)
# =========================================================
with tab1:
    st.subheader("Simulasi Penilaian Risiko Mahasiswa (Individual)")
    st.write(
        "Masukkan indikator akademik dan finansial utama mahasiswa di bawah ini. "
        "Fitur pendukung lainnya otomatis diisi nilai median kohort referensi agar proses input cepat."
    )

    with st.form("individual_form"):
        col_a, col_b, col_c = st.columns(3)
        user_input = dict(MEDIANS)  # mulai dari nilai median semua 36 fitur

        with col_a:
            st.markdown("**Akademik Semester 1**")
            if COLS_MAP["sem1_enr"]:
                user_input[COLS_MAP["sem1_enr"]] = st.number_input(
                    "Mata Kuliah Diambil (Sem 1)", 0, 26, int(round(MEDIANS[COLS_MAP["sem1_enr"]]))
                )
            if COLS_MAP["sem1_app"]:
                user_input[COLS_MAP["sem1_app"]] = st.number_input(
                    "Mata Kuliah Lulus (Sem 1)", 0, 26, int(round(MEDIANS[COLS_MAP["sem1_app"]]))
                )
            if COLS_MAP["sem1_grd"]:
                user_input[COLS_MAP["sem1_grd"]] = st.slider(
                    "Rata-rata Nilai Sem 1 (Skala 0–20)", 0.0, 20.0,
                    float(round(MEDIANS[COLS_MAP["sem1_grd"]], 1)), 0.5
                )

        with col_b:
            st.markdown("**Akademik Semester 2**")
            if COLS_MAP["sem2_enr"]:
                user_input[COLS_MAP["sem2_enr"]] = st.number_input(
                    "Mata Kuliah Diambil (Sem 2)", 0, 26, int(round(MEDIANS[COLS_MAP["sem2_enr"]]))
                )
            if COLS_MAP["sem2_app"]:
                user_input[COLS_MAP["sem2_app"]] = st.number_input(
                    "Mata Kuliah Lulus (Sem 2)", 0, 26, int(round(MEDIANS[COLS_MAP["sem2_app"]]))
                )
            if COLS_MAP["sem2_grd"]:
                user_input[COLS_MAP["sem2_grd"]] = st.slider(
                    "Rata-rata Nilai Sem 2 (Skala 0–20)", 0.0, 20.0,
                    float(round(MEDIANS[COLS_MAP["sem2_grd"]], 1)), 0.5
                )

        with col_c:
            st.markdown("**Finansial & Profil Masuk**")
            if COLS_MAP["tuition"]:
                tuition_opt = st.selectbox("Pembayaran UKT/SPP Lancar?", ["Ya (1)", "Tidak (0)"], index=0)
                user_input[COLS_MAP["tuition"]] = 1.0 if "Ya" in tuition_opt else 0.0
            if COLS_MAP["debtor"]:
                debtor_opt = st.selectbox("Memiliki Tunggakan (Debtor)?", ["Tidak (0)", "Ya (1)"], index=0)
                user_input[COLS_MAP["debtor"]] = 1.0 if "Ya" in debtor_opt else 0.0
            if COLS_MAP["scholarship"]:
                sch_opt = st.selectbox("Penerima Beasiswa?", ["Tidak (0)", "Ya (1)"], index=0)
                user_input[COLS_MAP["scholarship"]] = 1.0 if "Ya" in sch_opt else 0.0
            if COLS_MAP["age"]:
                user_input[COLS_MAP["age"]] = st.number_input(
                    "Usia Saat Masuk (Tahun)", 17, 65, int(round(MEDIANS[COLS_MAP["age"]]))
                )
            if COLS_MAP["adm_grade"]:
                user_input[COLS_MAP["adm_grade"]] = st.slider(
                    "Nilai Seleksi Masuk (Skala 95–190)", 95.0, 190.0,
                    float(round(MEDIANS[COLS_MAP["adm_grade"]], 1)), 1.0
                )

        submitted = st.form_submit_button("🔍 Hitung Risiko Dropout", type="primary")

    if submitted:
        input_df = pd.DataFrame([user_input])[FEATS]
        prob = float(model.predict_proba(input_df)[0, 1])
        tier_label, emoji = classify_risk(prob, CHOSEN_THR)
        triggers, actions = generate_recommendations(user_input, COLS_MAP, prob, CHOSEN_THR)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilitas Dropout", f"{prob:.1%}")
        m2.metric("Kategori Risiko", f"{emoji} {tier_label}")
        m3.metric("Ambang Keputusan (Threshold)", f"{CHOSEN_THR:.2f}")

        st.progress(min(max(prob, 0.0), 1.0))

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Indikator Pemicu Utama")
            for t in triggers:
                st.write(f"- {t}")
        with c_right:
            st.markdown("#### Rekomendasi Intervensi Suportif (Dosen Wali)")
            for a in actions:
                st.write(f"- {a}")

# =========================================================
# TAB 2: BATCH UPLOAD CSV
# =========================================================
with tab2:
    st.subheader("Penilaian Batch Kohort Mahasiswa (CSV Anonim)")
    st.write(
        "Unggah file CSV mahasiswa anonim (misalnya `00_sample_demo_upload.csv` dari Colab) "
        "untuk menghasilkan daftar prioritas konseling bagi fakultas."
    )

    sample_df = load_csv_if_exists("00_sample_demo_upload.csv")
    if sample_df is not None:
        st.download_button(
            "⬇️ Unduh Contoh CSV Demo (5 Mahasiswa Anonim)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="00_sample_demo_upload.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Unggah CSV Mahasiswa Anonim", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        batch_df.columns = [c.replace("\t", "").strip() for c in batch_df.columns]
        missing_cols = [c for c in FEATS if c not in batch_df.columns]

        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan di CSV: {missing_cols[:8]} (total {len(missing_cols)} kolom).")
        else:
            X_batch = batch_df[FEATS].apply(pd.to_numeric, errors="coerce")
            probs = model.predict_proba(X_batch)[:, 1]

            result_df = pd.DataFrame({
                "Student_ID_Anon": [f"BATCH-{i+1:04d}" for i in range(len(batch_df))],
                "Dropout_Probability": np.round(probs, 4),
                "Risk_Tier": [classify_risk(p, CHOSEN_THR)[0] for p in probs],
                "Flag_Konseling": (probs >= CHOSEN_THR).astype(int),
            }).sort_values("Dropout_Probability", ascending=False).reset_index(drop=True)

            k1, k2, k3 = st.columns(3)
            k1.metric("Total Mahasiswa Diproses", len(result_df))
            k2.metric("Risiko Tinggi (Perlu Konseling)", int(result_df["Flag_Konseling"].sum()))
            k3.metric("Rata-rata Probabilitas", f"{probs.mean():.1%}")

            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                "⬇️ Unduh Daftar Prioritas Konseling (CSV)",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="daftar_prioritas_konseling.csv",
                mime="text/csv",
            )

# =========================================================
# TAB 3: AUDIT 3 LAPIS & EVIDENTLY 0.7
# =========================================================
with tab3:
    st.subheader("Portofolio Bukti Audit Tiga Lapis (Mökander et al., 2023)")
    layer = st.radio(
        "Pilih Lapisan Audit:",
        [
            "Layer 1: Governance Audit (Proses, Datasheet & ROI)",
            "Layer 2: Model Audit (Performa, Robustness & Evidently 0.7)",
            "Layer 3: Application Audit (Bias Subgrup, Drift & Tiered Trigger)",
        ],
        horizontal=True,
    )

    if layer.startswith("Layer 1"):
        st.markdown("### Layer 1 — Governance Audit")
        ds_info = load_json_if_exists("01_datasheet_summary.json")
        if ds_info:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Baris Dataset", ds_info.get("total_rows", "-"))
            c2.metric("Data Berlabel", ds_info.get("labeled_rows_dropout_vs_graduate", "-"))
            c3.metric("Kohort Aktif (Enrolled)", ds_info.get("live_enrolled_rows", "-"))
            c4.metric("Missing Values", ds_info.get("missing_values_total", "-"))
            with st.expander("Lihat Detail Datasheet JSON"):
                st.json(ds_info)

        st.markdown("#### Simulasi Sensitivitas ROI & Analisis Biaya (Asumsi Konfigurable)")
        roi_df = load_csv_if_exists("06_roi_sensitivity_assumptions.csv")
        if roi_df is not None:
            st.dataframe(roi_df, use_container_width=True)
        else:
            st.info("File `06_roi_sensitivity_assumptions.csv` belum tersedia.")

    elif layer.startswith("Layer 2"):
        st.markdown("### Layer 2 — Model Audit (Ex-Ante)")
        comp_df = load_csv_if_exists("02_model_comparison.csv")
        if comp_df is not None:
            st.markdown("#### Perbandingan 3 Kandidat Model (Held-out Test, threshold=0.50)")
            st.dataframe(comp_df, use_container_width=True)

            thr_df = load_csv_if_exists("02_threshold_tradeoff_ref.csv")
            if thr_df is not None:
                st.markdown("#### Kalibrasi Threshold HGB_All pada Held-out Reference (Target Recall ≥ 0.85 → Terpilih 0.45)")
                st.dataframe(thr_df, use_container_width=True)

        col_img, col_rob = st.columns([1.2, 1])
        with col_img:
            img_fi = os.path.join(ARTIFACTS_DIR, "02_feature_importance.png")
            if os.path.exists(img_fi):
                st.image(img_fi, caption="Permutation Importance (ROC-AUC pada Reference Set)", use_container_width=True)
        with col_rob:
            st.markdown("#### Uji Robustness / Edge Cases")
            rob_df = load_csv_if_exists("02_robustness_edge_cases.csv")
            if rob_df is not None:
                st.dataframe(rob_df, use_container_width=True)

        st.markdown("#### Laporan Interaktif Evidently 0.7 (Model & Data Quality)")
        ev_choice = st.selectbox(
            "Pilih Laporan Evidently 0.7:",
            [
                "02_model_audit_test_vs_ref.html",
                "01_data_quality_summary.html",
            ],
        )
        render_html_report(ev_choice, height=650)

    else:
        st.markdown("### Layer 3 — Application Audit (Bias & Continuous Ex-Post Monitoring)")

        st.markdown("#### 1. Hasil Uji Bias & Fairness Antar Subgrup")
        img_bias = os.path.join(ARTIFACTS_DIR, "04_bias_fairness_audit.png")
        if os.path.exists(img_bias):
            st.image(img_bias, caption="Perbandingan Recall (TPR) & FPR Antar Subgrup Sensitif", use_container_width=True)

        c_gap, c_det = st.columns(2)
        with c_gap:
            st.markdown("**Perbandingan Gap Fairness: `HGB_All` vs `HGB_NoSensitive`**")
            gap_df = load_csv_if_exists("04_bias_fairness_gaps.csv")
            if gap_df is not None:
                st.dataframe(gap_df, use_container_width=True)
        with c_det:
            st.markdown("**Detail Metrik per Subgrup**")
            det_df = load_csv_if_exists("04_bias_subgroup_details.csv")
            if det_df is not None:
                st.dataframe(det_df, use_container_width=True)

        st.divider()
        st.markdown("#### 2. Simulasi Continuous Ex-Post Monitoring & Tiered Trigger Policy")
        img_sim = os.path.join(ARTIFACTS_DIR, "05_drift_vs_performance_simulation.png")
        if os.path.exists(img_sim):
            st.image(
                img_sim,
                caption="Simulasi 3 Fase (Stable, Concept Drift, Benign Covariate Drift) — Mengacu Lab Sesi 13",
                use_container_width=True,
            )

        trig_df = load_csv_if_exists("05_tiered_trigger_log.csv")
        if trig_df is not None:
            st.dataframe(trig_df, use_container_width=True)

        st.markdown("#### Laporan Drift Interaktif Evidently 0.7")
        ev_app = st.selectbox(
            "Pilih Laporan Drift Evidently 0.7:",
            [
                "03_live_enrolled_input_drift.html",
                "05_phaseB_concept_drift_batch5.html",
                "05_phaseC_benign_drift_batch8.html",
            ],
        )
        render_html_report(ev_app, height=650)

# =========================================================
# TAB 4: PUTUSAN AUDIT (SESSION 14 DEFENSE)
# =========================================================
with tab4:
    st.subheader("Keputusan Audit: 🟡 DEPLOY WITH CONDITIONS")
    st.markdown(
        """
        Berdasarkan bukti evaluasi teknis, uji bias demografis/sosio-ekonomi, simulasi *drift*,
        dan analisis ROI, sistem **direkomendasikan untuk Pilot Terbatas (1–2 Fakultas, 1 Semester)**
        dengan **3 syarat wajib (*conditions*)**:

        1. **Wajib Human-in-the-Loop & Larangan Penggunaan Punitif:**
           Skor risiko hanya dapat diakses oleh dosen wali dan tim konseling sebagai pemicu dukungan proaktif
           (bimbingan belajar, konseling, bantuan UKT)—bukan untuk sanksi otomatis atau pencabutan beasiswa.
        2. **Mitigasi Bias & Kanal Keberatan Mahasiswa:**
           Lakukan peninjauan berkala terhadap disparitas *False Positive Rate* dan *Recall* pada kelompok rentan
           (seperti mahasiswa dengan tunggakan biaya/*Debtor* dan kelompok usia lanjut), disertai hak klarifikasi
           mahasiswa (*complaints management*).
        3. **Continuous Ex-Post Monitoring dengan Tiered Trigger Terkalibrasi (Evidently 0.7):**
           Jalankan audit drift & performa setiap akhir siklus semester dengan kebijakan **T0 Observe / T1 Watch / T2 Review**.
           Jangan bergantung pada *input drift* semata (terbukti buta terhadap *concept drift* pada Fase B);
           eskalasi *retraining* (T2) wajib dipicu oleh penurunan kualitas prediksi yang persisten.
        """
    )

    st.divider()
    st.caption(
        "AI Disclosure: Generative AI (Gemini) was used to assist in structuring the three-layered audit framework, "
        "drafting Python/Streamlit code templates, and refining wording; all experiments, data checks, and final audit decisions were executed and verified by the author (Fajar Saputra - 022026008)."
    )
