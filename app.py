import pandas as pd
import streamlit as st

from config import MODEL_PATH
from data_prep import clean_features
from model import ChurnModel

EXPECTED_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

st.set_page_config(
    page_title="Customer Churn Scoring",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');

        html, body, .stApp {
            font-family: 'IBM Plex Sans Arabic', sans-serif;
            direction: rtl;
            background-color: #f5f7fa;
            color: #0f172a;
        }

        .block-container {
            max-width: 1240px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        /* Header */
        .header-wrap {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1rem;
            padding-bottom: 1.1rem;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid #e2e8f0;
        }
        .header-wrap h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #0f172a;
        }
        .header-wrap p {
            margin: 0.3rem 0 0 0;
            font-size: 0.92rem;
            color: #64748b;
        }
        .badge-row {
            display: flex;
            gap: 0.45rem;
            flex-wrap: wrap;
        }
        .pill {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: #334155;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            white-space: nowrap;
        }

        /* Native bordered containers as clean cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border: 1px solid #e2e8f0 !important;
            border-radius: 14px !important;
            padding: 0.35rem 0.55rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        .sec-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.75rem 0;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid #f1f5f9;
        }

        /* Fix RTL on labels, selectboxes, and metrics */
        label, .stMarkdown, .stCaption {
            text-align: right !important;
        }
        [data-baseweb="select"] > div {
            min-height: 42px;
            border-radius: 10px !important;
            border-color: #cbd5e1 !important;
        }
        [data-baseweb="select"] span {
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            direction: ltr;
            text-align: left;
        }
        [data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }
        [data-testid="stMetricLabel"] > div {
            justify-content: flex-start;
            font-size: 0.78rem;
            color: #64748b;
        }
        [data-testid="stMetricValue"] {
            direction: ltr;
            text-align: left;
            font-size: 1.35rem;
            font-weight: 700;
            color: #0f172a;
        }

        /* Result box */
        .result-card {
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            border: 1px solid;
            margin-bottom: 0.9rem;
        }
        .res-low { background: #f0fdf4; border-color: #86efac; color: #166534; }
        .res-med { background: #fffbeb; border-color: #fcd34d; color: #92400e; }
        .res-high { background: #fef2f2; border-color: #fca5a5; color: #991b1b; }
        .res-num {
            font-size: 2.5rem;
            font-weight: 700;
            line-height: 1.1;
            margin: 0.25rem 0 0.45rem 0;
            direction: ltr;
            text-align: left;
        }

        div.stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button {
            background: #0f172a;
            color: #ffffff;
            border: none;
            border-radius: 10px;
            height: 2.85rem;
            font-weight: 600;
        }
        div.stButton > button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            background: #1e293b;
        }

        footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return ChurnModel.load(MODEL_PATH)


DEFAULTS = {
    "gender": "Male",
    "senior": 0,
    "partner": "No",
    "dependents": "No",
    "tenure": 1,
    "phone": "Yes",
    "multi": "No",
    "internet": "Fiber optic",
    "sec": "No",
    "backup": "No",
    "dev": "No",
    "tech": "No",
    "tv": "No",
    "movies": "No",
    "contract": "Month-to-month",
    "paperless": "Yes",
    "payment": "Electronic check",
    "monthly": 50.0,
}

PRESETS = {
    "عينة: خطر مرتفع": {
        "gender": "Female", "senior": 0, "partner": "No", "dependents": "No",
        "tenure": 2, "phone": "Yes", "multi": "No", "internet": "Fiber optic",
        "sec": "No", "backup": "No", "dev": "No", "tech": "No",
        "tv": "Yes", "movies": "Yes", "contract": "Month-to-month",
        "paperless": "Yes", "payment": "Electronic check", "monthly": 89.5,
    },
    "عينة: خطر منخفض": {
        "gender": "Male", "senior": 0, "partner": "Yes", "dependents": "Yes",
        "tenure": 54, "phone": "Yes", "multi": "Yes", "internet": "DSL",
        "sec": "Yes", "backup": "Yes", "dev": "Yes", "tech": "Yes",
        "tv": "Yes", "movies": "No", "contract": "Two year",
        "paperless": "No", "payment": "Credit card (automatic)", "monthly": 74.0,
    },
}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

model = get_model()

# --- Header ---
st.markdown(
    """
    <div class="header-wrap">
        <div>
            <h1>توقع إلغاء اشتراك العميل</h1>
            <p>تقييم احتمالية المغادرة (Churn) ودعم قرارات الاحتفاظ بناءً على 19 خاصية خام.</p>
        </div>
        <div class="badge-row">
            <span class="pill">19 Features</span>
            <span class="pill">Telco Churn</span>
            <span class="pill">Rule-Checked</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Presets bar ---
p1, p2, p3 = st.columns([1.5, 0.7, 3.3])
with p1:
    selected_preset = st.selectbox(
        "سيناريو جاهز",
        ["إدخال يدوي"] + list(PRESETS.keys()),
        label_visibility="collapsed",
    )
with p2:
    if selected_preset != "إدخال يدوي" and st.button("تطبيق", use_container_width=True):
        for k, v in PRESETS[selected_preset].items():
            st.session_state[k] = v
        st.rerun()

tab_predict, tab_schema = st.tabs(["التوقع الفردي", "ملخص الأعمدة والبيانات"])

with tab_predict:
    left, right = st.columns([1.85, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown('<div class="sec-title">1. البيانات الديموغرافية والاشتراك</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            gender = c1.selectbox("النوع (gender)", ["Male", "Female"], key="gender")
            senior_citizen = c2.selectbox(
                "كبير سن (SeniorCitizen)",
                [0, 1],
                format_func=lambda x: "نعم (1)" if x == 1 else "لا (0)",
                key="senior",
            )
            contract = c3.selectbox("نوع العقد (Contract)", ["Month-to-month", "One year", "Two year"], key="contract")

            c4, c5, c6 = st.columns(3)
            partner = c4.selectbox("شريك / متزوج (Partner)", ["No", "Yes"], key="partner")
            dependents = c5.selectbox("معالون (Dependents)", ["No", "Yes"], key="dependents")
            tenure = c6.number_input("مدة الاشتراك (بالشهور)", min_value=0, max_value=72, step=1, key="tenure")

        with st.container(border=True):
            st.markdown('<div class="sec-title">2. الخدمات والباقات</div>', unsafe_allow_html=True)
            s1, s2 = st.columns(2)
            phone_service = s1.selectbox("خدمة الهاتف (PhoneService)", ["Yes", "No"], key="phone")
            internet_service = s2.selectbox("خدمة الإنترنت (InternetService)", ["Fiber optic", "DSL", "No"], key="internet")

            if phone_service == "No":
                multiple_lines = "No phone service"
                st.caption("تم ضبط MultipleLines تلقائيًا على No phone service.")
            else:
                multiple_lines = st.selectbox("تعدد الخطوط (MultipleLines)", ["No", "Yes", "No phone service"], key="multi")

            if internet_service == "No":
                online_security = online_backup = device_protection = "No internet service"
                tech_support = streaming_tv = streaming_movies = "No internet service"
                st.caption("تم ضبط خدمات الإنترنت الإضافية تلقائيًا على No internet service.")
            else:
                a1, a2, a3 = st.columns(3)
                online_security = a1.selectbox("الأمان أونلاين", ["No", "Yes", "No internet service"], key="sec")
                online_backup = a2.selectbox("النسخ الاحتياطي", ["No", "Yes", "No internet service"], key="backup")
                device_protection = a3.selectbox("حماية الأجهزة", ["No", "Yes", "No internet service"], key="dev")

                b1, b2, b3 = st.columns(3)
                tech_support = b1.selectbox("الدعم الفني", ["No", "Yes", "No internet service"], key="tech")
                streaming_tv = b2.selectbox("بث التلفزيون", ["No", "Yes", "No internet service"], key="tv")
                streaming_movies = b3.selectbox("بث الأفلام", ["No", "Yes", "No internet service"], key="movies")

        with st.container(border=True):
            st.markdown('<div class="sec-title">3. الفوترة والدفع</div>', unsafe_allow_html=True)
            f1, f2, f3 = st.columns(3)
            paperless_billing = f1.selectbox("الفاتورة الإلكترونية", ["Yes", "No"], key="paperless")
            payment_method = f2.selectbox(
                "طريقة الدفع",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                key="payment",
            )
            monthly = f3.number_input("الفاتورة الشهرية ($)", min_value=0.0, step=1.0, key="monthly")

            auto_total = float(tenure * monthly)
            override_total = st.checkbox("إدخال TotalCharges يدويًا", value=False)
            total_charges = (
                st.number_input("إجمالي الفواتير (TotalCharges)", min_value=0.0, value=auto_total)
                if override_total
                else auto_total
            )

        run_predict = st.button("توقّع الآن", type="primary", use_container_width=True)

    row = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly,
        "TotalCharges": total_charges,
    }])[EXPECTED_COLUMNS]

    if run_predict:
        try:
            prepared = clean_features(row.copy())
            proba = max(0.0, min(1.0, float(model.predict_proba(prepared)[0])))
            st.session_state["proba"] = proba
            st.session_state["last_row"] = row
        except Exception as exc:
            st.error(f"حدث خطأ أثناء التوقع: {exc}")

    with right:
        with st.container(border=True):
            st.markdown('<div class="sec-title">نتيجة التقييم</div>', unsafe_allow_html=True)
            proba = st.session_state.get("proba")

            if proba is None:
                st.caption("اختر البيانات أو سيناريو جاهز ثم اضغط «توقّع الآن».")
                m1, m2 = st.columns(2)
                m1.metric("الفاتورة الشهرية", f"${monthly:,.2f}")
                m2.metric("الإجمالي التقديري", f"${total_charges:,.2f}")
            else:
                if proba < 0.35:
                    cls, label, tip = "res-low", "منخفضة", "العميل مستقر حاليًا؛ متابعة دورية كافية."
                elif proba < 0.65:
                    cls, label, tip = "res-med", "متوسطة", "يُنصح باقتراح عقد سنوي أو خصم على الدفع التلقائي."
                else:
                    cls, label, tip = "res-high", "مرتفعة", "تدخل سريع من فريق الاحتفاظ أو مراجعة الباقة."

                st.markdown(
                    f"""
                    <div class="result-card {cls}">
                        <div style="font-size:0.85rem;font-weight:700;">خطورة الإلغاء: {label}</div>
                        <div class="res-num">{proba:.1%}</div>
                        <div style="font-size:0.88rem;">{tip}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(proba)

                m1, m2 = st.columns(2)
                m1.metric("الفاتورة الشهرية", f"${monthly:,.2f}")
                m2.metric("الإجمالي التقديري", f"${total_charges:,.2f}")

with tab_schema:
    with st.container(border=True):
        st.markdown('<div class="sec-title">الأعمدة الـ 19 المرسلة إلى النموذج</div>', unsafe_allow_html=True)
        final_row = st.session_state.get("last_row", row)
        st.dataframe(final_row, use_container_width=True, hide_index=True)
        st.download_button(
            "تحميل CSV",
            data=final_row.to_csv(index=False).encode("utf-8-sig"),
            file_name="churn_row.csv",
            mime="text/csv",
        )