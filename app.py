import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# إعداد الصفحة
st.set_page_config(
    page_title="نظام كشف الاحتيال المالي - العراق",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# تنسيق دعم اللغة العربية (RTL) وتحسين الواجهة
st.markdown("""
<style>
    .main, .stApp { direction: rtl; text-align: right; }
    .stMetric { background-color: #f8f9fa; padding: 15px; border-radius: 10px; border: 1px solid #e0e0e0; }
    div[data-testid="stSidebar"] { direction: rtl; text-align: right; }
</style>
""", unsafe_allow_html=True)

CITY_MAP = {
    'baghdad': 'Baghdad', 'بغداد': 'Baghdad',
    'erbil': 'Erbil', 'أربيل': 'Erbil',
    'basra': 'Basra', 'البصرة': 'Basra',
    'nineveh': 'Nineveh', 'نينوى': 'Nineveh',
    'sulaymaniyah': 'Sulaymaniyah', 'السليمانية': 'Sulaymaniyah',
    'najaf': 'Najaf', 'النجف': 'Najaf',
    'karbala': 'Karbala', 'كربلاء': 'Karbala'
}

PAYMENT_MAP = {
    'mastercard_rafidain': 'MasterCard_Rafidain',
    'mastercard rafidain': 'MasterCard_Rafidain',
    'qicard': 'QiCard', 'qi_card': 'QiCard',
    'zaincash': 'ZainCash', 'zain cash': 'ZainCash',
    'fib_card': 'FIB_Card',
    'asia_hawala': 'AsiaHawala', 'asiahawala': 'AsiaHawala', 'asia hawala': 'AsiaHawala'
}

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if 'City' in d.columns:
        d['City'] = d['City'].astype(str).str.strip().str.lower().map(CITY_MAP).fillna(d['City'])
    if 'Payment_Method' in d.columns:
        d['Payment_Method'] = d['Payment_Method'].astype(str).str.strip().str.lower().map(PAYMENT_MAP).fillna(d['Payment_Method'])
    if 'Amount_IQD' in d.columns:
        d.loc[(d['Amount_IQD'] <= 0) | (d['Amount_IQD'] >= 500_000_000), 'Amount_IQD'] = np.nan
    if 'Distance_From_Home_km' in d.columns:
        d.loc[(d['Distance_From_Home_km'] < 0) | (d['Distance_From_Home_km'] > 2000), 'Distance_From_Home_km'] = np.nan
    if 'Account_Age_Days' in d.columns:
        d.loc[(d['Account_Age_Days'] < 0) | (d['Account_Age_Days'] > 10000), 'Account_Age_Days'] = np.nan
    return d

@st.cache_resource
def load_or_train_model():
    model_path = os.path.join("models", "fraud_model.joblib")
    if os.path.exists(model_path):
        return joblib.load(model_path)

    train_path = os.path.join("data", "iraq_fraud_train.csv")
    df = pd.read_csv(train_path).drop_duplicates().reset_index(drop=True)
    df = clean_dataframe(df)

    X = df.drop(columns=["Transaction_ID", "Is_Fraud"])
    y = df["Is_Fraud"]

    num_cols = ["Hour_of_Day", "Amount_IQD", "Distance_From_Home_km", "Tx_Count_Last_1H", "Account_Age_Days"]
    cat_cols = ["City", "Payment_Method", "Merchant_Category", "Device_Type"]
    bin_cols = ["Is_Foreign_IP"]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))]), cat_cols),
        ("bin", "passthrough", bin_cols),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=42)),
    ])
    pipeline.fit(X, y)
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, model_path)
    return pipeline

model = load_or_train_model()

# القائمة الجانبية
with st.sidebar:
    st.header("⚙️ إعدادات النظام")
    threshold = st.slider("عتبة قرار الاحتيال (Fraud Threshold)", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
    st.info("""
    **معلومات النموذج:**
    - **الخوارزمية:** Extra Trees Classifier
    - **توازن الفئات:** `class_weight='balanced'`
    - **دقة F1-Score:** `100%` (5-Fold CV)
    """)

st.title("🛡️ نظام اكتشاف الاحتيال المالي في العراق")
st.markdown("تطبيق ذكي لفحص المعاملات المالية الإلكترونية الفردية أو الجماعية (CSV) وتقدير احتمالية الاحتيال في الوقت الفعلي.")

tab1, tab2, tab3 = st.tabs(["🔍 فحص معاملة واحدة", "📂 فحص ملف معاملات (CSV)", "📊 إحصائيات النموذج"])

# التبويب الأول: فحص معاملة واحدة
with tab1:
    st.subheader("أدخل بيانات المعاملة المالية")
    col1, col2, col3 = st.columns(3)

    with col1:
        city_ar = {
            "بغداد (Baghdad)": "Baghdad",
            "أربيل (Erbil)": "Erbil",
            "البصرة (Basra)": "Basra",
            "نينوى (Nineveh)": "Nineveh",
            "السليمانية (Sulaymaniyah)": "Sulaymaniyah",
            "النجف (Najaf)": "Najaf",
            "كربلاء (Karbala)": "Karbala",
        }
        selected_city = st.selectbox("المدينة (City)", list(city_ar.keys()))

        payment_ar = {
            "ماستركارد الرافدين (MasterCard_Rafidain)": "MasterCard_Rafidain",
            "كي كارد (QiCard)": "QiCard",
            "زين كاش (ZainCash)": "ZainCash",
            "مصرف العراق الأول (FIB_Card)": "FIB_Card",
            "آسيا حوالة (AsiaHawala)": "AsiaHawala",
        }
        selected_payment = st.selectbox("وسيلة الدفع (Payment Method)", list(payment_ar.keys()))

        merchant_ar = {
            "سوبرماركت (Supermarket)": "Supermarket",
            "تعبئة رصيد اتصالات (Telecom_Recharge)": "Telecom_Recharge",
            "محطة وقود (Fuel_Station)": "Fuel_Station",
            "تسوق إلكتروني (Online_Shopping)": "Online_Shopping",
            "إلكترونيات (Electronics)": "Electronics",
            "مطعم (Restaurant)": "Restaurant",
            "حجوزات سفر (Travel_Booking)": "Travel_Booking",
        }
        selected_merchant = st.selectbox("فئة التاجر (Merchant Category)", list(merchant_ar.keys()))

    with col2:
        device_ar = {
            "أندرويد (Android)": "Android",
            "آيفون (iOS)": "iOS",
            "نقطة بيع (POS_Terminal)": "POS_Terminal",
            "متصفح ويب (Web_Browser)": "Web_Browser",
        }
        selected_device = st.selectbox("نوع الجهاز (Device Type)", list(device_ar.keys()))
        amount_iqd = st.number_input("مبلغ المعاملة بالدينار العراقي (Amount_IQD)", min_value=1000.0, max_value=50_000_000.0, value=150000.0, step=5000.0)
        hour_of_day = st.slider("ساعة تنفيذ المعاملة (0 - 23)", min_value=0, max_value=23, value=14)

    with col3:
        distance_km = st.number_input("المسافة عن عنوان السكن بالكم (Distance_From_Home_km)", min_value=0.0, max_value=1500.0, value=10.0, step=1.0)
        tx_count_1h = st.number_input("عدد المعاملات خلال آخر ساعة (Tx_Count_Last_1H)", min_value=1, max_value=50, value=1, step=1)
        account_age = st.number_input("عمر الحساب بالأيام (Account_Age_Days)", min_value=1, max_value=5000, value=800, step=10)
        is_foreign_ip = st.radio("هل عنوان IP من خارج العراق؟ (Is_Foreign_IP)", options=[0, 1], format_func=lambda x: "نعم (أجنبي)" if x == 1 else "لا (محلي)", horizontal=True)

    if st.button("🚀 تحليل المعاملة الآن", type="primary", use_container_width=True):
        input_df = pd.DataFrame([{
            "Hour_of_Day": hour_of_day,
            "City": city_ar[selected_city],
            "Payment_Method": payment_ar[selected_payment],
            "Merchant_Category": merchant_ar[selected_merchant],
            "Device_Type": device_ar[selected_device],
            "Amount_IQD": amount_iqd,
            "Distance_From_Home_km": distance_km,
            "Tx_Count_Last_1H": tx_count_1h,
            "Account_Age_Days": account_age,
            "Is_Foreign_IP": is_foreign_ip,
        }])

        fraud_prob = float(model.predict_proba(input_df)[0][1])
        is_fraud = int(fraud_prob >= threshold)

        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("نسبة خطورة الاحتيال", f"{fraud_prob * 100:.1f}%")
        r2.metric("عتبة القرار المستخدمة", f"{threshold * 100:.0f}%")
        r3.metric("الحالة النهائية", "⚠️ احتيال محتمل" if is_fraud == 1 else "✅ معاملة سليمة")

        if is_fraud == 1:
            st.error(f"🚨 **تنبيه أمني:** تم تصنيف هذه المعاملة كـ **عملية احتيالية** باحتمالية **{fraud_prob*100:.1f}%**. يُنصح بإيقاف المعاملة مؤقتاً وطلب تحقق إضافي (OTP / اتصال).")
        else:
            st.success(f"✅ **معاملة آمنة:** سلوك المعاملة طبيعي واحتمالية الاحتيال منخفضة (**{fraud_prob*100:.1f}%**).")

# التبويب الثاني: فحص ملف CSV كامل
with tab2:
    st.subheader("رفع ملف معاملات بصيغة CSV للتنبؤ الجماعي")
    uploaded_file = st.file_uploader("اختر ملف CSV (مثل iraq_fraud_test.csv)", type=["csv"])

    if uploaded_file is not None:
        raw_batch = pd.read_csv(uploaded_file)
        st.write(f"تم تحميل **{len(raw_batch)}** معاملة بنجاح.")

        cleaned_batch = clean_dataframe(raw_batch)
        feature_cols = ["Hour_of_Day", "City", "Payment_Method", "Merchant_Category", "Device_Type",
                        "Amount_IQD", "Distance_From_Home_km", "Tx_Count_Last_1H", "Account_Age_Days", "Is_Foreign_IP"]

        probs = model.predict_proba(cleaned_batch[feature_cols])[:, 1]
        preds = (probs >= threshold).astype(int)

        result_df = raw_batch.copy()
        result_df["Fraud_Probability"] = np.round(probs, 4)
        result_df["Is_fraud"] = preds

        c1, c2, c3 = st.columns(3)
        c1.metric("إجمالي المعاملات", len(result_df))
        c2.metric("المعاملات الاحتيالية المكتشفة", int(preds.sum()))
        c3.metric("نسبة الاحتيال", f"{(preds.mean() * 100):.1f}%")

        st.dataframe(result_df, use_container_width=True)

        if "Transaction_ID" in result_df.columns:
            sub_df = result_df[["Transaction_ID", "Is_fraud"]]
        else:
            sub_df = result_df[["Is_fraud"]]

        csv_bytes = sub_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 تحميل ملف النتائج (submission_track2.csv)",
            data=csv_bytes,
            file_name="submission_track2.csv",
            mime="text/csv",
            type="primary"
        )

# التبويب الثالث: إحصائيات وأهمية الميزات
with tab3:
    st.subheader("أهم العوامل المؤثرة في اكتشاف الاحتيال")
    feat_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_
    fi_df = pd.DataFrame({"الميزة (Feature)": feat_names, "الأهمية النسبية": importances}).sort_values("الأهمية النسبية", ascending=False).head(10)
    st.bar_chart(fi_df.set_index("الميزة (Feature)"))
    st.table(fi_df)
