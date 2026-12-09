# 🛡️ نظام اكتشاف الاحتيال المالي في المعاملات الإلكترونية العراقية (Iraq Fraud Detection)

تطبيق متكامل لتعلم الآلة (Machine Learning) مع واجهة مستخدم تفاعلية مبنية باستخدام **Streamlit** لاكتشاف المعاملات المالية الاحتيالية في العراق، سواء لفحص معاملة فردية في الوقت الفعلي أو معالجة ملفات CSV كاملة.

---

## 📁 هيكل المشروع (Repository Structure)

```text
iraq-fraud-detection/
├── app.py                              # واجهة المستخدم التفاعلية (Streamlit Web App)
├── requirements.txt                    # المكتبات البرمجية المطلوبة للتشغيل والنشر
├── README.md                           # توثيق المشروع ومنهجية العمل
├── .gitignore                          # الملفات المستبعدة من Git
├── submission_track2.csv               # ملف التوقعات النهائي لبيانات الاختبار
├── data/
│   ├── iraq_fraud_train.csv            # بيانات التدريب الخام
│   └── iraq_fraud_test.csv             # بيانات الاختبار الخام
├── models/
│   └── fraud_model.joblib              # النموذج المدرب جاهز للاستدعاء المباشر
└── notebooks/
    └── Iraq_Fraud_Detection_Track2.ipynb # دفتر Google Colab المشروح بالكامل
```

---

## 🧹 منهجية تنظيف البيانات والنمذجة

1. **تنظيف البيانات وتوحيد النصوص:**
   - إزالة الصفوف المكررة من بيانات التدريب (15 صفاً مكرراً) ليصبح العدد 600 معاملة فريدة.
   - توحيد 27 صيغة مختلفة لأسماء المدن (العربية والإنجليزية) إلى 7 مدن قياسية (`Baghdad`, `Erbil`, `Basra`, `Nineveh`, `Sulaymaniyah`, `Najaf`, `Karbala`).
   - توحيد 18 صيغة لوسائل الدفع إلى 5 وسائل قياسية (`MasterCard_Rafidain`, `QiCard`, `ZainCash`, `FIB_Card`, `AsiaHawala`).
   - معالجة القيم الشاذة غير المنطقية في المبالغ والمسافات وعمر الحساب وتحويلها إلى `NaN` لتعويضها إحصائياً بالوسيط داخل خط الأنابيب.
2. **منع تسرب البيانات (Data Leakage Prevention):**
   - تقسيم البيانات (`80% Train / 20% Validation`) قبل حساب الوسيط أو تطبيق `StandardScaler` و`OneHotEncoder`.
3. **الخوارزمية والنتائج المحققة:**
   - **النموذج الفائز:** `ExtraTreesClassifier(n_estimators=200, class_weight='balanced', random_state=42)`
   - **متوسط F1-Score (عبر 50 تقسيماً - 10x5 Repeated Stratified CV):** `0.9960` (99.60%، بنطاق يتراوح بين `0.9714` و`1.0000`)
   - **متوسط Precision:** `1.0000` (100%)
   - **متوسط Recall:** `0.9922` (99.22%)
   - **متوسط ROC-AUC:** `1.0000` (100%)

---

## 🚀 طريقة التشغيل محلياً (Local Setup)

```bash
# 1. استنساخ المستودع
git clone https://github.com/YOUR_USERNAME/iraq-fraud-detection.git
cd iraq-fraud-detection

# 2. تثبيت المكتبات
pip install -r requirements.txt

# 3. تشغيل الواجهة التفاعلية
streamlit run app.py
```

---

## ☁️ النشر المجاني على السحابة (Streamlit Community Cloud)
1. ارفع المشروع إلى مستودع عام (Public Repository) على **GitHub**.
2. انتقل إلى [share.streamlit.io](https://share.streamlit.io) وسجّل الدخول بحساب GitHub.
3. اختر المستودع والملف الرئيسي `app.py` واضغط **Deploy**. **Deploy**.
