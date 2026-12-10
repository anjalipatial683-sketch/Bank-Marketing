import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Bank Marketing - AdaBoost", page_icon="📊", layout="wide")
st.title("📊 Bank Marketing Prediction")
st.write("AdaBoost model se predict karein ki customer term deposit subscribe karega ya nahi.")

@st.cache_data
def load_data(file):
    if file is not None:
        return pd.read_csv(file)
    return pd.read_csv("bank_marketing.csv")

def clean_data(data):
    df = data.copy()
    df = df.drop_duplicates()

    # Notebook ke according balance ke 'k' ko 1000 se multiply karna
    has_k = df["balance"].astype(str).str.contains("k", case=False, na=False)
    df["balance"] = df["balance"].astype(str).str.replace("k", "", case=False, regex=False)
    df["balance"] = pd.to_numeric(df["balance"], errors="coerce")
    df.loc[has_k, "balance"] = df.loc[has_k, "balance"] * 1000

    df.loc[df["age"] < 18, "age"] = None
    df["age"] = df["age"].fillna(df["age"].median())

    df["job"] = df["job"].astype(str).str.strip().str.capitalize()
    df["job"] = df["job"].replace({"Retd": "Retired"})

    df["loan"] = df["loan"].astype(str).str.strip().str.capitalize()
    df["loan"] = df["loan"].replace({"Y": "Yes", "N": "No"})

    df["previous_result"] = df["previous_result"].astype(str).str.strip().str.capitalize()
    df["subscribed"] = df["subscribed"].astype(str).str.strip().str.capitalize()

    df["loan"] = df["loan"].map({"No": 0, "Yes": 1})
    df = df.dropna(subset=["balance", "loan", "call_duration_sec", "calls_this_campaign", "subscribed"])
    df = pd.get_dummies(df, columns=["job", "previous_result"], dtype=int)
    return df

uploaded_file = st.sidebar.file_uploader("bank_marketing.csv upload karein", type=["csv"])

try:
    raw_df = load_data(uploaded_file)
    df = clean_data(raw_df)
except Exception as e:
    st.error(f"CSV load/clean nahi hui: {e}")
    st.stop()

if df.empty:
    st.error("Cleaning ke baad dataset empty hai.")
    st.stop()

st.sidebar.header("AdaBoost Settings")
n_estimators = st.sidebar.number_input("Number of estimators", min_value=1, max_value=500, value=100)
learning_rate = st.sidebar.number_input("Learning rate", min_value=0.01, max_value=5.0, value=0.5, step=0.05)

st.subheader("1. Dataset Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Rows after cleaning", len(df))
c2.metric("Features", len(df.columns) - 1)
c3.metric("Target column", "subscribed")
st.dataframe(df.head(10), use_container_width=True)

X = df.drop(columns=["subscribed"])
y = df["subscribed"]

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError as e:
    st.error(f"Train-test split nahi ho paya: {e}")
    st.stop()

model = AdaBoostClassifier(
    n_estimators=int(n_estimators),
    learning_rate=float(learning_rate),
    random_state=42
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.subheader("2. Model Performance")
train_accuracy = accuracy_score(y_train, model.predict(X_train))
test_accuracy = accuracy_score(y_test, y_pred)
a, b, c = st.columns(3)
a.metric("Train Accuracy", f"{train_accuracy:.3f}")
b.metric("Test Accuracy", f"{test_accuracy:.3f}")
c.metric("Number of stumps", len(model.estimators_))

left, right = st.columns(2)
with left:
    st.write("**Confusion Matrix**")
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    st.dataframe(pd.DataFrame(cm, index=model.classes_, columns=model.classes_), use_container_width=True)
with right:
    st.write("**Classification Report**")
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

st.subheader("3. First 5 Decision Stumps")
st.caption("Har stump ek chhota decision tree hota hai.")
stump_details = []
for i in range(min(5, len(model.estimators_))):
    stump = model.estimators_[i]
    feature_index = stump.tree_.feature[0]
    feature_name = X.columns[feature_index] if feature_index >= 0 else "Leaf"
    threshold = stump.tree_.threshold[0]
    stump_details.append({
        "Stump": i + 1,
        "Feature": feature_name,
        "Condition": f"<= {threshold:.1f}" if feature_index >= 0 else "-",
        "Weight (say)": round(model.estimator_weights_[i], 3)
    })
st.dataframe(pd.DataFrame(stump_details), use_container_width=True)

st.subheader("4. Feature Importance")
importance = pd.Series(model.feature_importances_, index=X.columns).sort_values()
st.bar_chart(importance)

st.subheader("5. New Customer Prediction")
st.write("Customer ki details enter karein. Prediction trained AdaBoost model se aayegi.")

job_options = sorted(
    [col.replace("job_", "") for col in X.columns if col.startswith("job_")]
)
previous_options = sorted(
    [col.replace("previous_result_", "") for col in X.columns if col.startswith("previous_result_")]
)

with st.form("customer_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=45)
        balance = st.number_input("Balance", min_value=0, value=90000, step=1000)
        loan = st.selectbox("Personal loan", ["No", "Yes"])
        job = st.selectbox("Job", job_options)
    with col2:
        duration = st.number_input("Call duration (seconds)", min_value=0, value=600)
        calls = st.number_input("Calls this campaign", min_value=0, value=2)
        previous_result = st.selectbox("Previous result", previous_options)
    predict_button = st.form_submit_button("Predict")

if predict_button:
    new_customer = pd.DataFrame([{
        "age": age,
        "balance": balance,
        "loan": 0 if loan == "No" else 1,
        "call_duration_sec": duration,
        "calls_this_campaign": calls,
        "job": job,
        "previous_result": previous_result
    }])
    new_customer = pd.get_dummies(new_customer, columns=["job", "previous_result"], dtype=int)
    new_customer = new_customer.reindex(columns=X.columns, fill_value=0)

    prediction = model.predict(new_customer)[0]
    probabilities = model.predict_proba(new_customer)[0]
    probability_df = pd.DataFrame({
        "Result": model.classes_,
        "Probability (%)": (probabilities * 100).round(2)
    })

    if str(prediction).lower() == "yes":
        st.success("Prediction: Customer subscribe karega — YES")
    else:
        st.warning("Prediction: Customer subscribe nahi karega — NO")
    st.dataframe(probability_df, use_container_width=True)

st.caption("Note: Ye educational project hai. Prediction aapke uploaded dataset ke patterns par based hai.")
