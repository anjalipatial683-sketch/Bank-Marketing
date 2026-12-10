import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(
    page_title="Bank Marketing | AI Prediction Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {
 background: radial-gradient(circle at 10% 5%, #253b73 0, transparent 28%),
             radial-gradient(circle at 90% 15%, #56346f 0, transparent 27%),
             linear-gradient(135deg,#0b1224 0%,#111b34 48%,#15152d 100%);
 color:#f5f7ff;
}
[data-testid="stSidebar"] {
 background: linear-gradient(180deg,#121d38 0%,#1c2040 100%);
 border-right:1px solid rgba(255,255,255,.10);
}
.block-container {padding-top:2rem; padding-bottom:3rem; max-width:1450px;}
h1,h2,h3 {color:#f7f8ff !important; letter-spacing:-.5px;}
p, label, .stMarkdown {color:#dce4ff;}
.hero {
 padding:30px 34px; border-radius:24px; margin-bottom:24px;
 background:linear-gradient(110deg,rgba(58,105,214,.38),rgba(155,82,197,.30));
 border:1px solid rgba(255,255,255,.16);
 box-shadow:0 18px 55px rgba(0,0,0,.20);
}
.hero-kicker {color:#a9c4ff;font-size:12px;font-weight:800;letter-spacing:2px;text-transform:uppercase;}
.hero-title {font-size:36px;font-weight:800;color:#fff;line-height:1.2;margin:8px 0;}
.hero-sub {color:#d9e2ff;font-size:15px;max-width:780px;}
.metric {
 padding:19px 20px; border-radius:18px;
 background:linear-gradient(145deg,rgba(40,57,99,.88),rgba(30,37,70,.88));
 border:1px solid rgba(255,255,255,.12);
 box-shadow:0 10px 30px rgba(0,0,0,.16); min-height:115px;
}
.metric-label {font-size:12px;color:#b9c8ed;font-weight:700;text-transform:uppercase;letter-spacing:1px;}
.metric-value {font-size:29px;font-weight:800;color:white;margin-top:8px;}
.metric-note {font-size:11px;color:#9db2e6;margin-top:3px;}
.panel {
 padding:20px 22px;border-radius:18px;
 background:rgba(25,36,68,.78);border:1px solid rgba(255,255,255,.10);
}
div[data-testid="stTabs"] button {color:#cbd8ff;font-weight:700;}
.stButton>button {
 border:0;border-radius:12px;padding:.65rem 1.1rem;font-weight:800;
 color:white;background:linear-gradient(90deg,#4776e6,#8e54e9);
}
.stButton>button:hover {background:linear-gradient(90deg,#5b8cff,#a36aff);color:white;}
div[data-testid="stDataFrame"] {border:1px solid rgba(255,255,255,.12);border-radius:12px;}
.stSelectbox div[data-baseweb="select"], .stNumberInput input {
 background-color:#202d50 !important;color:white !important;border-radius:10px;
}
div[data-testid="stAlert"] {border-radius:12px;}
.small-muted {color:#9eafd9;font-size:12px;}
</style>
""", unsafe_allow_html=True)

# ---------- Data preparation ----------
@st.cache_data
def load_default_data():
    return pd.read_csv("bank_marketing.csv")

def clean_data(raw):
    data = raw.copy()
    required = ["age","balance","job","loan","call_duration_sec",
                "calls_this_campaign","previous_result","subscribed"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))

    data = data[required].drop_duplicates().copy()
    data["balance"] = data["balance"].astype(str).str.strip()
    has_k = data["balance"].str.lower().str.endswith("k")
    numeric_balance = pd.to_numeric(
        data["balance"].str.replace(r"(?i)k$", "", regex=True), errors="coerce"
    )
    numeric_balance.loc[has_k] = numeric_balance.loc[has_k] * 1000
    data["balance"] = numeric_balance

    data["age"] = pd.to_numeric(data["age"], errors="coerce")
    data.loc[data["age"] < 18, "age"] = np.nan
    data["age"] = data["age"].fillna(data["age"].median())

    for col in ["job","loan","previous_result","subscribed"]:
        data[col] = data[col].astype(str).str.strip().str.capitalize()

    data["job"] = data["job"].replace({"Retd":"Retired"})
    data["loan"] = data["loan"].replace({"Y":"Yes","N":"No"})
    data["subscribed"] = data["subscribed"].replace({"Y":"Yes","N":"No"})
    data["previous_result"] = data["previous_result"].replace({"Na":"New"})

    for col in ["call_duration_sec","calls_this_campaign"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].fillna(data[col].median())

    data["balance"] = data["balance"].fillna(data["balance"].median())
    data = data[data["subscribed"].isin(["Yes","No"])].copy()
    if data.empty or data["subscribed"].nunique() < 2:
        raise ValueError("The target column must contain both Yes and No values.")
    return data

def train_model(data):
    X = data.drop(columns=["subscribed"])
    y = data["subscribed"]
    X = pd.get_dummies(X, columns=["job","previous_result","loan"], dtype=int)
    # Keep a stable feature schema for prediction in this app session.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42)
    model.fit(X_train, y_train)
    return model, X, X_train, X_test, y_train, y_test

def metric_card(label, value, note=""):
    st.markdown(f"""<div class="metric">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-note">{note}</div>
    </div>""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## ✦ PREDICT.AI")
    st.caption("BANK MARKETING ANALYTICS")
    st.markdown("---")
    page = st.radio("NAVIGATION", ["Overview","Model Performance","Predict Customer","Dataset Explorer"])
    st.markdown("---")
    st.markdown("**MODEL CONFIGURATION**")
    st.markdown("`AdaBoostClassifier`")
    st.markdown("Estimators: **100**")
    st.markdown("Learning rate: **0.5**")
    st.markdown("Random state: **42**")
    st.markdown("---")
    st.caption("Built with Streamlit • Scikit-learn")

# ---------- Load CSV ----------
uploaded = st.sidebar.file_uploader("Upload a CSV dataset", type=["csv"])
try:
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        source_name = uploaded.name
    else:
        raw_df = load_default_data()
        source_name = "bank_marketing.csv"
    df = clean_data(raw_df)
    model, X_all, X_train, X_test, y_train, y_test = train_model(df)
    y_pred = model.predict(X_test)
except FileNotFoundError:
    st.error("Could not find bank_marketing.csv. Place it beside app.py or upload it in the sidebar.")
    st.stop()
except Exception as e:
    st.error(f"Unable to prepare the dataset: {e}")
    st.stop()

total = len(df)
yes_count = int((df["subscribed"] == "Yes").sum())
no_count = int((df["subscribed"] == "No").sum())
test_acc = accuracy_score(y_test, y_pred)
train_acc = accuracy_score(y_train, model.predict(X_train))
yes_rate = yes_count / total * 100 if total else 0

# ---------- Header ----------
st.markdown("""
<div class="hero">
 <div class="hero-kicker">CUSTOMER INTELLIGENCE • MACHINE LEARNING</div>
 <div class="hero-title">Bank Marketing Prediction Studio</div>
 <div class="hero-sub">Explore customer insights, evaluate your AdaBoost model, and estimate the likelihood that a customer will subscribe to the campaign.</div>
</div>
""", unsafe_allow_html=True)

st.caption(f"📁 Data source: {source_name}  ·  {total:,} cleaned records  ·  Target: subscribed")

# ---------- Pages ----------
if page == "Overview":
    st.subheader("📌 Campaign at a glance")
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("Total customers", f"{total:,}", "After cleaning & duplicates")
    with c2: metric_card("Subscribed", f"{yes_count:,}", f"{yes_rate:.1f}% conversion")
    with c3: metric_card("Not subscribed", f"{no_count:,}", f"{100-yes_rate:.1f}% of customers")
    with c4: metric_card("Test accuracy", f"{test_acc:.1%}", "AdaBoost • held-out test set")

    st.write("")
    left,right = st.columns([1.05,1])
    with left:
        st.markdown("### Subscription distribution")
        counts = df["subscribed"].value_counts().reindex(["Yes","No"]).fillna(0).reset_index()
        counts.columns = ["Subscription","Customers"]
        fig = px.pie(counts, names="Subscription", values="Customers", hole=.62,
                     color="Subscription", color_discrete_map={"Yes":"#36d6b0","No":"#7189ff"})
        fig.update_traces(textposition="outside", textinfo="label+percent",
                          marker=dict(line=dict(color="#17213e",width=3)))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#edf2ff",showlegend=False,margin=dict(t=15,b=15,l=10,r=10))
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("### Customer profile by age")
        fig = px.histogram(df,x="age",color="subscribed",nbins=18,barmode="overlay",
                           color_discrete_map={"Yes":"#36d6b0","No":"#7189ff"},
                           labels={"age":"Age","subscribed":"Subscribed"})
        fig.update_traces(opacity=.78)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#edf2ff",legend_title_text="",margin=dict(t=15,b=15))
        fig.update_xaxes(gridcolor="rgba(255,255,255,.08)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,.08)")
        st.plotly_chart(fig,use_container_width=True)

    a,b = st.columns(2)
    with a:
        st.markdown("### Subscription by job")
        job_rate = df.groupby("job",as_index=False).agg(
            Customers=("subscribed","size"),
            Subscription_Rate=("subscribed",lambda s:(s=="Yes").mean()*100))
        fig=px.bar(job_rate,x="job",y="Subscription_Rate",color="Subscription_Rate",
                   color_continuous_scale=["#4776e6","#36d6b0"],text_auto=".1f")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#edf2ff",coloraxis_showscale=False,
                          xaxis_title="",yaxis_title="Subscription rate (%)")
        st.plotly_chart(fig,use_container_width=True)
    with b:
        st.markdown("### Average call duration")
        duration=df.groupby("subscribed",as_index=False)["call_duration_sec"].mean()
        fig=px.bar(duration,x="subscribed",y="call_duration_sec",color="subscribed",
                   color_discrete_map={"Yes":"#36d6b0","No":"#7189ff"},text_auto=".0f")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#edf2ff",showlegend=False,xaxis_title="",yaxis_title="Seconds")
        st.plotly_chart(fig,use_container_width=True)

elif page == "Model Performance":
    st.subheader("🧠 AdaBoost model evaluation")
    st.write("The model is trained using the same core settings as your notebook: 100 estimators, learning rate 0.5, and an 80/20 stratified split.")
    c1,c2,c3 = st.columns(3)
    with c1: metric_card("Training accuracy",f"{train_acc:.1%}","Training split")
    with c2: metric_card("Testing accuracy",f"{test_acc:.1%}","Unseen test split")
    with c3: metric_card("Weak learners",str(len(model.estimators_)),"Decision stumps")

    left,right=st.columns([1,1.15])
    with left:
        st.markdown("### Confusion matrix")
        cm=confusion_matrix(y_test,y_pred,labels=["No","Yes"])
        fig=px.imshow(cm,text_auto=True,x=["Predicted No","Predicted Yes"],
                      y=["Actual No","Actual Yes"],color_continuous_scale="Blues",aspect="auto")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font_color="#edf2ff",
                          coloraxis_showscale=False,margin=dict(t=20,b=10))
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("### Classification report")
        report=classification_report(y_test,y_pred,labels=["No","Yes"],output_dict=True,zero_division=0)
        rep=pd.DataFrame(report).T
        st.dataframe(rep.round(3),use_container_width=True)
    st.markdown("### Most influential features")
    importance=pd.DataFrame({"Feature":X_all.columns,"Importance":model.feature_importances_})
    importance=importance.sort_values("Importance",ascending=True).tail(12)
    fig=px.bar(importance,x="Importance",y="Feature",orientation="h",
               color="Importance",color_continuous_scale=["#4776e6","#36d6b0"])
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#edf2ff",coloraxis_showscale=False,
                      xaxis_title="Feature importance",yaxis_title="",margin=dict(l=10,r=10,t=15,b=10))
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Metrics are calculated on the held-out test split from the currently loaded CSV.")

elif page == "Predict Customer":
    st.subheader("✨ Predict a new customer")
    st.write("Enter customer details below. The app applies the notebook's trained AdaBoost model and displays the predicted subscription probability.")
    with st.form("customer_form"):
        x1,x2,x3=st.columns(3)
        with x1:
            age=st.number_input("Age",min_value=18,max_value=100,value=45,step=1)
            balance=st.number_input("Account balance",min_value=0,value=90000,step=1000)
        with x2:
            job=st.selectbox("Job",sorted(df["job"].dropna().unique()),index=(sorted(df["job"].dropna().unique()).index("Salaried") if "Salaried" in set(df["job"]) else 0))
            loan=st.selectbox("Personal loan",["No","Yes"])
        with x3:
            duration=st.number_input("Call duration (seconds)",min_value=0,max_value=10000,value=600,step=10)
            calls=st.number_input("Calls in this campaign",min_value=0,max_value=100,value=2,step=1)
        previous=st.selectbox("Previous campaign result",sorted(df["previous_result"].dropna().unique()))
        submitted=st.form_submit_button("🚀 Predict subscription",use_container_width=True)

    if submitted:
        new=pd.DataFrame([{
            "age":age,"balance":balance,"loan":loan,
            "call_duration_sec":duration,"calls_this_campaign":calls,
            "job":job,"previous_result":previous
        }])
        new_encoded=pd.get_dummies(new,columns=["job","previous_result","loan"],dtype=int)
        new_encoded=new_encoded.reindex(columns=X_all.columns,fill_value=0)
        pred=model.predict(new_encoded)[0]
        probs=model.predict_proba(new_encoded)[0]
        classes=list(model.classes_)
        yes_prob=float(probs[classes.index("Yes")]) if "Yes" in classes else 0.0
        no_prob=float(probs[classes.index("No")]) if "No" in classes else 0.0
        st.markdown("---")
        if pred=="Yes":
            st.success("The model predicts: LIKELY TO SUBSCRIBE")
        else:
            st.warning("The model predicts: NOT LIKELY TO SUBSCRIBE")
        p1,p2=st.columns(2)
        with p1: metric_card("Probability: Yes",f"{yes_prob:.1%}","Estimated subscription probability")
        with p2: metric_card("Probability: No",f"{no_prob:.1%}","Estimated non-subscription probability")
        fig=go.Figure(go.Bar(x=["Yes","No"],y=[yes_prob,no_prob],
                             marker_color=["#36d6b0","#7189ff"],
                             text=[f"{yes_prob:.1%}",f"{no_prob:.1%}"],textposition="outside"))
        fig.update_layout(yaxis=dict(range=[0,1],tickformat=".0%"),paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)",font_color="#edf2ff",
                          showlegend=False,margin=dict(t=25,b=10))
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Probabilities are model estimates, not guarantees.")

elif page == "Dataset Explorer":
    st.subheader("🗂️ Explore your customer records")
    c1,c2,c3=st.columns(3)
    with c1: metric_card("Rows",f"{len(df):,}","Cleaned records")
    with c2: metric_card("Columns",str(df.shape[1]),"Model input + target")
    with c3: metric_card("Duplicate rows",str(raw_df.duplicated().sum()),"In uploaded source")
    search=st.text_input("🔎 Search within the dataset")
    view=df.copy()
    if search:
        mask=view.astype(str).apply(lambda col:col.str.contains(search,case=False,na=False)).any(axis=1)
        view=view[mask]
    st.dataframe(view,use_container_width=True,height=430)
    st.download_button("⬇️ Download cleaned dataset",df.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_bank_marketing.csv",mime="text/csv")
    st.markdown("### Column summary")
    st.dataframe(df.describe(include="all").transpose().fillna("—"),use_container_width=True)

st.markdown("---")
st.markdown("<div class='small-muted'>PREDICT.AI · Bank Marketing Analytics · AdaBoost Classification</div>",unsafe_allow_html=True)
