# streamlit_app.py
import streamlit as st
import pandas as pd
import pickle
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Load Model & Dataset
# -------------------------------
@st.cache_resource
def load_model():
    with open("xgb_model (1).pkl", "rb") as f:
        model = pickle.load(f)
    return model

@st.cache_data
def load_data():
    return pd.read_csv("breast_cancer_data___.csv")

model = load_model()
df = load_data()

# Encode target if it's categorical
if df['treatment'].dtype == 'object':
    le = LabelEncoder()
    df['treatment_encoded'] = le.fit_transform(df['treatment'])
    target_col = 'treatment_encoded'
else:
    target_col = 'treatment'

# -------------------------------
# Dashboard Title
# -------------------------------
st.title("💊 Breast Cancer Treatment Dashboard")
st.markdown("Explore the dataset, visualize patterns, evaluate the model, and make predictions.")

# -------------------------------
# Sidebar Navigation
# -------------------------------
page = st.sidebar.radio("Navigation", [
    "📊 Data Exploration", 
    "📈 Visualizations", 
    "📊 Model Evaluation",
    "🤖 Model Prediction"
])

# -------------------------------
# Page 1: Data Exploration
# -------------------------------
if page == "📊 Data Exploration":
    st.subheader("Dataset Overview")
    st.write(df.head())

    st.write("**Dataset Shape:**", df.shape)
    st.write("**Missing Values:**")
    st.write(df.isnull().sum())

    with st.expander("View Summary Statistics"):
        st.write(df.describe())

    st.markdown("### 🔍 Advanced Filtering")
    filter_cols = st.multiselect("Select columns to filter", df.columns)
    filtered_df = df.copy()
    for col in filter_cols:
        if df[col].dtype in ['int64', 'float64']:
            min_val, max_val = st.slider(f"Filter {col}", float(df[col].min()), float(df[col].max()), (float(df[col].min()), float(df[col].max())))
            filtered_df = filtered_df[(filtered_df[col] >= min_val) & (filtered_df[col] <= max_val)]
        else:
            selected_vals = st.multiselect(f"Select values for {col}", df[col].unique())
            if selected_vals:
                filtered_df = filtered_df[filtered_df[col].isin(selected_vals)]
    st.write(filtered_df)

# -------------------------------
# Page 2: Visualizations
# -------------------------------
elif page == "📈 Visualizations":
    st.subheader("Data Visualizations")

    chart_type = st.selectbox("Choose a chart type", ["Histogram", "Boxplot", "Scatter Plot", "Correlation Heatmap"])

    if chart_type == "Histogram":
        col = st.selectbox("Select column", df.select_dtypes(include=['int64','float64']).columns)
        fig, ax = plt.subplots()
        ax.hist(df[col], bins=20, color='skyblue', edgecolor='black')
        ax.set_title(f"Histogram of {col}")
        st.pyplot(fig)

    elif chart_type == "Boxplot":
        col = st.selectbox("Select column", df.select_dtypes(include=['int64','float64']).columns)
        fig, ax = plt.subplots()
        sns.boxplot(x=df[col], ax=ax)
        ax.set_title(f"Boxplot of {col}")
        st.pyplot(fig)

    elif chart_type == "Scatter Plot":
        col_x = st.selectbox("Select X-axis", df.select_dtypes(include=['int64','float64']).columns)
        col_y = st.selectbox("Select Y-axis", df.select_dtypes(include=['int64','float64']).columns)
        fig, ax = plt.subplots()
        ax.scatter(df[col_x], df[col_y], alpha=0.7)
        ax.set_xlabel(col_x)
        ax.set_ylabel(col_y)
        ax.set_title(f"Scatter Plot of {col_x} vs {col_y}")
        st.pyplot(fig)

    elif chart_type == "Correlation Heatmap":
        fig, ax = plt.subplots(figsize=(8,6))
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

# -------------------------------
# Page 3: Model Evaluation
# -------------------------------
elif page == "📊 Model Evaluation":
    st.subheader("Model Performance Metrics")

    X = df.drop(columns=['treatment', target_col], errors='ignore')
    y = df[target_col]

    preds = model.predict(X)
    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds, average='weighted', zero_division=0)
    rec = recall_score(y, preds, average='weighted', zero_division=0)
    f1 = f1_score(y, preds, average='weighted', zero_division=0)

    st.write(f"**Accuracy:** {acc:.2f}")
    st.write(f"**Precision:** {prec:.2f}")
    st.write(f"**Recall:** {rec:.2f}")
    st.write(f"**F1-score:** {f1:.2f}")

    # Confusion Matrix
    cm = confusion_matrix(y, preds)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    # ROC Curve (only if binary classification)
    if len(y.unique()) == 2:
        fpr, tpr, _ = roc_curve(y, preds)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, color='blue', label=f'AUC = {roc_auc:.2f}')
        ax.plot([0, 1], [0, 1], color='red', linestyle='--')
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        st.pyplot(fig)

# -------------------------------
# Page 4: Model Prediction
# -------------------------------
elif page == "🤖 Model Prediction":
    st.subheader("Predict Treatment")

    feature_cols = [col for col in df.columns if col not in ['treatment', target_col]]
    user_input = {}
    for col in feature_cols:
        if df[col].dtype in ['int64','float64']:
            val = st.number_input(f"Enter value for {col}", float(df[col].min()), float(df[col].max()), float(df[col].mean()))
        else:
            val = st.selectbox(f"Select value for {col}", df[col].unique())
        user_input[col] = val

    if st.button("Predict"):
        input_df = pd.DataFrame([user_input])
        for col in input_df.select_dtypes(include=['object']).columns:
            input_df[col] = pd.Categorical(input_df[col]).codes  # simple encoding
        prediction = model.predict(input_df)[0]

        if 'le' in locals():
            prediction = le.inverse_transform([int(prediction)])[0]

        st.success(f"Predicted Treatment: **{prediction}**")
import os

MODEL_PATH = r"C:\Users\samra\OneDrive\Desktop\breast_cancer_treatment\xgb_model.pkl"

def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model
