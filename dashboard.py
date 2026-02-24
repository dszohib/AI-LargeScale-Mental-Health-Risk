import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.title("National Mental Health Analytics Dashboard")

df = pd.read_csv("data/national_mental_health_dataset.csv")

st.metric("Total Records", len(df))
st.metric("Average Risk Score", round(df["risk_score"].mean(), 3))

st.subheader("Risk Distribution by Region")
plt.figure()
sns.boxplot(x="region", y="risk_score", data=df)
st.pyplot(plt)

st.subheader("Depression vs Risk")
plt.figure()
plt.scatter(df["depression_score"], df["risk_score"])
st.pyplot(plt)