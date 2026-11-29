import streamlit as st
import pandas as pd

st.title("My First Data Science App")
st.write("나의 첫 번째 데이터 분석 웹사이트!")

data = pd.DataFrame({
    "Month": [1, 2, 3, 4, 5],
    "Sales": [100, 250, 150, 300, 400]
})

st.dataframe(data)
st.bar_chart(data.set_index("Month"))

name = st.text_input("이름을 입력하세요")

if name:
    st.success(f"{name}님 환영합니다!")
