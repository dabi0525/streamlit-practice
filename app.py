import io

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Auto EDA Lab", page_icon="📊", layout="wide")
st.title("📊 Auto EDA Lab")
st.caption("CSV를 업로드하면 데이터를 탐색하고 주요 특징을 자동으로 요약합니다.")

@st.cache_data(show_spinner=False, max_entries=8)
def read_csv(raw, encoding, separator):
    encodings = ["utf-8-sig", "cp949", "euc-kr", "utf-16"] if encoding == "자동" else [encoding]
    last_error = None
    for enc in encodings:
        try:
            if separator == "자동":
                return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
            return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=separator)
        except UnicodeError as exc:
            last_error = exc
    raise ValueError("파일 인코딩을 확인해 주세요.") from last_error

@st.cache_data(show_spinner=False)
def sample_data():
    rng = np.random.default_rng(42)
    n = 240
    price = rng.integers(10, 150, n)
    units = rng.integers(1, 15, n)
    df = pd.DataFrame({
        "category": rng.choice(["Electronics", "Beauty", "Clothing"], n),
        "price": price,
        "units": units,
        "sales": price * units,
        "rating": rng.choice([1., 2., 3., 4., 5.], n, p=[.04, .06, .15, .35, .4]),
        "month": rng.integers(1, 13, n)
    })
    df.loc[rng.choice(n, 12, replace=False), "rating"] = np.nan
    return pd.concat([df, df.iloc[:3]], ignore_index=True)

with st.sidebar:
    st.header("데이터 설정")
    uploaded = st.file_uploader("CSV 파일 업로드", type=["csv"])
    encoding = st.selectbox("문자 인코딩", ["자동", "utf-8-sig", "cp949", "euc-kr", "utf-16"])
    delimiter = st.selectbox("구분 문자", ["쉼표 (,)", "탭", "세미콜론 (;)", "자동"])
    sep = {"쉼표 (,)": ",", "탭": "\t", "세미콜론 (;)": ";", "자동": "자동"}[delimiter]
    st.caption("파일이 없으면 연습용 가상 데이터로 분석합니다.")
    st.download_button("예제 CSV 다운로드", sample_data().to_csv(index=False).encode("utf-8-sig"),
                       file_name="sample_eda.csv", mime="text/csv")
    st.info("개인정보나 민감한 정보가 포함된 데이터는 공개 앱에 업로드하지 마세요.")

if uploaded is None:
    df = sample_data()
    st.info("현재 연습용 가상 데이터를 분석하고 있습니다. 왼쪽에서 CSV를 업로드해 보세요.")
else:
    try:
        with st.spinner("CSV 읽는 중..."):
            df = read_csv(uploaded.getvalue(), encoding, sep)
        st.success(f"업로드 완료: {uploaded.name}")
    except Exception as exc:
        st.error(f"CSV를 읽을 수 없습니다. 인코딩과 구분 문자를 확인하세요. ({type(exc).__name__})")
        st.stop()

if df.empty or len(df.columns) == 0:
    st.warning("데이터 행과 열이 모두 있는 CSV가 필요합니다.")
    st.stop()

rows, cols = df.shape
missing = df.isna().sum()
missing_pct = missing / rows * 100
duplicates = int(df.duplicated().sum())
numeric = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
num_cols = list(numeric.columns)
cat_cols = [c for c in df.columns if c not in num_cols]
summary = pd.DataFrame({
    "자료형": df.dtypes.astype(str),
    "결측치 수": missing,
    "결측률(%)": missing_pct.round(2),
    "고유값 수": df.nunique(dropna=True)
})
summary.index.name = "변수"

m1, m2, m3, m4 = st.columns(4)
m1.metric("행 (Rows)", f"{rows:,}")
m2.metric("열 (Columns)", f"{cols:,}")
m3.metric("결측치 비율", f"{missing.sum() / (rows * cols) * 100:.2f}%")
m4.metric("중복 행", f"{duplicates:,}")

overview, quality, dist, relationship, insights = st.tabs(
    ["01 데이터 개요", "02 데이터 품질", "03 변수 분포", "04 변수 관계", "05 자동 인사이트"]
)

with overview:
    st.subheader("데이터 미리보기")
    preview = st.slider("표시할 최대 행 수", 10, 100, 20, step=10)
    st.dataframe(df.head(preview), use_container_width=True)
    st.subheader("변수별 정보")
    st.dataframe(summary, use_container_width=True)
    st.caption(f"수치형 {len(num_cols)}개 · 기타 변수 {len(cat_cols)}개 (CSV 자동 추론 기준)")
    if num_cols:
        st.subheader("기초통계량")
        st.dataframe(numeric.describe().T, use_container_width=True)
    else:
        st.info("수치형 변수가 없어 기초통계량을 생략합니다.")

with quality:
    st.subheader("결측치 분석")
    missing_table = summary[["결측치 수", "결측률(%)"]].sort_values("결측치 수", ascending=False)
    affected = missing_table[missing_table["결측치 수"] > 0]
    if affected.empty:
        st.success("결측치가 없습니다.")
    else:
        st.dataframe(affected, use_container_width=True)
        top_missing = affected.head(30).reset_index()
        st.plotly_chart(px.bar(top_missing, x="결측률(%)", y="변수", orientation="h",
                              title="결측률 상위 30개 변수"), use_container_width=True)
    st.subheader("중복 데이터")
    st.write(f"완전히 동일한 행 중 첫 행을 제외한 중복 행: {duplicates:,}개")
    if duplicates:
        st.dataframe(df[df.duplicated(keep=False)].head(100), use_container_width=True)
        st.caption("중복 그룹의 예시 최대 100행입니다. 원본은 수정하지 않습니다.")
    if num_cols:
        st.caption("무한대 값은 수치 분석에서 제외하지만 원본 결측치 통계에는 포함하지 않습니다.")

with dist:
    if num_cols:
        st.subheader("수치형 변수 분포")
        col = st.selectbox("수치형 변수 선택", num_cols)
        values = numeric[col].dropna()
        if not values.empty:
            bins = st.slider("히스토그램 구간 수", 5, 80, 20)
            st.plotly_chart(px.histogram(values.to_frame(), x=col, nbins=bins,
                                         title=f"{col} 분포"), use_container_width=True)
            st.plotly_chart(px.box(values.to_frame(), y=col, title=f"{col} 상자그림"),
                            use_container_width=True)
            q1, q3 = values.quantile([.25, .75])
            iqr = q3 - q1
            outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
            a, b, c = st.columns(3)
            a.metric("평균", f"{values.mean():,.3g}")
            b.metric("중앙값", f"{values.median():,.3g}")
            c.metric("IQR 기준 이상치 후보", f"{outliers:,}")
            st.caption("이상치 후보는 자동 제거하지 않습니다. 분석 맥락에 따라 확인하세요.")
        else:
            st.info("이 변수에는 유효한 수치가 없습니다.")
    if cat_cols:
        st.subheader("범주형 및 기타 변수 빈도")
        cat = st.selectbox("변수 선택", cat_cols)
        counts = df[cat].value_counts(dropna=True).head(20)
        if counts.empty:
            st.info("결측치가 아닌 값이 없습니다.")
        else:
            chart = pd.DataFrame({"값": counts.index.astype(str), "빈도": counts.to_numpy()})
            st.plotly_chart(px.bar(chart, x="값", y="빈도", title=f"{cat} 상위 20개 값"),
                            use_container_width=True)
            st.dataframe(chart, use_container_width=True)
            st.caption("고유값이 많은 변수는 상위 20개 값만 표시합니다.")

with relationship:
    st.subheader("상관관계 분석")
    if len(num_cols) >= 2:
        selected = st.multiselect("상관계수에 포함할 변수 (최대 30개)", num_cols,
                                  default=num_cols[:min(10, len(num_cols))], max_selections=30)
        method = st.radio("상관계수", ["pearson", "spearman"], horizontal=True)
        if len(selected) >= 2:
            corr = numeric[selected].corr(method=method)
            st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                                      zmin=-1, zmax=1, title="상관계수 히트맵"),
                            use_container_width=True)
            st.caption("결측치는 변수 쌍별로 제외합니다. 상수 변수 등은 상관계수가 계산되지 않을 수 있습니다.")
        else:
            st.info("변수를 두 개 이상 선택하세요.")
        st.subheader("산점도")
        left, right = st.columns(2)
        x = left.selectbox("X축", num_cols)
        y = right.selectbox("Y축", num_cols, index=1)
        points = numeric[[x, y]].dropna() if x != y else numeric[[x]].dropna()
        if not points.empty:
            if len(points) > 10000:
                points = points.sample(10000, random_state=42)
                st.caption("산점도에는 무작위 표본 10,000행을 표시합니다.")
            st.plotly_chart(px.scatter(points, x=x, y=y, opacity=.65), use_container_width=True)
        else:
            st.info("함께 관측된 유효한 데이터가 없습니다.")
    else:
        st.info("상관관계 분석에는 수치형 변수가 두 개 이상 필요합니다.")

with insights:
    st.subheader("What did you learn?")
    findings = [f"데이터는 {rows:,}행, {cols:,}열이며 수치형 변수는 {len(num_cols)}개입니다."]
    if missing.sum():
        worst = missing_pct.idxmax()
        findings.append(f"결측률이 가장 높은 변수는 '{worst}'로 {missing_pct[worst]:.1f}%입니다. 결측 원인을 확인할 필요가 있습니다.")
    else:
        findings.append("기록된 결측치가 없습니다.")
    findings.append(f"중복 행은 {duplicates:,}개입니다. 중복이 오류인지 반복 관측인지 확인해 보세요." if duplicates else "완전히 동일한 중복 행이 없습니다.")
    if len(num_cols) >= 2:
        candidates = num_cols[:30]
        corr = numeric[candidates].corr()
        best = None
        for i, x_name in enumerate(candidates):
            for y_name in candidates[i+1:]:
                value = corr.loc[x_name, y_name]
                if pd.notna(value) and (best is None or abs(value) > abs(best[2])):
                    best = (x_name, y_name, value)
        if best:
            x_name, y_name, value = best
            findings.append(f"첫 {len(candidates)}개 수치형 변수 중 절대 피어슨 상관계수가 가장 큰 쌍은 '{x_name}'와 '{y_name}'입니다 (r = {value:.3f}). 상관관계가 인과관계를 뜻하지는 않습니다.")
    if cat_cols:
        name = cat_cols[0]
        counts = df[name].value_counts(dropna=True)
        if not counts.empty:
            findings.append(f"'{name}'의 최빈값은 '{counts.index[0]}'이며 유효 관측치 중 {counts.iloc[0] / counts.sum() * 100:.1f}%를 차지합니다.")
    for i, finding in enumerate(findings, 1):
        st.markdown(f"**{i}.** {finding}")
    st.caption("규칙 기반 통계 요약이며 GPT API를 사용하지 않습니다. 자동 요약을 실제 데이터의 맥락과 함께 해석하세요.")
    report = "Auto EDA Lab - 분석 요약\n\n" + "\n".join(f"{i}. {f}" for i, f in enumerate(findings, 1))
    st.download_button("인사이트 TXT 다운로드", report.encode("utf-8-sig"),
                       file_name="eda_insights.txt", mime="text/plain")
    st.download_button("변수별 요약 CSV 다운로드", summary.to_csv().encode("utf-8-sig"),
                       file_name="eda_summary.csv", mime="text/csv")

st.divider()
st.caption("Auto EDA Lab · Python / Pandas / Plotly / Streamlit")
