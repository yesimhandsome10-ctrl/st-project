import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

st.title("닭강정 팀 프로젝트")
st.header("처벌이 강할수록 범죄가 정말 줄어들까?")

# --- 1. 데이터 불러오기 ---
filepath = 'data/전과자_재범기간_및_종류_20261125122139.xlsx'
df_raw = pd.read_excel(filepath, sheet_name='데이터', header=None)
data = df_raw.iloc[3:].copy().reset_index(drop=True)

# --- 2. 데이터 개요 ---
st.subheader("1. 원본 데이터 개요")
st.write(f"- **총 데이터 크기:** {data.shape[0]}행(Row) × {data.shape[1]}열(Column)")

# --- 3. 데이터 전처리 ---
cols = [
    '범죄별_1', '범죄별_2', '범죄별_3', '합계',
    '동종_소계', '동종_1개월이내', '동종_3개월이내', '동종_6개월이내', '동종_1년이내', '동종_2년이내', '동종_3년이내', '동종_3년초과',
    '이종_소계', '이종_1개월이내', '이종_3개월이내', '이종_6개월이내', '이종_1년이내', '이종_2년이내', '이종_3년이내', '이종_3년초과'
]
data.columns = cols

data['범죄별_1'] = data['범죄별_1'].ffill()
data['범죄별_2'] = data['범죄별_2'].ffill()

for c in cols[3:]:
    data[c] = pd.to_numeric(data[c].replace('-', 0), errors='coerce').fillna(0)

# 최하위 범죄만 남기기 위한 조건
is_leaf = (
    ((data['범죄별_1'] == '형법범') & (data['범죄별_3'] != '소계')) |
    ((data['범죄별_1'] == '특별법범') & (data['범죄별_2'] != '소계'))
)

# 세부 범죄이면서 재범자가 0명 초과인 범죄만 필터링
leaves = data[is_leaf & (data['합계'] > 0)].copy().reset_index(drop=True)
leaves['범죄명'] = np.where(leaves['범죄별_3'] != '소계', leaves['범죄별_3'], leaves['범죄별_2'])

# 비율 데이터 계산
leaves['동종재범률'] = leaves['동종_소계'] / leaves['합계']
leaves['단기1년재범률'] = (
    leaves['동종_1개월이내'] + leaves['동종_3개월이내'] + leaves['동종_6개월이내'] + leaves['동종_1년이내'] +
    leaves['이종_1개월이내'] + leaves['이종_3개월이내'] + leaves['이종_6개월이내'] + leaves['이종_1년이내']
) / leaves['합계']
leaves['장기3년초과재범률'] = (leaves['동종_3년초과'] + leaves['이종_3년초과']) / leaves['합계']

# 가설 검증을 위한 '처벌 수위' 분류
def categorize_punishment(crime_name):
    if any(x in crime_name for x in ['살인', '강도', '방화']):
        return '1. 매우 강함 (벌금형 없음)'
    elif any(x in crime_name for x in ['성폭력', '마약', '통화']):
        return '2. 강함 (중형)'
    elif any(x in crime_name for x in ['절도', '사기', '폭행', '상해']):
        return '3. 보통 (징역·벌금 선택)'
    elif any(x in crime_name for x in ['도로교통법', '위생', '폐기물', '예비군']):
        return '4. 약함 (벌금형 위주)'
    else:
        return '5. 기타 범죄'

leaves['처벌수위(분류)'] = leaves['범죄명'].apply(categorize_punishment)

features = ['범죄명', '합계', '처벌수위(분류)', '동종재범률', '단기1년재범률', '장기3년초과재범률']
df_final = leaves[features].copy()

# --- 4. 전처리 결과 및 제외된 12개 데이터 설명 ---
st.subheader("2. 데이터 전처리 결과 및 기준")
st.write(f"원본 데이터 {data.shape[0]}행 중 **총 12개의 데이터를 제외**하고 {df_final.shape[0]}개의 세부 범죄만 남겼습니다.")
st.markdown("""
**[제외된 12개 데이터의 기준]**
* **중복 집계 방지 (10건 제외):** 전체 범죄 총합계 행, 형법범/특별법범 대분류 소계 행, 재산범죄 등 중분류 소계 행 등은 하위 범죄와 이중으로 계산되므로 뺐습니다.
* **통계적 무의미 및 특수 범죄 (2건 제외):** '내란의 죄'처럼 일반인이 저지르기 힘들거나, 해당 연도에 재범 인원이 아예 0명(-)이어서 재범률(비율)을 계산할 수 없는 빈 데이터는 제외했습니다.
""")
st.dataframe(df_final)

# --- 5. 탐색적 데이터 분석 그래프 (EDA) ---
st.subheader("3. 탐색적 데이터 분석 (EDA)")

# 5-1. 높은 순 (상위 10개)
st.write("#### 📈 동종재범률 상위 10개 범죄 (높은 순)")
top10 = df_final.sort_values('동종재범률', ascending=False).head(10)

chart_high = alt.Chart(top10).mark_bar(color='#1f77b4').encode(
    x=alt.X('범죄명', sort='-y', title='범죄명'), 
    y=alt.Y('동종재범률', title='동종재범률')
).properties(height=400)
st.altair_chart(chart_high, use_container_width=True)

# 5-2. 낮은 순 (하위 10개 + 살인, 방화 등 강력범죄 포함)
st.write("#### 📉 동종재범률 최하위권 및 주요 강력범죄 비교 (낮은 순)")
st.caption("우리의 초기 예상(강력범죄의 재범률이 높을 것이다)이 맞는지 검증하기 위한 그래프입니다.")

bottom10 = df_final.sort_values('동종재범률', ascending=True).head(10)
target_crimes = ['살인', '방화', '성폭력', '강도']
violent_df = df_final[df_final['범죄명'].isin(target_crimes)]
bottom_and_violent = pd.concat([bottom10, violent_df]).drop_duplicates(subset=['범죄명'])
bottom_and_violent = bottom_and_violent.sort_values('동종재범률', ascending=True)

chart_low = alt.Chart(bottom_and_violent).mark_bar(color='#ff7f0e').encode(
    x=alt.X('범죄명', sort='y', title='범죄명'), 
    y=alt.Y('동종재범률', title='동종재범률')
).properties(height=400)
st.altair_chart(chart_low, use_container_width=True)

# --- 6. 팀 가설 검증 결과 요약 ---
st.subheader("4. 가설 검증: 처벌이 강할수록 재범률이 줄어들까?")
st.write("""
주요 범죄별 **실제 법정형(징역·벌금)**과 동종재범률을 직접 비교한 결과, 저희의 **초기 가설은 기각(틀림)**되었습니다.
* **벌금형이 아예 없고 최소 징역 3년~사형까지 선고되는 중범죄(살인·방화·강도)**는 동종재범률이 **10% 안팎**으로 매우 낮았습니다.
* 반면 **벌금형(500만~2,000만 원 이하)으로 처벌이 가능한 범죄(절도·도로교통법·사기)**는 오히려 동종재범률이 **37~43%대**로 최상위권을 기록했습니다.
""")

# 주요 범죄별 실제 법정형(형법 및 도로교통법 기준) 매핑
penalty_map = {
    '절도': '6년 이하 징역 또는 1,000만 원 이하 벌금 (형법 제329조)',
    '도로교통법': '1~5년 이하 징역 또는 500만~2,000만 원 벌금 (음주운전 기준)',
    '사기': '10년 이하 징역 또는 2,000만 원 이하 벌금 (2026년 개정: 20년/5,000만 원)',
    '강도': '3년 이상의 유기징역 / 벌금형 없음 (형법 제333조)',
    '살인': '사형, 무기 또는 5년 이상의 징역 / 벌금형 없음 (형법 제250조)',
    '방화': '무기 또는 3년 이상의 징역 / 벌금형 없음 (현주건조물 기준, 형법 제164조)'
}

hyp_crimes = ['절도', '도로교통법', '사기', '강도', '살인', '방화']
hyp_df = df_final[df_final['범죄명'].isin(hyp_crimes)][['범죄명', '처벌수위(분류)', '동종재범률']].copy()
hyp_df['법정형(징역·벌금 기준)'] = hyp_df['범죄명'].map(penalty_map)
hyp_df['동종재범률(%)'] = (hyp_df['동종재범률'] * 100).round(1).astype(str) + '%'

# 보기 좋게 열 순서 정렬 후 출력
hyp_df = hyp_df.sort_values('동종재범률', ascending=False)[['범죄명', '처벌수위(분류)', '법정형(징역·벌금 기준)', '동종재범률(%)']]
st.dataframe(hyp_df, use_container_width=True, hide_index=True)
