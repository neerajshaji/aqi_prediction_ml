import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title='AQI Predictor', layout='wide')

model = joblib.load('aqi_prediction.pkl')

medians = pd.read_csv('city_month_medians.csv')

st.title('Next-Day AQI Warning System')

st.write('Predict tomorrow’s AQI using current pollutant measurements.')

st.subheader('Location and Date')

city = st.selectbox('Select City', sorted(medians['city'].unique()))
date = st.date_input('Select Current Date')

st.subheader('Pollutant Measurements')

col1, col2 = st.columns(2)

with col1:
    pm2_5 = st.number_input('PM2.5', min_value=0.0)
    pm10 = st.number_input('PM10', min_value=0.0)
    o3 = st.number_input('O3 (8h max)', min_value=0.0)

with col2:
    so2 = st.number_input('SO2', min_value=0.0)
    dust = st.number_input('Dust', min_value=0.0)

if st.button('Predict Tomorrow AQI'):

    data = medians[
        (medians['city'] == city) &
        (medians['month'] == date.month)
    ].copy()

    if data.empty:
        st.error('Historical data is unavailable for this city and month.')

    else:
        data['pm2_5'] = pm2_5
        data['pm10'] = pm10
        data['o3_8h_max'] = o3
        data['so2'] = so2
        data['dust'] = dust

        prediction = model.predict(data)[0]

        st.subheader('Prediction Result')

        st.metric('Tomorrow AQI', round(prediction, 2))

        st.write('Forecast Date:', date + pd.Timedelta(days=1))

        if prediction < 0 or prediction > 500:
            st.warning('Prediction outside standard AQI range')

        elif prediction <= 50:
            st.success('AQI Category: Good')

        elif prediction <= 100:
            st.success('AQI Category: Satisfactory')

        elif prediction <= 200:
            st.warning('AQI Category: Moderate')

        elif prediction <= 300:
            st.warning('AQI Category: Poor')

        elif prediction <= 400:
            st.error('AQI Category: Very Poor')

        else:
            st.error('AQI Category: Severe')

st.caption('Remaining features are estimated using historical monthly medians.')
st.caption('This is an ML estimate, not an official AQI forecast.')