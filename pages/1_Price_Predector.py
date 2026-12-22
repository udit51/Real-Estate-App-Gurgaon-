
import gzip
import os
import streamlit as st
import pickle
import pandas as pd
import numpy as np

st.set_page_config(page_title="Viz Demo")



@st.cache_data
def load_data():
    with open('df.pkl', 'rb') as file:
        return pickle.load(file)


@st.cache_resource
def load_pipeline():
    if os.path.exists('pipeline.pkl.gz'):
        with gzip.open('pipeline.pkl.gz', 'rb') as file:
            return pickle.load(file)
    with open('pipeline.pkl', 'rb') as file:
        return pickle.load(file)


@st.cache_data
def load_bot_data():
    return pd.read_csv('dataset/data_viz1.csv')


df = load_data()
pipeline = load_pipeline()


st.header('Enter your inputs')

# property_type
property_type = st.selectbox('Property Type',['flat','house'])

# sector
sector = st.selectbox('Sector',sorted(df['sector'].unique().tolist()))

bedrooms = float(st.selectbox('Number of Bedroom',sorted(df['bedRoom'].unique().tolist())))

bathroom = float(st.selectbox('Number of Bathrooms',sorted(df['bathroom'].unique().tolist())))

balcony = st.selectbox('Balconies',sorted(df['balcony'].unique().tolist()))

property_age = st.selectbox('Property Age',sorted(df['agePossession'].unique().tolist()))

built_up_area = float(st.number_input('Built Up Area'))

servant_room = float(st.selectbox('Servant Room',[0.0, 1.0]))
store_room = float(st.selectbox('Store Room',[0.0, 1.0]))

furnishing_type = st.selectbox('Furnishing Type',sorted(df['furnishing_type'].unique().tolist()))
luxury_category = st.selectbox('Luxury Category',sorted(df['luxury_category'].unique().tolist()))
floor_category = st.selectbox('Floor Category',sorted(df['floor_category'].unique().tolist()))

if st.button('Predict'):

    # form a dataframe
    data = [[property_type, sector, bedrooms, bathroom, balcony, property_age, built_up_area, servant_room, store_room, furnishing_type, luxury_category, floor_category]]
    columns = ['property_type', 'sector', 'bedRoom', 'bathroom', 'balcony',
               'agePossession', 'built_up_area', 'servant room', 'store room',
               'furnishing_type', 'luxury_category', 'floor_category']

    # Convert to DataFrame
    one_df = pd.DataFrame(data, columns=columns)

    # predict
    base_price = float(np.expm1(pipeline.predict(one_df))[0])
    low = max(0.0, base_price - 0.22)
    high = base_price + 0.22

    # display
    st.success(f"The estimated price of the {property_type} is between ₹{round(low, 2)} Cr and ₹{round(high, 2)} Cr")
    st.dataframe(one_df)






####### FOR CHATBOT
from chatbot import property_chatbot
# Use the CSV you just uploaded for the bot's knowledge
bot_df = load_bot_data()
property_chatbot(bot_df)