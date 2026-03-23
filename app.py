import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from pymongo import MongoClient
import datetime

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Stock App", layout="wide")



# ---------------- MONGODB ----------------
client = MongoClient("mongodb://localhost:27017/")
db = client["stockDB"]
collection = db["stocks"]

# ---------------- SIDEBAR ----------------
menu = st.sidebar.radio("Menu", ["Home", "Search Stock", "History", "CRUD"])

# ---------------- FUNCTION ----------------
def get_stock_data(ticker):
    data = yf.download(ticker, period="6mo")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    return data if not data.empty else None

# ---------------- HOME ----------------
if menu == "Home":
    st.title("📈 Stock Prediction App")
    st.write("Predict stock prices using machine learning.")
# ---------------- SEARCH ----------------
elif menu == "Search Stock":

    stocks = [
    "TCS.NS",
    "INFY.NS",
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "WIPRO.NS"
]

    ticker = st.selectbox("Select Stock", stocks)

    if ticker:
        data = get_stock_data(ticker)

        if data is None:
            st.error("Invalid Stock ❌")
        else:
            st.success("Data Loaded ✅")

            st.subheader("Closing Price")
            st.line_chart(data["Close"])

            data["MA20"] = data["Close"].rolling(20).mean()
            data["MA50"] = data["Close"].rolling(50).mean()

            plot_data = data[["Close", "MA20", "MA50"]].dropna()

            st.subheader("Moving Average")
            if not plot_data.empty:
                st.line_chart(plot_data)

            # Prediction
            data = data.dropna()

            if len(data) > 50:
                data["Prediction"] = data["Close"].shift(-1)

                X = np.array(data.drop(["Prediction"], axis=1))[:-1]
                y = np.array(data["Prediction"])[:-1]

                model = LinearRegression()
                model.fit(X, y)

                prediction = model.predict([X[-1]])[0]

                st.subheader(f"Prediction: {prediction:.2f}")

                # Save
                note = st.text_input("Note")

                if st.button("Save to MongoDB"):
                    collection.insert_one({
                        "ticker": ticker,
                        "prediction": float(prediction),
                        "note": note,
                        "date": str(datetime.datetime.now().date())
                    })
                    st.success("Saved ✅")

# ---------------- HISTORY ----------------
elif menu == "History":

    st.subheader("All Records")

    records = list(collection.find())

    if records:
        df = pd.DataFrame(records)

        # remove MongoDB id column
        if "_id" in df.columns:
            df = df.drop(columns=["_id"])

        st.dataframe(df, use_container_width=True)

        st.success(f"Total Records: {len(df)}")

    else:
        st.warning("No Data Found")

# ---------------- CRUD ----------------
elif menu == "CRUD":

    st.subheader("CRUD Operations")

    records = list(collection.find())

    if records:
        for r in records:
            st.markdown("---")

            col1, col2, col3 = st.columns([3,2,2])

            col1.write(f"{r['ticker']} | {r['prediction']}")

            # Update
            new_note = col2.text_input("Update Note", key=str(r["_id"]))

            if col2.button("Update", key="u"+str(r["_id"])):
                collection.update_one(
                    {"_id": r["_id"]},
                    {"$set": {"note": new_note}}
                )
                st.success("Updated ✅")
                st.rerun()

            # Delete
            if col3.button("Delete", key="d"+str(r["_id"])):
                collection.delete_one({"_id": r["_id"]})
                st.warning("Deleted ❌")
                st.rerun()

    else:
        st.warning("No Records Available")