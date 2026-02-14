import streamlit as st
import pickle as pkl
import tensorflow as tf
import pandas as pd

model=tf.keras.models.load_model("model.h5")
le=pkl.load(open("label_encoder.pkl","rb"))
ohe=pkl.load(open("ohe.pkl","rb"))
scaler=pkl.load(open("scaler.pkl","rb"))



st.title("Customer churn predection")
credit_score=st.number_input("Enter your credit score")
gender=st.selectbox("Enter your gender",["Male","Female"])
age=st.slider("enter your age",min_value=10,max_value=100)
tenure=st.number_input("Enter tenure")
Balance=st.number_input("Enter balance")
NumOfProducts=st.number_input("Enter No of products")
HasCrCard=st.selectbox("select 1 if you have a crcard otherwise select 0",[0,1])
IsActiveMember=st.selectbox("select 1 if you are active member otherwise select 0",[0,1])
EstimatedSalary=st.number_input("enter your salary")
Geography=st.selectbox("Enter your geography",["France","Germany","Spain"])


input_data = {
    'CreditScore': [credit_score],
    'Gender': [gender],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [Balance],
    'NumOfProducts': [NumOfProducts],
    'HasCrCard': [HasCrCard],
    'IsActiveMember': [IsActiveMember],
    'EstimatedSalary': [EstimatedSalary],
    'Geography': [Geography]
}

input=pd.DataFrame(input_data)


input["Gender"]=le.transform(input["Gender"])
geo=ohe.transform([input["Geography"]])




geo_df=pd.DataFrame(geo.toarray(),columns=ohe.get_feature_names_out())
input_final=pd.concat([input.drop("Geography",axis=1),geo_df],axis=1)





input_data_scaled=scaler.transform(input_final)


model_prediction=model.predict(input_data_scaled)


st.write("The predicted value is ",model_prediction[0][0])

if model_prediction[0][0]>0.5:
    st.write("The customer is likely to churn")
else:
    st.write("The customer is not likely to churn")
