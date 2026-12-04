import os
import pandas as pd 
import joblib 

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline 
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

MODEL_FILE = "model.pkl1"
PIPELINE_FILE = "pipeline.pkl1"

def build_pipeline(text_attribs):
    text_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=5000
    )),
    ])

    full_pipeline = ColumnTransformer([
    ("trxt", text_pipeline, text_attribs)
    ]) 

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    # TRANING PHASE
    sms_data = pd.read_csv("sms-spam.csv", encoding='latin1')
    train_set, test_set = train_test_split(sms_data, test_size=0.2, random_state=42)

    sms = train_set.copy()
    # Saperate features and labels
    sms_labels = sms["label"].copy()
    sms_feature = sms.drop("label", axis=1)

    text_attribs = "massage"

    pipeline = build_pipeline(text_attribs)
    sms_prepared = pipeline.fit_transform(sms_feature)

    model = MultinomialNB()
    model.fit(sms_prepared, sms_labels)

    # Save model and pipeline
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("model traind and saved.")

        

else:
    # INFERENCE PHASE
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)


    input_data = pd.read_csv("input.csv")
    transform_input = pipeline.transform(input_data)
    predicition = model.predict(transform_input)
    input_data["massage"] = predicition

    input_data.to_csv("output.csv", index=False)
    print("INferance complete. Results saved to  output.csv")