import re
import pandas as pd


def remove_conflicting_labels(df):
    conflicting_texts = (
        df.groupby("text")["label"]
        .nunique()
        .loc[lambda x: x > 1]
        .index
    )

    cleaned_df = df[~df["text"].isin(conflicting_texts)].copy()

    return cleaned_df


def remove_duplicates(df):
    return df.drop_duplicates(subset=["text"], keep="first").copy()



def clean_text(text):
    text = text.lower()

    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    text = re.sub(r"@\w+", "", text)

    text = re.sub(r"[^a-zA-Z\s]", "", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text
