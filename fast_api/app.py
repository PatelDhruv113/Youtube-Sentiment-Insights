import io
import logging
import pickle
import re
from pathlib import Path
from threading import Lock
from typing import Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from pydantic import BaseModel, Field
from wordcloud import WordCloud

logger = logging.getLogger(__name__)
app = FastAPI(title="YouTube Sentiment Insights API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOT_LOCK = Lock()


class TimestampedComment(BaseModel):
    text: str
    timestamp: str


class TimestampedPredictionRequest(BaseModel):
    comments: list[TimestampedComment] = Field(default_factory=list)


class PredictionRequest(BaseModel):
    comments: list[str] = Field(default_factory=list)


class ChartRequest(BaseModel):
    sentiment_counts: dict[str, int] = Field(default_factory=dict)


class WordCloudRequest(BaseModel):
    comments: list[str] = Field(default_factory=list)


class TrendPoint(BaseModel):
    timestamp: str
    sentiment: Literal[-1, 0, 1]


class TrendGraphRequest(BaseModel):
    sentiment_data: list[TrendPoint] = Field(default_factory=list)


def load_model(model_path: Path, vectorizer_path: Path):
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)

    with vectorizer_path.open("rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)

    return model, vectorizer


model, vectorizer = load_model(
    PROJECT_ROOT / "lgbm_model.pkl",
    PROJECT_ROOT / "tfidf_vectorizer.pkl",
)


def preprocess_comment(comment: str) -> str:
    comment = comment.lower().strip()
    comment = re.sub(r"\n", " ", comment)
    comment = re.sub(r"[^A-Za-z0-9\s!?.,]", "", comment)

    stop_words = set(stopwords.words("english")) - {
        "not",
        "but",
        "however",
        "no",
        "yet",
    }
    words = [word for word in comment.split() if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    return " ".join(lemmatizer.lemmatize(word) for word in words)


def predict_comments(comments: list[str]) -> list[int]:
    cleaned_comments = [preprocess_comment(comment) for comment in comments]
    transformed_comments = vectorizer.transform(cleaned_comments)
    return model.predict(transformed_comments.toarray()).tolist()


def image_response(image_buffer: io.BytesIO) -> Response:
    return Response(content=image_buffer.getvalue(), media_type="image/png")


@app.get("/", response_class=PlainTextResponse)
def home() -> str:
    return "Welcome to our FastAPI"


@app.post("/predict_with_timestamps")
def predict_with_timestamps(payload: TimestampedPredictionRequest):
    if not payload.comments:
        return JSONResponse({"error": "No comments provided"}, status_code=400)

    try:
        comments = [item.text for item in payload.comments]
        timestamps = [item.timestamp for item in payload.comments]
        predictions = [str(value) for value in predict_comments(comments)]
    except Exception as error:
        logger.exception("Prediction with timestamps failed")
        return JSONResponse(
            {"error": f"Prediction failed: {error}"},
            status_code=500,
        )

    return [
        {"comment": comment, "sentiment": sentiment, "timestamp": timestamp}
        for comment, sentiment, timestamp in zip(comments, predictions, timestamps)
    ]


@app.post("/predict")
def predict(payload: PredictionRequest):
    if not payload.comments:
        return JSONResponse({"error": "No comments provided"}, status_code=400)

    try:
        predictions = predict_comments(payload.comments)
    except Exception as error:
        logger.exception("Prediction failed")
        return JSONResponse(
            {"error": f"Prediction failed: {error}"},
            status_code=500,
        )

    return [
        {"comment": comment, "sentiment": sentiment}
        for comment, sentiment in zip(payload.comments, predictions)
    ]


@app.post("/generate_chart")
def generate_chart(payload: ChartRequest):
    sentiment_counts = payload.sentiment_counts
    if not sentiment_counts:
        return JSONResponse(
            {"error": "No sentiment counts provided"},
            status_code=400,
        )

    try:
        sizes = [
            sentiment_counts.get("1", 0),
            sentiment_counts.get("0", 0),
            sentiment_counts.get("-1", 0),
        ]
        if sum(sizes) == 0:
            raise ValueError("Sentiment counts sum to zero")

        with PLOT_LOCK:
            figure, axis = plt.subplots(figsize=(6, 6))
            try:
                axis.pie(
                    sizes,
                    labels=["Positive", "Neutral", "Negative"],
                    colors=["#36A2EB", "#C9CBCF", "#FF6384"],
                    autopct="%1.1f%%",
                    startangle=140,
                    textprops={"color": "w"},
                )
                axis.axis("equal")
                image_buffer = io.BytesIO()
                figure.savefig(image_buffer, format="PNG", transparent=True)
            finally:
                plt.close(figure)

        image_buffer.seek(0)
        return image_response(image_buffer)
    except Exception as error:
        logger.exception("Error in /generate_chart")
        return JSONResponse(
            {"error": f"Chart generation failed: {error}"},
            status_code=500,
        )


@app.post("/generate_wordcloud")
def generate_wordcloud(payload: WordCloudRequest):
    if not payload.comments:
        return JSONResponse({"error": "No comments provided"}, status_code=400)

    try:
        text = " ".join(preprocess_comment(comment) for comment in payload.comments)
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color="black",
            colormap="Blues",
            stopwords=set(stopwords.words("english")),
            collocations=False,
        ).generate(text)

        image_buffer = io.BytesIO()
        wordcloud.to_image().save(image_buffer, format="PNG")
        image_buffer.seek(0)
        return image_response(image_buffer)
    except Exception as error:
        logger.exception("Error in /generate_wordcloud")
        return JSONResponse(
            {"error": f"Word cloud generation failed: {error}"},
            status_code=500,
        )


@app.post("/generate_trend_graph")
def generate_trend_graph(payload: TrendGraphRequest):
    if not payload.sentiment_data:
        return JSONResponse(
            {"error": "No sentiment data provided"},
            status_code=400,
        )

    try:
        dataframe = pd.DataFrame(
            [point.model_dump() for point in payload.sentiment_data]
        )
        dataframe["timestamp"] = pd.to_datetime(dataframe["timestamp"])
        dataframe.set_index("timestamp", inplace=True)

        monthly_counts = (
            dataframe.resample("ME")["sentiment"]
            .value_counts()
            .unstack(fill_value=0)
        )
        monthly_totals = monthly_counts.sum(axis=1)
        monthly_percentages = (monthly_counts.T / monthly_totals).T * 100

        for sentiment_value in [-1, 0, 1]:
            if sentiment_value not in monthly_percentages.columns:
                monthly_percentages[sentiment_value] = 0
        monthly_percentages = monthly_percentages[[-1, 0, 1]]

        sentiment_labels = {-1: "Negative", 0: "Neutral", 1: "Positive"}
        colors = {-1: "red", 0: "gray", 1: "green"}

        with PLOT_LOCK:
            figure, axis = plt.subplots(figsize=(12, 6))
            try:
                for sentiment_value in [-1, 0, 1]:
                    axis.plot(
                        monthly_percentages.index,
                        monthly_percentages[sentiment_value],
                        marker="o",
                        linestyle="-",
                        label=sentiment_labels[sentiment_value],
                        color=colors[sentiment_value],
                    )

                axis.set_title("Monthly Sentiment Percentage Over Time")
                axis.set_xlabel("Month")
                axis.set_ylabel("Percentage of Comments (%)")
                axis.grid(True)
                axis.tick_params(axis="x", labelrotation=45)
                axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
                axis.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=12))
                axis.legend()
                figure.tight_layout()

                image_buffer = io.BytesIO()
                figure.savefig(image_buffer, format="PNG")
            finally:
                plt.close(figure)

        image_buffer.seek(0)
        return image_response(image_buffer)
    except Exception as error:
        logger.exception("Error in /generate_trend_graph")
        return JSONResponse(
            {"error": f"Trend graph generation failed: {error}"},
            status_code=500,
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
