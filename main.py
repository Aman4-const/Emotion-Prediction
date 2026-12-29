
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import numpy as np
import pickle
import re


# --------------------------------------------------
# 1. MODEL CONFIGURATION
# --------------------------------------------------

MODEL_PATH = "Artifacts/BiGRU_Model.keras"
TOKENIZER_PATH = "Artifacts/tokenizer.pkl"

MAX_SEQUENCE_LENGTH = 50

# IMPORTANT:
# This order MUST match the order used during training.
EMOTION_LABELS = [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise"
]

EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲"
}


# --------------------------------------------------
# 2. TEXT PREPROCESSING
# --------------------------------------------------

def preprocess_text(text: str) -> str:

    text = text.lower().strip()

    # Remove apostrophes
    text = re.sub(r"'", "", text)

    # Remove special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# 3. REQUEST AND RESPONSE SCHEMAS
# --------------------------------------------------

class TextInput(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The sentence to analyze"
    )


class PredictionResponse(BaseModel):

    text: str
    predicted_emotion: str
    confidence: float
    all_probabilites: dict[str, float]


class HealthResponse(BaseModel):

    status: str
    model_loaded: bool


# --------------------------------------------------
# 4. MODEL AND TOKENIZER LOADING
# --------------------------------------------------

dl_model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading BiGRU model and tokenizer...")

    try:

        dl_model["BiGRU"] = load_model(MODEL_PATH)

        with open(TOKENIZER_PATH, "rb") as file:
            dl_model["Tokenizer"] = pickle.load(file)

        print("Model loaded successfully!")
        print("Tokenizer loaded successfully!")

        # Check model output classes
        output_shape = dl_model["BiGRU"].output_shape

        print("Model output shape:", output_shape)

        if output_shape[-1] != len(EMOTION_LABELS):
            raise ValueError(
                "Model output classes do not match emotion labels."
            )

    except Exception as e:

        dl_model.clear()

        print("Model loading error:", str(e))

        raise RuntimeError(
            "Failed to load model or tokenizer."
        ) from e

    yield

    dl_model.clear()

    print("Model resources released.")


# --------------------------------------------------
# 5. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Moodline Emotion Detection API",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)


# --------------------------------------------------
# 6. HOMEPAGE
# --------------------------------------------------

@app.get("/", include_in_schema=False)
def server_ui():

    return FileResponse("static/index.html")


# --------------------------------------------------
# 7. HEALTH CHECK
# --------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health_check():

    return HealthResponse(
        status="Server is running",
        model_loaded=(
            "BiGRU" in dl_model
            and "Tokenizer" in dl_model
        )
    )


# --------------------------------------------------
# 8. EMOTION PREDICTION
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_emotion(text_input: TextInput):

    BiGRU_model = dl_model.get("BiGRU")
    tokenizer_model = dl_model.get("Tokenizer")

    if BiGRU_model is None or tokenizer_model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet."
        )

    try:

        # Step 1: Preprocess input
        cleaned_text = preprocess_text(text_input.text)

        if not cleaned_text:

            raise HTTPException(
                status_code=400,
                detail="Please enter meaningful text."
            )

        # Step 2: Tokenize text
        tokenized_text = tokenizer_model.texts_to_sequences(
            [cleaned_text]
        )

        # Check whether tokenizer recognizes any words
        if not tokenized_text[0]:

            raise HTTPException(
                status_code=422,
                detail="No recognized words found in the input."
            )

        # Step 3: Padding
        padded_sequence = pad_sequences(
            tokenized_text,
            maxlen=MAX_SEQUENCE_LENGTH,
            padding="post",
            truncating="post"
        )

        # Step 4: Model prediction
        probabilities = BiGRU_model.predict(
            padded_sequence,
            verbose=0
        )[0]

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64
        )

        # Step 5: Validate model output
        if (
            len(probabilities) != len(EMOTION_LABELS)
            or not np.all(np.isfinite(probabilities))
        ):

            raise HTTPException(
                status_code=500,
                detail="Invalid model prediction output."
            )

        # Step 6: Get highest probability
        top_emotion_index = int(
            np.argmax(probabilities)
        )

        predicted_emotion = EMOTION_LABELS[
            top_emotion_index
        ]

        confidence = float(
            probabilities[top_emotion_index]
        )

        # Step 7: All emotion probabilities
        all_probabilities = {

            label: float(prob)

            for label, prob in zip(
                EMOTION_LABELS,
                probabilities
            )

        }

        # Debugging information
        print("\n----------- PREDICTION -----------")

        print("Original:", text_input.text)
        print("Cleaned:", cleaned_text)
        print("Tokens:", tokenized_text)
        print("Predicted:", predicted_emotion)
        print("Confidence:", confidence)
        print("Probabilities:", all_probabilities)

        print("----------------------------------\n")

        # Step 8: Return response
        return PredictionResponse(

            text=text_input.text,

            predicted_emotion=predicted_emotion,

            confidence=confidence,

            all_probabilites=all_probabilities

        )

    except HTTPException:
        raise

    except Exception as e:

        print("Prediction error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Unable to process emotion prediction."
        )
