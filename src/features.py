"""Leakage-safe Stage 1 feature engineering."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

CATEGORICAL_CORE = [
    "banner_pos", "site_id", "site_domain", "site_category", "app_id", "app_domain",
    "app_category", "device_id", "device_ip", "device_model", "device_type",
    "device_conn_type", "C1", "C14", "C15", "C16", "C17", "C18", "C19", "C20", "C21",
]
CHARACTER_CATEGORICAL = ["character_id", "safety_tier", "creator_type"]
FREQUENCY_KEYS = ["character_id", "device_id", "device_ip", "app_id", "site_id", "C14"]
PAIR_KEYS = [("app_id", "character_id"), ("site_id", "character_id")]


def _normalize_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).lower()).strip()


@dataclass
class CharacterTextEncoder:
    n_components: int = 32
    random_state: int = 42
    word: TfidfVectorizer = field(init=False)
    char: TfidfVectorizer = field(init=False)
    svd: TruncatedSVD = field(init=False)

    def fit(self, characters: pd.DataFrame) -> "CharacterTextEncoder":
        text = self._text(characters)
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25_000, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=35_000, sublinear_tf=True)
        matrix = hstack([self.word.fit_transform(text), self.char.fit_transform(text)], format="csr")
        components = min(self.n_components, max(2, matrix.shape[0] - 1), max(2, matrix.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=components, random_state=self.random_state)
        self.svd.fit(matrix)
        return self

    def transform(self, characters: pd.DataFrame) -> pd.DataFrame:
        matrix = hstack([self.word.transform(self._text(characters)), self.char.transform(self._text(characters))], format="csr")
        values = self.svd.transform(matrix).astype("float32")
        return pd.DataFrame(values, columns=[f"text_svd_{i:02d}" for i in range(values.shape[1])], index=characters.index)

    @staticmethod
    def _text(characters: pd.DataFrame) -> pd.Series:
        return (characters["character_name"].fillna("") + " " + characters["character_description"].fillna("")).map(_normalize_text)

    def save(self, path) -> None:
        joblib.dump(self, path)


@dataclass
class FeatureBuilder:
    dataset_start: pd.Timestamp | None = None
    frequency_maps: dict = field(default_factory=dict)
    text_encoder: CharacterTextEncoder | None = None
    character_vectors: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame, include_text: bool = True, all_characters: pd.DataFrame | None = None) -> "FeatureBuilder":
        self.dataset_start = train["hour_dt"].min()
        for key in FREQUENCY_KEYS:
            self.frequency_maps[key] = train[key].value_counts(dropna=False)
        for left, right in PAIR_KEYS:
            pair = train[left].astype(str) + "|" + train[right].astype(str)
            self.frequency_maps[f"{left}__{right}"] = pair.value_counts()
        if include_text:
            train_chars = train[["character_id", "character_name", "character_description"]].drop_duplicates("character_id").reset_index(drop=True)
            # Vocabulary/SVD are learned on historical characters only. Metadata
            # vectors for unseen characters are transformed without refitting.
            transform_chars = train_chars if all_characters is None else all_characters[["character_id", "character_name", "character_description"]].drop_duplicates("character_id").reset_index(drop=True)
            self.text_encoder = CharacterTextEncoder().fit(train_chars)
            vectors = self.text_encoder.transform(transform_chars)
            vectors.insert(0, "character_id", transform_chars["character_id"].astype(str).values)
            self.character_vectors = vectors.set_index("character_id")
        return self

    def transform(self, frame: pd.DataFrame, variant: str = "full") -> tuple[pd.DataFrame, list[str]]:
        out = pd.DataFrame(index=frame.index)
        for col in CATEGORICAL_CORE:
            out[col] = frame[col].astype(str).fillna("__missing__")
        hour = frame["hour_dt"]
        out["hour_of_day"] = hour.dt.hour.astype("int8")
        out["day_of_week"] = hour.dt.dayofweek.astype("int8")
        out["elapsed_hours"] = ((hour - self.dataset_start).dt.total_seconds() / 3600).astype("float32")
        out["hour_sin"] = np.sin(2 * np.pi * hour.dt.hour / 24).astype("float32")
        out["hour_cos"] = np.cos(2 * np.pi * hour.dt.hour / 24).astype("float32")

        full_variants = {"full", "no_device_ip", "no_device_id", "diagnostic"}
        include_character_id = variant == "character_id" or variant in full_variants
        include_structured = variant in {"structured", "metadata_text_no_id"} or variant in full_variants
        include_text = variant in {"text", "metadata_text_no_id"} or variant in full_variants
        include_conversation = variant in {"conversation", "metadata_text_no_id"} or variant in full_variants
        if include_character_id:
            out["character_id"] = frame["character_id"].astype(str)
        if include_structured:
            out["safety_tier"] = frame["safety_tier"].astype(str)
            out["creator_type"] = frame["creator_type"].astype(str)
            age_hours = ((hour - frame["created_at"]).dt.total_seconds() / 3600).clip(lower=0)
            out["character_age_hours"] = age_hours.astype("float32")
            out["character_age_days"] = (age_hours / 24).astype("float32")
            out["log_character_age"] = np.log1p(age_hours).astype("float32")
            out["description_length"] = frame["character_description"].str.len().fillna(0).astype("int32")
            out["name_length"] = frame["character_name"].str.len().fillna(0).astype("int16")
        if include_text and self.character_vectors is not None:
            joined = self.character_vectors.reindex(frame["character_id"].astype(str))
            joined.index = frame.index
            missing = joined.isna().all(axis=1)
            if missing.any() and self.text_encoder is not None:
                required = ["character_name", "character_description"]
                if all(column in frame for column in required):
                    encoded = self.text_encoder.transform(frame.loc[missing, required])
                    encoded.index = frame.index[missing]
                    joined.loc[missing, encoded.columns] = encoded
            joined = joined.fillna(0)
            out = pd.concat([out, joined], axis=1)
        if include_conversation:
            turn = frame["conversation_turn"].clip(lower=1)
            out["conversation_turn"] = turn.astype("int32")
            out["log_conversation_turn"] = np.log1p(turn).astype("float32")
            out["turn_bucket"] = pd.cut(turn, [0, 1, 3, 10, np.inf], labels=["turn_1", "turn_2_3", "turn_4_10", "turn_11_plus"]).astype(str)
        if variant == "diagnostic":
            out["session_msg_count"] = frame["session_msg_count"].astype("int32")
            out["relative_session_progress"] = (frame["conversation_turn"] / frame["session_msg_count"].clip(lower=1)).clip(0, 1).astype("float32")
            out["log_num_interactions"] = np.log1p(frame["num_interactions"]).astype("float32")

        for key, counts in self.frequency_maps.items():
            character_derived = key == "character_id" or "__character_id" in key
            if character_derived and variant not in ({"character_id"} | full_variants):
                continue
            if "__" in key:
                left, right = key.split("__")
                values = frame[left].astype(str) + "|" + frame[right].astype(str)
            else:
                values = frame[key]
            out[f"log_freq_{key}"] = np.log1p(values.map(counts).fillna(0)).astype("float32")
        if variant == "no_device_ip":
            out = out.drop(columns=["device_ip", "log_freq_device_ip"])
        if variant == "no_device_id":
            out = out.drop(columns=["device_id", "log_freq_device_id"])
        categorical = [c for c in out.columns if out[c].dtype == object or isinstance(out[c].dtype, pd.StringDtype)]
        return out, categorical

    def save(self, path) -> None:
        joblib.dump(self, path)
