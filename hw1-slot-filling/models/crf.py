"""Course-provided skeleton for Part A: CRF slot filling.

The constructor, `fit()`, and `predict()` are fully implemented — they
wire the model together and call into `sklearn-crfsuite`. The one thing
left to implement is `extract_features()`: turning a tokenized sentence
into a per-token feature dict. Per the README, feature engineering *is*
the Part A assignment — look for the `# TODO: implement` block below.
"""

from __future__ import annotations
from typing import Any, cast
import sklearn_crfsuite


class CRFModel:
    def __init__(self) -> None:
        """Initialize underlying `sklearn-crfsuite` CRF estimator.

        Reasonable defaults are set here; override them by editing this
        constructor or by reconstructing `self.model` with different
        hyperparameters as you experiment.
        """
        self.model = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=0.1,
            c2=0.1,
            max_iterations=100,
            all_possible_transitions=True,
        )

    def extract_features(self, sentence: list[str]) -> list[dict[str, Any]]:
        """Convert a tokenized sentence into one feature dict per token.

        This is the part you implement.

        Args:
            sentence: A list of token strings, e.g. ["show", "me", "flights", "to", "boston"].

        Returns:
            A list the same length as `sentence`, where each element is a
            dict of features for the token at that position. Typical
            features to consider: word identity, casing, prefixes/suffixes,
            surrounding-token context window, gazetteers if you build them.
        """
        # These are the feature-template knobs to vary in later ablations.
        context_window = 1
        prefix_lengths = (1, 2, 3)
        suffix_lengths = (1, 2, 3)
        use_word_shape = True
        use_casing = True
        use_digit_features = True
        use_hyphen_feature = True

        def word_shape(token: str) -> str:
            """Collapse character runs: ``Boston-12`` becomes ``Xx-d``."""
            shape: list[str] = []
            for char in token:
                marker = (
                    "X" if char.isupper() else "x" if char.islower()
                    else "d" if char.isdigit() else char
                )
                if not shape or marker != shape[-1]:
                    shape.append(marker)
            return "".join(shape)

        def token_features(token: str, offset: str) -> dict[str, Any]:
            """Return lexical and orthographic features, namespaced by offset."""
            lower = token.lower()
            features: dict[str, Any] = {
                f"{offset}word": lower,
                **{f"{offset}prefix{n}": lower[:n] for n in prefix_lengths},
                **{f"{offset}suffix{n}": lower[-n:] for n in suffix_lengths},
            }
            if use_casing:
                features.update({
                    f"{offset}isupper": token.isupper(),
                    f"{offset}istitle": token.istitle(),
                    f"{offset}islower": token.islower(),
                })
            if use_word_shape:
                features[f"{offset}shape"] = word_shape(token)
            if use_digit_features:
                features[f"{offset}isdigit"] = token.isdigit()
                features[f"{offset}hasdigit"] = any(char.isdigit() for char in token)
            if use_hyphen_feature:
                features[f"{offset}hashyphen"] = "-" in token
            return features

        sentence_features: list[dict[str, Any]] = []

        for index, token in enumerate(sentence):
            features: dict[str, Any] = {"bias": 1.0}
            features.update(token_features(token, ""))

            for offset in range(1, context_window + 1):
                previous = index - offset
                following = index + offset
                if previous >= 0:
                    features.update(token_features(sentence[previous], f"-{offset}:"))
                else:
                    features[f"BOS{offset}"] = True
                if following < len(sentence):
                    features.update(token_features(sentence[following], f"+{offset}:"))
                else:
                    features[f"EOS{offset}"] = True

            sentence_features.append(features)
        return sentence_features

    def fit(self, sentences: list[list[str]], labels: list[list[str]]) -> None:
        """Train CRF on tokenized sentences and their BIO label sequences.

        Args:
            sentences: A list of tokenized sentences.
            labels: A list of BIO label sequences, one per sentence, aligned
                token-for-token with `sentences`.
        """
        features = [self.extract_features(sentence) for sentence in sentences]
        self.model.fit(features, labels)

    def predict(self, sentences: list[list[str]], vocab: Any = None) -> list[list[str]]:
        """Predict BIO label sequences for tokenized sentences.

        Args:
            sentences: A list of tokenized sentences.
            vocab: Unused. Accepted only so `CRFModel.predict()` and
                `BiLSTMModel.predict()` share the exact same call signature —
                sklearn-crfsuite works on raw token features, not vocab ids,
                so there's nothing for CRF to look up here. This is
                intentional, not a bug.

        Returns:
            A list of predicted BIO label sequences, one per sentence,
            aligned token-for-token with `sentences`.
        """
        features = [self.extract_features(sentence) for sentence in sentences]
        return cast(list[list[str]], self.model.predict(features))
