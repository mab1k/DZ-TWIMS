"""PLSA для ДЗ-2: предобработка, EM, регуляризация, выбор числа тем."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


RU_STOP = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то", "все",
    "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по",
    "только", "ее", "мне", "было", "вот", "от", "меня", "еще", "нет", "о", "из",
    "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли", "если", "уже", "или",
    "ни", "быть", "был", "него", "до", "вас", "нибудь", "опять", "уж", "вам",
    "ведь", "там", "потом", "себя", "ничего", "ей", "может", "они", "тут", "где",
    "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем", "была", "сам",
    "чтоб", "без", "будто", "чего", "раз", "тоже", "себе", "под", "будет", "ж",
    "тогда", "кто", "этот", "того", "потому", "этого", "какой", "совсем", "ним",
    "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас",
    "были", "куда", "зачем", "сказать", "всех", "никогда", "сегодня", "можно",
    "при", "наконец", "два", "об", "другой", "хоть", "после", "над", "больше",
    "тот", "через", "эти", "нас", "про", "всего", "них", "какая", "много",
    "разве", "три", "эту", "моя", "впрочем", "хорошо", "свою", "этой", "перед",
    "иногда", "лучше", "чуть", "том", "нельзя", "такой", "им", "более", "всегда",
    "конечно", "всю", "между", "это", "эта", "этих", "этим", "мне", "тебе",
    "моя", "мой", "моё", "мое", "твоя", "твой", "твое", "твоё", "наш", "нашa",
    "ваш", "просто", "очень", "ещё", "лишь", "свой", "свои", "свою",
    "своей", "своих", "всё", "всей", "всем", "кого", "кому",
}


def preprocess_lyrics(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"\[.*?\]", " ", text)
    text = re.sub(r"[^а-яa-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if len(t) >= 3 and t not in RU_STOP]
    return " ".join(tokens)


@dataclass
class PLSAResult:
    theta: np.ndarray  # (D, K)
    phi: np.ndarray    # (K, W)
    history: list
    vocab: list
    vectorizer: CountVectorizer
    n_dw: sparse.csr_matrix


class PLSA:
    """Классический PLSA (EM) с опциональной регуляризацией."""

    def __init__(
        self,
        n_topics: int = 10,
        max_iter: int = 40,
        tol: float = 1e-4,
        random_state: int = 0,
        regularization: Optional[str] = "smooth",
        tau: float = 0.1,
        beta: float = 0.05,
        max_features: int = 8000,
        min_df: int = 5,
        max_df: float = 0.5,
    ):
        self.n_topics = n_topics
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.regularization = regularization  # None | "smooth" | "sparse" | "both"
        self.tau = tau    # сила сглаживания (Dirichlet-like)
        self.beta = beta  # сила разреживания
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.result_: Optional[PLSAResult] = None

    def _vectorize(self, texts: list[str]) -> tuple[sparse.csr_matrix, CountVectorizer]:
        cleaned = [preprocess_lyrics(t) for t in texts]
        vec = CountVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            token_pattern=r"(?u)\b\w+\b",
        )
        n_dw = vec.fit_transform(cleaned)
        return n_dw.tocsr(), vec

    def _init_params(self, D: int, W: int, K: int, rng: np.random.Generator):
        theta = rng.random((D, K)) + 1e-3
        theta /= theta.sum(axis=1, keepdims=True)
        phi = rng.random((K, W)) + 1e-3
        phi /= phi.sum(axis=1, keepdims=True)
        return theta, phi

    def _apply_regularization(self, theta: np.ndarray, phi: np.ndarray):
        reg = self.regularization
        if reg in ("smooth", "both"):
            # аддитивное сглаживание ~ Dirichlet prior
            theta = theta + self.tau / theta.shape[1]
            phi = phi + self.tau / phi.shape[1]
        if reg in ("sparse", "both"):
            # мягкая разреживающая регуляризация: прижимаем малые вероятности
            theta = np.maximum(theta - self.beta * theta.mean(axis=1, keepdims=True), 1e-12)
            phi = np.maximum(phi - self.beta * phi.mean(axis=1, keepdims=True), 1e-12)
        theta = np.maximum(theta, 1e-12)
        phi = np.maximum(phi, 1e-12)
        theta /= theta.sum(axis=1, keepdims=True)
        phi /= phi.sum(axis=1, keepdims=True)
        return theta, phi

    def fit(self, texts: list[str], n_dw: sparse.csr_matrix | None = None,
            vectorizer: CountVectorizer | None = None) -> "PLSA":
        rng = np.random.default_rng(self.random_state)
        if n_dw is None:
            n_dw, vectorizer = self._vectorize(texts)
        else:
            assert vectorizer is not None

        D, W = n_dw.shape
        K = self.n_topics
        theta, phi = self._init_params(D, W, K, rng)

        # индексы ненулевых (d, w)
        n_dw_coo = n_dw.tocoo()
        rows, cols, vals = n_dw_coo.row, n_dw_coo.col, n_dw_coo.data.astype(np.float64)
        history = []
        prev_ll = -np.inf

        for it in range(self.max_iter):
            # E: r_dwk ∝ theta_dk * phi_kw
            joint = theta[rows] * phi[:, cols].T  # (nnz, K)
            r = joint / (joint.sum(axis=1, keepdims=True) + 1e-300)

            # M: взвешенные частоты
            weighted = vals[:, None] * r
            theta_num = np.zeros((D, K), dtype=np.float64)
            np.add.at(theta_num, rows, weighted)
            phi_num = np.zeros((K, W), dtype=np.float64)
            for k in range(K):
                np.add.at(phi_num[k], cols, weighted[:, k])

            # пустые документы -> равномерный theta
            empty = theta_num.sum(axis=1) <= 0
            theta_num[empty] = 1.0
            theta = theta_num + 1e-12
            phi = phi_num + 1e-12
            theta /= theta.sum(axis=1, keepdims=True)
            phi /= phi.sum(axis=1, keepdims=True)
            theta, phi = self._apply_regularization(theta, phi)

            pwd = (theta[rows] * phi[:, cols].T).sum(axis=1)
            ll = float(np.sum(vals * np.log(pwd + 1e-300)))
            history.append(ll)
            # при регуляризации чистый LL не обязан монотонно расти
            if abs(ll - prev_ll) < self.tol * (1 + abs(prev_ll)):
                break
            prev_ll = ll

        vocab = list(vectorizer.get_feature_names_out())
        self.result_ = PLSAResult(theta=theta, phi=phi, history=history,
                                  vocab=vocab, vectorizer=vectorizer, n_dw=n_dw)
        return self

    def transform(self, texts: list[str], max_iter: int = 20) -> np.ndarray:
        """Fold-in: фиксируем phi, оцениваем theta для новых документов."""
        assert self.result_ is not None
        phi = self.result_.phi
        vec = self.result_.vectorizer
        cleaned = [preprocess_lyrics(t) for t in texts]
        n_dw = vec.transform(cleaned).tocsr()
        D, W = n_dw.shape
        K = self.n_topics
        rng = np.random.default_rng(self.random_state)
        theta = rng.random((D, K)) + 1e-3
        theta /= theta.sum(axis=1, keepdims=True)

        coo = n_dw.tocoo()
        rows, cols, vals = coo.row, coo.col, coo.data.astype(np.float64)
        for _ in range(max_iter):
            joint = theta[rows] * phi[:, cols].T
            r = joint / (joint.sum(axis=1, keepdims=True) + 1e-300)
            weighted = vals[:, None] * r
            theta_num = np.zeros((D, K))
            np.add.at(theta_num, rows, weighted)
            empty = theta_num.sum(axis=1) <= 0
            theta_num[empty] = 1.0
            theta = np.maximum(theta_num, 1e-12)
            theta /= theta.sum(axis=1, keepdims=True)
        return theta

    def top_words(self, n: int = 12) -> list[list[str]]:
        assert self.result_ is not None
        phi, vocab = self.result_.phi, self.result_.vocab
        out = []
        for k in range(self.n_topics):
            idx = np.argsort(phi[k])[::-1][:n]
            out.append([vocab[i] for i in idx])
        return out

    def top_docs(self, meta: pd.DataFrame, n: int = 3) -> list[pd.DataFrame]:
        assert self.result_ is not None
        theta = self.result_.theta
        tables = []
        for k in range(self.n_topics):
            idx = np.argsort(theta[:, k])[::-1][:n]
            chunk = meta.iloc[idx][["artist", "title"]].copy()
            chunk["p_topic"] = theta[idx, k]
            tables.append(chunk.reset_index(drop=True))
        return tables


def select_n_topics(
    texts: list[str],
    ks: list[int] | None = None,
    holdout: float = 0.15,
    max_iter: int = 25,
    regularization: str = "smooth",
    random_state: int = 0,
    max_features: int = 5000,
) -> pd.DataFrame:
    """Выбор K по hold-out perplexity (меньше — лучше)."""
    if ks is None:
        ks = [5, 8, 10, 12, 15]
    rng = np.random.default_rng(random_state)
    n = len(texts)
    idx = np.arange(n)
    rng.shuffle(idx)
    cut = int(n * (1 - holdout))
    train_idx, test_idx = idx[:cut], idx[cut:]
    train_texts = [texts[i] for i in train_idx]
    test_texts = [texts[i] for i in test_idx]

    # словарь только по train, иначе hold-out слегка врёт
    probe = PLSA(
        n_topics=ks[0], max_iter=1, max_features=max_features,
        regularization=regularization, random_state=random_state,
    )
    n_train, vec = probe._vectorize(train_texts)
    n_test = vec.transform([preprocess_lyrics(t) for t in test_texts]).tocsr()

    rows = []
    for K in ks:
        model = PLSA(
            n_topics=K, max_iter=max_iter, regularization=regularization,
            random_state=random_state, max_features=max_features,
        )
        model.fit(train_texts, n_dw=n_train, vectorizer=vec)
        theta_te = model.transform(test_texts, max_iter=15)
        phi = model.result_.phi
        coo = n_test.tocoo()
        if coo.nnz == 0:
            perp = float("inf")
            ll = 0.0
        else:
            pwd = (theta_te[coo.row] * phi[:, coo.col].T).sum(axis=1)
            ll = float(np.sum(coo.data * np.log(pwd + 1e-300)))
            n_tokens = float(coo.data.sum())
            perp = float(np.exp(-ll / max(n_tokens, 1.0)))
        rows.append({"K": K, "holdout_ll": ll, "perplexity": perp, "train_ll": model.result_.history[-1]})
        print(f"K={K}: holdout perplexity={perp:.1f}, train_ll={model.result_.history[-1]:.1f}")
    return pd.DataFrame(rows)
