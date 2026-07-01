"""Loader pentru dataset-ul 20 Newsgroups folosit in laboratorul NLP."""
from __future__ import annotations

from sklearn.datasets import fetch_20newsgroups

# Categoriile de calculatoare din 20 Newsgroups. Sunt pastrate in tema
# proiectului deoarece aplicatia trateaza interventii si mesaje IT.
IT_CATEGORIES = [
    "comp.graphics",
    "comp.os.ms-windows.misc",
    "comp.sys.ibm.pc.hardware",
    "comp.sys.mac.hardware",
    "comp.windows.x",
]


def load_20newsgroups_it(limit: int = 5000):
    """Incarca 20 Newsgroups doar pentru categoriile IT.

    Dataset-ul, TF-IDF si cei patru clasificatori sunt folosite in laboratorul
    NLP. Proiectul extinde laboratorul prin interfata, comparatii configurabile
    si studiu al dictionarelor TF-IDF (unigrame/bigrame/trigrame).
    """
    train = fetch_20newsgroups(
        subset="train",
        categories=IT_CATEGORIES,
        remove=("headers", "footers", "quotes"),
    )
    test = fetch_20newsgroups(
        subset="test",
        categories=IT_CATEGORIES,
        remove=("headers", "footers", "quotes"),
    )

    train_limit = min(int(limit), len(train.data))
    test_limit = min(len(test.data), max(500, train_limit // 3))
    x_train, y_train = train.data[:train_limit], train.target[:train_limit]
    x_test, y_test = test.data[:test_limit], test.target[:test_limit]
    labels = [name.replace("comp.", "") for name in train.target_names]
    return x_train, x_test, y_train, y_test, labels, "20 Newsgroups - IT categories"


def load_dataset_by_name(name: str, limit: int):
    """Compatibilitate cu interfata: proiectul foloseste un singur dataset."""
    return load_20newsgroups_it(limit)
