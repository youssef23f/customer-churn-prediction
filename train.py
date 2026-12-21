from sklearn.model_selection import train_test_split

from config import DATA_PATH, MODEL_PATH, RANDOM_STATE, TEST_SIZE
from data_prep import load_data, split_xy
from model import ChurnModel


def main():
    df = load_data(DATA_PATH)
    X, y = split_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = ChurnModel().fit(X_train, y_train)
    model.evaluate(X_test, y_test)
    model.save(MODEL_PATH)


if __name__ == "__main__":
    main()