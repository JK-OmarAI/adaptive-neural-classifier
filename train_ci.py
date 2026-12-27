import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
TABULAR_EXTENSIONS = {".csv"}


def parse_args():
    default_data = Path(__file__).resolve().parent / "datasets" / "breast_cancer.csv"
    parser = argparse.ArgumentParser(
        description="Train ANN for tabular data or CNN for image data."
    )
    parser.add_argument(
        "--data",
        default=str(default_data),
        help="Path to CSV file or image folder. Defaults to datasets/breast_cancer.csv.",
    )
    parser.add_argument(
        "--target",
        help="Target column name for tabular data. If omitted, the last column is used.",
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Epochs for CNN training on image data."
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for CNN training."
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=128,
        help="Image width/height used for CNN input.",
    )
    return parser.parse_args()


def detect_dataset_type(path: Path) -> str:
    if path.is_file() and path.suffix.lower() in TABULAR_EXTENSIONS:
        return "tabular"

    if path.is_dir():
        image_files = [file for file in path.rglob("*") if file.suffix.lower() in IMAGE_EXTENSIONS]
        if image_files:
            return "image"

    raise ValueError(
        "Unsupported dataset. Use a CSV file for tabular data or a folder containing images."
    )


def infer_task_type(target_series: pd.Series) -> str:
    if target_series.dtype == "object":
        return "classification"
    unique_values = target_series.nunique(dropna=True)
    if unique_values <= 20:
        return "classification"
    return "regression"


def train_ann_on_tabular(data_path: Path, target_column: str | None):
    df = pd.read_csv(data_path)
    if df.empty:
        raise ValueError("The CSV file is empty.")

    target_column = target_column or df.columns[-1]
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' was not found in the dataset.")

    x = df.drop(columns=[target_column])
    y = df[target_column]
    task_type = infer_task_type(y)

    numeric_features = x.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [col for col in x.columns if col not in numeric_features]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    stratify = y if task_type == "classification" else None
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=stratify
    )

    if task_type == "classification":
        model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
    else:
        model = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    print(f"Dataset type: tabular")
    print(f"Model used: ANN ({model.__class__.__name__})")
    print(f"Task type: {task_type}")
    print(f"Rows: {len(df)}, Features: {x.shape[1]}")
    print(f"Target column: {target_column}")

    if task_type == "classification":
        accuracy = accuracy_score(y_test, predictions)
        print(f"Accuracy: {accuracy:.4f}")
        print("Classification report:")
        print(classification_report(y_test, predictions))
    else:
        mse = mean_squared_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions, squared=False)
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        print(f"MAE: {mae:.4f}")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2 score: {r2:.4f}")


def build_cnn_model(input_shape, num_classes):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for CNN image training. Install it with 'pip install tensorflow'."
        ) from exc

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Rescaling(1.0 / 255, input_shape=input_shape),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn_on_images(data_path: Path, img_size: int, batch_size: int, epochs: int):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for CNN image training. Install it with 'pip install tensorflow'."
        ) from exc

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size,
    )

    class_names = train_ds.class_names
    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    model = build_cnn_model((img_size, img_size, 3), len(class_names))
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)
    _, accuracy = model.evaluate(val_ds, verbose=0)

    print("Dataset type: image")
    print("Model used: CNN (TensorFlow/Keras)")
    print(f"Classes: {class_names}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Final training loss: {history.history['loss'][-1]:.4f}")
    print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")


def main():
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset path was not found: {data_path}")

    dataset_type = detect_dataset_type(data_path)
    if dataset_type == "tabular":
        train_ann_on_tabular(data_path, args.target)
    else:
        train_cnn_on_images(data_path, args.img_size, args.batch_size, args.epochs)


if __name__ == "__main__":
    main()
