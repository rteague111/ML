# ENVIRONMENT NOTE: This script uses Python 3.11.9
# The sk12onnx runtime wont run on the latest Python version

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

# creating a dummy dataset

data = {

    "feature1": np.random.rand(100),
    "feature2": np.random.rand(100),
    "target": np.random.rand(100)
}
df = pd.DataFrame(data)

X = df[["feature1", "feature2"]].values
y = df["target"].values

# 2.) Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3.)train a scikit-learn model

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained!")

# 4.) Convert to ONNX
initial_type = [("float_input", FloatTensorType([None, X_train.shape[1]]))]
onnx_model = convert_sklearn(model, initial_types=initial_type)

onnx_model_path = "linear_model.onnx"
with open(onnx_model_path, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"ONNX model saved to {onnx_model_path}")

# 5.) Run inference with ONNX Runtime
session = ort.InferenceSession(onnx_model_path)
input_name = session.get_inputs()[0].name

preds = session.run(None, {input_name: X_test.astype(np.float32)})[0]

print("Predictions (first 5):", preds[:5])
