# Ames Housing Premium Classifier 🏡🤖

An end-to-end Machine Learning inference pipeline that identifies premium ("Expensive") residential properties based on structural characteristics, material quality, and spatial features.

This model compresses complex categorical quality scales into a highly optimized, production-ready Random Forest pipeline.

---

## 📊 Project Architecture & Engineering Highlights

* **Multi-Scale Ordinal Encoding:** Dynamically maps features with completely unique quality hierarchies (`KitchenQual`, `ExterQual`, `BsmtExposure`) matching scikit-learn positions one-to-one.
* **Automated Feature Splitting:** Uses dynamic column matching to isolate specified ordinal columns and route all remaining nominal categories directly to a One-Hot Encoder pipeline.
* **Production State Retention:** Implements `.set_output(transform="pandas")` to prevent nested data-stripping issues within the `SimpleImputer` sub-pipelines, ensuring seamless DataFrame transitions during deployment.

---

## 📈 Model Performance & Evaluation

The pipeline was optimized using a 5-fold cross-validated grid search (`GridSearchCV`) targeting a `RandomForestClassifier`. Evaluated against the test partition, the model achieved exceptional classification clarity:

* **Global Prediction Accuracy:** 98.97%
* **Total Mistakes:** Only 15 misclassifications out of 1,460 total test records.

### Confusion Matrix Breakdown

* **True Negatives (Correctly Identified Standard Homes):** 1,238
* **True Positives (Correctly Identified Luxury Homes):** 207
* **False Negatives (Overpriced/Under-featured Properties):** 10
* **False Positives (Premium Standard Extensions):** 5

---

## 🚀 Step-by-Step Inference Guide

To load the optimized model state and generate instant predictions on raw, unseen test partitions, use the following production code inside your inference notebook:

```python
import os
import pickle
import pandas as pd

# 1. Define your verified directory path
project_folder = r"./My-project"

# 2. Re-establish paths to pipeline components
model_path = os.path.join(project_folder, "optimized_rf_classifier.pkl")
data_path = os.path.join(project_folder, "housing_iteration_5_classification.csv")

# 3. Load the grid search wrapper and extract the best estimator
with open(model_path, "rb") as file:
    loaded_search = pickle.load(file)

best_pipe = loaded_search.best_estimator_

# 4. Prevent scikit-learn matrix warnings by preserving column headers
best_pipe.named_steps["columntransformer"].set_output(transform="pandas")

# 5. Read raw data and generate predictions instantly
X_new = pd.read_csv(data_path)
X_new["Predicted_Expensive"] = best_pipe.predict(X_new)
X_new["Expensive_Probability"] = best_pipe.predict_proba(X_new)[:, 1]

# 6. Save results out for Tableau visualization
X_new.to_csv(os.path.join(project_folder, "housing_predictions_output.csv"), index=False)
print("🎉 Deployment Inference Cycle Complete!")
