# 🌟 Star Classifier (Physics-Informed)

A Machine Learning project that classifies stars and validates data using the **Stefan-Boltzmann Law**. 

Unlike standard ML models that blindly trust input data, this system wraps a **Decision Tree Classifier** inside a custom **Physics Validation Layer**. If a star's attributes violate the laws of thermodynamics ($L \propto R^2 T^4$), the system rejects the prediction and flags it as an anomaly.

## 🚀 Features
* **Hybrid AI:** Combines Scikit-Learn (Machine Learning) with hard-coded Physics rules.
* **Anomaly Detection:** Automatically catches "Frankenstein Stars" (e.g., Cold stars that are impossibly bright).
* **Smart Visualization:** Generates a Hertzsprung-Russell (H-R) Diagram where valid stars are colored by type and anomalies are marked with a black **X**.
* **Robust Data Handling:** Automatically switches to backup data if the CSV file is missing.

## 🛠️ Tech Stack
* **Python 3.x**
* **Pandas** (Data Processing)
* **Scikit-Learn** (ML Model)
* **Matplotlib** (Scientific Plotting)

## 📦 How to Run

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/preetam-5115/Star-Classifier.git](https://github.com/preetam-5115/Star-Classifier.git)
    cd Star-Classifier
    ```

2.  **Install dependencies:**
    ```bash
    pip install pandas matplotlib scikit-learn
    ```

3.  **Run the script:**
    ```bash
    python star_classifier.py
    ```

## 📊 Example Output

**Console:**
```text
--- System Ready ---
Test Star (1000K, 10000L): AI predicts 'Supergiant'
Physics Validation: FAILED (Anomaly detected)
