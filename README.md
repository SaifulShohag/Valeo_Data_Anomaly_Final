# Valeo Data Anomaly: Defect Prediction on Starter Motor Production Lines

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Latest-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-green.svg)](https://pandas.pydata.org/)
[![Academic Project](https://img.shields.io/badge/M2-Institut_Polytechnique_de_Paris-red.svg)](https://www.ip-paris.fr/)

## 📌 Project Overview
This repository contains the code and methodology for a machine learning project developed during my M2 at **Institut Polytechnique de Paris**, in collaboration with **Valeo**. 

The primary objective is to build predictive models that forecast manufacturing defects (classified as **OK / KO**) on starter motor production lines. By analyzing sensor measurements taken during assembly, this model enables the early isolation of defective units *before* they reach the final, time-consuming test benches, thereby optimizing production efficiency and reducing costs.

## 📊 Dataset & Challenges
* **Size:** Over 34,000 samples collected directly from Valeo assembly lines.
* **Features:** Sensor measurements, primarily focusing on physical parameters like **torques** and **angles**.
* **Core Challenge - Class Imbalance:** As with most manufacturing lines, actual defects (KO) are extremely rare compared to successful assemblies (OK). A significant portion of this project focuses on addressing this severe class imbalance to prevent the model from blindly predicting the majority class.

## 🧠 Methodology
1. **Data Preprocessing & EDA:** Cleaning sensor data, handling missing values, and exploring the distributions of torques and angles for both OK and KO parts.
2. **Handling Class Imbalance:** Implementing advanced resampling techniques (e.g., SMOTE, undersampling) and adjusting class weights to ensure the minority class is properly learned.
3. **Model Selection:** Experimenting with various machine learning algorithms, including **Naive Bayes** as a baseline, alongside more advanced tree-based models and SVMs.
4. **Evaluation:** Due to the imbalanced nature of the dataset, standard accuracy is an invalid metric. The models are evaluated primarily using the **Area Under the Receiver Operating Characteristic Curve (AUROC)**.

## 📈 Key Results
* Successfully built an anomaly detection pipeline capable of early defect isolation.
* Achieved an **AUROC score > 0.675** on the highly imbalanced 34k+ sample dataset, demonstrating the model's robust ability to distinguish between normal and defective motor assemblies despite the sparse anomaly data.

## 🛠️ Technologies Used
* **Programming Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** scikit-learn (Naive Bayes, SVM, Evaluation Metrics)
* **Data Visualization:** Matplotlib, Seaborn

## 📂 Repository Structure
```text
Valeo_Data_Anomaly_Final/
│
├── data/                   # (Ignored) Raw and processed sensor datasets
├── notebooks/              # Jupyter notebooks containing EDA and model training steps
│   ├── 01_EDA_and_Preprocessing.ipynb
│   └── 02_Model_Training_and_Evaluation.ipynb
├── src/                    # Source code for data pipelines and ML models
│   ├── data_processing.py
│   ├── models.py
│   └── evaluate.py
├── presentation/           # Project presentation and output reports (PDFs)
├── requirements.txt        # Python package dependencies
└── README.md               # Project documentation
````

## 🚀 Installation & Usage

1.  **Clone the repository:**

    ```bash
    git clone [https://github.com/SaifulShohag/Valeo_Data_Anomaly_Final.git](https://github.com/SaifulShohag/Valeo_Data_Anomaly_Final.git)
    cd Valeo_Data_Anomaly_Final
    ```

2.  **Create a virtual environment and install dependencies:**

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    pip install -r requirements.txt
    ```

3.  **Run the analysis:**

      * Navigate to the `notebooks/` directory to view the step-by-step exploratory data analysis and model training processes.
      * *(Optional: Add specific command-line execution instructions if you have a `main.py` entry point)*.

## 👤 Author

**Saiful Shohag** \* **LinkedIn:** [linkedin.com/in/saifeir990](https://www.google.com/search?q=https://linkedin.com/in/saifeir990)

  * **GitHub:** [@SaifulShohag](https://www.google.com/search?q=https://github.com/SaifulShohag)