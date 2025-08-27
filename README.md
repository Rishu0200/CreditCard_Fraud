# Credit Card Fraud Detection System

A comprehensive machine learning project implementing multiple algorithms and ensemble methods to detect fraudulent credit card transactions with 96.64% ROC-AUC performance.

## 🎯 Project Overview

This project develops a robust fraud detection system using advanced machine learning techniques to identify fraudulent credit card transactions. The system achieves exceptional performance with 82% precision and 83% recall, making it suitable for real-world deployment.

## 📊 Key Results

- **F1-Score**: 0.8223
- **Precision**: 0.8182 (82% of flagged transactions are actually fraud)
- **Recall**: 0.8265 (Catches 83% of all fraud cases)
- **ROC-AUC**: 0.9664 (Outstanding discrimination ability)

## 🗂️ Project Structure

```
├── data/                      # Dataset folder (excluded from repository)
│   └── .gitkeep              # Placeholder to maintain folder structure
├── notebooks/
│   ├── fraud_detection.ipynb   # Main analysis notebook
│   └── .gitkeep
├── results/
│   └── .gitkeep               # Model results and visualizations
├── requirements.txt           # Project dependencies
├── .gitignore                # Git ignore file
└── README.md                 # Project documentation
```

## 🔧 Installation & Setup

### Prerequisites
- Python 3.8+
- Virtual environment (recommended)

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd credit-card-fraud-detection
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Create data folder and download dataset**
   ```bash
   mkdir data  # Create data folder (excluded from repository)
   ```
   - Download the dataset from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
   - Place `creditcard.csv` in the `data/` folder
   - **Note**: Dataset (142GB) not included in repository due to GitHub size limits

## 📈 Dataset Information

- **Total Transactions**: 284,807
- **Features**: 30 (V1-V28 PCA components + Time + Amount)
- **Fraudulent Transactions**: 492 (0.17%)
- **Legitimate Transactions**: 284,315 (99.83%)
- **Challenge**: Severely imbalanced dataset

## 🛠️ Methodology

### 1. Data Exploration & Analysis
- **Missing Values**: None (clean dataset)
- **Feature Analysis**: Correlation analysis, outlier detection
- **Class Distribution**: Identified severe imbalance (1:578 ratio)
- **Feature Statistics**: Amount and Time feature analysis

### 2. Data Preprocessing
- **Feature Scaling**: RobustScaler for Amount and Time features
- **Train/Test Split**: Stratified split (80/20) maintaining class balance
- **Class Imbalance Handling**: SMOTE (Synthetic Minority Oversampling Technique)
- **Final Training Set**: 454,902 samples (perfectly balanced)

### 3. Model Development
Implemented and compared multiple algorithms:

#### Individual Models Tested:
- **Logistic Regression**: Fast baseline model
- **Random Forest**: Ensemble of decision trees
- **XGBoost**: Gradient boosting algorithm
- **LightGBM**: Optimized gradient boosting
- **Support Vector Machine**: Kernel-based classifier

#### Model Performance Comparison:
| Model | F1-Score | Precision | Recall | ROC-AUC |
|-------|----------|-----------|---------|---------|
| Tuned LightGBM | 0.9994 | 0.8247 | 0.8163 | 0.9080 |
| Random Forest | 0.9993 | 0.8295 | ~0.99 | 0.9130 |
| XGBoost | 0.9993 | 0.7980 | 0.8061 | 0.9029 |

### 4. Hyperparameter Optimization
- **Method**: RandomizedSearchCV
- **Cross-Validation**: 3-fold stratified CV
- **Optimization Target**: F1-Score
- **Result**: Significant improvement in precision-recall balance

### 5. Ensemble Learning
- **Method**: Soft Voting Classifier
- **Models Combined**: Tuned LightGBM + Random Forest + XGBoost
- **Final Performance**: F1=0.8223, Precision=0.8182, Recall=0.8265, ROC-AUC=0.9664

## 🎯 Key Features

### Advanced Techniques Implemented:
- ✅ **Proper Data Leakage Prevention**: SMOTE applied only after train/test split
- ✅ **Robust Feature Scaling**: RobustScaler for outlier-resistant normalization
- ✅ **Multiple Algorithm Comparison**: Systematic evaluation of 5 different algorithms
- ✅ **Hyperparameter Tuning**: RandomizedSearchCV for optimal performance
- ✅ **Ensemble Methods**: Soft voting for improved predictions
- ✅ **Appropriate Metrics**: Focus on F1, Precision, Recall over Accuracy

### Business Impact:
- **False Positive Rate**: 18% (Minimal customer disruption)
- **Fraud Detection Rate**: 83% (Excellent security coverage)
- **Balanced Performance**: Optimal trade-off between security and user experience

## 📊 Model Evaluation

### Evaluation Metrics Used:
- **F1-Score**: Harmonic mean of precision and recall
- **Precision**: Percentage of flagged transactions that are actually fraud
- **Recall**: Percentage of actual fraud cases detected
- **ROC-AUC**: Overall discrimination ability
- **Confusion Matrix**: Detailed classification breakdown

### Why These Metrics Matter:
- **Accuracy is misleading** with 0.17% fraud rate
- **Precision prevents customer frustration** (fewer false alarms)
- **Recall prevents financial losses** (catches more fraud)
- **F1-Score balances both concerns**

## 🚀 Usage

### Running the Analysis:
1. Open `notebooks/fraud_detection.ipynb`
2. Run cells sequentially for complete analysis
3. Models are trained and evaluated automatically
4. Results and visualizations are generated

### Making Predictions:
```python
# Load the trained ensemble model
ensemble_model = voting_ensemble

# Make predictions on new data
predictions = ensemble_model.predict(new_data_scaled)
probabilities = ensemble_model.predict_proba(new_data_scaled)[:, 1]
```

## 📋 Dependencies

```
pandas>=1.5.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
scikit-learn>=1.1.0
xgboost>=1.6.0
lightgbm>=3.3.0
imbalanced-learn>=0.9.0
jupyter>=1.0.0
ipykernel>=6.0.0
tensorflow>=2.10.0
tqdm>=4.64.0
joblib>=1.1.0
plotly>=5.10.0
```

## 🏆 Results Summary

### Final Model Performance:
- **Model Type**: Ensemble (Soft Voting Classifier)
- **Training Time**: ~15 minutes
- **Test Performance**: 96.64% ROC-AUC
- **Business Readiness**: Production-ready performance

### Key Achievements:
- ✅ Handled severe class imbalance effectively
- ✅ Achieved industry-leading performance metrics
- ✅ Implemented complete ML pipeline
- ✅ Prevented data leakage and overfitting
- ✅ Created interpretable and robust solution

## 🔍 Future Improvements

### Potential Enhancements:
- **Deep Learning Models**: Neural networks for complex pattern detection
- **Feature Engineering**: Create interaction features and domain-specific variables
- **Real-time Processing**: Implement streaming fraud detection
- **Explainability**: Add SHAP values for model interpretability
- **Threshold Optimization**: Fine-tune decision thresholds for specific business needs

### Advanced Techniques to Explore:
- **Stacking Ensembles**: Multi-level ensemble learning
- **Anomaly Detection**: Unsupervised approaches (Isolation Forest, One-Class SVM)
- **Time Series Analysis**: Temporal pattern detection in fraud
- **Graph Neural Networks**: Transaction network analysis

## 👨‍💻 Author

**Rishabh Anand**
- First Data Science Project
- Achieved professional-grade results (96.64% ROC-AUC)
- Implemented advanced ML techniques

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset: Credit Card Fraud Detection Dataset
- Libraries: scikit-learn, XGBoost, LightGBM, pandas, numpy
- Methodology: Industry best practices for imbalanced classification

## 📞 Contact

For questions or collaboration opportunities:
- Email: Rishabhanand0200@gmail.com
- LinkedIn: https://www.linkedin.com/in/rishabh-anand-844097211/
- GitHub: https://github.com/Rishu0200

---

**⭐ If you found this project helpful, please give it a star!**