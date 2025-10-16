# SVM Classification Projects

This repository contains two Jupyter notebooks demonstrating Support Vector Machine (SVM) classification on different datasets using scikit-learn.

## 📁 Files Overview

### 1. `BreastCancerSVM.ipynb`
**Breast Cancer Classification with RBF Kernel SVM**

This notebook implements a comprehensive SVM classification pipeline for the Wisconsin Breast Cancer dataset using hyperparameter tuning.

**Key Features:**
- **Dataset**: Wisconsin Breast Cancer dataset (569 samples, 30 features)
- **Kernel**: RBF (Radial Basis Function)
- **Hyperparameter Tuning**: GridSearchCV with 5-fold cross-validation
- **Pipeline**: StandardScaler + SVC with automated scaling
- **Performance**: 98% accuracy on test set

**Parameters Tuned:**
- `C` (regularization): [0.1, 1, 10, 100]
- `gamma`: [1, 0.1, 0.01, 0.001]
- `kernel`: ['rbf']

**Results:**
- Best parameters: C=10, gamma=0.01, kernel='rbf'
- Cross-validation accuracy: 97.36%
- Test accuracy: 98%
- Excellent precision and recall for both classes

**Visualization:**
- Heatmap showing mean CV accuracy across different C and gamma combinations

### 2. `SVMLinear.ipynb`
**Iris Classification with Linear Kernel SVM**

This notebook demonstrates SVM classification on the classic Iris dataset using a linear kernel with decision boundary visualization.

**Key Features:**
- **Dataset**: Iris dataset (150 samples, 4 features)
- **Kernel**: Linear
- **Pipeline**: StandardScaler + SVC with linear kernel
- **Performance**: 97% accuracy on test set
- **Visualization**: 2D decision boundary plot

**Results:**
- Test accuracy: 97%
- Perfect classification for Setosa (class 0)
- High accuracy for Versicolor and Virginica classes
- Clear linear separation visible in 2D projection

**Visualization:**
- Decision boundary plot using first two features (sepal length and width)
- Color-coded regions showing classification boundaries

## 🚀 Getting Started

### Prerequisites
```bash
pip install numpy pandas scikit-learn matplotlib jupyter
```

### Running the Notebooks
1. Clone this repository
2. Open Jupyter Notebook or JupyterLab
3. Navigate to the notebook files
4. Run all cells to reproduce the results

## 📊 Key Insights

### Breast Cancer Classification
- **High-dimensional data** (30 features) benefits from RBF kernel
- **Hyperparameter tuning** significantly improves performance
- **Feature scaling** is crucial for SVM performance
- **GridSearchCV** efficiently finds optimal parameters

### Iris Classification
- **Low-dimensional data** (4 features) works well with linear kernel
- **Linear separability** makes this dataset ideal for linear SVM
- **2D visualization** helps understand decision boundaries
- **Multi-class classification** handled effectively

## 🔧 Technical Implementation

Both notebooks follow best practices:
- **Pipeline approach** for preprocessing and modeling
- **Train-test split** for proper evaluation
- **StandardScaler** for feature normalization
- **Comprehensive evaluation** with accuracy, classification report, and confusion matrix
- **Visualization** for better understanding

## 📈 Performance Comparison

| Dataset | Kernel | Accuracy | Features | Samples |
|---------|--------|----------|----------|---------|
| Breast Cancer | RBF | 98% | 30 | 569 |
| Iris | Linear | 97% | 4 | 150 |

## 🎯 Use Cases

- **Breast Cancer**: Medical diagnosis, high-dimensional feature analysis
- **Iris**: Educational purposes, decision boundary visualization, multi-class classification

## 📚 Learning Outcomes

These notebooks demonstrate:
- SVM implementation with different kernels
- Hyperparameter tuning techniques
- Pipeline construction for ML workflows
- Model evaluation and visualization
- Handling different types of datasets (high vs low dimensional)

---

