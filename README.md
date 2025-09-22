Autism Prediction using Machine Learning
This project focuses on predicting the likelihood of an individual having Autism Spectrum Disorder (ASD) based on a series of behavioral traits and demographic information. The prediction is framed as a binary classification task, where the model classifies an individual as either likely having ASD or not.

Project Workflow
The project follows a standard machine learning workflow, from data exploration and preprocessing to model training and evaluation.

1. Data Loading & Understanding
The dataset is loaded from a train.csv file.

An initial inspection is performed to understand the data's structure, identify data types, and check for missing values. Missing values were found in the ethnicity and relation columns, represented by a '?'.

2. Exploratory Data Analysis (EDA)
Univariate Analysis: The distributions of numerical features like age and result were analyzed using histograms and box plots to identify outliers. The distribution of categorical features was examined using count plots. A significant class imbalance was noted in the target variable Class/ASD.

Bivariate Analysis: A correlation heatmap was generated to understand the relationships between different features.

3. Data Preprocessing
The ID and age_desc columns were dropped as they were not relevant for prediction.

Outliers in the age and result columns were handled by replacing them with the median value of the respective column.

Missing values in ethnicity and relation were imputed.

Categorical features (gender, ethnicity, jaundice, etc.) were converted into numerical format using LabelEncoder. The fitted encoders were saved to a encoders.pkl file for use in the predictive system.

4. Handling Class Imbalance
To address the class imbalance observed in the training data, the SMOTE (Synthetic Minority Oversampling Technique) was applied to generate synthetic samples for the minority class.

5. Model Training & Selection
Three tree-based classification models were evaluated:

Decision Tree

Random Forest

XGBoost

5-fold cross-validation was performed on the default models to get a baseline accuracy. The Random Forest classifier showed the best initial performance.

6. Hyperparameter Tuning
RandomizedSearchCV was used to find the optimal hyperparameters for each of the three models to improve their performance.

After tuning, the Random Forest Classifier emerged as the best-performing model with a cross-validation accuracy of approximately 93% on the balanced training data.

7. Evaluation
The best model (tuned Random Forest) was evaluated on the unseen test set.

The final model achieved an accuracy of approximately 82% on the test data. A detailed classification report and confusion matrix were generated to assess its performance.

Predictive System
A predictive system was built using the saved best_model.pkl and encoders.pkl. This system can take new, unseen data as input and predict the likelihood of ASD.

How to Use
Clone the repository to your local machine.

Ensure you have all the required dependencies installed. You can install them using pip:

pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost

Place the train.csv file in the same directory.

Run the Jupyter Notebook Autism_Preidiction_using_machine_Learning.ipynb to see the complete analysis and model training process.

To make a new prediction, you can use the predict_asd function defined at the end of the notebook by providing the required input data.
