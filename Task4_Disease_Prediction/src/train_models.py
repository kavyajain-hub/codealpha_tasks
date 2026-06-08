import time
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_all_models(X_train, y_train, random_seed=42):
    models = {}
    train_times = {}
    
    # 1. Support Vector Machine (SVM)
    print("Training SVM...")
    start_time = time.time()
    svm_model = SVC(kernel='rbf', probability=True, random_state=random_seed)
    svm_model.fit(X_train, y_train)
    train_times['SVM'] = time.time() - start_time
    models['SVM'] = svm_model
    
    # 2. Logistic Regression
    print("Training Logistic Regression...")
    start_time = time.time()
    lr_model = LogisticRegression(random_state=random_seed, max_iter=1000)
    lr_model.fit(X_train, y_train)
    train_times['Logistic Regression'] = time.time() - start_time
    models['Logistic Regression'] = lr_model
    
    # 3. Random Forest
    print("Training Random Forest...")
    start_time = time.time()
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_seed)
    rf_model.fit(X_train, y_train)
    train_times['Random Forest'] = time.time() - start_time
    models['Random Forest'] = rf_model
    
    # 4. XGBoost
    print("Training XGBoost...")
    start_time = time.time()
    xgb_model = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=random_seed, eval_metric='logloss')
    xgb_model.fit(X_train, y_train)
    train_times['XGBoost'] = time.time() - start_time
    models['XGBoost'] = xgb_model
    
    return models, train_times
