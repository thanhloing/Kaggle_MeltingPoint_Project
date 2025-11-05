''''
THIS FILE IS TO TRAIN AND EVALUATE MODEL AND MAKE FINAL PREDICTIONS.

'''

# IMPORT NECESSARY LIBRARIES AND MODULES:
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error as MAE
import optuna
import json



df = pd.read_csv('dataset/train.csv')
X = df.iloc[:,3:]
y = df['Tm']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)


# INITIALISE XGBOOST MODEL:
# (Declare models within an "objective" function for later Optuna's hyperparameter fine-tuning)
    
def xgb_objective(trial,X,y):

    # Define search space:
    # Activate callback and early stopping condition for efficiency.
    params = {
        'objective': 'reg:absoluteerror',
        'booster': 'dart',
        'n_estimators': 5000,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.001, 10, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 0.01, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'random_state': 3,
        'tree_method': 'hist',
        'early_stopping_rounds': 50,
    }

    # Run KFold cross validation for 5 folds:
    kf = KFold(n_splits=5, shuffle=True, random_state=3)
    cv_scores = []
    for fold, (train_idx,test_idx) in enumerate(kf.split(X,y)):
        X_train,X_test = X.iloc[train_idx],X.iloc[test_idx]
        y_train,y_test = y.iloc[train_idx],y.iloc[test_idx]

        X_tr,X_t,y_tr,y_t = train_test_split(X_train,y_train,test_size=0.1,random_state=3)
        model = XGBRegressor(**params)
        model.fit(
            X_tr, y_tr,
            eval_set = [(X_t,y_t)],
            verbose=10
        )
        y_preds = model.predict(X_test)
        cv_scores.append(MAE(y_preds,y_test))

        current_mean = np.mean(cv_scores)
        trial.report(value=current_mean,step=fold)
        if trial.should_prune():
            raise optuna.TrialPruned(f'Trial pruned at fold {fold} with mean MAE: {current_mean:.4f}')

    return np.mean(cv_scores)

    

# CONDUCT OPTUNA BAYESIAN OPTIMISATION:
sampler = optuna.samplers.TPESampler(seed=3)
pruner = optuna.pruners.MedianPruner(n_warmup_steps=10)
xgb_study = optuna.create_study(direction='minimize',sampler=sampler,pruner=pruner)
xgb_study.optimize(
    func = lambda trial: xgb_objective(trial,X_train,y_train),
    n_trials=100,
    n_jobs=1,
    show_progress_bar=True)


# OUTPUT THE BEST PARAMETERS AND MAE & TEST ON TEST SET:
best_params = xgb_study.best_params
best_score = xgb_study.best_value
with open('best_params.json','w') as f:
    json.dump(best_params,f)


X_tr,X_t,y_tr,y_t = train_test_split(X_train,y_train,test_size=0.1,random_state=3)
final_model = XGBRegressor(**best_params)
final_model.fit(
    X_tr, y_tr,
    eval_set = [(X_t,y_t)],
    verbose=None
)
y_preds = final_model.predict(X_test)

print('\nModel: XGBoost')
print('--'*50)
print(f'Best params: {best_params}')
print(f'Best mean MAE: {best_score}')
print('--'*50,'\n')
print(f'MAE of predictions in test split: {MAE(y_test,y_preds)}')
print('--'*30,'\n')


# UPDATE FINAL SUBMISSION:
final_test = pd.read_csv('dataset/test.csv')
X_final = final_test.iloc[:,2:]
final_test['Tm'] = final_model.predict(X_final)
final_test[['id','Tm']].to_csv('submission.csv',index=False)


optuna.visualization.plot_param_importances(xgb_study)
