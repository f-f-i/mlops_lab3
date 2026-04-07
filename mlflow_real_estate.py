import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

def preprocess_data(df):
    """Полная предобработка данных"""
    df = df.copy()
    
    # 1. Обработка выбросов (винсоризация для расстояния до метро)
    Q1 = df['X3 distance to the nearest MRT station'].quantile(0.25)
    Q3 = df['X3 distance to the nearest MRT station'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df['X3 distance to the nearest MRT station'] = df['X3 distance to the nearest MRT station'].clip(lower_bound, upper_bound)
    
    # 2. Извлечение года и месяца из даты
    df['year'] = df['X1 transaction date'].astype(int)
    month_frac = df['X1 transaction date'] - df['year']
    df['month'] = (month_frac * 12).round().astype(int).clip(lower=1, upper=12)
    
    # 3. Расстояние до центра города
    center_lat = df['X5 latitude'].mean()
    center_lon = df['X6 longitude'].mean()
    df['distance_to_center'] = np.sqrt((df['X5 latitude'] - center_lat)**2 + (df['X6 longitude'] - center_lon)**2)
    
    # 4. Создание категориальных признаков
    df['age_group'] = pd.cut(df['X2 house age'], bins=[0, 10, 30, 100], 
                              labels=['new', 'old', 'very_old'])
    df['store_category'] = pd.cut(df['X4 number of convenience stores'], 
                                   bins=[-1, 0, 3, 6, 100], 
                                   labels=['none', 'few', 'moderate', 'many'])
    
    return df

def prepare_features(df):
    """Подготовка признаков для модели"""
    df = preprocess_data(df)
    

    df = pd.get_dummies(df, columns=['age_group', 'store_category'], drop_first=True)
    

    feature_cols = ['X2 house age', 'X3 distance to the nearest MRT station', 
                    'X4 number of convenience stores', 'year', 'month', 
                    'distance_to_center']
    

    for col in df.columns:
        if col.startswith('age_group_') or col.startswith('store_category_'):
            feature_cols.append(col)
    
    X = df[feature_cols]
    y = df['Y house price of unit area']
    
    return X, y


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


def main():
    # Загрузка данных
    df = pd.read_csv('real_estate.csv')
    print(f"Загружено {len(df)} записей")
    
    # Подготовка признаков
    X, y = prepare_features(df)
    print(f"Признаки: {X.columns.tolist()}")
    
    # Разделение на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Масштабирование
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Ridge регрессия 
    with mlflow.start_run(run_name="Ridge_Regression"):
        param_grid = {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}
        
        ridge = Ridge(random_state=42)
        grid_search = GridSearchCV(ridge, param_grid, cv=5, scoring='r2')
        grid_search.fit(X_train_scaled, y_train)
        
        best_model = grid_search.best_estimator_
        best_alpha = grid_search.best_params_['alpha']
        
        # Предсказания
        y_pred = best_model.predict(X_test_scaled)
        rmse, mae, r2 = eval_metrics(y_test, y_pred)
        
        mlflow.log_param("model_type", "Ridge")
        mlflow.log_param("best_alpha", best_alpha)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        # Сохранение модели
        signature = infer_signature(X_train_scaled, best_model.predict(X_train_scaled))
        mlflow.sklearn.log_model(best_model, "ridge_model", signature=signature)
        
        print(f"Ridge: alpha={best_alpha}, R2={r2:.4f}, RMSE={rmse:.2f}")
    
    # Lasso регрессия
    with mlflow.start_run(run_name="Lasso_Regression"):
        param_grid = {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0]}
        
        lasso = Lasso(random_state=42)
        grid_search = GridSearchCV(lasso, param_grid, cv=5, scoring='r2')
        grid_search.fit(X_train_scaled, y_train)
        
        best_model = grid_search.best_estimator_
        best_alpha = grid_search.best_params_['alpha']
        
        y_pred = best_model.predict(X_test_scaled)
        rmse, mae, r2 = eval_metrics(y_test, y_pred)
        
        mlflow.log_param("model_type", "Lasso")
        mlflow.log_param("best_alpha", best_alpha)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        signature = infer_signature(X_train_scaled, best_model.predict(X_train_scaled))
        mlflow.sklearn.log_model(best_model, "lasso_model", signature=signature)
        
        print(f"Lasso: alpha={best_alpha}, R2={r2:.4f}, RMSE={rmse:.2f}")
    
    # ElasticNet 
    with mlflow.start_run(run_name="ElasticNet"):
        param_grid = {
            'alpha': [0.01, 0.1, 1.0],
            'l1_ratio': [0.2, 0.5, 0.8]
        }
        
        elastic = ElasticNet(random_state=42)
        grid_search = GridSearchCV(elastic, param_grid, cv=5, scoring='r2')
        grid_search.fit(X_train_scaled, y_train)
        
        best_model = grid_search.best_estimator_
        best_alpha = grid_search.best_params_['alpha']
        best_l1_ratio = grid_search.best_params_['l1_ratio']
        
        y_pred = best_model.predict(X_test_scaled)
        rmse, mae, r2 = eval_metrics(y_test, y_pred)
        
        mlflow.log_param("model_type", "ElasticNet")
        mlflow.log_param("best_alpha", best_alpha)
        mlflow.log_param("best_l1_ratio", best_l1_ratio)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        signature = infer_signature(X_train_scaled, best_model.predict(X_train_scaled))
        mlflow.sklearn.log_model(best_model, "elastic_model", signature=signature)
        
        print(f"ElasticNet: alpha={best_alpha}, l1_ratio={best_l1_ratio}, R2={r2:.4f}, RMSE={rmse:.2f}")

if __name__ == "__main__":
    main()