# file: model_fm.py - Факторизационная машина с one-hot признаками
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def create_onehot_features(L, C, n_users, n_items, n_bins=5):
    """
    Создает one-hot признаки из непрерывных характеристик.
    
    Параметры:
    - L: признаки пользователей (n_users × n_user_features)
    - C: признаки товаров (n_items × n_item_features)
    - n_users, n_items: размерности
    - n_bins: количество бинов для дискретизации
    
    Возвращает:
    - user_features_onehot: one-hot признаки пользователей
    - item_features_onehot: one-hot признаки товаров
    - total_user_features: общее количество one-hot фич для пользователей
    - total_item_features: общее количество one-hot фич для товаров
    """
    
    n_user_features = L.shape[1]
    n_item_features = C.shape[1]
    
    # One-hot для пользователей
    user_onehot_parts = []
    for feat_idx in range(n_user_features):
        feature_values = L[:, feat_idx]
        
        if feat_idx == 0:  # Возраст (непрерывный)
            bins = np.linspace(feature_values.min(), feature_values.max(), n_bins + 1)
            binned = np.digitize(feature_values, bins[:-1]) - 1
            onehot = np.eye(n_bins)[binned]
            user_onehot_parts.append(onehot)
            
        elif feat_idx == 1:  # История побед (дискретный)
            max_val = int(feature_values.max()) + 1
            onehot = np.eye(max_val)[feature_values.astype(int)]
            user_onehot_parts.append(onehot)
            
        elif feat_idx == 2:  # Состояние (непрерывный)
            bins = np.linspace(feature_values.min(), feature_values.max(), n_bins + 1)
            binned = np.digitize(feature_values, bins[:-1]) - 1
            onehot = np.eye(n_bins)[binned]
            user_onehot_parts.append(onehot)
    
    user_features_onehot = np.hstack(user_onehot_parts)
    
    # One-hot для товаров
    item_onehot_parts = []
    for feat_idx in range(n_item_features):
        feature_values = C[:, feat_idx]
        
        if feat_idx == 0:  # Сертификация (бинарный)
            unique_vals = np.unique(feature_values)
            n_cats = len(unique_vals)
            mapping = {val: i for i, val in enumerate(unique_vals)}
            indices = np.array([mapping[val] for val in feature_values])
            onehot = np.eye(n_cats)[indices]
            item_onehot_parts.append(onehot)
            
        elif feat_idx == 1:  # Размер (непрерывный)
            bins = np.linspace(feature_values.min(), feature_values.max(), n_bins + 1)
            binned = np.digitize(feature_values, bins[:-1]) - 1
            onehot = np.eye(n_bins)[binned]
            item_onehot_parts.append(onehot)
            
        elif feat_idx == 2:  # Вес (непрерывный)
            bins = np.linspace(feature_values.min(), feature_values.max(), n_bins + 1)
            binned = np.digitize(feature_values, bins[:-1]) - 1
            onehot = np.eye(n_bins)[binned]
            item_onehot_parts.append(onehot)
    
    item_features_onehot = np.hstack(item_onehot_parts)
    
    total_user_features = user_features_onehot.shape[1]
    total_item_features = item_features_onehot.shape[1]
    
    return (user_features_onehot, item_features_onehot, 
            total_user_features, total_item_features)


def init_model(n_users, n_items, latent_dim, n_user_features, n_item_features):
    """
    Инициализирует параметры факторизационной машины с one-hot признаками.
    
    Параметры:
    - n_users, n_items: размерности данных
    - latent_dim: размерность латентного пространства
    - n_user_features: количество one-hot признаков пользователей
    - n_item_features: количество one-hot признаков товаров
    
    Возвращает:
    - mu, U, P, beta, gamma: параметры модели
    """
    mu = 0.0
    U = np.random.randn(n_users, latent_dim) * 0.1
    P = np.random.randn(n_items, latent_dim) * 0.1
    beta = np.zeros(n_user_features)  # Коэффициенты для one-hot признаков пользователей
    gamma = np.zeros(n_item_features)  # Коэффициенты для one-hot признаков товаров
    
    print(f"Инициализирована FM с one-hot признаками (latent_dim={latent_dim})")
    print(f"U: {U.shape}, P: {P.shape}, beta: {beta.shape}, gamma: {gamma.shape}")
    
    return mu, U, P, beta, gamma


def train_model(train_obs, mu, U, P, beta, gamma, 
                L_onehot, C_onehot, learning_rate=0.01, n_epochs=100, lambda_reg=0.05):
    """
    Обучает факторизационную машину с one-hot признаками.
    
    Параметры:
    - train_obs: обучающие наблюдения
    - mu, U, P, beta, gamma: параметры модели
    - L_onehot, C_onehot: one-hot признаки пользователей и товаров
    - learning_rate: скорость обучения
    - n_epochs: количество эпох
    - lambda_reg: коэффициент регуляризации
    
    Возвращает:
    - Обновленные параметры модели
    - История ошибок
    """
    errors_history = []
    
    print(f"\n=== ОБУЧЕНИЕ FM С ONE-HOT ПРИЗНАКАМИ ===")
    print(f"Эпох: {n_epochs}, learning_rate: {learning_rate}, lambda: {lambda_reg}")
    
    for epoch in range(n_epochs):
        epoch_error = 0.0
        
        shuffled = train_obs.copy()
        np.random.shuffle(shuffled)
        
        for user_id, item_id, true_bid in shuffled:
            # Предсказание с one-hot признаками
            pred = (mu 
                    + np.dot(U[user_id], P[item_id]) 
                    + np.dot(L_onehot[user_id], beta) 
                    + np.dot(C_onehot[item_id], gamma))
            
            error = true_bid - pred
            epoch_error += error ** 2
            
            # Обновление параметров
            mu += learning_rate * error
            
            old_U = U[user_id].copy()
            U[user_id] += learning_rate * (error * P[item_id] - lambda_reg * U[user_id])
            P[item_id] += learning_rate * (error * old_U - lambda_reg * P[item_id])
            beta += learning_rate * (error * L_onehot[user_id] - lambda_reg * beta)
            gamma += learning_rate * (error * C_onehot[item_id] - lambda_reg * gamma)
        
        epoch_error /= len(train_obs)
        errors_history.append(epoch_error)
        
        if (epoch + 1) % 10 == 0:
            print(f"Эпоха {epoch + 1}/{n_epochs}, Train MSE: {epoch_error:.6f}")
    
    return mu, U, P, beta, gamma, errors_history


def predict_all(mu, U, P, beta, gamma, L_onehot, C_onehot, n_users, n_items):
    """
    Предсказывает ставки для всех пар (пользователь, товар).
    """
    predictions = np.zeros((n_users, n_items))
    for i in range(n_users):
        for j in range(n_items):
            predictions[i, j] = (mu 
                                + np.dot(U[i], P[j]) 
                                + np.dot(L_onehot[i], beta) 
                                + np.dot(C_onehot[j], gamma))
    return predictions.round(2)


def evaluate(predictions, observations):
    """
    Вычисляет метрики качества MSE и MAE.
    """
    true_list = []
    pred_list = []
    
    for user_id, item_id, true_bid in observations:
        true_list.append(true_bid)
        pred_list.append(predictions[user_id, item_id])
    
    mse = mean_squared_error(true_list, pred_list)
    mae = mean_absolute_error(true_list, pred_list)
    
    return mse, mae


def get_model_summary(mu, U, P, beta, gamma, predictions, train_obs, test_obs):
    """
    Возвращает сводку результатов модели.
    """
    train_mse, train_mae = evaluate(predictions, train_obs)
    test_mse, test_mae = evaluate(predictions, test_obs)
    
    summary = {
        'Train MSE': train_mse,
        'Train MAE': train_mae,
        'Test MSE': test_mse,
        'Test MAE': test_mae,
        'Норма U (средняя)': np.mean(np.linalg.norm(U, axis=1)),
        'Норма P (средняя)': np.mean(np.linalg.norm(P, axis=1)),
        'Норма beta': np.linalg.norm(beta),
        'Норма gamma': np.linalg.norm(gamma),
        'Переобучение': 'Да' if test_mse > train_mse * 1.2 else 'Нет'
    }
    
    return summary