import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def init_model(n_users, n_items, latent_dim):
    """
    Инициализирует параметры модели факторизационной машины.
    
    Параметры:
    - n_users, n_items: размерности данных
    - latent_dim: размерность латентного пространства
    
    Возвращает:
    - mu, U, P: параметры модели (без beta и gamma)
    """
    mu = 0.0
    U = np.random.randn(n_users, latent_dim) * 0.1
    P = np.random.randn(n_items, latent_dim) * 0.1
    
    print(f"Инициализирована факторизационная машина с латентной размерностью {latent_dim}")
    print(f"U: {U.shape}, P: {P.shape}")
    
    return mu, U, P


def train_model(train_obs, mu, U, P, learning_rate=0.01, n_epochs=100, lambda_reg=0.05):
    """
    Обучает факторизационную машину без явных признаков.
    
    Параметры:
    - train_obs: обучающие наблюдения
    - mu, U, P: параметры модели
    - learning_rate: скорость обучения
    - n_epochs: количество эпох
    - lambda_reg: коэффициент регуляризации
    
    Возвращает:
    - Обновленные параметры модели
    - История ошибок
    """
    errors_history = []
    
    print(f"\n=== ОБУЧЕНИЕ ФАКТОРИЗАЦИОННОЙ МАШИНЫ ===")
    print(f"Эпох: {n_epochs}, learning_rate: {learning_rate}, lambda: {lambda_reg}")
    
    for epoch in range(n_epochs):
        epoch_error = 0.0
        
        shuffled = train_obs.copy()
        np.random.shuffle(shuffled)
        
        for user_id, item_id, true_bid in shuffled:
            # Предсказание без явных признаков
            pred = mu + np.dot(U[user_id], P[item_id])
            
            error = true_bid - pred
            epoch_error += error ** 2
            
            # Обновление параметров
            mu += learning_rate * error
            
            old_U = U[user_id].copy()
            U[user_id] += learning_rate * (error * P[item_id] - lambda_reg * U[user_id])
            P[item_id] += learning_rate * (error * old_U - lambda_reg * P[item_id])
        
        epoch_error /= len(train_obs)
        errors_history.append(epoch_error)
        
        if (epoch + 1) % 10 == 0:
            print(f"Эпоха {epoch + 1}/{n_epochs}, Train MSE: {epoch_error:.6f}")
    
    return mu, U, P, errors_history


def predict_all(mu, U, P, n_users, n_items):
    """
    Предсказывает ставки для всех пар (пользователь, товар).
    """
    predictions = np.zeros((n_users, n_items))
    for i in range(n_users):
        for j in range(n_items):
            predictions[i, j] = mu + np.dot(U[i], P[j])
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


def get_model_summary(mu, U, P, predictions, train_obs, test_obs):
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
        'Переобучение': 'Да' if test_mse > train_mse * 1.2 else 'Нет'
    }
    
    return summary