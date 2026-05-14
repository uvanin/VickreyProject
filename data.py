import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

np.random.seed(42)

def generate_data(n_users=100, n_items=200, latent_dim=3, r=2, 
                  n_user_features=3, n_item_features=3, noise_std=0.1, density=0.4):
    """
    Генерирует синтетические данные для модели аукциона Викри.
    
    Возвращает:
    - L_normalized, C_normalized: нормализованные признаки пользователей и товаров
    - observations: список наблюдений (user_id, item_id, bid)
    - train_obs, test_obs: разделенные данные
    - true_values: истинные значения ставок
    - различные метаданные
    """
    
    print("=== ГЕНЕРАЦИЯ ДАННЫХ ===")
    print(f"Участников: {n_users}, Товаров: {n_items}, Плотность: {density}")
    print(f"Ожидаемое число наблюдений: ~{int(n_users * n_items * density)}")
    
    true_U = np.random.randn(n_users, latent_dim)
    true_P = np.random.randn(n_items, latent_dim)
    true_mu = 100.0
    
    true_beta = np.random.uniform(-0.5, 0.5, n_user_features)
    true_gamma = np.random.uniform(-0.5, 0.5, n_item_features)
    
    age = np.random.normal(40, 15, n_users)
    age = np.clip(age, 18, 70)
    age = age.round()
    wins_history = np.random.poisson(3, n_users)
    wealth_status = np.random.randint(true_mu-r, true_mu+r, n_users)
    L = np.column_stack([age, wins_history, wealth_status])
    
    size = np.random.normal(15, 2, n_items)
    size = np.clip(size, 11, 18)
    certified = np.random.binomial(1, 0.4, n_items)
    weight = np.random.normal(2.0, 0.6, n_items)
    weight = np.clip(weight, 0.8, 3.5)
    C = np.column_stack([certified, size, weight])
    
    scaler_L = StandardScaler()
    scaler_C = StandardScaler()
    L_normalized = scaler_L.fit_transform(L)
    C_normalized = scaler_C.fit_transform(C)
    
    true_values = np.zeros((n_users, n_items))
    for i in range(n_users):
        for j in range(n_items):
            true_values[i, j] = (true_mu 
                                + np.dot(true_U[i], true_P[j]) 
                                + np.dot(L_normalized[i], true_beta) 
                                + np.dot(C_normalized[j], true_gamma)).round(2)
    
    observed_bids = true_values + np.random.normal(0, noise_std, (n_users, n_items))
    
    observations = []
    for i in range(n_users):
        for j in range(n_items):
            if np.random.random() < density:
                observations.append((i, j, observed_bids[i, j]))
    
    n_observations = len(observations)
    print(f"Фактическое число наблюдений: {n_observations}")
    print(f"Размерность L (участники × признаки): {L_normalized.shape}")
    print(f"Размерность C (товары × признаки): {C_normalized.shape}")
    
    train_idx, test_idx = train_test_split(
        np.arange(n_observations), 
        test_size=0.2, 
        random_state=42, 
        shuffle=True
    )
    
    train_obs = [observations[idx] for idx in train_idx]
    test_obs = [observations[idx] for idx in test_idx]
    
    print(f"Обучающая выборка: {len(train_obs)} наблюдений ({len(train_obs)/n_observations*100:.1f}%)")
    print(f"Тестовая выборка: {len(test_obs)} наблюдений ({len(test_obs)/n_observations*100:.1f}%)")
    
    # Информация о холодном старте
    train_users = set([obs[0] for obs in train_obs])
    train_items = set([obs[1] for obs in train_obs])
    test_users = set([obs[0] for obs in test_obs])
    test_items = set([obs[1] for obs in test_obs])
    
    cold_users = test_users - train_users
    cold_items = test_items - train_items
    
    print(f"\nУчастники только в test (холодный старт): {len(cold_users)}")
    print(f"Товары только в test (холодный старт): {len(cold_items)}")
    
    user_feature_names = ['Возраст', 'История', 'Состояние']
    item_feature_names = ['Сертификация', 'Размеры', 'Вес']
    
    metadata = {
        'n_users': n_users,
        'n_items': n_items,
        'latent_dim': latent_dim,
        'n_user_features': n_user_features,
        'n_item_features': n_item_features,
        'user_feature_names': user_feature_names,
        'item_feature_names': item_feature_names,
        'true_values': true_values,
        'cold_users': cold_users,
        'cold_items': cold_items
    }
    
    return (L_normalized, C_normalized, observations, train_obs, test_obs, metadata)


def get_data_summary(metadata):
    """Возвращает сводку о данных."""
    return {
        'Количество пользователей': metadata['n_users'],
        'Количество товаров': metadata['n_items'],
        'Размерность латентного пространства': metadata['latent_dim'],
        'Признаки пользователей': metadata['user_feature_names'],
        'Признаки товаров': metadata['item_feature_names'],
        'Пользователи холодного старта': len(metadata['cold_users']),
        'Товары холодного старта': len(metadata['cold_items'])
    }