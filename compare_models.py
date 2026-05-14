# file: compare_models.py - Сравнение трех моделей
import numpy as np
import pickle
from data import generate_data
from model_fcn import init_model as init_hybrid, train_model as train_hybrid, predict_all as predict_hybrid
from model_ffm import (init_model as init_fm, train_model as train_fm, predict_all as predict_fm,
                       create_onehot_features)
from sklearn.metrics import mean_squared_error, mean_absolute_error

def train_and_evaluate_all(params, L, C, train_obs, test_obs, n_users, n_items):
    """Обучает и оценивает все три модели."""
    
    results = {}
    print("\n" + "="*60)
    print("МОДЕЛЬ 1: ГИБРИДНАЯ (нормализованные признаки)")
    print("="*60)
    
    mu_h, U_h, P_h, beta_h, gamma_h = init_hybrid(
        n_users, n_items, params['latent_dim'], L.shape[1], C.shape[1]
    )
    mu_h, U_h, P_h, beta_h, gamma_h, history_h = train_hybrid(
        train_obs, mu_h, U_h, P_h, beta_h, gamma_h,
        L, C, params['learning_rate'], params['n_epochs'], params['lambda_reg']
    )
    pred_h = predict_hybrid(mu_h, U_h, P_h, beta_h, gamma_h, L, C, n_users, n_items)
    
    train_mse, train_mae = mean_squared_error(
        [o[2] for o in train_obs], [pred_h[o[0], o[1]] for o in train_obs]
    ), mean_absolute_error(
        [o[2] for o in train_obs], [pred_h[o[0], o[1]] for o in train_obs]
    )
    test_mse, test_mae = mean_squared_error(
        [o[2] for o in test_obs], [pred_h[o[0], o[1]] for o in test_obs]
    ), mean_absolute_error(
        [o[2] for o in test_obs], [pred_h[o[0], o[1]] for o in test_obs]
    )
    
    results['hybrid_normalized'] = {
        'name': 'Гибридная',
        'predictions': pred_h,
        'history': history_h,
        'train_mse': train_mse, 'train_mae': train_mae,
        'test_mse': test_mse, 'test_mae': test_mae,
        'n_features': L.shape[1] + C.shape[1],
        'n_params': n_users * params['latent_dim'] + n_items * params['latent_dim'] + L.shape[1] + C.shape[1] + 1
    }
    
    # 2. Факторизационная машина с one-hot признаками
    print("\n" + "="*60)
    print("МОДЕЛЬ 2: FM С ONE-HOT ПРИЗНАКАМИ")
    print("="*60)
    
    L_onehot, C_onehot, n_user_oh, n_item_oh = create_onehot_features(
        L, C, n_users, n_items, n_bins=5
    )
    print(f"One-hot признаки: пользователи {n_user_oh}, товары {n_item_oh}")
    
    mu_fm1, U_fm1, P_fm1, beta_fm1, gamma_fm1 = init_fm(
        n_users, n_items, params['latent_dim'], n_user_oh, n_item_oh
    )
    mu_fm1, U_fm1, P_fm1, beta_fm1, gamma_fm1, history_fm1 = train_fm(
        train_obs, mu_fm1, U_fm1, P_fm1, beta_fm1, gamma_fm1,
        L_onehot, C_onehot, params['learning_rate'], params['n_epochs'], params['lambda_reg']
    )
    pred_fm1 = predict_fm(mu_fm1, U_fm1, P_fm1, beta_fm1, gamma_fm1, L_onehot, C_onehot, n_users, n_items)
    
    train_mse, train_mae = mean_squared_error(
        [o[2] for o in train_obs], [pred_fm1[o[0], o[1]] for o in train_obs]
    ), mean_absolute_error(
        [o[2] for o in train_obs], [pred_fm1[o[0], o[1]] for o in train_obs]
    )
    test_mse, test_mae = mean_squared_error(
        [o[2] for o in test_obs], [pred_fm1[o[0], o[1]] for o in test_obs]
    ), mean_absolute_error(
        [o[2] for o in test_obs], [pred_fm1[o[0], o[1]] for o in test_obs]
    )
    
    results['fm_onehot'] = {
        'name': 'FM',
        'predictions': pred_fm1,
        'history': history_fm1,
        'train_mse': train_mse, 'train_mae': train_mae,
        'test_mse': test_mse, 'test_mae': test_mae,
        'n_features': n_user_oh + n_item_oh,
        'n_params': n_users * params['latent_dim'] + n_items * params['latent_dim'] + n_user_oh + n_item_oh + 1
    }
    
    return results

def print_comparison(results):
    """Выводит сравнение всех моделей."""
    
    print("\n" + "="*100)
    print("СРАВНЕНИЕ МОДЕЛЕЙ")
    print("="*100)
    
    models = list(results.keys())
    
    # Заголовок таблицы
    header = f"{'Метрика':<25}"
    for model_key in models:
        header += f" {results[model_key]['name']:<30}"
    print(header)
    print("-"*100)
    
    metrics = [
        ('Train MSE', 'train_mse', '{:.6f}'),
        ('Train MAE', 'train_mae', '{:.6f}'),
        ('Test MSE', 'test_mse', '{:.6f}'),
        ('Test MAE', 'test_mae', '{:.6f}'),
        ('Test/Train MSE Ratio', 'test_mse_ratio', '{:.4f}'),
    ]
    
    for name, key, fmt in metrics:
        if key == 'test_mse_ratio':
            row = f"{name:<25}"
            for model_key in models:
                ratio = results[model_key]['test_mse'] / results[model_key]['train_mse']
                row += f" {fmt.format(ratio):<30}"
        else:
            row = f"{name:<25}"
            for model_key in models:
                row += f" {fmt.format(results[model_key][key]):<30}"
        print(row)
    
    print(f"\n{'Признаков':<25}", end="")
    for model_key in models:
        print(f" {results[model_key]['n_features']:<30}", end="")
    
    print(f"\n{'Параметров':<25}", end="")
    for model_key in models:
        print(f" {results[model_key]['n_params']:<30}", end="")
    
    print()


def main():
    np.random.seed(42)
    
    params = {
        'latent_dim': 4,
        'learning_rate': 0.003,
        'n_epochs': 150,
        'lambda_reg': 0.08,
        'n_users': 100,
        'n_items': 200,
        'density': 0.6
    }
    
    L, C, observations, train_obs, test_obs, metadata = generate_data(
        n_users=params['n_users'],
        n_items=params['n_items'],
        density=params['density']
    )
    
    
    
    results = train_and_evaluate_all(
        params, L, C, train_obs, test_obs,
        metadata['n_users'], metadata['n_items']
    )
    
    print_comparison(results)
    
    save_data = {
        'results': results,
        'params': params,
        'train_obs': train_obs,
        'test_obs': test_obs,
        'L': L,
        'C': C,
        'metadata': metadata
    }
    
    with open('model_comparison_all.pkl', 'wb') as f:
        pickle.dump(save_data, f)
    
    print(f"Результаты сохранены в 'model_comparison_all.pkl'")


if __name__ == "__main__":
    main()