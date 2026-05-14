# file: compare_models.py - Сравнение двух моделей
import numpy as np
import pickle
from data import generate_data
from model_fcn import init_model as init_hybrid, train_model as train_hybrid, predict_all as predict_hybrid
from simple_fm import init_model as init_fm, train_model as train_fm, predict_all as predict_fm
from sklearn.metrics import mean_squared_error, mean_absolute_error

def evaluate_model(predictions, observations):
    """Вычисляет метрики качества."""
    true = [obs[2] for obs in observations]
    pred = [predictions[obs[0], obs[1]] for obs in observations]
    return mean_squared_error(true, pred), mean_absolute_error(true, pred)

def train_and_evaluate_both(params, L, C, train_obs, test_obs, n_users, n_items):
    """Обучает и оценивает обе модели."""
    
    results = {}
    
    # --- Гибридная модель (с признаками) ---
    print("\n" + "="*50)
    print("ГИБРИДНАЯ МОДЕЛЬ (с признаками)")
    print("="*50)
    
    mu_h, U_h, P_h, beta_h, gamma_h = init_hybrid(
        n_users, n_items, params['latent_dim'], L.shape[1], C.shape[1]
    )
    
    mu_h, U_h, P_h, beta_h, gamma_h, history_h = train_hybrid(
        train_obs, mu_h, U_h, P_h, beta_h, gamma_h,
        L, C, params['learning_rate'], params['n_epochs'], params['lambda_reg']
    )
    
    pred_h = predict_hybrid(mu_h, U_h, P_h, beta_h, gamma_h, L, C, n_users, n_items)
    
    train_mse_h, train_mae_h = evaluate_model(pred_h, train_obs)
    test_mse_h, test_mae_h = evaluate_model(pred_h, test_obs)
    
    results['hybrid'] = {
        'params': params,
        'predictions': pred_h,
        'history': history_h,
        'train_mse': train_mse_h,
        'train_mae': train_mae_h,
        'test_mse': test_mse_h,
        'test_mae': test_mae_h,
        'norms': {
            'U': np.mean(np.linalg.norm(U_h, axis=1)),
            'P': np.mean(np.linalg.norm(P_h, axis=1)),
            'beta': np.linalg.norm(beta_h),
            'gamma': np.linalg.norm(gamma_h)
        },
        'n_params': n_users * params['latent_dim'] + n_items * params['latent_dim'] + L.shape[1] + C.shape[1] + 1
    }
    
    # --- Факторизационная машина (без признаков) ---
    print("\n" + "="*50)
    print("ФАКТОРИЗАЦИОННАЯ МАШИНА (без признаков)")
    print("="*50)
    
    mu_f, U_f, P_f = init_fm(n_users, n_items, params['latent_dim'])
    
    mu_f, U_f, P_f, history_f = train_fm(
        train_obs, mu_f, U_f, P_f, params['learning_rate'], params['n_epochs'], params['lambda_reg']
    )
    
    pred_f = predict_fm(mu_f, U_f, P_f, n_users, n_items)
    
    train_mse_f, train_mae_f = evaluate_model(pred_f, train_obs)
    test_mse_f, test_mae_f = evaluate_model(pred_f, test_obs)
    
    results['fm'] = {
        'params': params,
        'predictions': pred_f,
        'history': history_f,
        'train_mse': train_mse_f,
        'train_mae': train_mae_f,
        'test_mse': test_mse_f,
        'test_mae': test_mae_f,
        'norms': {
            'U': np.mean(np.linalg.norm(U_f, axis=1)),
            'P': np.mean(np.linalg.norm(P_f, axis=1))
        },
        'n_params': n_users * params['latent_dim'] + n_items * params['latent_dim'] + 1
    }
    
    return results

def print_comparison(results):
    """Выводит сравнение моделей."""
    
    print("\n" + "="*90)
    print("СРАВНЕНИЕ МОДЕЛЕЙ")
    print("="*90)
    
    print(f"{'Метрика':<30} {'Гибридная':<25} {'Факторизационная':<25} {'Разница':<15}")
    print("-"*95)
    
    metrics = [
        ('Train MSE', 'train_mse'),
        ('Train MAE', 'train_mae'),
        ('Test MSE', 'test_mse'),
        ('Test MAE', 'test_mae'),
    ]
    
    for name, key in metrics:
        h_val = results['hybrid'][key]
        f_val = results['fm'][key]
        diff = ((f_val - h_val) / h_val) * 100
        print(f"{name:<30} {h_val:<25.6f} {f_val:<25.6f} {diff:+.1f}%")
    
    print(f"\n{'Параметры':<30} {results['hybrid']['n_params']:<25} {results['fm']['n_params']:<25}")
    
    print(f"\n{'Нормы U':<30} {results['hybrid']['norms']['U']:<25.4f} {results['fm']['norms']['U']:<25.4f}")
    print(f"{'Нормы P':<30} {results['hybrid']['norms']['P']:<25.4f} {results['fm']['norms']['P']:<25.4f}")


def main():
    """Основная функция."""
    
    np.random.seed(42)
    
    # Параметры (используем оптимальные)
    params = {
        'latent_dim': 4,
        'learning_rate': 0.003,
        'n_epochs': 150,
        'lambda_reg': 0.08,
        'n_users': 100,
        'n_items': 200,
        'density': 0.6
    }
    
    # Генерация данных
    L, C, observations, train_obs, test_obs, metadata = generate_data(
        n_users=params['n_users'],
        n_items=params['n_items'],
        density=params['density']
    )
    
    # Обучение и оценка
    results = train_and_evaluate_both(
        params, L, C, train_obs, test_obs, 
        metadata['n_users'], metadata['n_items']
    )
    
    # Сравнение
    print_comparison(results)
    
    # Сохранение
    save_data = {
        'results': results,
        'params': params,
        'train_obs': train_obs,
        'test_obs': test_obs,
        'L': L,
        'C': C,
        'metadata': metadata
    }
    
    with open('model_comparison.pkl', 'wb') as f:
        pickle.dump(save_data, f)
    
    print(f"\nРезультаты сохранены в 'model_comparison.pkl'")


if __name__ == "__main__":
    main()