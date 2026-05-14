import numpy as np
import pickle
from data import generate_data, get_data_summary
from model_fcn import init_model, train_model, predict_all, evaluate, get_model_summary

def get_hyperparameters():
    """Запрашивает гиперпараметры у пользователя."""
    print("\n" + "="*50)
    print("ВВЕДИТЕ ГИПЕРПАРАМЕТРЫ МОДЕЛИ")
    print("="*50)
    
    try:
        latent_dim = int(input("Размерность латентного пространства (по умолчанию 6): ") or "6")
        learning_rate = float(input("Скорость обучения (по умолчанию 0.01): ") or "0.01")
        n_epochs = int(input("Количество эпох (по умолчанию 100): ") or "100")
        lambda_reg = float(input("Коэффициент регуляризации (по умолчанию 0.05): ") or "0.05")
        
        print("\nПараметры генерации данных:")
        n_users = int(input("Количество пользователей (по умолчанию 100): ") or "100")
        n_items = int(input("Количество товаров (по умолчанию 200): ") or "200")
        density = float(input("Плотность наблюдений (по умолчанию 0.4): ") or "0.4")
        
    except ValueError:
        print("Ошибка ввода! Используются значения по умолчанию.")
        latent_dim, learning_rate, n_epochs, lambda_reg = 6, 0.01, 100, 0.05
        n_users, n_items, density = 100, 200, 0.4
    
    return {
        'latent_dim': latent_dim,
        'learning_rate': learning_rate,
        'n_epochs': n_epochs,
        'lambda_reg': lambda_reg,
        'n_users': n_users,
        'n_items': n_items,
        'density': density
    }


def run_auction_example(predictions, n_users, item_id=10):
    """Демонстрирует пример аукциона Викри."""
    item_predictions = [predictions[i, item_id].round(2) for i in range(n_users)]
    item_predictions_sorted = sorted(item_predictions, reverse=True)
    winner_idx = np.argmax(item_predictions)
    price = item_predictions_sorted[1]
    
    print(f"\n=== ПРИМЕР АУКЦИОНА ВИКРИ (товар {item_id}) ===")
    print(f"Предсказанные ценности (первые 10 участников): {item_predictions[:10]}")
    print(f"Победитель: участник {winner_idx}")
    print(f"Цена (вторая ставка): {price:.4f}")
    
    return winner_idx, price


def main():
    """Основная функция для интерактивного запуска."""
    print("="*60)
    print("МОДЕЛЬ ФАКТОРИЗАЦИИ ДЛЯ АУКЦИОНА ВИКРИ")
    print("="*60)
    
    # Получение гиперпараметров
    params = get_hyperparameters()
    
    # Генерация данных
    print("\n" + "="*50)
    print("ГЕНЕРАЦИЯ ДАННЫХ")
    print("="*50)
    
    L_normalized, C_normalized, observations, train_obs, test_obs, metadata = generate_data(
        n_users=params['n_users'],
        n_items=params['n_items'],
        density=params['density']
    )
    
    # Инициализация модели
    print("\n" + "="*50)
    print("ИНИЦИАЛИЗАЦИЯ МОДЕЛИ")
    print("="*50)
    
    mu, U, P, beta, gamma = init_model(
        metadata['n_users'], 
        metadata['n_items'], 
        params['latent_dim'],
        metadata['n_user_features'], 
        metadata['n_item_features']
    )
    
    # Обучение модели
    print("\n" + "="*50)
    print("ОБУЧЕНИЕ МОДЕЛИ")
    print("="*50)
    
    mu_trained, U_trained, P_trained, beta_trained, gamma_trained, history = train_model(
        train_obs, mu, U, P, beta, gamma,
        L_normalized, C_normalized,
        learning_rate=params['learning_rate'],
        n_epochs=params['n_epochs'],
        lambda_reg=params['lambda_reg']
    )
    
    # Предсказания и оценка
    print("\n" + "="*50)
    print("РЕЗУЛЬТАТЫ МОДЕЛИ")
    print("="*50)
    
    predictions = predict_all(
        mu_trained, U_trained, P_trained, beta_trained, gamma_trained,
        L_normalized, C_normalized, metadata['n_users'], metadata['n_items']
    )
    
    # Сводка результатов
    summary = get_model_summary(
        mu_trained, U_trained, P_trained, beta_trained, gamma_trained,
        predictions, train_obs, test_obs
    )
    
    print(f"\nМетрики качества:")
    print(f"  Train MSE: {summary['Train MSE']:.6f}")
    print(f"  Train MAE: {summary['Train MAE']:.6f}")
    print(f"  Test MSE:  {summary['Test MSE']:.6f}")
    print(f"  Test MAE:  {summary['Test MAE']:.6f}")
    print(f"  Переобучение: {summary['Переобучение']}")
    
    print(f"\nНормы векторов:")
    print(f"  Средняя норма U: {summary['Норма U (средняя)']:.4f}")
    print(f"  Средняя норма P: {summary['Норма P (средняя)']:.4f}")
    print(f"  Норма beta: {summary['Норма beta']:.4f}")
    print(f"  Норма gamma: {summary['Норма gamma']:.4f}")
    
    # Пример аукциона
    run_auction_example(predictions, metadata['n_users'])
    
    # Сохранение результатов для использования в ноутбуке
    results = {
        'params': params,
        'metadata': metadata,
        'predictions': predictions,
        'history': history,
        'summary': summary,
        'train_obs': train_obs,
        'test_obs': test_obs,
        'L_normalized': L_normalized,
        'C_normalized': C_normalized,
        'mu_trained': mu_trained,
        'U_trained': U_trained,
        'P_trained': P_trained,
        'beta_trained': beta_trained,
        'gamma_trained': gamma_trained
    }
    
    # Сохранение в файл
    with open('model_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print("\n" + "="*50)
    print("Результаты сохранены в 'model_results.pkl'")
    print("Теперь вы можете запустить graphics.ipynb для визуализации")
    print("="*50)
    
    return results


if __name__ == "__main__":
    main()