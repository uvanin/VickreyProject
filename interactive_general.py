import numpy as np
import pandas as pd
import pickle
from data import generate_data, get_data_summary
from model_fcn import init_model, train_model, predict_all, evaluate, get_model_summary

def test_hyperparameters(param_configs):
    """
    Тестирует несколько конфигураций гиперпараметров.
    
    Параметры:
    - param_configs: список словарей с разными гиперпараметрами
    
    Возвращает:
    - Список результатов для каждой конфигурации
    """
    results_list = []
    
    for i, params in enumerate(param_configs):
        print(f"\n{'='*50}")
        print(f"ТЕСТИРОВАНИЕ КОНФИГУРАЦИИ {i+1}")
        print(f"{'='*50}")
        print(f"Параметры: {params}")
        
        np.random.seed(42)
        L_normalized, C_normalized, observations, train_obs, test_obs, metadata = generate_data(
            n_users=params['n_users'],
            n_items=params['n_items'],
            density=params['density']
        )
        
        true_val = metadata['true_values'];
        
        # Инициализация
        mu, U, P, beta, gamma = init_model(
            metadata['n_users'], 
            metadata['n_items'], 
            params['latent_dim'],
            metadata['n_user_features'], 
            metadata['n_item_features']
        )
        
        # Обучение
        mu_trained, U_trained, P_trained, beta_trained, gamma_trained, history = train_model(
            train_obs, mu, U, P, beta, gamma,
            L_normalized, C_normalized,
            learning_rate=params['learning_rate'],
            n_epochs=params['n_epochs'],
            lambda_reg=params['lambda_reg']
        )
        
        # Предсказания
        predictions = predict_all(
            mu_trained, U_trained, P_trained, beta_trained, gamma_trained,
            L_normalized, C_normalized, metadata['n_users'], metadata['n_items']
        )
        
        # Оценка
        summary = get_model_summary(
            mu_trained, U_trained, P_trained, beta_trained, gamma_trained,
            predictions, train_obs, test_obs
        )
        
        # Проверка на переобучение
        overfitting_ratio = summary['Test MSE'] / summary['Train MSE']
        summary['Overfitting_Ratio'] = overfitting_ratio
        summary['Is_Overfitting'] = overfitting_ratio > 1.2
        
        result = {'params': params,'summary': summary,'history': history,'predictions': predictions,'true_values':true_val,
                  'train_obs': train_obs,'test_obs': test_obs,'L_normalized': L_normalized,'C_normalized': C_normalized,
                  'mu_trained': mu_trained,'U_trained': U_trained,'P_trained': P_trained,'beta_trained': beta_trained,'gamma_trained': gamma_trained,
                  'metadata': metadata}
        
        results_list.append(result)
        
        # Вывод результатов
        print(f"\nРезультаты конфигурации {i+1}:")
        print(f"  Train MSE: {summary['Train MSE']:.6f}")
        print(f"  Test MSE: {summary['Test MSE']:.6f}")
        print(f"  Train MAE: {summary['Train MAE']:.6f}")
        print(f"  Test MAE: {summary['Test MAE']:.6f}")
        print(f"  Отношение Test/Train MSE: {overfitting_ratio:.3f}")
        print(f"  Переобучение: {'ДА!' if summary['Is_Overfitting'] else 'Нет'}")
    
    return results_list


def select_top_configurations(results_list, top_n=3):
    """
    Выбирает топ-N конфигураций по критериям:
    1. Отсутствие переобучения (Test/Train MSE < 1.2)
    2. Минимальная Test MSE
    3. Сбалансированность Train и Test ошибок
    """
    
    # Разделяем на конфигурации с переобучением и без
    no_overfit = [r for r in results_list if not r['summary']['Is_Overfitting']]
    with_overfit = [r for r in results_list if r['summary']['Is_Overfitting']]
    
    # Сортируем без переобучения по Test MSE
    no_overfit.sort(key=lambda x: x['summary']['Test MSE'])
    
    # Если есть конфигурации с легким переобучением, но отличным качеством
    with_overfit.sort(key=lambda x: (
        x['summary']['Overfitting_Ratio'],  # Сначала с минимальным переобучением
        x['summary']['Test MSE']            # Затем по качеству
    ))
    
    top_configs = []
    
    # Берем лучшие без переобучения
    top_configs.extend(no_overfit[:top_n])
    
    # Если не хватает до top_n, добавляем лучшие с минимальным переобучением
    if len(top_configs) < top_n and with_overfit:
        remaining = top_n - len(top_configs)
        # Берем только те, где отношение не слишком большое (< 1.5)
        mild_overfit = [r for r in with_overfit if r['summary']['Overfitting_Ratio'] < 1.5]
        if mild_overfit:
            top_configs.extend(mild_overfit[:remaining])
        else:
            top_configs.extend(with_overfit[:remaining])
    
    categories = []
    for config in top_configs:
        if config['summary']['Is_Overfitting']:
            if config['summary']['Overfitting_Ratio'] < 1.3:
                categories.append("Легкое переобучение")
            else:
                categories.append("Заметное переобучение")
        else:
            if config['summary']['Test MSE'] < config['summary']['Train MSE'] * 1.05:
                categories.append("")
            else:
                categories.append("")
    
    return top_configs[:top_n], categories


def create_comparison_table(top_configs, categories):
    """Создает красивую сравнительную таблицу конфигураций."""
    print("\n" + "="*90)
    print("ТОП-3 ЛУЧШИХ КОНФИГУРАЦИИ")
    print("="*90)
    
    # Заголовок таблицы
    header = (f"{'Ранг':<6} {'Категория':<20} {'Latent':<8} {'LR':<8} "
              f"{'Epochs':<8} {'Lambda':<8} {'Train MSE':<12} {'Test MSE':<12} "
              f"{'Ratio':<8} {'Train MAE':<12} {'Test MAE':<12}")
    print(header)
    print("-"*90)
    
    for rank, (config, category) in enumerate(zip(top_configs, categories), 1):
        p = config['params']
        s = config['summary']
        if rank == 1:
            rank_symbol = "FIRST"
        elif rank == 2:
            rank_symbol = "SECOND"
        elif rank == 3:
            rank_symbol = "THIRD"
        else:
            rank_symbol = f"#{rank}"
        row = (f"{rank_symbol:<6} {category:<20} {p['latent_dim']:<8} {p['learning_rate']:<8.3f} "
               f"{p['n_epochs']:<8} {p['lambda_reg']:<8.3f} "
               f"{s['Train MSE']:<12.4f} {s['Test MSE']:<12.4f} "
               f"{s['Overfitting_Ratio']:<8.3f} {s['Train MAE']:<12.4f} {s['Test MAE']:<12.4f}")
        print(row)
    
    return top_configs


def analyze_configurations(top_configs, categories):
    """Анализирует различия между конфигурациями."""
    
    print("\n" + "="*90)
    print("АНАЛИЗ РАЗЛИЧИЙ МЕЖДУ КОНФИГУРАЦИЯМИ")
    print("="*90)
    
    print("\n1. Влияние размерности латентного пространства:")
    for rank, (config, category) in enumerate(zip(top_configs, categories), 1):
        p = config['params']
        s = config['summary']
        print(f"   Ранг {rank} (latent_dim={p['latent_dim']}): "
              f"Test MSE = {s['Test MSE']:.4f}, "
              f"Нормы U={s['Норма U (средняя)']:.4f}, P={s['Норма P (средняя)']:.4f}")
    
    print("\n2. Влияние регуляризации:")
    for rank, (config, category) in enumerate(zip(top_configs, categories), 1):
        p = config['params']
        s = config['summary']
        print(f"   Ранг {rank} (lambda={p['lambda_reg']}): "
              f"Нормы U={s['Норма U (средняя)']:.4f}, "
              f"beta={s['Норма beta']:.4f}, gamma={s['Норма gamma']:.4f}")
    
    print("\n3. Анализ сходимости:")
    for rank, (config, category) in enumerate(zip(top_configs, categories), 1):
        p = config['params']
        history = config['history']
        print(f"   Ранг {rank}: Начальная MSE = {history[0]:.4f}, "
              f"Финальная MSE = {history[-1]:.4f}, "
              f"Улучшение = {(history[0] - history[-1])/history[0]*100:.1f}%")
    
    print("\n4. Рекомендации:")
    best_config = top_configs[0]
    if best_config['summary']['Is_Overfitting']:
        print("Даже лучшая конфигурация показывает признаки переобучения.")
        print("Рекомендации: увеличить lambda_reg, уменьшить n_epochs или latent_dim")
    else:
        print("Лучшая конфигурация не показывает переобучения.")


def main():
    """Основная функция с подбором гиперпараметров."""
    print("="*90)
    print("ОПТИМИЗАЦИЯ ГИПЕРПАРАМЕТРОВ ДЛЯ МОДЕЛИ АУКЦИОНА ВИКРИ")
    print("="*90)
    
    # Расширенный набор тестируемых конфигураций
    param_configs = [
        {'latent_dim': 4,'learning_rate': 0.003,'n_epochs': 150,'lambda_reg': 0.05,'n_users': 100,'n_items': 200,'density': 0.6,'name': 'Set 1'},
        {'latent_dim': 4,'learning_rate': 0.003,'n_epochs': 150,'lambda_reg': 0.1,'n_users': 100,'n_items': 200,'density': 0.6,'name': 'Set 2'},
        {'latent_dim': 5,'learning_rate': 0.003,'n_epochs': 150,'lambda_reg': 0.15,'n_users': 100,'n_items': 200,'density': 0.6,'name': 'Set 3'},
        {'latent_dim': 4,'learning_rate': 0.003,'n_epochs': 150,'lambda_reg': 0.2,'n_users': 100,'n_items': 200,'density': 0.6,'name': 'Set 4'},
        {'latent_dim': 4,'learning_rate': 0.003,'n_epochs': 150,'lambda_reg': 0.25,'n_users': 100,'n_items': 200,'density': 0.6,'name': 'Set 5'},
        {'latent_dim': 6,'learning_rate': 0.003,'n_epochs': 150,'lambda_reg': 0.2,'n_users': 100,'n_items': 200,'density': 0.6,'name': 'Set 6'},
        {'latent_dim': 4,'learning_rate': 0.003,'n_epochs': 150,'lambda_reg': 0.08,'n_users': 100,'n_items': 200,'density': 0.6,'name': 'Set 7'},
        {'latent_dim': 4,'learning_rate': 0.003,'n_epochs': 150,'lambda_reg': 0.12,'n_users': 100,'n_items': 200,'density': 0.6,'name': 'Set 8'}
    ]
    
    all_results = test_hyperparameters(param_configs)
    top_configs, categories = select_top_configurations(all_results, top_n=3)
    
    create_comparison_table(top_configs, categories)
    analyze_configurations(top_configs, categories)
    
    # Сохранение всех топ-3 конфигураций
    print("\n" + "="*90)
    print("СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
    print("="*90)
    
    # Подготавливаем данные для сохранения
    save_data = {
        'top_configs': [],
        'comparison_data': {
            'histories': [],
            'names': [],
            'test_mses': [],
            'train_mses': [],
            'overfitting_ratios': []
        }
    }
    
    for rank, (config, category) in enumerate(zip(top_configs, categories), 1):
        config_data = {
            'rank': rank,
            'category': category,
            'params': config['params'],
            'summary': config['summary'],
            'history': config['history'],
            'predictions': config['predictions'],
            'true_values': config['true_values'],
            'train_obs': config['train_obs'],
            'test_obs': config['test_obs']
        }
        save_data['top_configs'].append(config_data)
        
        save_data['comparison_data']['histories'].append(config['history'])
        save_data['comparison_data']['names'].append(
            f"{config['params'].get('name', f'Конфигурация {rank}')}"
        )
        save_data['comparison_data']['test_mses'].append(config['summary']['Test MSE'])
        save_data['comparison_data']['train_mses'].append(config['summary']['Train MSE'])
        save_data['comparison_data']['overfitting_ratios'].append(config['summary']['Overfitting_Ratio'])
    
    # Сохраняем все данные
    with open('top3_model_results.pkl', 'wb') as f:
        pickle.dump(save_data, f)
    print("Топ-3 конфигурации сохранены в 'top3_model_results.pkl'")
    print("Данные готовы для визуализации в graphics.ipynb")
    print("\n" + "="*90)
    return top_configs, categories


if __name__ == "__main__":
    top_configs, categories = main()