import pandas as pd
import numpy as np
from pypfopt import expected_returns, risk_models, EfficientFrontier, CLA, DiscreteAllocation
from pypfopt import plotting as pplt
from matplotlib.ticker import FuncFormatter
import sklearn

def markovits_analyze(data):
    capital = 10000

    # Заменяем нулевые значения на NaN и удаляем строки с NaN
    data = data.replace(0, np.nan).dropna()

    # Рассчитываем годовую доходность для каждого актива
    mu = expected_returns.mean_historical_return(data)

    # Рассчитываем ковариационную матрицу (риск активов) с использованием метода Ledoit-Wolf
    Sigma = risk_models.CovarianceShrinkage(data).ledoit_wolf()

    # Оптимизация портфеля: Максимальный коэффициент Шарпа
    ef = EfficientFrontier(mu, Sigma, weight_bounds=(0, 1))
    sharpe_pfolio = ef.max_sharpe()
    sharpe_pwt = ef.clean_weights()

    # Оптимизация портфеля: Минимальная волатильность
    ef1 = EfficientFrontier(mu, Sigma, weight_bounds=(0, 1))
    minvol = ef1.min_volatility()
    minvol_pwt = ef1.clean_weights()

    # Печатаем показатели эффективности портфеля
    ef.portfolio_performance(verbose=True)

    # Получаем текущие цены для дискретного распределения активов
    latest_prices = data.iloc[-1]

    # Дискретное распределение активов для минимальной волатильности
    allocation_minv, rem_minv = DiscreteAllocation(minvol_pwt, latest_prices, capital).lp_portfolio()

    # Дискретное распределение активов для максимального коэффициента Шарпа
    allocation_shp, rem_shp = DiscreteAllocation(sharpe_pwt, latest_prices, capital).lp_portfolio()


    data_results = pd.DataFrame({
        'Капитал': capital,
        'Портфель с К.Ш.': sharpe_pwt,
        'Портфель c М.В.': minvol_pwt,
        'Распределение активов c М.В.': allocation_minv,
        'Остаток средств c М.В.': rem_minv,
        'Распределение активов с К.Ш.': allocation_shp,
        'Остаток средств с К.Ш.': rem_shp
    }).T
    print(data_results)
    return

# Пример данных
data = pd.DataFrame({
    'AAPL': [0.0, 190.0, 200.0, 190.0, 190.0, 210.0, 210.0, 180.0, 210.0, 210.0, 190.0, 220.0, 190.0],
    'Meta': [0.0, 190.0, 200.0, 190.0, 190.0, 210.0, 210.0, 180.0, 210.0, 210.0, 190.0, 220.0, 190.0],
    'TSLA': [0.0, 25.86, 65.79, 20.98, 40.14, 52.0, 18.13, 27.22, 53.4, 31.51, 51.03, 55.54, 109.72],
    'Visa': [0.0, 190.0, 200.0, 190.0, 190.0, 210.0, 210.0, 180.0, 210.0, 210.0, 190.0, 220.0, 190.0]
}, index=pd.date_range(start='2023-11', periods=13, freq='M'))

markovits_analyze(data)