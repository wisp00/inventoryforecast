import pandas as pd
import pmdarima as pm
# from statsmodels.tsa.arima.model import 

df = pd.read_excel('data/1-22.xlsx')

# Assume your dataset is a pandas DataFrame 'df'
for kodebarang, group_data in df.groupby('KODEBARANG'):
    # Now 'group_data' is the time series data for this specific KODEBARANG
    print(f'Training for {kodebarang}')

    group_data['date'] = pd.to_datetime(group_data['TGL'])
    group_data.set_index('date', inplace=True)
    print(f"BEFORE GROUP: {kodebarang}: {group_data}")

    group_data = group_data.groupby('TGL')['QTY'].sum().reset_index()
    # Proceed to model training for each 'group_data'
    if len(group_data.index) < 7:
        print("Not enough data")
        continue

    from statsmodels.tsa.arima.model import ARIMA

    # Example: Assuming you've already determined p, d, q for ARIMA
    p, d, q = 1,1, 1  # Replace with your values
    
    # Train ARIMA model
    print(f"GROUP: {kodebarang}: {group_data}")
    model = pm.auto_arima(group_data['QTY'], start_p=1, start_q=1,
                      test='adf',       # use adftest to find optimal 'd'
                      max_p=3, max_q=3, # maximum p and q
                      m=1,              # frequency of series
                      d=None,           # let model determine 'd'
                      seasonal=False,   # No Seasonality
                      start_P=0, 
                      D=0, 
                      trace=True,
                      error_action='ignore',  
                      suppress_warnings=True, 
                      stepwise=True)
    # Forecast the next x steps (e.g., days)
    forecast = model.predict(n_periods=30)  # Predict next 7 days
    print(f'Forecast for {kodebarang}:', forecast)