import datetime
import numpy as np
import pandas as pd
import os
import time
from flask import Flask, render_template, request, jsonify, request, redirect, url_for, flash
from flask_migrate import Migrate
from models import ConvertedTransaction, db, Item, Transaction, Model, User
from utils import safe_open_w
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from pmdarima import auto_arima
import joblib
from werkzeug.security import generate_password_hash
from flask import redirect, url_for
from werkzeug.security import check_password_hash
from flask_login import LoginManager, login_user, logout_user, login_required
from flask import session
from flask import request, render_template, flash, redirect, url_for
from io import BytesIO
from flask import send_file


app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root@localhost/postgrad'
migrator = Migrate()
login_manager = LoginManager()

# login_manager.init_app(app)
db.init_app(app)
migrator.init_app(app, db)

@app.route('/')
def index():
    if not session.get('user_id'):
        return redirect('/login')
    
    # top_items = Item.query.order_by(Item.name).limit(200).all()
    # return render_template('index.html', items=top_items)

    items = Item.query.all()

    return render_template('index.html', items=items)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        hashed_password = generate_password_hash(password)

        user = User(username=username, email=email, password=hashed_password)

        db.session.add(user)
        db.session.commit()
        return redirect(url_for('login'))

    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if session.get('user_id') is not None:
        return redirect('/')
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        user = User.query.filter_by(username=username).first()

        if not user or not check_password_hash(user.password, password):
            return 'Login Failed!'

        session['user_id'] = user.id
        session['username'] = user.username
        return redirect(url_for('index'))

    return render_template('login.html')

@app.route('/logout', methods=['POST'])
def logout():
    session.pop('user_id', None)
    session.pop('username', None)
    return redirect('/login')

@app.route('/uploads', methods=['GET', 'POST'])
def upload_page():
    if request.method == 'POST':
        pass
    # items = Item.query.all()
    return render_template('upload.html')#, items=items)

@app.route('/predicts', methods=['GET'])
def predict_page():
    return render_template('predict.html')


@app.route('/upload', methods=['GET','POST'])
def upload():
    print("Uploading")
    start_time = time.time()
    
    file = request.files.get('file')
    save_path = f'uploads/{file.filename}'
    file.save(save_path)
    data = pd.read_excel(save_path)

    unit_conversion = {
        'B0X': 25,'BOX': 25, 'CRT': 1200, 'CTN': 1200, 'GRS': 144, 'KD': 20, 'KTK': 25,
        'LSN': 12, 'PAK': 10, 'PCS': 1, 'PP': 1, 'PPN': 1, 'PSG': 1,
        'RIM': 1, 'ROL': 1, 'SET': 1, 'TB': 1, 'TBG': 1
    }
    for i, row in data.iterrows():
        item = Item.query.filter(Item.code==row['KODEBARA']).first()
        if not item:
            item = Item(
                name=row['NAMABARA'],
                code=row['KODEBARA'],
            )
            db.session.add(item)
            db.session.commit()

        transaction = Transaction(
            item_id=item.id,
            date=row['TGL'],
            value=row['QTY'],
            qtype=row['SATUAN'] if row['SATUAN'] in unit_conversion else 'PCS',
        )
        db.session.add(transaction)
        db.session.commit()
        
        qtype = row['SATUAN']
        value = row['QTY']
        if qtype in unit_conversion:
            converted_quantity = int(value) * unit_conversion[qtype]
        else:
            converted_quantity = int(value) 

        converted_transaction = ConvertedTransaction(
            transaction_id=transaction.id,
            item_id=item.id,
            date=row['TGL'],
            converted_quantity=converted_quantity
        )
        db.session.add(converted_transaction)
    db.session.commit()
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"Upload processing completed in {elapsed_time:.2f} seconds.")
    flash("File uploaded successfully!", "success")
    return redirect(url_for('upload_page')) 

@app.route('/bulk-train')
def bulk_train():
    items = Item.query.all()
    items_sorted = sorted(items, key=lambda item: len(item.converted_transactions), reverse=True)
    # items_to_train = [item for item in items_sorted if len(item.models) == 0]
    top_items = items_sorted[:200]

    for item in top_items:
        data = [{'date': t.date, 'value': t.converted_quantity} for t in item.converted_transactions]
        df = pd.DataFrame(data)
        df = df.groupby('date')['value'].sum().reset_index()

        if len(df.index) < 7:
            print(f"Not enough data for {item.name}, skipping training")
            continue

        try:
            ar_model = auto_arima(df['value'],
            start_p=0, start_q=0,
            max_p=5, max_q=5,
            test='adf',
            m=12,
            d=1,
            seasonal=True,   
            start_P=1, start_Q=1,
            max_P=5, max_Q=5,
            D=None,
            trace=False,     
            error_action='ignore',
            suppress_warnings=True,
            stepwise=True  
        )

            folder = f'models/{item.name}'
            os.makedirs(folder, exist_ok=True)
            filename = f'ar-{datetime.datetime.now().date()}.pkl'
            save_path = f'{folder}/{filename}'
            joblib.dump(ar_model, safe_open_w(folder, filename, 'wb'))
            item_model_ar: Model = item.get_model('ar')
            if not item_model_ar:
                model = Model(
                    item_id=item.id,
                    file_path=save_path,
                    type='ar'
                )
                db.session.add(model)
            else:
                item_model_ar.file_path = save_path

            df['date'] = pd.to_datetime(df['date'])
            df['days'] = (df['date'] - df['date'].min()).dt.days
            X = df[['days']].values
            y = df['value'].values

            lr_model = LinearRegression()
            lr_model.fit(X, y)

            filename = f'lr-{datetime.datetime.now().date()}.pkl'
            save_path = f'{folder}/{filename}'

            joblib.dump(lr_model, safe_open_w(folder, filename, 'wb'))

            item_model_lr: Model = item.get_model('lr')

            if not item_model_lr:
                model = Model(
                    item_id=item.id,
                    file_path=save_path,
                    type='lr'
                )
                db.session.add(model)
            else:
                item_model_lr.file_path = save_path
            db.session.commit()
            print(f"Trained models and saved for item: {item.name}")
        except Exception as e:
            print(f"Failed to train item {item.name}: {e}")
            continue
    return 'Success: Trained top 200 items based on transaction count.'

@app.route('/train/<id>', methods=['GET'])
def train(id):
    item: Item = Item.query.filter(Item.id == id).first()
    data = [{'date': t.date, 'value': t.converted_quantity} for t in item.converted_transactions]
    df = pd.DataFrame(data)
    df = df.groupby('date')['value'].sum().reset_index()
    print(df)
    if len(df.index) < 7:
        return "Not enough data to train"

    from pmdarima import auto_arima
    import joblib
    
    ar_model = auto_arima(df['value'],
            start_p=0, start_q=0,
            max_p=5, max_q=5,
            test='adf',
            m=12,
            d=1,
            seasonal=True,   
            start_P=1, start_Q=1,
            max_P=5, max_Q=5,
            D=1,
            trace=True,     
            error_action='ignore',
            suppress_warnings=True,
            stepwise=True  
        )

    folder = f'models/{item.name}'
    filename = f'ar-{datetime.datetime.now().date()}.pkl'
    save_path = f'{folder}/{filename}'

    joblib.dump(ar_model, safe_open_w(folder, filename, 'wb'))
    item_model_ar: Model = item.get_model('ar')
    if not item_model_ar:
        model = Model(
            item_id=item.id,
            file_path=save_path,
            type='ar'
        )
        db.session.add(model)
    else:
        item_model_ar.file_path = save_path

    df['date'] = pd.to_datetime(df['date'])
    df['days'] = (df['date'] - df['date'].min()).dt.days
    X = df[['days']].values
    y = df['value'].values

    from sklearn.linear_model import LinearRegression
    import joblib

    lr_model = LinearRegression()
    lr_model.fit(X, y)

    folder = f'models/{item.name}'
    os.makedirs(folder, exist_ok=True)
    filename = f'lr-{datetime.datetime.now().date()}.pkl'
    save_path = f'{folder}/{filename}'
    joblib.dump(lr_model, safe_open_w(folder, filename, 'wb'))
    item_model_lr: Model = item.get_model('lr')
    if not item_model_lr:
        model = Model(
            item_id=item.id,
            file_path=save_path,
            type='lr'
        )
        db.session.add(model)
    else:
        item_model_lr.file_path = save_path
    db.session.commit()
    return redirect(url_for('index')) 

@app.route('/predict/<id>', methods=['GET'])
def predict(id):

    periods = request.args.get('periods', type=int)
    if not periods:
        return 'Periods must be specified'
    item: Item = Item.query.filter(Item.id == id).first()
    ar_model, lr_model = item.get_model('ar'), item.get_model('lr')
    if not item or not ar_model or not lr_model:
        return 'Model not found'
    
    data = [{'date': t.date, 'value': t.converted_quantity} for t in item.converted_transactions]
    df = pd.DataFrame(data)
    df = df.groupby('date')['value'].sum().reset_index()

    ar_model = joblib.load(ar_model.file_path)
    lr_model = joblib.load(lr_model.file_path)

    ar_forecast = ar_model.predict(n_periods=periods)
    
    last_date = pd.to_datetime(df['date'].max())
    future_dates = [last_date + datetime.timedelta(days=i) for i in range(1, periods + 1)]
    future_days = [(date - df['date'].min()).days for date in future_dates]

    X_future = np.array(future_days).reshape(-1, 1)
    lr_forecast = lr_model.predict(X_future)



    final_prediction = (0.8 * np.array(ar_forecast)) + (0.2 * np.array(lr_forecast))
    
    actual_values = df['value'].tail(periods).values  
    mean_actual = np.mean(actual_values)
    rmse = np.sqrt(mean_squared_error(actual_values, final_prediction))
    total_forecast = round(final_prediction.sum())
    rmse_percentage = (rmse / mean_actual) * 100
    r_squared = r2_score(actual_values, final_prediction)
    r_squared_percentage = r_squared * 100
    prediction_result = []
    
    for i in range(periods):
        prediction_result.append({
            "arima": ar_forecast.tolist()[i],
            "linear": lr_forecast.tolist()[i],
            "final": round(final_prediction.tolist()[i]),
            "Total Forecast": sum(final_prediction),
            "rmse":rmse,
            "rmse_percentage":rmse_percentage,
            "r_squared":r_squared,
            "r_squared_percentage":r_squared_percentage,
        }) 
        
    return render_template('predict.html', prediction_result= prediction_result, item=item, total_forecast=total_forecast)

@app.route('/bulk-predict', methods=['GET'])
def bulk_predict():

    periods = request.args.get('periods', type=int)
    export = request.args.get('export', default='', type=str).lower()
    if not periods:
        return 'Periods must be specified'
    
    items = Item.query.filter(
        Item.models.any(Model.type == 'ar'),
        Item.models.any(Model.type == 'lr')
    ).all()

    items_sorted = sorted(items, key=lambda item: len(item.converted_transactions), reverse=True)
    top_items = items_sorted[:200]

    all_dates = []
    for item in top_items:
        all_dates.extend([t.date for t in item.converted_transactions])
    if all_dates:
        global_last_transaction_date = max(all_dates).strftime('%d-%m-%Y')
    else:
        global_last_transaction_date = 'N/A'

    results = []
    valid_count = 0

    for item in top_items:
        try:
            ar_model_obj, lr_model_obj = item.get_model('ar'), item.get_model('lr')

            data = [{'date': t.date, 'value': t.converted_quantity} for t in item.converted_transactions]
            df = pd.DataFrame(data)
            df = df.groupby('date')['value'].sum().reset_index()

            if len(df) < 7:
                print(f"Not enough data for item {item.name}, skipping prediction")
                continue

            ar_model = joblib.load(ar_model_obj.file_path)
            lr_model = joblib.load(lr_model_obj.file_path)
            # AR
            ar_forecast = ar_model.predict(n_periods=periods)
            # LR
            last_date = pd.to_datetime(df['date'].max())
            future_dates = [last_date + datetime.timedelta(days=i) for i in range(1, periods + 1)]
            future_days = [(date - df['date'].min()).days for date in future_dates]

            X_future = np.array(future_days).reshape(-1, 1)
            lr_forecast = lr_model.predict(X_future)

            final_prediction = (0.7 * np.array(ar_forecast)) + (0.3 * np.array(lr_forecast))
            valid_count += 1

            prediction_result = []
            for i in range(periods):
                prediction_result.append({
                    "arima": max(0, ar_forecast.tolist()[i]),
                    "linear": max(0, lr_forecast.tolist()[i]),
                    "final": max(0, round(final_prediction.tolist()[i]))
                })

            results.append({
                'item': item,
                'prediction_result': prediction_result,
                "total": sum([p["final"] for p in prediction_result])
            })

        except Exception as e:
            print(f"Error processing item {item.id}: {e}")
    
    if export == 'excel':
        STORE_NAME = "Toko Jaya Abadi"
        rows = []
        for res in results:
            item = res['item']
            rows.append({
                'Nama Barang': item.name,
                'Total (Pcs)': res['total']
            })
            
        export_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=['Nama Barang', 'Total (Pcs)'])
        output = BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            startrow= 4
            sheet_name = 'Hasil Prediksi'
            export_df.to_excel(writer, index=False, sheet_name=sheet_name, startrow=startrow)

            workbook  = writer.book
            worksheet = writer.sheets[sheet_name]

            title_fmt = workbook.add_format({'bold': True, 'font_size': 14})
            label_fmt = workbook.add_format({'bold': True})
            normal_fmt = workbook.add_format()

            ncols = max(len(export_df.columns), 2) 
            last_col_idx = ncols - 1
            
            if isinstance(global_last_transaction_date, str) and global_last_transaction_date.strip():
                last_date_text = global_last_transaction_date.strip()
            else:
                try:
                    last_date_text = pd.to_datetime(global_last_transaction_date).strftime('%d-%m-%Y')
                except Exception:
                    last_date_text = 'N/A'

            title_fmt = workbook.add_format({'bold': True, 'font_size': 14})
            label_fmt = workbook.add_format({'bold': True})
            normal_fmt = workbook.add_format()

            ncols = max(export_df.shape[1], 2)
            last_col_idx = ncols - 1
            
            worksheet.merge_range(0, 0, 0, last_col_idx, "Laporan Hasail Prediksi Kebutuhan Stok ", title_fmt)
            worksheet.write_string(1, 0, f"{STORE_NAME}:", label_fmt)
            worksheet.write_string(2, 0, "Untuk 30 hari semenjak tanggal :", label_fmt)
            worksheet.write_string(2, 1, str(last_date_text))  

            for i, col in enumerate(export_df.columns):
                if not export_df.empty:
                    max_len_data = export_df[col].astype(str).map(len).max()
                else:
                    max_len_data = 0
                header_len = len(str(col))
                width = max(max_len_data, header_len) + 2
                worksheet.set_column(i, i, width)

        worksheet.freeze_panes(startrow + 1, 0)

        if not export_df.empty:
            worksheet.autofilter(startrow, 0, startrow + len(export_df), len(export_df.columns) - 1)
        if 'Total (Pcs)' in export_df.columns:
            total_idx = export_df.columns.get_loc('Total (Pcs)')
            int_fmt = workbook.add_format({'num_format': '0'})
            worksheet.set_column(total_idx, total_idx, None, int_fmt)

        writer.close()

        output.seek(0)
        filename = f'Hasil_Prediksi_.xlsx'
        return send_file(
            output,
            download_name=filename,
            as_attachment=True,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
        # with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        #     export_df.to_excel(writer, index=False, sheet_name='Hasil Prediksi Predictions')
        #     writer.close()
        # output.seek(0)
        # filename = f'_hasil_prediksi_{datetime.datetime.now().date()}.xlsx'
        # return send_file(output, download_name=filename, as_attachment=True, mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

        
    return render_template(
        'bulk-predict.html',
        items=results,
        global_last_transaction_date=global_last_transaction_date
    )