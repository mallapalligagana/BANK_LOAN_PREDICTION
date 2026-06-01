# app.py (updated with all 13 columns)
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
from lime.lime_tabular import LimeTabularExplainer
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend
import matplotlib.pyplot as plt
import io
import base64
import os
from datetime import datetime
from functools import wraps

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'fedloan-ai-secret-key-2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///loan_predictions.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize database
db = SQLAlchemy(app)

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    predictions = db.relationship('Prediction', backref='user', lazy=True)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Input features (13 columns)
    person_age = db.Column(db.Float)
    person_gender = db.Column(db.String(20))
    person_education = db.Column(db.String(50))
    person_income = db.Column(db.Float)
    person_emp_exp = db.Column(db.Float)
    person_home_ownership = db.Column(db.String(50))
    loan_amnt = db.Column(db.Float)
    loan_intent = db.Column(db.String(50))
    loan_int_rate = db.Column(db.Float)
    loan_percent_income = db.Column(db.Float)
    cb_person_cred_hist_length = db.Column(db.Float)
    credit_score = db.Column(db.Float)
    previous_loan_defaults_on_file = db.Column(db.String(10))
    
    # Predictions
    final_prediction = db.Column(db.Integer)
    final_probability = db.Column(db.Float)
    status = db.Column(db.String(20))  # Approved/Rejected
    explanation_image = db.Column(db.Text)  # Store base64 image
    
# Create tables
with app.app_context():
    db.create_all()

# Load pre-trained models
models_loaded = False
global_mlp = None
xgboost_model = None
preprocessor = None
X_train_hid = None

try:
    # Update paths based on your directory structure
    model_dir = 'models'
    global_mlp = joblib.load(os.path.join(model_dir, 'global_mlp_fedavg.pkl'))
    xgboost_model = joblib.load(os.path.join(model_dir, 'final_xgboost_federated_features.pkl'))
    preprocessor = joblib.load(os.path.join(model_dir, 'preprocessor.pkl'))
    X_train_hid = joblib.load(os.path.join(model_dir, 'hidden_activations.pkl'))
    models_loaded = True
    print("✓ All models loaded successfully!")
except Exception as e:
    print(f"✗ Error loading models: {e}")
    print("⚠ Running in demo mode")

# Define columns for preprocessing (13 columns)
numerical_cols = [
    'person_age', 'person_income', 'person_emp_exp', 'loan_amnt', 
    'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length', 
    'credit_score'
]

categorical_cols = [
    'person_gender', 'person_education', 'person_home_ownership', 
    'loan_intent', 'previous_loan_defaults_on_file'
]

# Authentication decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Helper function to extract hidden layer activations
def get_hidden_activations(mlp, X):
    activation = X
    for i in range(len(mlp.coefs_) - 1):
        activation = np.dot(activation, mlp.coefs_[i]) + mlp.intercepts_[i]
        activation = np.maximum(activation, 0)  # ReLU
    return activation

# Create LIME explainer
def create_lime_explainer():
    return LimeTabularExplainer(
        X_train_hid,
        feature_names=[f'Hidden_{i+1}' for i in range(X_train_hid.shape[1])],
        mode='classification'
    )

# Routes
@app.route('/')
def home():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('home.html', models_loaded=models_loaded)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if password != confirm_password:
            flash('Passwords do not match', 'error')
            return redirect(url_for('register'))
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return redirect(url_for('register'))
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return redirect(url_for('register'))
        
        hashed_password = generate_password_hash(password)
        new_user = User(username=username, email=email, password_hash=hashed_password)
        
        try:
            db.session.add(new_user)
            db.session.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash('Registration failed. Please try again.', 'error')
    
    return render_template('register.html')

@app.route('/dashboard')
@login_required
def dashboard():
    user = User.query.get(session['user_id'])
    recent_predictions = Prediction.query.filter_by(user_id=user.id)\
        .order_by(Prediction.timestamp.desc())\
        .limit(5)\
        .all()
    
    # Calculate stats
    total_predictions = Prediction.query.filter_by(user_id=user.id).count()
    approved_predictions = Prediction.query.filter_by(user_id=user.id, status='Approved').count()
    rejected_predictions = Prediction.query.filter_by(user_id=user.id, status='Rejected').count()
    
    return render_template('dashboard.html',
                         username=session['username'],
                         predictions=recent_predictions,
                         total_predictions=total_predictions,
                         approved_predictions=approved_predictions,
                         rejected_predictions=rejected_predictions,
                         models_loaded=models_loaded)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        try:
            # Get input data from form (13 columns)
            data = {
                'person_age': float(request.form.get('person_age', 25)),
                'person_gender': request.form.get('person_gender', 'female'),
                'person_education': request.form.get('person_education', 'Bachelor'),
                'person_income': float(request.form.get('person_income', 50000)),
                'person_emp_exp': float(request.form.get('person_emp_exp', 2)),
                'person_home_ownership': request.form.get('person_home_ownership', 'RENT'),
                'loan_amnt': float(request.form.get('loan_amnt', 10000)),
                'loan_intent': request.form.get('loan_intent', 'PERSONAL'),
                'loan_int_rate': float(request.form.get('loan_int_rate', 10.0)),
                'loan_percent_income': float(request.form.get('loan_percent_income', 0.2)),
                'cb_person_cred_hist_length': float(request.form.get('cb_person_cred_hist_length', 3)),
                'credit_score': float(request.form.get('credit_score', 650)),
                'previous_loan_defaults_on_file': request.form.get('previous_loan_defaults_on_file', 'No')
            }
            
            # Convert to DataFrame
            df = pd.DataFrame([data])
            
            # Ensure numeric columns are properly typed
            df[numerical_cols] = df[numerical_cols].apply(pd.to_numeric, errors='coerce')
            df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
            
            # Apply preprocessing
            if preprocessor:
                transformed_data = preprocessor.transform(df)
            else:
                transformed_data = df[numerical_cols].values
            
            # Get hidden layer activations
            if global_mlp:
                X_hidden = get_hidden_activations(global_mlp, transformed_data)
            else:
                X_hidden = transformed_data
            
            # Make predictions
            if xgboost_model:
                final_pred_proba = xgboost_model.predict_proba(X_hidden)[:, 1]
                final_pred = xgboost_model.predict(X_hidden)
            else:
                # Demo mode - calculate probability based on rules
                prob = 0.5
                
                # Adjust based on credit score
                if data['credit_score'] > 700:
                    prob += 0.3
                elif data['credit_score'] > 600:
                    prob += 0.1
                else:
                    prob -= 0.2
                
                # Adjust based on income
                if data['person_income'] > 80000:
                    prob += 0.1
                elif data['person_income'] < 30000:
                    prob -= 0.2
                
                # Adjust based on previous defaults
                if data['previous_loan_defaults_on_file'] == 'Yes':
                    prob -= 0.3
                
                # Adjust based on employment experience
                if data['person_emp_exp'] > 5:
                    prob += 0.1
                elif data['person_emp_exp'] < 1:
                    prob -= 0.1
                
                # Clip to [0.1, 0.9]
                prob = max(0.1, min(0.9, prob))
                
                final_pred_proba = np.array([prob])
                final_pred = np.array([1 if prob > 0.5 else 0])
            
            # Convert to native Python types
            final_pred = int(final_pred[0])
            final_pred_proba = float(final_pred_proba[0])
            status = 'Approved' if final_pred == 1 else 'Rejected'
            
            # Generate LIME explanation
            lime_image_b64 = None
            if X_train_hid is not None and xgboost_model is not None:
                try:
                    explainer = create_lime_explainer()
                    explanation = explainer.explain_instance(
                        X_hidden[0], 
                        xgboost_model.predict_proba, 
                        num_features=10
                    )
                    
                    # Create plot
                    fig = plt.figure(figsize=(10, 6))
                    exp_list = explanation.as_list()
                    
                    # Sort features by absolute value
                    exp_list.sort(key=lambda x: abs(x[1]), reverse=True)
                    
                    # Create horizontal bar chart
                    features = [x[0] for x in exp_list[:10]]  # Top 10 features
                    values = [x[1] for x in exp_list[:10]]
                    colors = ['#4CAF50' if x > 0 else '#F44336' for x in values]
                    
                    plt.barh(range(len(features)), values, color=colors)
                    plt.yticks(range(len(features)), features, fontsize=10)
                    plt.xlabel('Feature Contribution', fontsize=12)
                    plt.title('LIME Explanation - Feature Contributions to Prediction', fontsize=14)
                    plt.grid(axis='x', alpha=0.3)
                    plt.tight_layout()
                    
                    # Convert to base64
                    img_buffer = io.BytesIO()
                    plt.savefig(img_buffer, format='png', dpi=100, bbox_inches='tight')
                    img_buffer.seek(0)
                    lime_image_b64 = base64.b64encode(img_buffer.read()).decode('utf-8')
                    plt.close(fig)
                    
                except Exception as e:
                    print(f"LIME explanation error: {e}")
                    lime_image_b64 = None
            
            # Save prediction to database
            prediction = Prediction(
                user_id=session['user_id'],
                # Input features
                person_age=data['person_age'],
                person_gender=data['person_gender'],
                person_education=data['person_education'],
                person_income=data['person_income'],
                person_emp_exp=data['person_emp_exp'],
                person_home_ownership=data['person_home_ownership'],
                loan_amnt=data['loan_amnt'],
                loan_intent=data['loan_intent'],
                loan_int_rate=data['loan_int_rate'],
                loan_percent_income=data['loan_percent_income'],
                cb_person_cred_hist_length=data['cb_person_cred_hist_length'],
                credit_score=data['credit_score'],
                previous_loan_defaults_on_file=data['previous_loan_defaults_on_file'],
                
                # Predictions
                final_prediction=final_pred,
                final_probability=final_pred_proba,
                status=status,
                explanation_image=lime_image_b64
            )
            
            db.session.add(prediction)
            db.session.commit()
            
            return render_template('prediction_result.html',
                                 prediction=prediction,
                                 input_data=data,
                                 lime_image=lime_image_b64,
                                 models_loaded=models_loaded)
            
        except Exception as e:
            flash(f'Error making prediction: {str(e)}', 'error')
            print(f"Prediction error: {e}")
    
    return render_template('predict.html', models_loaded=models_loaded)

@app.route('/history')
@login_required
def history():
    page = request.args.get('page', 1, type=int)
    per_page = 10
    
    predictions = Prediction.query.filter_by(user_id=session['user_id'])\
        .order_by(Prediction.timestamp.desc())\
        .paginate(page=page, per_page=per_page, error_out=False)
    
    return render_template('history.html', 
                         predictions=predictions.items,
                         pagination=predictions,
                         models_loaded=models_loaded)

@app.route('/prediction/<int:prediction_id>')
@login_required
def view_prediction(prediction_id):
    prediction = Prediction.query.get_or_404(prediction_id)
    
    # Check ownership
    if prediction.user_id != session['user_id']:
        flash('Access denied', 'error')
        return redirect(url_for('history'))
    
    return render_template('view_prediction.html',
                         prediction=prediction,
                         models_loaded=models_loaded)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.json
        
        # Prepare data
        df = pd.DataFrame([data])
        df[numerical_cols] = df[numerical_cols].apply(pd.to_numeric, errors='coerce')
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
        
        # Apply preprocessing
        if preprocessor:
            transformed_data = preprocessor.transform(df)
        else:
            transformed_data = df[numerical_cols].values
        
        # Get hidden layer activations
        if global_mlp:
            X_hidden = get_hidden_activations(global_mlp, transformed_data)
        else:
            X_hidden = transformed_data
        
        # Make predictions
        if xgboost_model:
            final_pred_proba = xgboost_model.predict_proba(X_hidden)[:, 1]
            final_pred = xgboost_model.predict(X_hidden)
        else:
            # Demo mode
            final_pred_proba = np.array([0.7])
            final_pred = np.array([1])
        
        return jsonify({
            'prediction': int(final_pred[0]),
            'probability': float(final_pred_proba[0]),
            'status': 'Approved' if final_pred[0] == 1 else 'Rejected',
            'model_status': 'real' if models_loaded else 'demo'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully', 'success')
    return redirect(url_for('home'))


# Add to app.py after the existing routes

@app.route('/accuracy_comparison')
@login_required
def accuracy_comparison():
    """Accuracy comparison page for all models"""
    
    # Model accuracy data (from your output)
    model_accuracies = {
        'models': ['Client 1 MLP', 'Client 2 MLP', 'Client 3 MLP', 'Global XGBoost', 'Global CatBoost'],
        'accuracy': [0.9181, 0.9253, 0.9303, 0.8966, 0.8972],
        'auc_roc': [None, None, None, 0.9061, 0.9053],  # Only for ensemble models
        'precision_0': [None, None, None, 0.90, 0.90],  # Class 0 precision
        'precision_1': [None, None, None, 0.86, 0.87],  # Class 1 precision
        'recall_0': [None, None, None, 0.97, 0.97],     # Class 0 recall
        'recall_1': [None, None, None, 0.64, 0.63],     # Class 1 recall
        'f1_0': [None, None, None, 0.94, 0.94],         # Class 0 F1-score
        'f1_1': [None, None, None, 0.73, 0.73],         # Class 1 F1-score
        'type': ['client', 'client', 'client', 'ensemble', 'ensemble']
    }
    
    # Calculate weighted averages for ensemble models
    model_accuracies['weighted_avg'] = [
        None, None, None, 0.89, 0.90
    ]
    
    # Model descriptions
    model_descriptions = {
        'Client 1 MLP': 'Individual neural network trained on Client 1 data',
        'Client 2 MLP': 'Individual neural network trained on Client 2 data',
        'Client 3 MLP': 'Individual neural network trained on Client 3 data',
        'Global XGBoost': 'XGBoost ensemble trained on federated MLP features',
        'Global CatBoost': 'CatBoost ensemble trained on federated MLP features'
    }
    
    # Performance summary statistics
    performance_summary = {
        'best_accuracy': max(model_accuracies['accuracy']),
        'best_model': model_accuracies['models'][model_accuracies['accuracy'].index(max(model_accuracies['accuracy']))],
        'avg_client_accuracy': sum(model_accuracies['accuracy'][:3]) / 3,
        'avg_ensemble_accuracy': sum(model_accuracies['accuracy'][3:]) / 2,
        'improvement': ((sum(model_accuracies['accuracy'][3:]) / 2) / (sum(model_accuracies['accuracy'][:3]) / 3) - 1) * 100
    }
    
    return render_template('accuracy_comparison.html',
                         model_accuracies=model_accuracies,
                         model_descriptions=model_descriptions,
                         performance_summary=performance_summary,
                         models_loaded=models_loaded)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)