import os
import json
import traceback
from starlette.applications import Starlette
from starlette.routing import Route, Mount
from starlette.responses import JSONResponse, HTMLResponse
from starlette.staticfiles import StaticFiles
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from src.data_processing import get_train_test_data, preprocess_single_transaction
from src.models import train_and_evaluate_model, get_active_model_details, load_active_model

# Constants
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)

# Pre-computed statistics of the fraud dataset for instant loading
DATASET_STATS = {
    "total_records": 555719,
    "fraud_count": 2145,
    "legit_count": 553574,
    "fraud_rate_percentage": 0.385986,
    "avg_amount": 69.39,
    "avg_fraud_amount": 528.36,
    "avg_legit_amount": 67.61,
    "hourly_distribution": [
        {"hour": 0, "count": 18153, "rate": 1.0356},
        {"hour": 1, "count": 18461, "rate": 0.9154},
        {"hour": 2, "count": 18140, "rate": 0.9261},
        {"hour": 3, "count": 18199, "rate": 1.0660},
        {"hour": 4, "count": 18075, "rate": 0.0830},
        {"hour": 5, "count": 17917, "rate": 0.1116},
        {"hour": 6, "count": 18106, "rate": 0.0773},
        {"hour": 7, "count": 18098, "rate": 0.0884},
        {"hour": 8, "count": 17993, "rate": 0.0556},
        {"hour": 9, "count": 18046, "rate": 0.0776},
        {"hour": 10, "count": 18049, "rate": 0.0665},
        {"hour": 11, "count": 18088, "rate": 0.0940},
        {"hour": 12, "count": 28037, "rate": 0.0606},
        {"hour": 13, "count": 28178, "rate": 0.0497},
        {"hour": 14, "count": 28204, "rate": 0.0496},
        {"hour": 15, "count": 28048, "rate": 0.0749},
        {"hour": 16, "count": 28563, "rate": 0.0735},
        {"hour": 17, "count": 28064, "rate": 0.0570},
        {"hour": 18, "count": 28001, "rate": 0.1071},
        {"hour": 19, "count": 27925, "rate": 0.0859},
        {"hour": 20, "count": 27983, "rate": 0.1287},
        {"hour": 21, "count": 28205, "rate": 0.0957},
        {"hour": 22, "count": 28388, "rate": 1.9374},
        {"hour": 23, "count": 28798, "rate": 1.8682}
    ],
    "category_distribution": [
        {"category": "shopping_net", "count": 41779, "rate": 1.2111},
        {"category": "misc_net", "count": 27367, "rate": 0.9756},
        {"category": "grocery_pos", "count": 52553, "rate": 0.9229},
        {"category": "shopping_pos", "count": 49791, "rate": 0.4278},
        {"category": "gas_transport", "count": 56370, "rate": 0.2732},
        {"category": "travel", "count": 17449, "rate": 0.2292},
        {"category": "grocery_net", "count": 19426, "rate": 0.2111},
        {"category": "misc_pos", "count": 34574, "rate": 0.2082},
        {"category": "personal_care", "count": 39327, "rate": 0.1780},
        {"category": "entertainment", "count": 40104, "rate": 0.1471},
        {"category": "health_fitness", "count": 36674, "rate": 0.1418},
        {"category": "food_dining", "count": 39268, "rate": 0.1375},
        {"category": "kids_pets", "count": 48692, "rate": 0.1335},
        {"category": "home", "count": 52345, "rate": 0.1280}
    ]
}

async def handle_stats(request):
    """Returns general statistics of the dataset."""
    return JSONResponse(DATASET_STATS)

async def handle_active_model(request):
    """Gets currently trained/cached model details."""
    details = get_active_model_details()
    if details is None:
        return JSONResponse({"status": "no_model_trained"})
    return JSONResponse({"status": "ready", "metadata": details})

async def handle_train(request):
    """Triggers the model training pipeline asynchronously."""
    try:
        body = await request.json()
        algorithm = body.get("algorithm")
        hyperparams = body.get("hyperparams", {})
        sampling_strategy = body.get("sampling_strategy", "downsample_10")
        
        if algorithm not in ["logistic_regression", "decision_tree", "random_forest"]:
            return JSONResponse({"error": f"Invalid algorithm: {algorithm}"}, status_code=400)
            
        # Helper synchronous function to perform the full load and train pipeline
        def run_pipeline():
            X_train, X_test, y_train, y_test, feature_cols = get_train_test_data(
                sampling_strategy=sampling_strategy
            )
            return train_and_evaluate_model(
                X_train, X_test, y_train, y_test, feature_cols, algorithm, hyperparams
            )
            
        # Execute training in a separate thread so ASGI loop remains responsive
        metadata = await run_in_threadpool(run_pipeline)
        
        return JSONResponse({"status": "success", "metadata": metadata})
        
    except Exception as e:
        error_msg = traceback.format_exc()
        print(f"Error during training: {error_msg}")
        return JSONResponse({"error": str(e), "trace": error_msg}, status_code=500)

async def handle_predict(request):
    """Predicts fraud probability for a single transaction input."""
    try:
        body = await request.json()
        
        # Required parameters
        required_fields = ['amt', 'category', 'gender', 'age', 'hour', 'day_of_week', 'distance_km']
        for field in required_fields:
            if field not in body:
                return JSONResponse({"error": f"Missing field: {field}"}, status_code=400)
                
        # Load active model
        model = load_active_model()
        if model is None:
            return JSONResponse({"error": "No model has been trained yet. Please train a model first."}, status_code=400)
            
        # Preprocess single transaction record
        tx_data = {
            'amt': float(body['amt']),
            'category': str(body['category']),
            'gender': str(body['gender']),
            'age': float(body['age']),
            'hour': int(body['hour']),
            'day_of_week': int(body['day_of_week']),
            'distance_km': float(body['distance_km'])
        }
        
        # Preprocess using the saved scaling pipeline
        X_single = preprocess_single_transaction(tx_data)
        
        # Predict
        prob = float(model.predict_proba(X_single)[0, 1])
        prediction = int(model.predict(X_single)[0])
        
        return JSONResponse({
            "status": "success",
            "prediction": prediction,
            "probability": prob,
            "interpretation": "Fraudulent" if prediction == 1 else "Legitimate"
        })
        
    except FileNotFoundError as fnf:
        return JSONResponse({"error": str(fnf)}, status_code=400)
    except Exception as e:
        error_msg = traceback.format_exc()
        print(f"Error during prediction: {error_msg}")
        return JSONResponse({"error": str(e), "trace": error_msg}, status_code=500)

async def serve_index(request):
    """Serves the index.html page."""
    html_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(html_path):
        return HTMLResponse("<h1>Static index.html not found!</h1>", status_code=404)
        
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

# Starlette App Configuration
routes = [
    Route("/", serve_index, methods=["GET"]),
    Route("/api/stats", handle_stats, methods=["GET"]),
    Route("/api/active-model", handle_active_model, methods=["GET"]),
    Route("/api/train", handle_train, methods=["POST"]),
    Route("/api/predict", handle_predict, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=STATIC_DIR), name="static")
]

middleware = [
    Middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
]

app = Starlette(debug=True, routes=routes, middleware=middleware)
