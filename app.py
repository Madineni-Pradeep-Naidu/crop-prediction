from flask import Flask, render_template, request, jsonify, session
import pandas as pd
import pickle
import numpy as np
import requests
from datetime import datetime, timedelta
import traceback
import os
import json
import re

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# =====================================
# Weather API Configuration
# =====================================

WEATHER_API_KEY = "2beacfa9421f76f25d807d9f91454f97"

# =====================================
# City Mapping for PIN Codes and Villages
# =====================================

VILLAGE_CITY_MAP = {
    "Yellanur": "Anantapur",
    "Araveedu": "Anantapur",
    "Chilamakuru": "Anantapur",
    "Chintakayamanda": "Anantapur",
    "Goddumarri": "Anantapur",
    "Jangampalli": "Anantapur",
    "Kalluru": "Anantapur",
    "Kuchivaripalli": "Anantapur",
    "Lakshmampalli": "Anantapur",
    "Lingareddipalli": "Anantapur",
    "Anantapur": "Anantapur",
    "Dharmavaram": "Dharmavaram",
    "Hindupur": "Hindupur",
    "Madanapalle": "Madanapalle",
    "Gooty": "Gooty",
    "Kadiri": "Kadiri",
    "Rayadurg": "Rayadurg",
    "Kalyandurg": "Kalyandurg",
    "Guntakal": "Guntakal",
    "Tadipatri": "Tadipatri",
    "Vijayawada": "Vijayawada",
    "Visakhapatnam": "Visakhapatnam",
    "Chennai": "Chennai",
    "Mumbai": "Mumbai",
    "New Delhi": "New Delhi",
    "Bengaluru": "Bengaluru",
    "Hyderabad": "Hyderabad",
    "Kolkata": "Kolkata",
    "Pune": "Pune",
    "Ahmedabad": "Ahmedabad",
    "Jaipur": "Jaipur",
    "Lucknow": "Lucknow",
    "Amritsar": "Amritsar",
    "Ludhiana": "Ludhiana",
    "Patna": "Patna",
    "Srivilliputhur": "Srivilliputhur",
    "Sivakasi": "Sivakasi",
    "Rajapalayam": "Rajapalayam",
    "Virudhunagar": "Virudhunagar",
}

PINCODE_CITY_MAP = {
    "515411": "Anantapur",
    "515465": "Anantapur",
    "515001": "Anantapur",
    "515002": "Anantapur",
    "515003": "Anantapur",
    "515004": "Anantapur",
    "515005": "Anantapur",
    "515006": "Anantapur",
    "515101": "Dharmavaram",
    "515201": "Hindupur",
    "515301": "Madanapalle",
    "515401": "Gooty",
    "515501": "Kadiri",
    "515601": "Rayadurg",
    "515671": "Kalyandurg",
    "515731": "Dharmavaram",
    "515801": "Guntakal",
    "515865": "Tadipatri",
    "515871": "Anantapur",
    "520001": "Vijayawada",
    "530001": "Visakhapatnam",
    "626126": "Srivilliputhur",
    "600001": "Chennai",
    "143001": "Amritsar",
    "141001": "Ludhiana",
    "226001": "Lucknow",
    "208001": "Kanpur",
    "400001": "Mumbai",
    "411001": "Pune",
    "560001": "Bengaluru",
    "380001": "Ahmedabad",
    "110001": "New Delhi",
    "302001": "Jaipur",
    "800001": "Patna",
    "700001": "Kolkata",
    "500001": "Hyderabad",
}

# =====================================
# Load PIN Code Dataset
# =====================================

print("📌 Loading PIN Code dataset...")

def load_pincode_data():
    """Load PIN code data from CSV file"""
    
    csv_files = ["india_pincodes.csv", "pincode_data.csv", "clean_pincode.csv", "pincodes.csv"]
    df = None
    
    for csv_file in csv_files:
        if os.path.exists(csv_file):
            try:
                df = pd.read_csv(csv_file)
                print(f"✅ Loaded data from {csv_file}")
                break
            except Exception as e:
                print(f"❌ Error loading {csv_file}: {e}")
                continue
    
    if df is None:
        print("❌ No PIN code CSV file found. Using fallback data.")
        return build_fallback_pincode_data()
    
    df.columns = df.columns.str.strip()
    
    column_mapping = {}
    for col in df.columns:
        col_lower = col.lower()
        if 'pincode' in col_lower or 'pin' in col_lower:
            column_mapping[col] = 'pincode'
        elif 'state' in col_lower:
            column_mapping[col] = 'state'
        elif 'district' in col_lower:
            column_mapping[col] = 'district'
        elif 'city' in col_lower or 'town' in col_lower or 'name' in col_lower:
            column_mapping[col] = 'city'
        elif 'block' in col_lower or 'mandal' in col_lower:
            column_mapping[col] = 'block'
        elif 'office' in col_lower or 'post' in col_lower:
            column_mapping[col] = 'post_office'
    
    if column_mapping:
        df = df.rename(columns=column_mapping)
    
    pincode_data = {}
    
    for pincode, group in df.groupby('pincode'):
        states = group['state'].unique() if 'state' in group.columns else []
        districts = group['district'].unique() if 'district' in group.columns else []
        cities = group['city'].unique() if 'city' in group.columns else []
        blocks = group['block'].unique() if 'block' in group.columns else []
        
        if 'post_office' in group.columns:
            villages = group['post_office'].dropna().unique().tolist()
        elif 'city' in group.columns:
            villages = group['city'].dropna().unique().tolist()
        else:
            villages = []
        
        villages = [str(v).strip() for v in villages if pd.notna(v) and str(v).strip()]
        
        pincode_data[str(pincode).strip()] = {
            "state": states[0] if len(states) > 0 else "Unknown",
            "district": districts[0] if len(districts) > 0 else "Unknown",
            "city": cities[0] if len(cities) > 0 else "Unknown",
            "block": blocks[0] if len(blocks) > 0 else "",
            "villages": villages
        }
    
    print(f"✅ Loaded {len(pincode_data)} PIN codes from CSV")
    return pincode_data

def build_fallback_pincode_data():
    """Build fallback PIN code data"""
    print("📌 Using fallback PIN code data...")
    
    fallback_data = {
        "515465": {"state": "Andhra Pradesh", "district": "Anantapur", "city": "Anantapur", 
                   "villages": ["Yellanur", "Araveedu", "Chilamakuru", "Chintakayamanda", "Goddumarri",
                               "Jangampalli", "Kalluru", "Kuchivaripalli", "Lakshmampalli", "Lingareddipalli"]},
        "515411": {"state": "Andhra Pradesh", "district": "Anantapur", "city": "Anantapur", 
                   "villages": ["Anantapur", "Kadiri", "Garladinne", "Uravakonda", "Kothacheruvu"]},
        "520001": {"state": "Andhra Pradesh", "district": "Krishna", "city": "Vijayawada", 
                   "villages": ["Vijayawada", "Governorpet", "Benz Circle", "Suryaraopet"]},
        "530001": {"state": "Andhra Pradesh", "district": "Visakhapatnam", "city": "Visakhapatnam", 
                   "villages": ["Visakhapatnam", "MVP Colony", "Waltair", "Siripuram"]},
        "626126": {"state": "Tamil Nadu", "district": "Virudhunagar", "city": "Srivilliputhur", 
                   "villages": ["Srivilliputhur", "Sivakasi", "Rajapalayam", "Virudhunagar"]},
        "600001": {"state": "Tamil Nadu", "district": "Chennai", "city": "Chennai", 
                   "villages": ["Chennai", "Anna Salai", "Mount Road", "Parry's Corner"]},
        "143001": {"state": "Punjab", "district": "Amritsar", "city": "Amritsar", 
                   "villages": ["Amritsar", "Hall Bazaar", "Guru Bazaar", "Mall Road"]},
        "141001": {"state": "Punjab", "district": "Ludhiana", "city": "Ludhiana", 
                   "villages": ["Ludhiana", "Civil Lines", "Model Town", "Dugri"]},
        "226001": {"state": "Uttar Pradesh", "district": "Lucknow", "city": "Lucknow", 
                   "villages": ["Lucknow", "Hazratganj", "Gomti Nagar", "Aminabad"]},
        "208001": {"state": "Uttar Pradesh", "district": "Kanpur", "city": "Kanpur", 
                   "villages": ["Kanpur", "Nawabganj", "Civil Lines", "Parmat"]},
        "400001": {"state": "Maharashtra", "district": "Mumbai", "city": "Mumbai", 
                   "villages": ["Mumbai", "Fort", "Colaba", "Churchgate"]},
        "411001": {"state": "Maharashtra", "district": "Pune", "city": "Pune", 
                   "villages": ["Pune", "Camp", "Shivaji Nagar", "Deccan Gymkhana"]},
        "560001": {"state": "Karnataka", "district": "Bengaluru", "city": "Bengaluru", 
                   "villages": ["Bengaluru", "M.G. Road", "Shivajinagar", "Ulsoor"]},
        "380001": {"state": "Gujarat", "district": "Ahmedabad", "city": "Ahmedabad", 
                   "villages": ["Ahmedabad", "Ellis Bridge", "Navrangpura", "Asarwa"]},
        "110001": {"state": "Delhi", "district": "New Delhi", "city": "New Delhi", 
                   "villages": ["New Delhi", "Connaught Place", "Janpath", "Karol Bagh"]},
        "302001": {"state": "Rajasthan", "district": "Jaipur", "city": "Jaipur", 
                   "villages": ["Jaipur", "M.I. Road", "Bapu Bazaar", "Johari Bazaar"]},
        "800001": {"state": "Bihar", "district": "Patna", "city": "Patna", 
                   "villages": ["Patna", "Patna City", "Kumhrar", "Phulwari Sharif"]},
        "700001": {"state": "West Bengal", "district": "Kolkata", "city": "Kolkata", 
                   "villages": ["Kolkata", "Dalhousie", "BBD Bagh", "Park Street"]},
        "500001": {"state": "Telangana", "district": "Hyderabad", "city": "Hyderabad", 
                   "villages": ["Hyderabad", "Abids", "Secunderabad", "Banjara Hills"]},
    }
    return fallback_data

PINCODE_DATA = load_pincode_data()
print(f"✅ Total PIN codes loaded: {len(PINCODE_DATA)}")

# =====================================
# Multi-language Support
# =====================================

TRANSLATIONS = {
    'en': {
        'app_title': '🌾 Smart Crop & Yield Prediction System',
        'predict_crop': 'Predict Crop & Yield',
        'crop_parameters': 'Crop Parameters',
        'nitrogen': 'Nitrogen (N)',
        'phosphorus': 'Phosphorus (P)',
        'potassium': 'Potassium (K)',
        'temperature': 'Temperature (°C)',
        'humidity': 'Humidity (%)',
        'ph': 'pH Level',
        'rainfall': 'Rainfall (mm)',
        'soil_type': 'Soil Type',
        'location': 'Location Details',
        'state': 'State',
        'district': 'District',
        'city': 'City/Town',
        'block': 'Block/Mandal',
        'pincode': 'PIN Code',
        'enter_pincode': 'Enter PIN Code',
        'select_village': 'Select Village/Post Office',
        'village': 'Village/Post Office',
        'fetch_location': '🔍 Fetch Location',
        'select_location': 'Select Location',
        'season': 'Season',
        'area': 'Area (Acres)',
        'predict_btn': '🌾 Predict Now',
        'results': 'Prediction Results',
        'predicted_crop': 'Predicted Crop',
        'yield_tonnes': 'Yield (Tonnes/Ha)',
        'yield_quintals': 'Yield (Quintals/Ha)',
        'total_production': 'Total Production',
        'total_quintals': 'Total Quintals',
        'total_bags': 'Total Bags (100kg)',
        'accuracy': 'Confidence',
        'top_predictions': 'Top Crop Predictions',
        'best_crop': '🏆 Best Crop Choice',
        'back_home': 'Back to Home',
        'history': 'History',
        'no_records': 'No records found',
        'delete': 'Delete',
        'clear_all': 'Clear All History',
        'language': 'Language',
        'error': 'Error',
        'try_again': 'Please try again',
        'fertilizer_recommendation': 'Fertilizer Recommendation',
        'disease_detection': 'Disease Detection',
        'location_found': '✅ Location Found!',
        'pincode_not_found': '❌ PIN Code not found. Please try again.',
        'enter_valid_pincode': 'Please enter a valid 6-digit PIN code',
        'loading': 'Loading...',
        'suggestions': 'Suggestions',
        'no_suggestions': 'No suggestions found',
        'success': 'Success!',
        'please_select_village': 'Please select a village/post office to continue',
        'villages_found': 'villages/post offices found under this PIN code',
        'select_village_hint': 'Select a village/post office from the dropdown',
        'weather': 'Current Weather',
        'temperature_weather': 'Temperature',
        'humidity_weather': 'Humidity',
        'weather_description': 'Weather',
        'wind_speed': 'Wind Speed',
        'forecast': '3-Day Weather Forecast',
        'day': 'Day',
        'high_low': 'High/Low',
        'condition': 'Condition'
    },
    'hi': {
        'app_title': '🌾 स्मार्ट फसल और उपज भविष्यवाणी प्रणाली',
        'predict_crop': 'फसल और उपज की भविष्यवाणी करें',
        'crop_parameters': 'फसल पैरामीटर',
        'nitrogen': 'नाइट्रोजन (N)',
        'phosphorus': 'फास्फोरस (P)',
        'potassium': 'पोटेशियम (K)',
        'temperature': 'तापमान (°C)',
        'humidity': 'आर्द्रता (%)',
        'ph': 'पीएच स्तर',
        'rainfall': 'वर्षा (मिमी)',
        'soil_type': 'मिट्टी का प्रकार',
        'location': 'स्थान विवरण',
        'state': 'राज्य',
        'district': 'जिला',
        'city': 'शहर/कस्बा',
        'block': 'ब्लॉक/मंडल',
        'pincode': 'पिन कोड',
        'enter_pincode': 'पिन कोड दर्ज करें',
        'select_village': 'गांव/पोस्ट ऑफिस चुनें',
        'village': 'गांव/पोस्ट ऑफिस',
        'fetch_location': '🔍 स्थान खोजें',
        'select_location': 'स्थान चुनें',
        'season': 'मौसम',
        'area': 'क्षेत्र (एकड़)',
        'predict_btn': '🌾 भविष्यवाणी करें',
        'results': 'भविष्यवाणी परिणाम',
        'predicted_crop': 'अनुमानित फसल',
        'yield_tonnes': 'उपज (टन/हेक्टेयर)',
        'yield_quintals': 'उपज (क्विंटल/हेक्टेयर)',
        'total_production': 'कुल उत्पादन',
        'total_quintals': 'कुल क्विंटल',
        'total_bags': 'कुल बैग (100 किग्रा)',
        'accuracy': 'विश्वसनीयता',
        'top_predictions': 'शीर्ष फसल भविष्यवाणियाँ',
        'best_crop': '🏆 सर्वश्रेष्ठ फसल',
        'back_home': 'होम पर वापस जाएं',
        'history': 'इतिहास',
        'no_records': 'कोई रिकॉर्ड नहीं मिला',
        'delete': 'हटाएं',
        'clear_all': 'सभी इतिहास हटाएं',
        'language': 'भाषा',
        'error': 'त्रुटि',
        'try_again': 'कृपया पुनः प्रयास करें',
        'fertilizer_recommendation': 'उर्वरक अनुशंसा',
        'disease_detection': 'रोग पहचान',
        'location_found': '✅ स्थान मिल गया!',
        'pincode_not_found': '❌ पिन कोड नहीं मिला। कृपया पुनः प्रयास करें।',
        'enter_valid_pincode': 'कृपया 6 अंकों का वैध पिन कोड दर्ज करें',
        'loading': 'लोड हो रहा है...',
        'suggestions': 'सुझाव',
        'no_suggestions': 'कोई सुझाव नहीं मिला',
        'success': 'सफलता!',
        'please_select_village': 'कृपया जारी रखने के लिए एक गांव/पोस्ट ऑफिस चुनें',
        'villages_found': 'इस पिन कोड के तहत गांव/पोस्ट ऑफिस मिले',
        'select_village_hint': 'ड्रॉपडाउन से एक गांव/पोस्ट ऑफिस चुनें',
        'weather': 'वर्तमान मौसम',
        'temperature_weather': 'तापमान',
        'humidity_weather': 'आर्द्रता',
        'weather_description': 'मौसम',
        'wind_speed': 'हवा की गति',
        'forecast': '3-दिन मौसम पूर्वानुमान',
        'day': 'दिन',
        'high_low': 'उच्च/निम्न',
        'condition': 'स्थिति'
    }
}

# =====================================
# Backendless Configuration
# =====================================

APP_ID = "CA1CF79A-9473-4173-B9BA-724B3EA12612"
API_KEY_BACKENDLESS = "422091BA-9477-41B5-B365-54CBE537166E"
BACKENDLESS_URL = f"https://api.backendless.com/{APP_ID}/{API_KEY_BACKENDLESS}/data/CropPredictions"
BACKENDLESS_OBJECT_ID_URL = f"https://api.backendless.com/{APP_ID}/{API_KEY_BACKENDLESS}/data/CropPredictions/"

# =====================================
# Load Models
# =====================================

print("🚀 Loading ML models...")

MODEL_DIR = "model"
crop_model = None
crop_encoder = None
crop_scaler = None

try:
    if os.path.exists(f"{MODEL_DIR}/crop_model.pkl"):
        crop_model = pickle.load(open(f"{MODEL_DIR}/crop_model.pkl", "rb"))
        print("✅ Crop model loaded successfully!")
    else:
        print("❌ crop_model.pkl not found")
        
    if os.path.exists(f"{MODEL_DIR}/label_encoders.pkl"):
        crop_encoder = pickle.load(open(f"{MODEL_DIR}/label_encoders.pkl", "rb"))
        print("✅ Label encoder loaded successfully!")
    else:
        print("❌ label_encoders.pkl not found")
        
    if os.path.exists(f"{MODEL_DIR}/crop_scaler.pkl"):
        crop_scaler = pickle.load(open(f"{MODEL_DIR}/crop_scaler.pkl", "rb"))
        print("✅ Crop scaler loaded successfully!")
    else:
        print("❌ crop_scaler.pkl not found")
        
except Exception as e:
    print(f"❌ Error loading models: {e}")

# =====================================
# ALL 22 CROPS from Dataset
# =====================================

ALL_CROPS = [
    'Rice', 'Wheat', 'Maize', 'Sugarcane', 'Cotton', 
    'Groundnut', 'Soybean', 'Sunflower', 'Mustard', 'Pigeonpea',
    'Chickpea', 'Green Gram', 'Black Gram', 'Sesame', 'Safflower',
    'Tomato', 'Potato', 'Onion', 'Chillies', 'Brinjal',
    'Cabbage', 'Cauliflower'
]

# =====================================
# Helper Functions
# =====================================

def get_city_for_location(city, village=None):
    if village and village in VILLAGE_CITY_MAP:
        return VILLAGE_CITY_MAP[village]
    if city and city in PINCODE_CITY_MAP.values():
        return city
    return city

def get_weather(city, village=None):
    try:
        weather_city = get_city_for_location(city, village)
        
        if not weather_city:
            return get_fallback_weather(village or city)
        
        print(f"🌤️ Fetching weather for: {weather_city} (Village: {village})")
        
        current_url = f"http://api.openweathermap.org/data/2.5/weather?q={weather_city}&appid={WEATHER_API_KEY}&units=metric"
        current_response = requests.get(current_url, timeout=10)
        
        if current_response.status_code != 200:
            for suffix in [",IN", ",India", ""]:
                if suffix:
                    test_url = f"http://api.openweathermap.org/data/2.5/weather?q={weather_city}{suffix}&appid={WEATHER_API_KEY}&units=metric"
                    test_response = requests.get(test_url, timeout=10)
                    if test_response.status_code == 200:
                        current_response = test_response
                        break
            
            if current_response.status_code != 200:
                print(f"❌ Could not fetch weather for {weather_city}")
                return get_fallback_weather(village or weather_city)
        
        current_data = current_response.json()
        
        forecast_url = f"http://api.openweathermap.org/data/2.5/forecast?q={weather_city}&appid={WEATHER_API_KEY}&units=metric&cnt=24"
        forecast_response = requests.get(forecast_url, timeout=10)
        
        forecast_data = None
        if forecast_response.status_code == 200:
            forecast_data = forecast_response.json()
        
        display_name = village if village else weather_city
        
        weather_info = {
            "temperature": current_data['main']['temp'],
            "humidity": current_data['main']['humidity'],
            "description": current_data['weather'][0]['description'],
            "icon": current_data['weather'][0]['icon'],
            "wind_speed": current_data['wind']['speed'],
            "city": display_name,
            "country": current_data['sys']['country'],
            "actual_city": weather_city
        }
        
        forecast_list = []
        if forecast_data and 'list' in forecast_data:
            for i in range(0, min(24, len(forecast_data['list'])), 8):
                if i < len(forecast_data['list']):
                    day_data = forecast_data['list'][i]
                    forecast_list.append({
                        "date": day_data['dt_txt'].split(' ')[0],
                        "temp_min": day_data['main']['temp_min'],
                        "temp_max": day_data['main']['temp_max'],
                        "description": day_data['weather'][0]['description'],
                        "icon": day_data['weather'][0]['icon']
                    })
                if len(forecast_list) >= 3:
                    break
        
        print(f"✅ Weather fetched successfully for {display_name}")
        return {
            "current": weather_info,
            "forecast": forecast_list
        }
        
    except Exception as e:
        print(f"❌ Weather error: {e}")
        return get_fallback_weather(village or city)

def get_fallback_weather(location_name="Location"):
    print(f"📊 Using fallback weather data for {location_name}")
    return {
        "current": {
            "temperature": 27.0,
            "humidity": 65,
            "description": "Partly cloudy",
            "icon": "03d",
            "wind_speed": 10,
            "city": location_name,
            "country": "IN",
            "actual_city": location_name
        },
        "forecast": [
            {
                "date": (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d"),
                "temp_min": 22,
                "temp_max": 30,
                "description": "Partly cloudy",
                "icon": "03d"
            },
            {
                "date": (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%d"),
                "temp_min": 23,
                "temp_max": 31,
                "description": "Sunny",
                "icon": "01d"
            },
            {
                "date": (datetime.now() + timedelta(days=3)).strftime("%Y-%m-%d"),
                "temp_min": 24,
                "temp_max": 29,
                "description": "Light rain",
                "icon": "10d"
            }
        ]
    }

def get_multiple_crop_predictions(n, p, k, temp, humidity, ph, rainfall, top_n=3):
    """Get top N crop predictions from all 22 crops"""
    try:
        # If model is available, use it
        if crop_model is not None and crop_encoder is not None:
            crop_features = np.array([[n, p, k, temp, humidity, ph, rainfall]])
            
            if crop_scaler is not None:
                crop_features = crop_scaler.transform(crop_features)
            
            if hasattr(crop_model, 'predict_proba'):
                probabilities = crop_model.predict_proba(crop_features)[0]
                top_indices = np.argsort(probabilities)[-top_n:][::-1]
                
                predictions = []
                for idx in top_indices:
                    crop_name = crop_encoder.inverse_transform([idx])[0]
                    confidence = probabilities[idx] * 100
                    predictions.append({
                        'crop': crop_name,
                        'confidence': round(confidence, 2)
                    })
                return predictions
            else:
                prediction = crop_model.predict(crop_features)[0]
                crop_name = crop_encoder.inverse_transform([prediction])[0]
                return [{'crop': crop_name, 'confidence': 85.0}]
        else:
            # Enhanced fallback with ALL 22 crops
            crops = []
            
            # Rice - high rainfall, warm temperature
            if rainfall > 200 and temp > 25:
                crops.append(("Rice", 90))
                crops.append(("Sugarcane", 75))
            elif rainfall > 150 and temp > 25:
                crops.append(("Sugarcane", 85))
                crops.append(("Rice", 70))
            
            # Wheat - cooler temperature
            if temp > 15 and temp < 25 and rainfall > 50:
                crops.append(("Wheat", 88))
                if rainfall < 100:
                    crops.append(("Mustard", 70))
            
            # Maize - moderate conditions
            if temp > 20 and temp < 30 and rainfall > 100:
                crops.append(("Maize", 85))
                if n > 40:
                    crops.append(("Soybean", 70))
            
            # Cotton - warm, moderate rainfall
            if temp > 25 and rainfall > 75 and rainfall < 150:
                crops.append(("Cotton", 80))
                if n > 30 and p > 20:
                    crops.append(("Pigeonpea", 65))
            
            # Groundnut - warm, low rainfall
            if temp > 25 and rainfall < 100:
                crops.append(("Groundnut", 78))
                crops.append(("Sunflower", 72))
            
            # Chickpea - cooler, low rainfall
            if temp < 25 and rainfall < 100:
                crops.append(("Chickpea", 75))
                if temp < 20:
                    crops.append(("Mustard", 70))
            
            # Green Gram - warm, moderate rainfall
            if temp > 25 and rainfall > 75 and rainfall < 150:
                crops.append(("Green Gram", 68))
                crops.append(("Black Gram", 65))
            
            # Sesame - warm, low rainfall
            if temp > 25 and rainfall < 100:
                crops.append(("Sesame", 62))
            
            # Safflower - cooler, low rainfall
            if temp < 25 and rainfall < 75:
                crops.append(("Safflower", 60))
            
            # Vegetables - based on temperature
            if temp > 20 and temp < 30:
                if rainfall > 100:
                    crops.append(("Tomato", 75))
                    crops.append(("Brinjal", 70))
                if rainfall > 75:
                    crops.append(("Cabbage", 68))
                    crops.append(("Cauliflower", 65))
                if temp > 25 and rainfall < 100:
                    crops.append(("Chillies", 72))
                    crops.append(("Onion", 65))
                if temp < 25 and rainfall > 75:
                    crops.append(("Potato", 70))
            
            # Remove duplicates and sort by confidence
            seen = set()
            unique_crops = []
            for crop, conf in crops:
                if crop not in seen:
                    seen.add(crop)
                    unique_crops.append((crop, conf))
            
            unique_crops.sort(key=lambda x: x[1], reverse=True)
            
            # Return top_n predictions
            predictions = [{'crop': crop, 'confidence': conf} for crop, conf in unique_crops[:top_n]]
            
            # Ensure we have at least top_n predictions
            if len(predictions) < top_n:
                default_crops = ['Wheat', 'Rice', 'Maize']
                for crop in default_crops:
                    if crop not in [p['crop'] for p in predictions]:
                        predictions.append({'crop': crop, 'confidence': 50 - len(predictions) * 5})
                    if len(predictions) >= top_n:
                        break
            
            return predictions
            
    except Exception as e:
        print(f"⚠️ Prediction error: {e}")
        return [
            {'crop': 'Wheat', 'confidence': 85.0},
            {'crop': 'Rice', 'confidence': 75.0},
            {'crop': 'Maize', 'confidence': 65.0}
        ]

def get_disease_recommendations(crop_name):
    """Get comprehensive disease recommendations for ALL 22 crops"""
    
    disease_db = {
        # Cereals
        'Rice': [
            {'name': 'Rice Blast', 'severity': 'High', 
             'symptoms': 'Diamond-shaped lesions with gray centers on leaves, infected nodes',
             'prevention': 'Use resistant varieties, avoid excessive nitrogen, maintain proper spacing',
             'treatment': 'Apply Tricyclazole (0.6 g/L) or Isoprothiolane (1 mL/L) at tillering stage.'},
            {'name': 'Brown Spot', 'severity': 'Medium',
             'symptoms': 'Small oval brown spots on leaves with yellow halos',
             'prevention': 'Balanced nutrition, avoid water stress, use disease-free seeds',
             'treatment': 'Apply Mancozeb (2 g/L) or Copper Oxychloride (2.5 g/L).'},
            {'name': 'Sheath Blight', 'severity': 'High',
             'symptoms': 'Irregular lesions on leaf sheaths, white mycelium growth',
             'prevention': 'Avoid dense planting, use resistant varieties, balanced fertilizer',
             'treatment': 'Apply Validamycin (3 mL/L) or Propiconazole (1 mL/L).'}
        ],
        'Wheat': [
            {'name': 'Wheat Rust', 'severity': 'High',
             'symptoms': 'Reddish-orange powdery pustules on leaves, stems and grains',
             'prevention': 'Use resistant varieties, early sowing, avoid dense planting',
             'treatment': 'Apply Propiconazole (1 mL/L) or Tebuconazole (1 mL/L).'},
            {'name': 'Powdery Mildew', 'severity': 'Medium',
             'symptoms': 'White powdery patches on leaves turning gray with age',
             'prevention': 'Avoid dense planting, ensure air circulation, use resistant varieties',
             'treatment': 'Apply Sulfur (2 g/L) or Tridemorph (1 mL/L).'},
            {'name': 'Loose Smut', 'severity': 'Medium',
             'symptoms': 'Black powdery masses replacing grains',
             'prevention': 'Use disease-free seeds, seed treatment with fungicides',
             'treatment': 'Seed treatment with Carbendazim (2 g/kg) or Thiram (3 g/kg).'}
        ],
        'Maize': [
            {'name': 'Maize Rust', 'severity': 'High',
             'symptoms': 'Pustules on leaves causing leaf death, reduced photosynthesis',
             'prevention': 'Resistant hybrids, avoid overwatering, balanced fertilizer',
             'treatment': 'Apply Tebuconazole (1 mL/L) or Propiconazole (1 mL/L).'},
            {'name': 'Corn Ear Rot', 'severity': 'High',
             'symptoms': 'White-pink mold on ears, reduced kernel quality',
             'prevention': 'Proper harvesting time, good storage, avoid mechanical injury',
             'treatment': 'Apply Carbendazim (1 g/L) or Trichoderma (5 g/L).'},
            {'name': 'Maize Leaf Blight', 'severity': 'Medium',
             'symptoms': 'Long cigar-shaped lesions on leaves, leaf drying',
             'prevention': 'Use resistant varieties, crop rotation, balanced fertilizer',
             'treatment': 'Apply Mancozeb (2 g/L) or Propiconazole (1 mL/L).'}
        ],
        
        # Commercial Crops
        'Sugarcane': [
            {'name': 'Red Rot', 'severity': 'High',
             'symptoms': 'Reddening of internal tissues, foul smell, death of canes',
             'prevention': 'Use disease-free setts, proper drainage, balanced fertilizer',
             'treatment': 'Apply Carbendazim (1 g/L) or Trichoderma (5 g/L).'},
            {'name': 'Yellow Leaf Disease', 'severity': 'Medium',
             'symptoms': 'Yellowing of leaves, stunted growth, reduced sugar content',
             'prevention': 'Balanced fertilizer application, use resistant varieties',
             'treatment': 'Apply micronutrients (Zn, Fe) + Carbendazim (1 g/L).'},
            {'name': 'Smut', 'severity': 'High',
             'symptoms': 'Whip-like structures (black), stunted growth',
             'prevention': 'Use disease-free setts, hot water treatment of setts',
             'treatment': 'Sett treatment with Carbendazim (2 g/L) + Trichoderma (5 g/L).'}
        ],
        'Cotton': [
            {'name': 'Boll Rot', 'severity': 'High',
             'symptoms': 'Boll rotting, discoloration, lint loss',
             'prevention': 'Avoid overwatering, proper spacing, balanced fertilizer',
             'treatment': 'Apply Carbendazim (1 g/L) or Copper Oxychloride (2.5 g/L).'},
            {'name': 'Leaf Spot', 'severity': 'Medium',
             'symptoms': 'Circular spots with red margins on leaves, defoliation',
             'prevention': 'Proper pruning, avoid overcrowding, use resistant varieties',
             'treatment': 'Apply Mancozeb (2 g/L) or Copper-based fungicides.'},
            {'name': 'Wilt Complex', 'severity': 'High',
             'symptoms': 'Wilting, yellowing, vascular discoloration',
             'prevention': 'Use resistant varieties, crop rotation, avoid waterlogging',
             'treatment': 'Apply Trichoderma (5 g/L) + Carbendazim (1 g/L).'}
        ],
        
        # Oilseeds
        'Groundnut': [
            {'name': 'Tikka Leaf Spot', 'severity': 'High',
             'symptoms': 'Brown-black spots on leaves, defoliation, reduced yield',
             'prevention': 'Use resistant varieties, crop rotation, balanced fertilizer',
             'treatment': 'Apply Mancozeb (2 g/L) or Carbendazim (1 g/L).'},
            {'name': 'Rust', 'severity': 'High',
             'symptoms': 'Orange-brown pustules on leaves, defoliation',
             'prevention': 'Use resistant varieties, early sowing, avoid dense planting',
             'treatment': 'Apply Tebuconazole (1 mL/L) or Propiconazole (1 mL/L).'}
        ],
        'Soybean': [
            {'name': 'Rust', 'severity': 'High',
             'symptoms': 'Yellow-brown pustules on leaves, premature defoliation',
             'prevention': 'Use resistant varieties, early sowing, balanced fertilizer',
             'treatment': 'Apply Tebuconazole (1 mL/L) or Propiconazole (1 mL/L).'},
            {'name': 'Charcoal Rot', 'severity': 'High',
             'symptoms': 'Wilting, black discoloration of stem, plant death',
             'prevention': 'Avoid water stress, use resistant varieties, crop rotation',
             'treatment': 'Apply Trichoderma (5 g/L) + Carbendazim (1 g/L).'}
        ],
        'Sunflower': [
            {'name': 'Rust', 'severity': 'High',
             'symptoms': 'Orange-brown pustules on leaves, defoliation',
             'prevention': 'Use resistant varieties, balanced fertilizer, proper spacing',
             'treatment': 'Apply Tebuconazole (1 mL/L) or Propiconazole (1 mL/L).'},
            {'name': 'Downy Mildew', 'severity': 'High',
             'symptoms': 'Yellow patches, white growth on underside, stunted growth',
             'prevention': 'Use resistant varieties, seed treatment, proper drainage',
             'treatment': 'Seed treatment with Metalaxyl (3 g/kg).'}
        ],
        'Mustard': [
            {'name': 'White Rust', 'severity': 'High',
             'symptoms': 'White pustules on leaves, deformed stems',
             'prevention': 'Use resistant varieties, crop rotation, avoid dense planting',
             'treatment': 'Apply Mancozeb (2 g/L) or Ridomil (1.5 g/L).'},
            {'name': 'Alternaria Blight', 'severity': 'High',
             'symptoms': 'Brown-black lesions on leaves, defoliation',
             'prevention': 'Use resistant varieties, crop rotation, balanced fertilizer',
             'treatment': 'Apply Mancozeb (2 g/L) or Carbendazim (1 g/L).'}
        ],
        
        # Pulses
        'Pigeonpea': [
            {'name': 'Wilt', 'severity': 'High',
             'symptoms': 'Wilting, yellowing, vascular discoloration',
             'prevention': 'Use resistant varieties, crop rotation, avoid waterlogging',
             'treatment': 'Apply Trichoderma (5 g/L) + Carbendazim (1 g/L).'},
            {'name': 'Sterility Mosaic', 'severity': 'High',
             'symptoms': 'Mosaic symptoms on leaves, stunted growth',
             'prevention': 'Control insect vectors, use resistant varieties',
             'treatment': 'Control mites with Dicofol (2 mL/L) or Fenazaquin (1.5 mL/L).'}
        ],
        'Chickpea': [
            {'name': 'Wilt', 'severity': 'High',
             'symptoms': 'Wilting, yellowing, vascular discoloration',
             'prevention': 'Use resistant varieties, crop rotation, avoid waterlogging',
             'treatment': 'Apply Trichoderma (5 g/L) + Carbendazim (1 g/L).'},
            {'name': 'Ascochyta Blight', 'severity': 'High',
             'symptoms': 'Brown spots on leaves, stem, pod, defoliation',
             'prevention': 'Use resistant varieties, crop rotation, avoid dense planting',
             'treatment': 'Apply Chlorothalonil (2 g/L) or Mancozeb (2 g/L).'}
        ],
        'Green Gram': [
            {'name': 'Yellow Mosaic Virus', 'severity': 'High',
             'symptoms': 'Yellow mosaic on leaves, stunted growth',
             'prevention': 'Use resistant varieties, early sowing, control whitefly',
             'treatment': 'Control whiteflies with Imidacloprid (1 mL/L).'},
            {'name': 'Powdery Mildew', 'severity': 'Medium',
             'symptoms': 'White powdery patches on leaves, stunted growth',
             'prevention': 'Avoid dense planting, use resistant varieties',
             'treatment': 'Apply Sulfur (2 g/L) or Tridemorph (1 mL/L).'}
        ],
        'Black Gram': [
            {'name': 'Yellow Mosaic Virus', 'severity': 'High',
             'symptoms': 'Yellow mosaic on leaves, stunted growth',
             'prevention': 'Use resistant varieties, early sowing, control whitefly',
             'treatment': 'Control whiteflies with Imidacloprid (1 mL/L).'},
            {'name': 'Powdery Mildew', 'severity': 'Medium',
             'symptoms': 'White powdery patches on leaves, stunted growth',
             'prevention': 'Avoid dense planting, use resistant varieties',
             'treatment': 'Apply Sulfur (2 g/L) or Tridemorph (1 mL/L).'}
        ],
        'Sesame': [
            {'name': 'Root Rot', 'severity': 'High',
             'symptoms': 'Wilting, root rot, plant death',
             'prevention': 'Avoid waterlogging, proper drainage, crop rotation',
             'treatment': 'Apply Trichoderma (5 g/L) + Carbendazim (1 g/L).'},
            {'name': 'Powdery Mildew', 'severity': 'Medium',
             'symptoms': 'White powdery patches on leaves, stunted growth',
             'prevention': 'Avoid dense planting, use resistant varieties',
             'treatment': 'Apply Sulfur (2 g/L) or Tridemorph (1 mL/L).'}
        ],
        'Safflower': [
            {'name': 'Rust', 'severity': 'High',
             'symptoms': 'Brown pustules on leaves, defoliation',
             'prevention': 'Use resistant varieties, avoid dense planting',
             'treatment': 'Apply Tebuconazole (1 mL/L) or Propiconazole (1 mL/L).'},
            {'name': 'Wilt', 'severity': 'Medium',
             'symptoms': 'Wilting, yellowing, vascular discoloration',
             'prevention': 'Use resistant varieties, crop rotation, avoid waterlogging',
             'treatment': 'Apply Trichoderma (5 g/L) + Carbendazim (1 g/L).'}
        ],
        
        # Vegetables
        'Tomato': [
            {'name': 'Early Blight', 'severity': 'High',
             'symptoms': 'Brown spots on leaves, defoliation, fruit rot',
             'prevention': 'Use resistant varieties, crop rotation, proper spacing',
             'treatment': 'Apply Mancozeb (2 g/L) or Chlorothalonil (2 g/L).'},
            {'name': 'Late Blight', 'severity': 'High',
             'symptoms': 'Water-soaked lesions, white growth, fruit rot',
             'prevention': 'Avoid overwatering, proper spacing, use resistant varieties',
             'treatment': 'Apply Ridomil (1.5 g/L) or Mancozeb (2 g/L).'},
            {'name': 'Bacterial Wilt', 'severity': 'High',
             'symptoms': 'Sudden wilting, bacterial ooze, plant death',
             'prevention': 'Use resistant varieties, proper drainage, crop rotation',
             'treatment': 'Apply Copper Oxychloride (2.5 g/L) + Streptomycin (0.5 g/L).'}
        ],
        'Potato': [
            {'name': 'Late Blight', 'severity': 'High',
             'symptoms': 'Water-soaked lesions, white growth, tuber rot',
             'prevention': 'Use disease-free seed tubers, proper spacing',
             'treatment': 'Apply Ridomil (1.5 g/L) or Mancozeb (2 g/L).'},
            {'name': 'Early Blight', 'severity': 'Medium',
             'symptoms': 'Brown spots on leaves, defoliation',
             'prevention': 'Use resistant varieties, crop rotation, balanced fertilizer',
             'treatment': 'Apply Mancozeb (2 g/L) or Chlorothalonil (2 g/L).'}
        ],
        'Onion': [
            {'name': 'Purple Blotch', 'severity': 'High',
             'symptoms': 'Purple-brown lesions on leaves, defoliation',
             'prevention': 'Crop rotation, balanced fertilizer, proper spacing',
             'treatment': 'Apply Mancozeb (2 g/L) or Carbendazim (1 g/L).'},
            {'name': 'Downy Mildew', 'severity': 'High',
             'symptoms': 'Yellow patches, white growth, stunted growth',
             'prevention': 'Avoid overwatering, proper spacing, use resistant varieties',
             'treatment': 'Apply Metalaxyl (1.5 g/L) or Mancozeb (2 g/L).'}
        ],
        'Chillies': [
            {'name': 'Anthracnose', 'severity': 'High',
             'symptoms': 'Dark sunken spots on fruits, defoliation',
             'prevention': 'Use resistant varieties, proper spacing, balanced fertilizer',
             'treatment': 'Apply Mancozeb (2 g/L) or Copper Oxychloride (2.5 g/L).'},
            {'name': 'Leaf Curl Virus', 'severity': 'High',
             'symptoms': 'Leaf curling, stunted growth, reduced fruit set',
             'prevention': 'Control whitefly vectors, use resistant varieties',
             'treatment': 'Control whiteflies with Imidacloprid (1 mL/L).'}
        ],
        'Brinjal': [
            {'name': 'Bacterial Wilt', 'severity': 'High',
             'symptoms': 'Sudden wilting, bacterial ooze, plant death',
             'prevention': 'Use resistant varieties, proper drainage, crop rotation',
             'treatment': 'Apply Copper Oxychloride (2.5 g/L) + Streptomycin (0.5 g/L).'},
            {'name': 'Little Leaf', 'severity': 'High',
             'symptoms': 'Small leaves, stunted growth, reduced yield',
             'prevention': 'Control insect vectors, use resistant varieties',
             'treatment': 'Control leafhoppers with Imidacloprid (1 mL/L).'}
        ],
        'Cabbage': [
            {'name': 'Black Rot', 'severity': 'High',
             'symptoms': 'V-shaped yellow lesions, black veins, rot',
             'prevention': 'Use disease-free seeds, crop rotation, avoid overhead watering',
             'treatment': 'Apply Copper Oxychloride (2.5 g/L) + Streptomycin (0.5 g/L).'},
            {'name': 'Downy Mildew', 'severity': 'Medium',
             'symptoms': 'Yellow patches, white growth, stunted growth',
             'prevention': 'Proper spacing, balanced fertilizer, avoid overwatering',
             'treatment': 'Apply Metalaxyl (1.5 g/L) or Mancozeb (2 g/L).'}
        ],
        'Cauliflower': [
            {'name': 'Black Rot', 'severity': 'High',
             'symptoms': 'V-shaped yellow lesions, black veins, rotting of curd',
             'prevention': 'Use disease-free seeds, crop rotation, avoid overhead watering',
             'treatment': 'Apply Copper Oxychloride (2.5 g/L) + Streptomycin (0.5 g/L).'},
            {'name': 'Downy Mildew', 'severity': 'Medium',
             'symptoms': 'Yellow patches, white growth, stunted growth',
             'prevention': 'Proper spacing, balanced fertilizer, avoid overwatering',
             'treatment': 'Apply Metalaxyl (1.5 g/L) or Mancozeb (2 g/L).'}
        ]
    }
    
    # Default diseases for any crop not listed
    default_diseases = [
        {'name': 'General Fungal Disease', 'severity': 'Medium',
         'symptoms': 'Spots or lesions on leaves, wilting, stunted growth',
         'prevention': 'Proper spacing, avoid overhead watering, balanced fertilizer',
         'treatment': 'Apply Mancozeb (2 g/L) or Propiconazole (1 mL/L).'},
        {'name': 'Bacterial Wilt', 'severity': 'Medium',
         'symptoms': 'Sudden wilting, yellowing, bacterial ooze',
         'prevention': 'Avoid overwatering, use disease-free seeds, crop rotation',
         'treatment': 'Apply Copper Oxychloride (2.5 g/L) + Streptomycin (0.5 g/L).'},
        {'name': 'Powdery Mildew', 'severity': 'Medium',
         'symptoms': 'White powdery patches on leaves, stunted growth',
         'prevention': 'Avoid dense planting, ensure air circulation, balanced fertilizer',
         'treatment': 'Apply Sulfur (2 g/L) or Tridemorph (1 mL/L).'}
    ]
    
    if crop_name in disease_db:
        return disease_db[crop_name]
    else:
        for key in disease_db.keys():
            if crop_name.lower() in key.lower() or key.lower() in crop_name.lower():
                return disease_db[key]
        return default_diseases

def get_fertilizer_recommendation(crop_name):
    """Get fertilizer recommendations for ALL 22 crops"""
    fertilizer_db = {
        # Cereals
        'Rice': {'recommended': 'NPK 20:20:20', 'rate': '120 kg/Ha', 'organic': 'FYM 15-20 tonnes/Ha', 'deficiency': 'Nitrogen deficiency causes yellowing'},
        'Wheat': {'recommended': 'NPK 15:15:15', 'rate': '100 kg/Ha', 'organic': 'Compost 10-15 tonnes/Ha', 'deficiency': 'Phosphorus deficiency causes purple leaves'},
        'Maize': {'recommended': 'NPK 20:10:10', 'rate': '150 kg/Ha', 'organic': 'Vermicompost 5-8 tonnes/Ha', 'deficiency': 'Potassium deficiency causes yellow margins'},
        
        # Commercial
        'Sugarcane': {'recommended': 'NPK 25:5:15', 'rate': '200 kg/Ha', 'organic': 'Pressmud + FYM 25 tonnes/Ha', 'deficiency': 'Potassium deficiency causes yellowing'},
        'Cotton': {'recommended': 'NPK 12:12:12', 'rate': '100 kg/Ha', 'organic': 'Green manure + compost 10 tonnes/Ha', 'deficiency': 'Nitrogen deficiency causes reddening'},
        
        # Oilseeds
        'Groundnut': {'recommended': 'NPK 10:20:15', 'rate': '80 kg/Ha', 'organic': 'FYM 10 tonnes/Ha', 'deficiency': 'Calcium deficiency causes pod deformation'},
        'Soybean': {'recommended': 'NPK 20:20:10', 'rate': '100 kg/Ha', 'organic': 'Vermicompost 5 tonnes/Ha', 'deficiency': 'Nitrogen deficiency causes yellowing'},
        'Sunflower': {'recommended': 'NPK 20:15:15', 'rate': '120 kg/Ha', 'organic': 'FYM 10 tonnes/Ha', 'deficiency': 'Boron deficiency causes head deformation'},
        'Mustard': {'recommended': 'NPK 15:15:20', 'rate': '100 kg/Ha', 'organic': 'FYM 8 tonnes/Ha', 'deficiency': 'Sulfur deficiency causes yellowing'},
        'Sesame': {'recommended': 'NPK 15:15:15', 'rate': '100 kg/Ha', 'organic': 'FYM 10 tonnes/Ha', 'deficiency': 'Potassium deficiency causes yellowing'},
        'Safflower': {'recommended': 'NPK 15:15:15', 'rate': '100 kg/Ha', 'organic': 'FYM 10 tonnes/Ha', 'deficiency': 'Phosphorus deficiency causes poor flowering'},
        
        # Pulses
        'Pigeonpea': {'recommended': 'NPK 10:20:15', 'rate': '80 kg/Ha', 'organic': 'FYM 10 tonnes/Ha + Rhizobium', 'deficiency': 'Phosphorus deficiency causes stunted growth'},
        'Chickpea': {'recommended': 'NPK 15:20:10', 'rate': '80 kg/Ha', 'organic': 'FYM 8-10 tonnes/Ha', 'deficiency': 'Phosphorus deficiency causes poor nodulation'},
        'Green Gram': {'recommended': 'NPK 10:20:15', 'rate': '80 kg/Ha', 'organic': 'FYM 10 tonnes/Ha + Rhizobium', 'deficiency': 'Phosphorus deficiency causes stunted growth'},
        'Black Gram': {'recommended': 'NPK 10:20:15', 'rate': '80 kg/Ha', 'organic': 'FYM 10 tonnes/Ha + Rhizobium', 'deficiency': 'Phosphorus deficiency causes stunted growth'},
        
        # Vegetables
        'Tomato': {'recommended': 'NPK 15:15:15', 'rate': '120 kg/Ha', 'organic': 'FYM 15 tonnes/Ha', 'deficiency': 'Calcium deficiency causes blossom end rot'},
        'Potato': {'recommended': 'NPK 12:12:18', 'rate': '150 kg/Ha', 'organic': 'FYM 20 tonnes/Ha', 'deficiency': 'Potassium deficiency causes tuber cracking'},
        'Onion': {'recommended': 'NPK 10:15:20', 'rate': '100 kg/Ha', 'organic': 'FYM 15 tonnes/Ha', 'deficiency': 'Sulfur deficiency causes small bulbs'},
        'Chillies': {'recommended': 'NPK 15:15:15', 'rate': '120 kg/Ha', 'organic': 'FYM 12 tonnes/Ha', 'deficiency': 'Magnesium deficiency causes interveinal chlorosis'},
        'Brinjal': {'recommended': 'NPK 15:15:15', 'rate': '120 kg/Ha', 'organic': 'FYM 15 tonnes/Ha', 'deficiency': 'Nitrogen deficiency causes yellowing'},
        'Cabbage': {'recommended': 'NPK 15:15:15', 'rate': '120 kg/Ha', 'organic': 'FYM 15 tonnes/Ha', 'deficiency': 'Boron deficiency causes hollow stem'},
        'Cauliflower': {'recommended': 'NPK 15:15:15', 'rate': '120 kg/Ha', 'organic': 'FYM 15 tonnes/Ha', 'deficiency': 'Boron deficiency causes brown curd'},
    }
    
    if crop_name in fertilizer_db:
        return fertilizer_db[crop_name]
    else:
        return {
            'recommended': 'NPK 15:15:15',
            'rate': '100-120 kg/Ha',
            'organic': 'Farm yard manure 10-15 tonnes/Ha',
            'deficiency': 'General nutrient deficiency - conduct soil test'
        }

def calculate_crop_yield(crop_name, area_hectares, temp, humidity, rainfall):
    """Calculate yield prediction for ALL 22 crops"""
    base_yield = {
        # Cereals
        'Rice': 3.5, 'Wheat': 3.0, 'Maize': 2.8,
        # Commercial
        'Sugarcane': 40.0, 'Cotton': 1.5,
        # Oilseeds
        'Groundnut': 1.8, 'Soybean': 2.2, 'Sunflower': 1.5, 'Mustard': 1.2,
        'Sesame': 1.0, 'Safflower': 1.0,
        # Pulses
        'Pigeonpea': 1.2, 'Chickpea': 1.5, 'Green Gram': 0.8, 'Black Gram': 0.8,
        # Vegetables
        'Tomato': 25.0, 'Potato': 20.0, 'Onion': 15.0, 'Chillies': 8.0,
        'Brinjal': 20.0, 'Cabbage': 25.0, 'Cauliflower': 20.0
    }.get(crop_name, 2.5)
    
    # Temperature factor (optimal 25°C)
    temp_factor = 1 - 0.02 * abs(temp - 25)
    # Rainfall factor (optimal 150mm)
    rain_factor = 1 - 0.01 * abs(rainfall - 150) / 50
    # Humidity factor (optimal 70%)
    humidity_factor = 1 - 0.01 * abs(humidity - 70) / 20
    
    yield_value = base_yield * max(0.1, temp_factor) * max(0.1, rain_factor) * max(0.1, humidity_factor)
    return max(0.1, yield_value)

def lookup_pincode(pincode):
    pincode = str(pincode).strip()
    
    if pincode in PINCODE_DATA:
        data = PINCODE_DATA[pincode]
        return {
            "pincode": pincode,
            "state": data.get("state", "Unknown"),
            "district": data.get("district", "Unknown"),
            "city": data.get("city", "Unknown"),
            "block": data.get("block", ""),
            "villages": data.get("villages", [])
        }
    return None

# =====================================
# Routes
# =====================================

@app.route("/")
def home():
    lang = session.get('lang', 'en')
    return render_template("index.html", lang=lang, translations=TRANSLATIONS[lang])

@app.route("/set-language", methods=["POST"])
def set_language():
    lang = request.json.get('lang', 'en')
    session['lang'] = lang
    return jsonify({"success": True, "lang": lang})

@app.route("/get-weather", methods=["POST"])
def get_weather_route():
    try:
        data = request.json
        city = data.get('city', '').strip()
        village = data.get('village', '').strip()
        
        location_name = village if village else city
        
        if not city and not village:
            return jsonify({"success": False, "error": "Location name required"})
        
        weather_data = get_weather(city, village)
        
        if weather_data:
            return jsonify({
                "success": True,
                "weather": weather_data,
                "location": location_name
            })
        else:
            return jsonify({
                "success": False,
                "error": "Could not fetch weather data"
            })
            
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/lookup-pincode", methods=["POST"])
def lookup_pincode_route():
    try:
        data = request.json
        pincode = data.get('pincode', '').strip()
        
        if not re.match(r'^\d{6}$', pincode):
            return jsonify({
                "success": False,
                "error": "Please enter a valid 6-digit PIN code"
            })
        
        result = lookup_pincode(pincode)
        
        if result:
            weather_city = PINCODE_CITY_MAP.get(pincode, result["city"])
            
            return jsonify({
                "success": True,
                "state": result["state"],
                "district": result["district"],
                "city": result["city"],
                "block": result.get("block", ""),
                "pincode": pincode,
                "villages": result.get("villages", []),
                "weather_city": weather_city,
                "message": "Location found successfully!"
            })
        else:
            suggestions = []
            for pin, data in PINCODE_DATA.items():
                if pin.startswith(pincode[:2]) or pin.startswith(pincode[:3]):
                    suggestions.append({
                        "pincode": pin,
                        "state": data.get("state", "Unknown"),
                        "district": data.get("district", "Unknown"),
                        "city": data.get("city", "Unknown")
                    })
                    if len(suggestions) >= 10:
                        break
            
            if suggestions:
                return jsonify({
                    "success": False,
                    "error": "PIN code not found. Please select from suggestions below:",
                    "suggestions": suggestions
                })
            else:
                return jsonify({
                    "success": False,
                    "error": "PIN code not found. Please try a different PIN code."
                })
                
    except Exception as e:
        print(f"❌ PIN lookup error: {e}")
        return jsonify({
            "success": False,
            "error": "An error occurred while looking up the PIN code. Please try again."
        })

@app.route("/history-data", methods=["GET"])
def get_history_data():
    try:
        response = requests.get(BACKENDLESS_URL, timeout=10)
        if response.status_code == 200:
            records = response.json()
            records.sort(key=lambda x: x.get('CreatedAt', ''), reverse=True)
            
            cleaned_records = []
            for record in records:
                cleaned = {}
                for key, value in record.items():
                    if value is None:
                        if key in ['Confidence', 'Yield_Tonnes_per_Ha', 'Area_Acres', 'Area_Hectares']:
                            cleaned[key] = 0
                        elif key in ['CreatedAt']:
                            cleaned[key] = ''
                        else:
                            cleaned[key] = 'N/A'
                    else:
                        cleaned[key] = value
                cleaned_records.append(cleaned)
            
            return jsonify({
                "success": True,
                "records": cleaned_records
            })
        else:
            return jsonify({
                "success": False,
                "message": f"Failed to fetch history (Status: {response.status_code})"
            })
    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        lang = session.get('lang', 'en')
        translations = TRANSLATIONS[lang]
        
        try:
            nitrogen = float(request.form.get("Nitrogen", 50))
        except:
            nitrogen = 50
            
        try:
            phosphorus = float(request.form.get("Phosphorus", 30))
        except:
            phosphorus = 30
            
        try:
            potassium = float(request.form.get("Potassium", 30))
        except:
            potassium = 30
            
        try:
            temperature = float(request.form.get("Temperature", 25))
        except:
            temperature = 25
            
        try:
            humidity = float(request.form.get("Humidity", 60))
        except:
            humidity = 60
            
        try:
            ph = float(request.form.get("pH", 6.5))
        except:
            ph = 6.5
            
        try:
            rainfall = float(request.form.get("Rainfall", 100))
        except:
            rainfall = 100
            
        soil_type = request.form.get("Soil_Type", "Loamy")
        
        pincode = request.form.get("Pincode", "").strip()
        state = request.form.get("State", "")
        district = request.form.get("District", "")
        city = request.form.get("City", "")
        block = request.form.get("Block", "")
        village = request.form.get("Village", "")
        
        if pincode and re.match(r'^\d{6}$', pincode) and not state:
            location = lookup_pincode(pincode)
            if location:
                state = location["state"]
                district = location["district"]
                city = location["city"]
                block = location.get("block", "")
        
        if not state:
            state = "Punjab"
            district = "Amritsar"
            city = "Amritsar"
        
        season = request.form.get("Season", "Kharif")
        
        try:
            area_acres = float(request.form.get("Area", 1.0))
        except:
            area_acres = 1.0

        # Get crop predictions from ALL 22 crops
        top_predictions = get_multiple_crop_predictions(
            nitrogen, phosphorus, potassium, 
            temperature, humidity, ph, rainfall
        )
        
        if top_predictions:
            crop_name = top_predictions[0]['crop']
            crop_confidence = top_predictions[0]['confidence']
        else:
            crop_name = 'Wheat'
            crop_confidence = 85.0
            top_predictions = [{'crop': 'Wheat', 'confidence': 85.0}]

        area_hectares = area_acres / 2.47105 if area_acres > 0 else 1.0
        
        crop_yields = []
        for pred in top_predictions:
            crop = pred['crop']
            y = calculate_crop_yield(crop, area_hectares, temperature, humidity, rainfall)
            crop_yields.append({
                'crop': crop,
                'confidence': pred['confidence'],
                'yield_tonnes_per_ha': round(y, 2),
                'total_quintals': round(y * area_hectares * 10, 2),
                'total_bags': round(y * area_hectares * 10, 0)
            })
        
        best_yield_crop = max(crop_yields, key=lambda x: x['yield_tonnes_per_ha']) if crop_yields else crop_yields[0]

        diseases = get_disease_recommendations(crop_name)
        fertilizer = get_fertilizer_recommendation(crop_name)

        yield_tonnes_per_ha = crop_yields[0]['yield_tonnes_per_ha'] if crop_yields else 2.5
        yield_quintals_per_ha = yield_tonnes_per_ha * 10
        total_quintals = yield_quintals_per_ha * area_hectares
        total_bags = total_quintals

        weather_data = None
        if city and city != "Unknown":
            weather_data = get_weather(city, village)

        try:
            data = {
                "Nitrogen": float(nitrogen),
                "Phosphorus": float(phosphorus),
                "Potassium": float(potassium),
                "Temperature": float(temperature),
                "Humidity": float(humidity),
                "pH": float(ph),
                "Rainfall": float(rainfall),
                "Soil_Type": str(soil_type),
                "State": str(state),
                "District": str(district),
                "City": str(city),
                "Block": str(block),
                "Village": str(village),
                "Pincode": str(pincode),
                "Season": str(season),
                "Area_Acres": float(round(area_acres, 2)),
                "Area_Hectares": float(round(area_hectares, 3)),
                "PredictedCrop": str(crop_name),
                "Confidence": float(crop_confidence),
                "Yield_Tonnes_per_Ha": float(round(yield_tonnes_per_ha, 2)),
                "Total_Quintals": float(round(total_quintals, 2)),
                "Total_Bags_100kg": float(round(total_bags, 0)),
                "CreatedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            response = requests.post(BACKENDLESS_URL, json=data, timeout=10)
            if response.status_code in [200, 201]:
                print("✅ Data saved to Backendless")
        except Exception as e:
            print(f"⚠️ Backendless error: {e}")

        return render_template(
            "result.html",
            crop=crop_name,
            confidence=crop_confidence,
            top_predictions=top_predictions,
            crop_yields=crop_yields,
            best_yield_crop=best_yield_crop,
            state=state,
            district=district,
            city=city,
            block=block,
            village=village,
            pincode=pincode,
            season=season,
            area_acres=round(area_acres, 2),
            area_hectares=round(area_hectares, 3),
            yield_tonnes_per_ha=round(yield_tonnes_per_ha, 2),
            yield_quintals_per_ha=round(yield_quintals_per_ha, 2),
            total_quintals=round(total_quintals, 2),
            total_bags=round(total_bags, 0),
            diseases=diseases,
            fertilizer=fertilizer,
            weather=weather_data,
            soil_type=soil_type,
            lang=lang,
            translations=translations
        )

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        print(traceback.format_exc())
        
        lang = session.get('lang', 'en')
        translations = TRANSLATIONS[lang]
        
        return render_template(
            "result.html",
            crop="Error",
            error_message=str(e),
            lang=lang,
            translations=translations
        )

@app.route("/history")
def history():
    try:
        lang = session.get('lang', 'en')
        translations = TRANSLATIONS[lang]
        return render_template("history.html", lang=lang, translations=translations)
    except Exception as e:
        lang = session.get('lang', 'en')
        translations = TRANSLATIONS[lang]
        return render_template("history.html", lang=lang, translations=translations, error=str(e))

@app.route("/clear-history", methods=["POST"])
def clear_history():
    try:
        response = requests.get(BACKENDLESS_URL, timeout=10)
        if response.status_code != 200:
            return jsonify({"success": False, "message": "Failed to fetch records"}), 500
        
        records = response.json()
        deleted_count = 0
        
        for record in records:
            object_id = record.get('objectId')
            if object_id:
                delete_response = requests.delete(f"{BACKENDLESS_OBJECT_ID_URL}{object_id}", timeout=5)
                if delete_response.status_code in [200, 204]:
                    deleted_count += 1
        
        return jsonify({"success": True, "message": f"Deleted {deleted_count} records", "deleted_count": deleted_count})
        
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/delete-record/<object_id>", methods=["DELETE"])
def delete_record(object_id):
    try:
        response = requests.delete(f"{BACKENDLESS_OBJECT_ID_URL}{object_id}", timeout=5)
        if response.status_code in [200, 204]:
            return jsonify({"success": True, "message": "Record deleted successfully"})
        else:
            return jsonify({"success": False, "message": f"Failed to delete (Status: {response.status_code})"}), 500
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/debug")
def debug():
    info = {
        "crop_model_loaded": crop_model is not None,
        "crop_encoder_loaded": crop_encoder is not None,
        "crop_scaler_loaded": crop_scaler is not None,
        "model_directory_exists": os.path.exists(MODEL_DIR),
        "model_files": os.listdir(MODEL_DIR) if os.path.exists(MODEL_DIR) else [],
        "pincode_data_loaded": len(PINCODE_DATA) > 0,
        "pincode_count": len(PINCODE_DATA),
        "sample_pincodes": list(PINCODE_DATA.keys())[:10],
        "weather_api_configured": WEATHER_API_KEY != "2beacfa9421f76f25d807d9f91454f97",
        "all_crops_available": len(ALL_CROPS)
    }
    return jsonify(info)

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 Starting Crop Prediction System...")
    print("📍 Visit http://127.0.0.1:5000")
    print("🔍 Debug: http://127.0.0.1:5000/debug")
    print("📊 PIN Codes loaded: " + str(len(PINCODE_DATA)))
    print(f"🌾 All {len(ALL_CROPS)} crops available for prediction:")
    print(f"   {', '.join(ALL_CROPS[:10])}...")
    print("🌤️ Weather API: " + ("✅ Configured" if WEATHER_API_KEY != "2beacfa9421f76f25d807d9f91454f97" else "❌ Not configured"))
    print("="*50)
    app.run(debug=True, host="0.0.0.0", port=5000)