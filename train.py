"""
Complete Training Script for Crop Prediction System
This script trains both Crop and Yield models and prepares the PIN code dataset
All models are saved in the 'model' folder
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🌾 CROP PREDICTION SYSTEM - TRAINING MODULE")
print("="*60)

# ============================================
# 1. Create Model Directory
# ============================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)
print(f"📁 Model directory created/verified: {MODEL_DIR}/")

# ============================================
# 2. Train Crop Prediction Model
# ============================================

print("\n" + "="*60)
print("🌾 TRAINING CROP PREDICTION MODEL")
print("="*60)

# Create enhanced dataset with more crops and samples
np.random.seed(42)

# Define crop growing conditions
crop_conditions = {
    'Rice': {
        'N': (60, 100), 'P': (30, 60), 'K': (30, 50),
        'temp': (22, 32), 'humidity': (70, 90), 'ph': (5.5, 6.5), 'rainfall': (150, 300)
    },
    'Wheat': {
        'N': (70, 120), 'P': (40, 70), 'K': (40, 60),
        'temp': (15, 25), 'humidity': (55, 75), 'ph': (6.0, 7.5), 'rainfall': (50, 150)
    },
    'Maize': {
        'N': (80, 150), 'P': (30, 60), 'K': (30, 50),
        'temp': (20, 30), 'humidity': (60, 80), 'ph': (5.8, 7.0), 'rainfall': (100, 200)
    },
    'Cotton': {
        'N': (40, 80), 'P': (20, 50), 'K': (30, 60),
        'temp': (25, 35), 'humidity': (50, 70), 'ph': (6.0, 7.5), 'rainfall': (40, 120)
    },
    'Sugarcane': {
        'N': (80, 150), 'P': (40, 80), 'K': (50, 80),
        'temp': (25, 35), 'humidity': (65, 85), 'ph': (6.0, 7.5), 'rainfall': (150, 250)
    },
    'Jute': {
        'N': (50, 90), 'P': (20, 50), 'K': (30, 60),
        'temp': (24, 35), 'humidity': (70, 90), 'ph': (5.5, 6.8), 'rainfall': (150, 300)
    },
    'Groundnut': {
        'N': (20, 60), 'P': (20, 50), 'K': (30, 60),
        'temp': (25, 35), 'humidity': (50, 70), 'ph': (6.0, 7.0), 'rainfall': (50, 120)
    },
    'Soybean': {
        'N': (30, 70), 'P': (20, 50), 'K': (30, 60),
        'temp': (20, 30), 'humidity': (55, 75), 'ph': (6.0, 7.0), 'rainfall': (80, 180)
    },
    'Sunflower': {
        'N': (40, 80), 'P': (20, 50), 'K': (30, 60),
        'temp': (20, 30), 'humidity': (50, 70), 'ph': (6.0, 7.5), 'rainfall': (50, 150)
    },
    'Mustard': {
        'N': (50, 100), 'P': (30, 60), 'K': (30, 50),
        'temp': (10, 25), 'humidity': (50, 70), 'ph': (6.0, 7.5), 'rainfall': (40, 100)
    }
}

# Generate data
crop_data = []
total_samples = 2000
samples_per_crop = total_samples // len(crop_conditions)

for crop, conditions in crop_conditions.items():
    for _ in range(samples_per_crop):
        n = np.random.uniform(conditions['N'][0], conditions['N'][1])
        p = np.random.uniform(conditions['P'][0], conditions['P'][1])
        k = np.random.uniform(conditions['K'][0], conditions['K'][1])
        temp = np.random.uniform(conditions['temp'][0], conditions['temp'][1])
        humidity = np.random.uniform(conditions['humidity'][0], conditions['humidity'][1])
        ph = np.random.uniform(conditions['ph'][0], conditions['ph'][1])
        rainfall = np.random.uniform(conditions['rainfall'][0], conditions['rainfall'][1])
        
        # Add some noise/outliers
        if np.random.random() < 0.05:
            n *= np.random.uniform(0.6, 1.4)
            p *= np.random.uniform(0.6, 1.4)
            k *= np.random.uniform(0.6, 1.4)
        
        crop_data.append([n, p, k, temp, humidity, ph, rainfall, crop])

crop_df = pd.DataFrame(crop_data, columns=[
    'Nitrogen', 'Phosphorus', 'Potassium', 
    'Temperature', 'Humidity', 'pH', 'Rainfall', 'Crop'
])

print(f"📊 Generated {len(crop_df)} crop samples")
print(f"🌾 Crops: {crop_df['Crop'].unique().tolist()}")

# Encode labels
crop_label_encoder = LabelEncoder()
crop_df['Crop_Encoded'] = crop_label_encoder.fit_transform(crop_df['Crop'])

# Features and target
crop_feature_cols = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall']
X_crop = crop_df[crop_feature_cols]
y_crop = crop_df['Crop_Encoded']

# Scale features
crop_scaler = StandardScaler()
X_crop_scaled = crop_scaler.fit_transform(X_crop)

# Split data
X_crop_train, X_crop_test, y_crop_train, y_crop_test = train_test_split(
    X_crop_scaled, y_crop, test_size=0.2, random_state=42, stratify=y_crop
)

print(f"📊 Training samples: {len(X_crop_train)}, Test samples: {len(X_crop_test)}")

# Train model
crop_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
crop_model.fit(X_crop_train, y_crop_train)

# Evaluate
crop_train_acc = crop_model.score(X_crop_train, y_crop_train)
crop_test_acc = crop_model.score(X_crop_test, y_crop_test)

print(f"\n📊 Crop Model Performance:")
print(f"   Training Accuracy: {crop_train_acc:.4f}")
print(f"   Test Accuracy: {crop_test_acc:.4f}")

# Save crop model to 'model' folder
pickle.dump(crop_model, open(f"{MODEL_DIR}/crop_model.pkl", "wb"))
pickle.dump(crop_label_encoder, open(f"{MODEL_DIR}/label_encoders.pkl", "wb"))
pickle.dump(crop_feature_cols, open(f"{MODEL_DIR}/crop_feature_cols.pkl", "wb"))
pickle.dump(crop_scaler, open(f"{MODEL_DIR}/crop_scaler.pkl", "wb"))

print(f"✅ Crop model saved to {MODEL_DIR}/")

# Test crop prediction
test_sample = np.array([[90, 42, 43, 20.5, 80, 6.5, 200]])
test_scaled = crop_scaler.transform(test_sample)
crop_pred = crop_model.predict(test_scaled)[0]
crop_name = crop_label_encoder.inverse_transform([crop_pred])[0]
print(f"🧪 Test crop prediction: {crop_name}")

# ============================================
# 3. Train Yield Prediction Model
# ============================================

print("\n" + "="*60)
print("🌾 TRAINING YIELD PREDICTION MODEL")
print("="*60)

# Define states and districts
states = {
    'Punjab': ['Amritsar', 'Ludhiana', 'Jalandhar', 'Patiala', 'Bathinda', 'Hoshiarpur', 'Sangrur'],
    'Uttar Pradesh': ['Lucknow', 'Kanpur', 'Varanasi', 'Agra', 'Prayagraj', 'Meerut', 'Ghaziabad'],
    'Madhya Pradesh': ['Bhopal', 'Indore', 'Jabalpur', 'Gwalior', 'Ujjain', 'Sagar', 'Rewa'],
    'Maharashtra': ['Mumbai', 'Pune', 'Nagpur', 'Nashik', 'Aurangabad', 'Solapur', 'Kolhapur'],
    'Karnataka': ['Bengaluru', 'Mysuru', 'Hubli', 'Mangaluru', 'Belagavi', 'Davanagere', 'Gulbarga'],
    'Tamil Nadu': ['Chennai', 'Coimbatore', 'Madurai', 'Tiruchirappalli', 'Salem', 'Tirunelveli', 'Vellore'],
    'Gujarat': ['Ahmedabad', 'Surat', 'Vadodara', 'Rajkot', 'Bhavnagar', 'Jamnagar', 'Junagadh']
}

seasons = ['Kharif', 'Rabi', 'Zaid']
crops = ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Jute', 'Groundnut', 'Soybean']

# Crop yield multipliers
crop_multipliers = {
    'Rice': (2.5, 4.5),
    'Wheat': (2.0, 4.0),
    'Maize': (1.5, 3.5),
    'Cotton': (1.0, 2.5),
    'Sugarcane': (35.0, 45.0),
    'Jute': (1.5, 3.0),
    'Groundnut': (1.0, 2.0),
    'Soybean': (1.5, 3.0)
}

# Generate synthetic yield data
yield_data = []
n_yield_samples = 3000

for _ in range(n_yield_samples):
    state = np.random.choice(list(states.keys()))
    district = np.random.choice(states[state])
    season = np.random.choice(seasons)
    crop = np.random.choice(crops)
    area = np.random.uniform(0.5, 10.0)
    
    if season == 'Kharif':
        temp = np.random.uniform(25, 35)
        humidity = np.random.uniform(65, 90)
        rainfall = np.random.uniform(100, 250)
    elif season == 'Rabi':
        temp = np.random.uniform(15, 25)
        humidity = np.random.uniform(50, 75)
        rainfall = np.random.uniform(20, 100)
    else:
        temp = np.random.uniform(30, 40)
        humidity = np.random.uniform(40, 60)
        rainfall = np.random.uniform(10, 50)
    
    base_yield_min, base_yield_max = crop_multipliers.get(crop, (2.0, 4.0))
    base_yield = np.random.uniform(base_yield_min, base_yield_max)
    
    temp_factor = 1 - 0.02 * abs(temp - 25)
    rain_factor = 1 - 0.01 * abs(rainfall - 150) / 50
    humidity_factor = 1 - 0.01 * abs(humidity - 70) / 20
    area_factor = 1 - 0.01 * (area - 1) / 5
    
    noise = np.random.normal(0, 0.1)
    yield_value = base_yield * temp_factor * rain_factor * humidity_factor * area_factor + noise
    yield_value = max(0.1, yield_value)
    
    yield_data.append([state, district, season, crop, area, temp, humidity, rainfall, yield_value])

yield_df = pd.DataFrame(yield_data, columns=[
    'State', 'District', 'Season', 'Crop', 
    'Area_Hectares', 'Temperature', 'Humidity', 'Rainfall', 'Yield_tonnes_per_ha'
])

print(f"📊 Generated {len(yield_df)} yield samples")
print(f"📈 Yield range: {yield_df['Yield_tonnes_per_ha'].min():.2f} - {yield_df['Yield_tonnes_per_ha'].max():.2f} tonnes/ha")

# Encode categorical variables
yield_encoders = {}
categorical_cols = ['State', 'District', 'Season', 'Crop']

for col in categorical_cols:
    encoder = LabelEncoder()
    yield_df[col] = encoder.fit_transform(yield_df[col])
    yield_encoders[col] = encoder
    print(f"✅ Encoded {col}: {len(encoder.classes_)} classes")

# Features and target
yield_feature_cols = ['State', 'District', 'Season', 'Crop', 'Area_Hectares', 'Temperature', 'Humidity', 'Rainfall']
X_yield = yield_df[yield_feature_cols]
y_yield = yield_df['Yield_tonnes_per_ha']

# Scale features
yield_scaler = StandardScaler()
X_yield_scaled = yield_scaler.fit_transform(X_yield)

# Split data
X_yield_train, X_yield_test, y_yield_train, y_yield_test = train_test_split(
    X_yield_scaled, y_yield, test_size=0.2, random_state=42
)

print(f"📊 Training samples: {len(X_yield_train)}, Test samples: {len(X_yield_test)}")

# Train model
yield_model = RandomForestRegressor(
    n_estimators=150,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
yield_model.fit(X_yield_train, y_yield_train)

# Evaluate
yield_train_pred = yield_model.predict(X_yield_train)
yield_test_pred = yield_model.predict(X_yield_test)

yield_train_r2 = r2_score(y_yield_train, yield_train_pred)
yield_test_r2 = r2_score(y_yield_test, yield_test_pred)
yield_rmse = np.sqrt(mean_squared_error(y_yield_test, yield_test_pred))

print(f"\n📊 Yield Model Performance:")
print(f"   Training R²: {yield_train_r2:.4f}")
print(f"   Test R²: {yield_test_r2:.4f}")
print(f"   RMSE: {yield_rmse:.4f}")

# Save yield model to 'model' folder
pickle.dump(yield_model, open(f"{MODEL_DIR}/yield_model.pkl", "wb"))
pickle.dump(yield_encoders, open(f"{MODEL_DIR}/yield_label_encoders.pkl", "wb"))
pickle.dump(yield_scaler, open(f"{MODEL_DIR}/yield_scaler.pkl", "wb"))
pickle.dump(yield_feature_cols, open(f"{MODEL_DIR}/yield_feature_cols.pkl", "wb"))

print(f"✅ Yield model saved to {MODEL_DIR}/")

# Test yield prediction
test_data = pd.DataFrame({
    'State': ['Punjab'],
    'District': ['Amritsar'],
    'Season': ['Kharif'],
    'Crop': ['Rice'],
    'Area_Hectares': [2.5],
    'Temperature': [25.0],
    'Humidity': [70.0],
    'Rainfall': [150.0]
})

for col in ['State', 'District', 'Season', 'Crop']:
    test_data[col] = yield_encoders[col].transform(test_data[col])

test_scaled = yield_scaler.transform(test_data)
yield_pred = yield_model.predict(test_scaled)[0]
print(f"🧪 Test yield prediction: {yield_pred:.2f} tonnes/ha")

# ============================================
# 4. Prepare PIN Code Dataset
# ============================================

print("\n" + "="*60)
print("📌 PREPARING PIN CODE DATASET")
print("="*60)

try:
    # Try to read the dataset
    PINCODE_FILE = os.path.join(BASE_DIR, "India_pincodes.csv")
    LEGACY_PINCODE_FILE = os.path.join(BASE_DIR, "india_pincodes.csv")
    CLEAN_PINCODE_FILE = os.path.join(BASE_DIR, "clean_pincode.csv")

    if os.path.exists(PINCODE_FILE):
        pincode_df = pd.read_csv(PINCODE_FILE)
        print(f"✅ Loaded {len(pincode_df)} records from {os.path.basename(PINCODE_FILE)}")
    elif os.path.exists(LEGACY_PINCODE_FILE):
        pincode_df = pd.read_csv(LEGACY_PINCODE_FILE)
        print(f"✅ Loaded {len(pincode_df)} records from {os.path.basename(LEGACY_PINCODE_FILE)}")
    else:
        pincode_df = None

    if pincode_df is not None:
        # Clean the dataset
        pincode_df.columns = pincode_df.columns.str.strip()
        pincode_df = pincode_df.drop_duplicates()
        pincode_df = pincode_df.dropna()
        
        # Keep only relevant columns
        relevant_columns = ['Pincode', 'Name', 'Block', 'District', 'State', 'Division', 'Region', 'Circle', 'BranchType', 'DeliveryStatus']
        existing_columns = [col for col in relevant_columns if col in pincode_df.columns]
        pincode_df = pincode_df[existing_columns]
        
        # Save cleaned dataset
        pincode_df.to_csv(CLEAN_PINCODE_FILE, index=False)
        print(f"✅ Saved cleaned dataset to {os.path.basename(CLEAN_PINCODE_FILE)} with {len(pincode_df)} records")
        print(f"📊 Columns: {', '.join(pincode_df.columns)}")
        
    else:
        print("❌ india_pincodes.csv not found!")
        print("📥 Please download the dataset from Kaggle:")
        print("   https://www.kaggle.com/datasets/arunavakr/india-pincode-dataset")
        
        print("\n⚠️ Creating fallback PIN code dataset...")
        
        # Create fallback data with major cities
        fallback_data = {
            'Pincode': ['143001', '141001', '144001', '147001', '151001', '146001', '148001',
                       '226001', '208001', '221001', '282001', '211001', '250001', '201001',
                       '462001', '452001', '482001', '474001', '456001',
                       '400001', '411001', '440001', '422001', '431001',
                       '560001', '570001', '580001', '575001', '590001',
                       '600001', '641001', '625001', '620001', '636001',
                       '380001', '395001', '390001', '360001', '364001',
                       '110001', '302001', '342001', '313001',
                       '800001', '842001',
                       '700001', '713101',
                       '520001', '530001',
                       '500001'],
            'Name': ['Amritsar', 'Ludhiana', 'Jalandhar', 'Patiala', 'Bathinda', 'Hoshiarpur', 'Sangrur',
                    'Lucknow', 'Kanpur', 'Varanasi', 'Agra', 'Prayagraj', 'Meerut', 'Ghaziabad',
                    'Bhopal', 'Indore', 'Jabalpur', 'Gwalior', 'Ujjain',
                    'Mumbai', 'Pune', 'Nagpur', 'Nashik', 'Aurangabad',
                    'Bengaluru', 'Mysuru', 'Hubli', 'Mangaluru', 'Belagavi',
                    'Chennai', 'Coimbatore', 'Madurai', 'Tiruchirappalli', 'Salem',
                    'Ahmedabad', 'Surat', 'Vadodara', 'Rajkot', 'Bhavnagar',
                    'New Delhi', 'Jaipur', 'Jodhpur', 'Udaipur',
                    'Patna', 'Muzaffarpur',
                    'Kolkata', 'Bardhaman',
                    'Vijayawada', 'Visakhapatnam',
                    'Hyderabad'],
            'District': ['Amritsar', 'Ludhiana', 'Jalandhar', 'Patiala', 'Bathinda', 'Hoshiarpur', 'Sangrur',
                        'Lucknow', 'Kanpur', 'Varanasi', 'Agra', 'Prayagraj', 'Meerut', 'Ghaziabad',
                        'Bhopal', 'Indore', 'Jabalpur', 'Gwalior', 'Ujjain',
                        'Mumbai', 'Pune', 'Nagpur', 'Nashik', 'Aurangabad',
                        'Bengaluru', 'Mysuru', 'Hubli', 'Mangaluru', 'Belagavi',
                        'Chennai', 'Coimbatore', 'Madurai', 'Tiruchirappalli', 'Salem',
                        'Ahmedabad', 'Surat', 'Vadodara', 'Rajkot', 'Bhavnagar',
                        'New Delhi', 'Jaipur', 'Jodhpur', 'Udaipur',
                        'Patna', 'Muzaffarpur',
                        'Kolkata', 'Bardhaman',
                        'Vijayawada', 'Visakhapatnam',
                        'Hyderabad'],
            'State': ['Punjab']*7 + ['Uttar Pradesh']*7 + ['Madhya Pradesh']*5 + 
                    ['Maharashtra']*5 + ['Karnataka']*5 + ['Tamil Nadu']*5 + 
                    ['Gujarat']*5 + ['Delhi']*1 + ['Rajasthan']*3 + 
                    ['Bihar']*2 + ['West Bengal']*2 + ['Andhra Pradesh']*2 + ['Telangana']*1
        }
        
        fallback_df = pd.DataFrame(fallback_data)
        fallback_df.to_csv(CLEAN_PINCODE_FILE, index=False)
        print(f"✅ Created fallback dataset with {len(fallback_df)} records")
        print("📊 Sample data:")
        print(fallback_df.head())
        
except Exception as e:
    print(f"❌ Error processing PIN code data: {e}")
    print("⚠️ Continuing with fallback dataset...")

# ============================================
# 5. Verification
# ============================================

print("\n" + "="*60)
print("✅ TRAINING COMPLETE - VERIFYING FILES")
print("="*60)

model_files = [
    'crop_model.pkl',
    'label_encoders.pkl',
    'crop_feature_cols.pkl',
    'crop_scaler.pkl',
    'yield_model.pkl',
    'yield_label_encoders.pkl',
    'yield_scaler.pkl',
    'yield_feature_cols.pkl'
]

print(f"\n📁 Model Files in '{MODEL_DIR}/' folder:")
for file in model_files:
    path = os.path.join(MODEL_DIR, file)
    if os.path.exists(path):
        size = os.path.getsize(path) / 1024
        print(f"  ✅ {file} ({size:.2f} KB)")
    else:
        print(f"  ❌ {file} NOT FOUND")

# Check PIN code file
if os.path.exists(CLEAN_PINCODE_FILE):
    size = os.path.getsize(CLEAN_PINCODE_FILE) / 1024
    print(f"\n📁 {os.path.basename(CLEAN_PINCODE_FILE)} ({size:.2f} KB)")
    # Show sample
    sample_df = pd.read_csv(CLEAN_PINCODE_FILE)
    print(f"   Records: {len(sample_df)}")
    print(f"   Columns: {', '.join(sample_df.columns[:5])}...")
else:
    print("\n❌ clean_pincode.csv NOT FOUND")

print("\n" + "="*60)
print("🎉 TRAINING COMPLETE! All models are ready.")
print(f"📁 Models saved in '{MODEL_DIR}/' folder")
print("🚀 Run 'python app.py' to start the web application")
print("="*60)

# ============================================
# 6. Quick Test
# ============================================

print("\n🧪 QUICK TEST - Loading and testing all models...")

try:
    # Test crop model
    loaded_crop_model = pickle.load(open(f"{MODEL_DIR}/crop_model.pkl", "rb"))
    loaded_encoder = pickle.load(open(f"{MODEL_DIR}/label_encoders.pkl", "rb"))
    loaded_scaler = pickle.load(open(f"{MODEL_DIR}/crop_scaler.pkl", "rb"))
    
    test_sample = np.array([[90, 42, 43, 20.5, 80, 6.5, 200]])
    test_scaled = loaded_scaler.transform(test_sample)
    pred = loaded_crop_model.predict(test_scaled)[0]
    crop = loaded_encoder.inverse_transform([pred])[0]
    print(f"✅ Crop Model Test: {crop}")
    
    # Test yield model
    loaded_yield_model = pickle.load(open(f"{MODEL_DIR}/yield_model.pkl", "rb"))
    loaded_yield_scaler = pickle.load(open(f"{MODEL_DIR}/yield_scaler.pkl", "rb"))
    loaded_yield_encoders = pickle.load(open(f"{MODEL_DIR}/yield_label_encoders.pkl", "rb"))
    
    test_data = pd.DataFrame({
        'State': ['Punjab'],
        'District': ['Amritsar'],
        'Season': ['Kharif'],
        'Crop': ['Rice'],
        'Area_Hectares': [2.5],
        'Temperature': [25.0],
        'Humidity': [70.0],
        'Rainfall': [150.0]
    })
    
    for col in ['State', 'District', 'Season', 'Crop']:
        test_data[col] = loaded_yield_encoders[col].transform(test_data[col])
    
    test_scaled = loaded_yield_scaler.transform(test_data)
    yield_pred = loaded_yield_model.predict(test_scaled)[0]
    print(f"✅ Yield Model Test: {yield_pred:.2f} tonnes/ha")
    
    print("\n✅ All models verified successfully!")

except Exception as e:
    print(f"❌ Model verification failed: {e}")

print("\n" + "="*60)