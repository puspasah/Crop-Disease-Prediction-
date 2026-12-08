import os
import sqlite3
from functools import lru_cache, wraps
from uuid import uuid4

import requests
import torch
from deep_translator import GoogleTranslator
from flask import Flask, jsonify, render_template, request, url_for, redirect, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image
from torchvision import models, transforms
from werkzeug.utils import secure_filename


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app = Flask(__name__, template_folder="templates", static_folder="static", static_url_path="/static")
app.secret_key = os.environ.get("SECRET_KEY", "crop-disease-local-development-key")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_CONTENT_LENGTH = 8 * 1024 * 1024
LOW_CONFIDENCE_THRESHOLD = 60
LANGUAGES = {
    "English": "en",
    "Kannada": "kn",
    "Telugu": "te",
    "Hindi": "hi",
    "Tamil": "ta",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Bengali": "bn",
    "Gujarati": "gu",
    "Punjabi": "pa",
    "Odia": "or",
    "Urdu": "ur",
}
UI_TEXT = {
    "app_title": "Plant Disease Detection",
    "hero_title": "Leaf diagnosis from a photo",
    "system_status": "AI system online",
    "capabilities_label": "App capabilities",
    "crop_categories": "38 crop categories",
    "ai_analysis": "AI-powered analysis",
    "local_support": "Local support",
    "subtitle": "Upload a clear plant leaf image to classify it across 38 crop disease and healthy categories.",
    "choose_image": "Choose leaf image",
    "add_file": "Add file",
    "file_types": "PNG, JPG, JPEG, or WEBP",
    "no_image_selected": "No image selected",
    "preview_alt": "Selected leaf preview",
    "uploaded_leaf_alt": "Uploaded plant leaf",
    "predict_button": "Predict Disease",
    "preferred_language": "Which language do you prefer?",
    "language_step_note": "Your diagnosis and recommendations will be shown only in this language.",
    "continue_to_prediction": "Show Result",
    "select_language": "Select language",
    "apply_language": "Apply",
    "translation_note": "Choose a language and apply it to translate the app.",
    "current_language": "Current",
    "prediction": "Prediction",
    "possible_prediction": "Possible prediction",
    "confidence": "Confidence",
    "low_confidence_warning": "Low confidence result. Upload a clearer close-up leaf photo before using this as the final diagnosis.",
    "top_matches": "Top possible matches",
    "treatment": "Treatment Recommendation",
    "tentative_treatment": "Tentative Treatment Recommendation",
    "low_confidence_treatment_note": "Because the model confidence is low, compare the top matches and confirm with an agriculture expert before applying chemical treatment.",
    "cause": "Cause",
    "symptoms": "Symptoms",
    "organic_treatment": "Organic treatment",
    "chemical_treatment": "Chemical treatment",
    "prevention": "Prevention tips",
    "recovery_time": "Expected recovery time",
    "nearby_help": "Nearby Agriculture Help",
    "nearby_title": "Find support around your location",
    "find_nearby": "Find nearby help",
    "nearby_status": "Allow location access to find fertilizer shops, agriculture offices, and helplines.",
    "fertilizer_shops": "Nearby fertilizer shops",
    "agriculture_offices": "Government agriculture offices",
    "helplines": "Agricultural helpline numbers",
    "map_links": "Map search links",
    "device": "Running on",
    "choose_leaf_error": "Please choose a leaf image.",
    "file_type_error": "Please upload a PNG, JPG, JPEG, or WEBP image.",
}
JS_TEXT = {
    "noImageSelected": "No image selected",
    "addressNotListed": "Address not listed",
    "phoneNotListed": "Phone not listed",
    "openInMaps": "Open in Maps",
    "searchFertilizerShops": "Search fertilizer shops",
    "searchAgricultureOffices": "Search agriculture offices",
    "searchKvk": "Search Krishi Vigyan Kendra",
    "openMapSearch": "Open map search",
    "searchingNearby": "Searching nearby agriculture support...",
    "unableNearby": "Unable to find nearby help.",
    "noFertilizerShops": "No fertilizer shops found from live search. Use the map search link.",
    "noAgricultureOffices": "No government agriculture offices found from live search. Use the map search link.",
    "nearbyLoaded": "Nearby agriculture support loaded.",
    "locationUnsupported": "Location is not supported in this browser.",
    "requestingLocation": "Requesting location permission...",
    "locationDenied": "Location permission was denied. Allow location access to find nearby help.",
}
OFFLINE_TRANSLATIONS = {
    "hi": {
        "Plant Disease Detection": "पौधा रोग पहचान",
        "Leaf diagnosis from a photo": "फोटो से पत्ती की जांच",
        "AI system online": "एआई सिस्टम ऑनलाइन है",
        "App capabilities": "ऐप की क्षमताएं",
        "38 crop categories": "38 फसल श्रेणियां",
        "AI-powered analysis": "एआई-संचालित विश्लेषण",
        "Local support": "स्थानीय सहायता",
        "Upload a clear plant leaf image to classify it across 38 crop disease and healthy categories.": "38 फसल रोग और स्वस्थ श्रेणियों में पहचान के लिए साफ पत्ती की फोटो अपलोड करें।",
        "Choose leaf image": "पत्ती की फोटो चुनें",
        "Add file": "फाइल जोड़ें",
        "PNG, JPG, JPEG, or WEBP": "PNG, JPG, JPEG, या WEBP",
        "No image selected": "कोई फोटो चुनी नहीं गई",
        "Predict Disease": "रोग पहचानें",
        "Select language": "भाषा चुनें",
        "Apply": "लागू करें",
        "Choose a language and apply it to translate the app.": "ऐप को अनुवाद करने के लिए भाषा चुनें और लागू करें।",
        "Current": "वर्तमान",
        "Prediction": "भविष्यवाणी",
        "Possible prediction": "संभावित भविष्यवाणी",
        "Confidence": "विश्वास",
        "Low confidence result. Upload a clearer close-up leaf photo before using this as the final diagnosis.": "कम विश्वास वाला परिणाम। अंतिम जांच मानने से पहले पत्ती की साफ नजदीकी फोटो अपलोड करें।",
        "Top possible matches": "शीर्ष संभावित मिलान",
        "Treatment Recommendation": "उपचार सुझाव",
        "Tentative Treatment Recommendation": "अस्थायी उपचार सुझाव",
        "Because the model confidence is low, compare the top matches and confirm with an agriculture expert before applying chemical treatment.": "मॉडल का विश्वास कम है, इसलिए रासायनिक उपचार से पहले शीर्ष मिलानों की तुलना करें और कृषि विशेषज्ञ से पुष्टि करें।",
        "Cause": "कारण",
        "Symptoms": "लक्षण",
        "Organic treatment": "जैविक उपचार",
        "Chemical treatment": "रासायनिक उपचार",
        "Prevention tips": "बचाव सुझाव",
        "Expected recovery time": "अनुमानित ठीक होने का समय",
        "Nearby Agriculture Help": "नजदीकी कृषि सहायता",
        "Find support around your location": "अपने स्थान के आसपास सहायता खोजें",
        "Find nearby help": "नजदीकी सहायता खोजें",
        "Allow location access to find fertilizer shops, agriculture offices, and helplines.": "उर्वरक दुकानें, कृषि कार्यालय और हेल्पलाइन खोजने के लिए लोकेशन अनुमति दें।",
        "Nearby fertilizer shops": "नजदीकी उर्वरक दुकानें",
        "Government agriculture offices": "सरकारी कृषि कार्यालय",
        "Agricultural helpline numbers": "कृषि हेल्पलाइन नंबर",
        "Map search links": "मैप खोज लिंक",
        "Running on": "चल रहा है",
        "Please choose a leaf image.": "कृपया पत्ती की फोटो चुनें।",
        "Please upload a PNG, JPG, JPEG, or WEBP image.": "कृपया PNG, JPG, JPEG, या WEBP फोटो अपलोड करें।",
        "Address not listed": "पता उपलब्ध नहीं",
        "Phone not listed": "फोन उपलब्ध नहीं",
        "Open in Maps": "मैप में खोलें",
        "Search fertilizer shops": "उर्वरक दुकानें खोजें",
        "Search agriculture offices": "कृषि कार्यालय खोजें",
        "Search Krishi Vigyan Kendra": "कृषि विज्ञान केंद्र खोजें",
        "Open map search": "मैप खोज खोलें",
        "Searching nearby agriculture support...": "नजदीकी कृषि सहायता खोजी जा रही है...",
        "Unable to find nearby help.": "नजदीकी सहायता नहीं मिल सकी।",
        "No fertilizer shops found from live search. Use the map search link.": "लाइव खोज में उर्वरक दुकान नहीं मिली। मैप खोज लिंक का उपयोग करें।",
        "No government agriculture offices found from live search. Use the map search link.": "लाइव खोज में सरकारी कृषि कार्यालय नहीं मिला। मैप खोज लिंक का उपयोग करें।",
        "Nearby agriculture support loaded.": "नजदीकी कृषि सहायता लोड हो गई।",
        "Location is not supported in this browser.": "इस ब्राउजर में लोकेशन समर्थित नहीं है।",
        "Requesting location permission...": "लोकेशन अनुमति मांगी जा रही है...",
        "Location permission was denied. Allow location access to find nearby help.": "लोकेशन अनुमति अस्वीकार हुई। नजदीकी सहायता के लिए लोकेशन अनुमति दें।",
        "Live nearby search is unavailable right now. Use the map search links below.": "लाइव नजदीकी खोज अभी उपलब्ध नहीं है। नीचे दिए गए मैप लिंक का उपयोग करें।",
        "Location is required to find nearby agriculture help.": "नजदीकी कृषि सहायता खोजने के लिए लोकेशन जरूरी है।",
        "Invalid location coordinates.": "गलत लोकेशन निर्देशांक।",
    }
}
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
NEARBY_RADIUS_METERS = 12000
AGRICULTURE_HELPLINES = [
    {
        "name": "Kisan Call Centre",
        "phone": "1800-180-1551",
        "description": "National farmer helpline for crop, soil, pest, and agriculture advisory support.",
    },
    {
        "name": "PM-Kisan Helpline",
        "phone": "155261 / 011-24300606",
        "description": "Support line for PM-Kisan and farmer assistance queries.",
    },
    {
        "name": "Local Krishi Vigyan Kendra",
        "phone": "Search nearby KVK",
        "description": "District-level agriculture experts for crop disease, fertilizer, and field advice.",
    },
]
HEALTHY_GUIDE = {
    "cause": "No visible disease pattern was detected by the model.",
    "symptoms": "Leaf appears generally normal, with no strong disease marks in the uploaded image.",
    "organic_treatment": "No treatment is needed. Continue balanced watering, compost, and regular inspection.",
    "chemical_treatment": "No chemical treatment is recommended for a healthy plant.",
    "prevention": "Keep leaves dry when possible, remove weeds, avoid overcrowding, and inspect plants weekly.",
    "recovery_time": "Already healthy; continue monitoring during the growing season.",
}
TREATMENT_GUIDES = {
    "apple scab": {
        "cause": "A fungal infection favored by cool, wet weather and infected fallen leaves.",
        "symptoms": "Olive-brown leaf spots, distorted leaves, dark fruit marks, and early leaf drop.",
        "organic_treatment": "Remove infected leaves, prune for airflow, and use neem oil or sulfur-based organic sprays.",
        "chemical_treatment": "Use a labeled apple fungicide such as captan or myclobutanil as directed.",
        "prevention": "Clean fallen leaves, avoid overhead irrigation, prune dense branches, and use resistant varieties.",
        "recovery_time": "New growth can improve in 2 to 4 weeks; damaged leaves will not fully repair.",
    },
    "black rot": {
        "cause": "A fungal disease that survives in infected plant debris and spreads during warm, humid weather.",
        "symptoms": "Dark circular spots, yellowing tissue, fruit rot, and shriveled infected parts.",
        "organic_treatment": "Remove infected plant parts, destroy fallen debris, and spray neem oil or copper where suitable.",
        "chemical_treatment": "Apply a crop-labeled fungicide such as mancozeb or captan according to the label.",
        "prevention": "Sanitize tools, prune for airflow, remove mummified fruit, and avoid wetting leaves.",
        "recovery_time": "Disease spread may slow within 1 to 3 weeks; badly infected tissue will not recover.",
    },
    "cedar apple rust": {
        "cause": "A fungal rust disease that moves between juniper/cedar and apple trees.",
        "symptoms": "Orange-yellow leaf spots, rust-colored spores, and premature leaf drop.",
        "organic_treatment": "Remove nearby cedar galls if possible and apply sulfur or copper sprays early in the season.",
        "chemical_treatment": "Use a labeled rust fungicide such as myclobutanil when infection risk is high.",
        "prevention": "Plant resistant apple varieties and keep susceptible cedar hosts away from orchards.",
        "recovery_time": "New leaves may stay clean after 2 to 4 weeks of protection; spotted leaves remain marked.",
    },
    "powdery mildew": {
        "cause": "A fungal disease encouraged by humid conditions, shade, and poor airflow.",
        "symptoms": "White powdery patches, curled leaves, yellowing, and reduced growth.",
        "organic_treatment": "Prune crowded growth and use neem oil, potassium bicarbonate, or sulfur sprays.",
        "chemical_treatment": "Apply a labeled mildew fungicide such as sulfur or myclobutanil as directed.",
        "prevention": "Improve sunlight and airflow, avoid excess nitrogen, and water at soil level.",
        "recovery_time": "Light infections often improve in 1 to 2 weeks; damaged leaves may remain scarred.",
    },
    "cercospora leaf spot gray leaf spot": {
        "cause": "A fungal leaf spot disease promoted by warm, humid weather and infected crop residue.",
        "symptoms": "Gray to tan rectangular leaf lesions, yellowing, and reduced photosynthesis.",
        "organic_treatment": "Remove infected residue, rotate crops, and use compost tea or approved biological sprays.",
        "chemical_treatment": "Use a labeled corn fungicide such as a strobilurin or triazole product if severity is high.",
        "prevention": "Rotate crops, choose resistant hybrids, manage residue, and avoid dense planting.",
        "recovery_time": "Spread can slow within 1 to 3 weeks; damaged leaf area will not turn green again.",
    },
    "common rust": {
        "cause": "Rust fungus spores spread by wind, especially in humid conditions.",
        "symptoms": "Small reddish-brown pustules on leaves and yellowing around infected areas.",
        "organic_treatment": "Remove heavily infected leaves and improve airflow; use sulfur where labeled.",
        "chemical_treatment": "Apply a crop-labeled rust fungicide if infection appears early or spreads quickly.",
        "prevention": "Use resistant varieties, avoid overhead watering, and remove volunteer host plants.",
        "recovery_time": "New growth can look better in 1 to 3 weeks after spread is controlled.",
    },
    "northern leaf blight": {
        "cause": "A fungal disease surviving in corn residue and spreading in wet, moderate weather.",
        "symptoms": "Long gray-green or tan cigar-shaped lesions on corn leaves.",
        "organic_treatment": "Remove residue after harvest, rotate crops, and improve plant spacing.",
        "chemical_treatment": "Use a labeled corn fungicide if lesions appear before or during tasseling.",
        "prevention": "Plant resistant hybrids, rotate away from corn, and manage crop debris.",
        "recovery_time": "Disease progress can slow within 1 to 3 weeks; existing lesions remain.",
    },
    "esca (black measles)": {
        "cause": "A complex grapevine trunk disease caused by wood-infecting fungi.",
        "symptoms": "Tiger-striped leaves, dark berry spotting, weak shoots, and vine decline.",
        "organic_treatment": "Prune infected wood during dry weather and remove severely affected vines.",
        "chemical_treatment": "There is no reliable curative spray; consult local extension guidance for trunk protection.",
        "prevention": "Protect pruning wounds, sanitize tools, avoid vine stress, and remove infected wood.",
        "recovery_time": "Recovery is slow; vines may need a full season or replacement if trunk damage is severe.",
    },
    "leaf blight (isariopsis leaf spot)": {
        "cause": "A fungal grape leaf disease favored by humidity and poor canopy airflow.",
        "symptoms": "Brown angular spots, leaf drying, and premature defoliation.",
        "organic_treatment": "Remove infected leaves and use copper or sulfur sprays where labeled.",
        "chemical_treatment": "Apply a labeled grape fungicide such as mancozeb or copper-based products as directed.",
        "prevention": "Prune for airflow, remove leaf litter, and avoid overhead irrigation.",
        "recovery_time": "Spread may reduce in 1 to 3 weeks; damaged leaves will remain damaged.",
    },
    "haunglongbing (citrus greening)": {
        "cause": "A bacterial disease spread mainly by citrus psyllids.",
        "symptoms": "Blotchy yellow leaves, small bitter fruit, twig dieback, and overall tree decline.",
        "organic_treatment": "Remove infected trees when confirmed and manage psyllids with horticultural oils.",
        "chemical_treatment": "Use locally approved psyllid control products; there is no cure for infected trees.",
        "prevention": "Use certified disease-free plants, monitor psyllids, and remove confirmed infected trees.",
        "recovery_time": "No true recovery; management focuses on slowing spread and protecting nearby citrus.",
    },
    "bacterial spot": {
        "cause": "Bacteria spread by splashing water, contaminated seed, tools, and warm wet conditions.",
        "symptoms": "Small water-soaked spots, dark lesions, yellow halos, leaf drop, and fruit spotting.",
        "organic_treatment": "Remove infected leaves, avoid overhead watering, and apply copper-based organic sprays where allowed.",
        "chemical_treatment": "Use labeled copper or copper plus mancozeb products; follow resistance guidance.",
        "prevention": "Use clean seed or transplants, rotate crops, sanitize tools, and keep foliage dry.",
        "recovery_time": "Spread can slow in 1 to 2 weeks; infected spots will not disappear.",
    },
    "early blight": {
        "cause": "A fungal disease that survives in soil and plant debris, common in warm humid weather.",
        "symptoms": "Brown target-like spots, yellowing lower leaves, and early defoliation.",
        "organic_treatment": "Remove lower infected leaves, mulch soil, rotate crops, and use copper or neem sprays.",
        "chemical_treatment": "Apply labeled fungicides such as chlorothalonil or mancozeb as directed.",
        "prevention": "Rotate crops, avoid wet leaves, stake plants, mulch, and remove old plant debris.",
        "recovery_time": "New growth may improve in 1 to 3 weeks if spread is controlled.",
    },
    "late blight": {
        "cause": "A serious water mold disease that spreads quickly in cool, wet weather.",
        "symptoms": "Water-soaked dark lesions, white fuzzy growth under leaves, stem rot, and rapid collapse.",
        "organic_treatment": "Remove infected plants immediately and use copper sprays preventively where labeled.",
        "chemical_treatment": "Use labeled late-blight fungicides promptly; severe infections may require plant removal.",
        "prevention": "Use certified seed/transplants, increase spacing, avoid overhead watering, and destroy infected debris.",
        "recovery_time": "Mild cases may stabilize in 1 to 2 weeks; severe cases often do not recover.",
    },
    "leaf mold": {
        "cause": "A fungal disease favored by high humidity and poor airflow, especially in greenhouses.",
        "symptoms": "Yellow upper leaf patches with olive-gray mold on leaf undersides.",
        "organic_treatment": "Improve ventilation, remove infected leaves, and use copper or biological fungicides.",
        "chemical_treatment": "Use a labeled tomato fungicide if humidity control and sanitation are not enough.",
        "prevention": "Reduce humidity, space plants, water at soil level, and choose resistant varieties.",
        "recovery_time": "New leaves may improve within 1 to 2 weeks after humidity is reduced.",
    },
    "septoria leaf spot": {
        "cause": "A fungal disease spread by splashing water from infected debris and soil.",
        "symptoms": "Many small circular spots with pale centers, yellowing, and lower-leaf drop.",
        "organic_treatment": "Remove spotted leaves, mulch soil, and apply copper-based organic sprays.",
        "chemical_treatment": "Use labeled fungicides such as chlorothalonil or mancozeb if disease is spreading.",
        "prevention": "Rotate crops, mulch, stake plants, avoid overhead watering, and remove debris.",
        "recovery_time": "Spread may slow in 1 to 3 weeks; spotted leaves remain marked.",
    },
    "spider mites two-spotted spider mite": {
        "cause": "Tiny sap-feeding mites that multiply during hot, dry conditions.",
        "symptoms": "Fine stippling, yellowing leaves, webbing, and weak plant growth.",
        "organic_treatment": "Spray leaves with water, release beneficial mites, and use insecticidal soap or neem oil.",
        "chemical_treatment": "Use a labeled miticide only when infestation is heavy; rotate modes of action.",
        "prevention": "Avoid drought stress, rinse dusty leaves, inspect leaf undersides, and encourage beneficial insects.",
        "recovery_time": "Light damage may improve in 1 to 2 weeks; badly bronzed leaves may drop.",
    },
    "target spot": {
        "cause": "A fungal disease favored by warm, humid conditions and dense foliage.",
        "symptoms": "Brown target-like spots, yellowing, leaf drop, and fruit lesions.",
        "organic_treatment": "Remove infected leaves, prune for airflow, and use copper or biological fungicides.",
        "chemical_treatment": "Use a labeled tomato fungicide such as chlorothalonil or mancozeb as directed.",
        "prevention": "Increase spacing, avoid overhead irrigation, rotate crops, and remove plant debris.",
        "recovery_time": "Disease spread can slow within 1 to 3 weeks; damaged leaves will not heal.",
    },
    "tomato yellow leaf curl virus": {
        "cause": "A virus spread mainly by whiteflies.",
        "symptoms": "Yellow curled leaves, stunted growth, flower drop, and poor fruit set.",
        "organic_treatment": "Remove infected plants and manage whiteflies with sticky traps, neem oil, or insecticidal soap.",
        "chemical_treatment": "Use locally labeled whitefly controls; chemical sprays do not cure infected plants.",
        "prevention": "Use resistant varieties, control whiteflies early, remove weeds, and protect young plants with netting.",
        "recovery_time": "Infected plants usually do not fully recover; remove severe cases to prevent spread.",
    },
    "tomato mosaic virus": {
        "cause": "A highly persistent virus spread by contact, infected seed, tools, and hands.",
        "symptoms": "Mottled leaves, curling, stunting, uneven ripening, and reduced yield.",
        "organic_treatment": "Remove infected plants and sanitize tools, hands, stakes, and trays.",
        "chemical_treatment": "No chemical treatment cures viral infection.",
        "prevention": "Use virus-free seed, avoid tobacco contamination, disinfect tools, and plant resistant varieties.",
        "recovery_time": "No true recovery; prevention and removal are the best controls.",
    },
    "leaf scorch": {
        "cause": "Usually caused by fungal infection or plant stress that damages leaf edges.",
        "symptoms": "Brown scorched leaf margins, purple-red spots, drying leaves, and weaker growth.",
        "organic_treatment": "Remove infected foliage, improve spacing, mulch, and use compost-based soil care.",
        "chemical_treatment": "Use a labeled strawberry fungicide if a fungal leaf disease is confirmed.",
        "prevention": "Avoid overhead watering, keep beds clean, rotate plantings, and use healthy runners.",
        "recovery_time": "New growth can improve in 2 to 4 weeks after stress or disease is controlled.",
    },
}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# ==============================
# PREDICTION HISTORY DATABASE
# ==============================

DATABASE_FOLDER = os.path.join(BASE_DIR, "database")
DB_PATH = os.path.join(DATABASE_FOLDER, "history.db")

os.makedirs(DATABASE_FOLDER, exist_ok=True)

# ==============================
# USER REGISTRATION DATABASE
# ==============================
def create_users_table():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()
def create_history_table():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_filename TEXT NOT NULL,
            disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("PRAGMA table_info(prediction_history)")
    columns = [column[1] for column in cursor.fetchall()]

    if "user_id" not in columns:
        cursor.execute("""
            ALTER TABLE prediction_history
            ADD COLUMN user_id INTEGER
        """)
    conn.commit()
    conn.close()


def save_prediction(image_filename, disease, confidence, user_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO prediction_history
        (image_filename, disease, confidence, user_id)
        VALUES (?, ?, ?,?)
    """, (image_filename, disease, confidence, user_id))

    conn.commit()
    conn.close()


def get_prediction_history(user_id):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM prediction_history
        WHERE user_id = ?
        ORDER BY id DESC
    """, (user_id,))

    history = cursor.fetchall()
    conn.close()

    return history

# ==============================
# LOGIN REQUIRED DECORATOR
# ==============================

def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):

        if "user_id" not in session:
            flash("Please login to access this page.")
            return redirect(url_for("login"))

        return view(*args, **kwargs)

    return wrapped_view

create_history_table()
create_users_table()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the trained MobileNetV2 model created by model/train_model.py
MODEL_PATH = os.path.join(BASE_DIR, "model", "crop_disease_model.pth")
model = None
class_names = []

if os.path.isfile(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint["class_names"]

    model = models.mobilenet_v2(weights=None)
    model = model.to(device)
    input_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(input_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    print(f"MobileNetV2 model loaded successfully ({len(class_names)} classes).")
else:
    print(f"Model file not found: {MODEL_PATH}")

# Keep preprocessing identical to the training script (160 x 160 RGB images).
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def clean_label(label):
    return label.replace("___", " - ").replace("__", " - ").replace("_", " ")


def get_selected_language():
    selected_language = request.values.get("language", "en")

    if selected_language not in LANGUAGES.values():
        selected_language = "en"

    return selected_language


def language_name(language_code):
    for name, code in LANGUAGES.items():
        if code == language_code:
            return name

    return "English"


@lru_cache(maxsize=4096)
def translate_single(text, language_code):
    """Translate every displayed string through Deep Translator and cache it."""
    if language_code == "en" or not text:
        return text

    offline_text = OFFLINE_TRANSLATIONS.get(language_code, {}).get(text)
    if offline_text:
        return offline_text

    try:
        translated_text = GoogleTranslator(source="en", target=language_code).translate(text)
        return translated_text or text
    except Exception:
        return text


def translate_dict(data, language_code):
    if language_code == "en":
        return data

    return {
        key: translate_single(value, language_code) if isinstance(value, str) else value
        for key, value in data.items()
    }


def translate_prediction_list(predictions, language_code):
    if language_code == "en" or not predictions:
        return predictions

    return [
        {
            **prediction,
            "label": translate_single(prediction["label"], language_code),
        }
        for prediction in predictions
    ]


def get_treatment_recommendation(prediction):
    disease_name = prediction.split(" - ", 1)[-1]
    lookup_name = disease_name.lower()

    if "healthy" in lookup_name:
        guide = HEALTHY_GUIDE
    else:
        guide = None
        for disease_key, disease_guide in TREATMENT_GUIDES.items():
            if disease_key in lookup_name:
                guide = disease_guide
                break

        if guide is None:
            guide = {
                "cause": "This condition is commonly linked to plant pathogens, plant stress, or unfavorable growing conditions.",
                "symptoms": "Look for spots, yellowing, curling, wilting, mold, or unusual marks on leaves and fruit.",
                "organic_treatment": "Remove affected leaves, improve airflow, avoid overhead watering, and use neem or copper sprays where suitable.",
                "chemical_treatment": "Use a locally approved pesticide or fungicide labeled for the crop and disease.",
                "prevention": "Use clean planting material, rotate crops, sanitize tools, and monitor plants regularly.",
                "recovery_time": "Mild cases may improve in 1 to 3 weeks; severe infections can take longer or need plant removal.",
            }

    return {
        "disease_name": prediction,
        "cause": guide["cause"],
        "symptoms": guide["symptoms"],
        "organic_treatment": guide["organic_treatment"],
        "chemical_treatment": guide["chemical_treatment"],
        "prevention": guide["prevention"],
        "recovery_time": guide["recovery_time"],
    }


def build_maps_url(latitude, longitude, query):
    return (
        "https://www.google.com/maps/search/"
        f"{query}/@{latitude},{longitude},13z"
    )


def format_place(element, category):
    tags = element.get("tags", {})
    latitude = element.get("lat") or element.get("center", {}).get("lat")
    longitude = element.get("lon") or element.get("center", {}).get("lon")
    name = tags.get("name") or category
    address_parts = [
        tags.get("addr:housenumber"),
        tags.get("addr:street"),
        tags.get("addr:city"),
        tags.get("addr:district"),
    ]
    address = ", ".join(part for part in address_parts if part)

    place = {
        "name": name,
        "category": category,
        "address": address or "Address not listed",
        "phone": tags.get("phone") or tags.get("contact:phone") or "Phone not listed",
        "maps_url": build_maps_url(latitude, longitude, name) if latitude and longitude else "",
    }

    return place


def find_nearby_agriculture_help(latitude, longitude):
    query = f"""
    [out:json][timeout:25];
    (
      node(around:{NEARBY_RADIUS_METERS},{latitude},{longitude})["shop"~"fertilizer|garden_centre|agrarian|farm|seeds",i];
      way(around:{NEARBY_RADIUS_METERS},{latitude},{longitude})["shop"~"fertilizer|garden_centre|agrarian|farm|seeds",i];
      node(around:{NEARBY_RADIUS_METERS},{latitude},{longitude})["name"~"fertilizer|fertiliser|seed|agri|krishi",i];
      way(around:{NEARBY_RADIUS_METERS},{latitude},{longitude})["name"~"fertilizer|fertiliser|seed|agri|krishi",i];
      node(around:{NEARBY_RADIUS_METERS},{latitude},{longitude})["office"="government"]["name"~"agriculture|horticulture|krishi|farm",i];
      way(around:{NEARBY_RADIUS_METERS},{latitude},{longitude})["office"="government"]["name"~"agriculture|horticulture|krishi|farm",i];
    );
    out center 20;
    """

    # Try the configured server first, then a backup server
    overpass_servers = [
        OVERPASS_URL,
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass-api.de/api/interpreter",
    ]

    elements = []
    last_error = None

    for server_url in dict.fromkeys(overpass_servers):
        try:
            response = requests.get(
                server_url,
                params={"data": query},
                timeout=(8, 35)
            )
            response.raise_for_status()

            result = response.json()
            elements = result.get("elements", [])
            break

        except (requests.RequestException, ValueError) as error:
            last_error = error
            continue

    else:
        raise requests.RequestException(
            f"All nearby-search servers failed: {last_error}"
        )

    fertilizer_shops = []
    agriculture_offices = []
    seen = set()

    for element in elements:
        tags = element.get("tags", {})
        name = tags.get("name", "").strip()

        # Ways may have their coordinates under "center"
        coordinates = element.get("center", element)
        lat = coordinates.get("lat")
        lon = coordinates.get("lon")

        key = (name.lower(), lat, lon)

        if not name or key in seen:
            continue

        seen.add(key)

        search_text = " ".join([
            name,
            tags.get("shop", ""),
            tags.get("office", ""),
            tags.get("amenity", ""),
        ]).lower()

        if any(word in search_text for word in [
            "agriculture", "horticulture", "krishi", "government"
        ]):
            agriculture_offices.append(
                format_place(element, "Government agriculture office")
            )

        elif any(word in search_text for word in [
            "fertilizer", "fertiliser", "seed", "agri", "garden", "farm"
        ]):
            fertilizer_shops.append(
                format_place(element, "Fertilizer or agriculture shop")
            )

    return fertilizer_shops[:6], agriculture_offices[:6]


def translate_helplines(helplines, language_code):
    if language_code == "en":
        return helplines

    translated_helplines = []

    for helpline in helplines:
        translated_helplines.append(
            {
                "name": translate_single(helpline["name"], language_code),
                "phone": helpline["phone"],
                "description": translate_single(helpline["description"], language_code),
            }
        )

    return translated_helplines


def build_nearby_help(latitude, longitude, language_code="en"):
    fallback_links = {
        "fertilizer_shops": build_maps_url(
            latitude, longitude, "fertilizer shops near me"
        ),
        "agriculture_offices": build_maps_url(
            latitude, longitude, "government agriculture office near me"
        ),
        "kvk": build_maps_url(
            latitude, longitude, "Krishi Vigyan Kendra near me"
        ),
    }

    try:
        fertilizer_shops, agriculture_offices = (
            find_nearby_agriculture_help(latitude, longitude)
        )
        error = None

    except requests.RequestException as exc:
        print("NEARBY SEARCH ERROR:", repr(exc))

        fertilizer_shops = []
        agriculture_offices = []

        error = translate_single(
            "Live nearby search is unavailable right now. Use the map search links below.",
            language_code,
        )

    return {
        "fertilizer_shops": fertilizer_shops,
        "agriculture_offices": agriculture_offices,
        "helplines": translate_helplines(
            AGRICULTURE_HELPLINES, language_code
        ),
        "fallback_links": fallback_links,
        "error": error,
    }



def predict_image(image_path):
    if model is None:
        raise RuntimeError(
            "MobileNetV2 model file is missing. "
            "Check model/crop_disease_model.pth"
        )

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, pred = torch.max(probabilities, 0)
        top_confidences, top_indices = torch.topk(
            probabilities, k=min(3, len(class_names))
        )

    top_predictions = [
        {
            "label": clean_label(class_names[index.item()]),
            "confidence": top_confidence.item() * 100,
        }
        for top_confidence, index in zip(top_confidences, top_indices)
    ]

    return (
        clean_label(class_names[pred.item()]),
        confidence.item() * 100,
        top_predictions
    )

@app.route("/nearby-help", methods=["POST"])
def nearby_help():
    data = request.get_json(silent=True) or {}
    language_code = data.get("language", "en")

    if language_code not in LANGUAGES.values():
        language_code = "en"

    try:
        latitude = float(data.get("latitude"))
        longitude = float(data.get("longitude"))
    except (TypeError, ValueError):
        return jsonify({"error": translate_single("Location is required to find nearby agriculture help.", language_code)}), 400

    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return jsonify({"error": translate_single("Invalid location coordinates.", language_code)}), 400

    return jsonify(build_nearby_help(latitude, longitude, language_code))


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    prediction = None
    confidence = None
    top_predictions = None
    is_low_confidence = False
    image_url = None
    recommendation = None
    error = None
    selected_language = get_selected_language()
    text = translate_dict(UI_TEXT, selected_language)
    js_text = translate_dict(JS_TEXT, selected_language)

    

    if request.method == "POST":
        file = request.files.get("file")

        if not file or file.filename == "":
            error = text["choose_leaf_error"]

        elif not allowed_file(file.filename):
            error = text["file_type_error"]

        else:
            try:
                # Check image size (maximum 8 MB)
                file.stream.seek(0, os.SEEK_END)
                file_size = file.stream.tell()
                file.stream.seek(0)

                if file_size == 0:
                    error = "The selected image is empty."

                elif file_size > 8 * 1024 * 1024:
                    error = "Image size must not exceed 8 MB."

                else:
                    # Verify image
                    image = Image.open(file.stream)
                    image.verify()
                    file.stream.seek(0)

                    # Generate unique filename
                    original_name = secure_filename(file.filename)
                    extension = original_name.rsplit(".", 1)[1].lower()

                    filename = f"{uuid4().hex}.{extension}"
                    image_path = os.path.join(
                        app.config["UPLOAD_FOLDER"],
                        filename
                    )

                    file.save(image_path)

                    try:
                        # Predict disease
                        prediction, confidence, top_predictions = predict_image(
                            image_path
                        )

                        if prediction is not None:
                            # Save user prediction history
                            save_prediction(
                                filename,
                                prediction,
                                confidence,
                                session["user_id"]
                            )

                            is_low_confidence = (
                                confidence < LOW_CONFIDENCE_THRESHOLD
                            )

                            recommendation = get_treatment_recommendation(
                                prediction
                            )

                            prediction = translate_single(
                                prediction, selected_language
                            )

                            top_predictions = translate_prediction_list(
                                top_predictions, selected_language
                            )

                            recommendation = translate_dict(
                                recommendation, selected_language
                            )

                            image_url = url_for(
                                "static",
                                filename=f"uploads/{filename}"
                            )

                    except Exception:
                        if os.path.exists(image_path):
                            os.remove(image_path)

                        error = "Prediction failed. Please try another clear leaf image."
                        prediction = None
                        confidence = None
                        top_predictions = None
                        recommendation = None
                        image_url = None

            except (OSError, ValueError):
                error = "Invalid or corrupted image. Please upload a valid leaf image."

            except Exception:
                error = "Unable to process the image. Please try again."

    # This return must be outside the POST condition
    return render_template(
        "index.html",
        text=text,
        js_text=js_text,
        languages=LANGUAGES,
        selected_language=selected_language,
        selected_language_name=language_name(selected_language),
        prediction=prediction,
        confidence=confidence,
        top_predictions=top_predictions,
        is_low_confidence=is_low_confidence,
        low_confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
        image_url=image_url,
        recommendation=recommendation,
        error=error,
        device=device,
    )

# ==============================
# REGISTRATION PAGE
# ==============================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:
            flash("Please fill all required fields.")
            return redirect(url_for("register"))

        if password != confirm_password:
            flash("Passwords do not match.")
            return redirect(url_for("register"))

        if len(password) < 8:
            flash("Password must contain at least 8 characters.")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
            """, (name, email, hashed_password))

            conn.commit()
            conn.close()

            flash("Registration successful! Please login.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("This email is already registered.")
            return redirect(url_for("register"))

    return render_template("register.html")


# ==============================
# LOGIN PAGE
# ==============================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        )

        user = cursor.fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):

            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]

            return redirect(url_for("dashboard"))

        flash("Invalid email or password.")

    return render_template("login.html")


# ==============================
# LOGOUT
# ==============================

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.")

    return redirect(url_for("login"))
# ==============================
# DASHBOARD PAGE
# ==============================

@app.route("/dashboard")
@login_required
def dashboard():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Total predictions
    cursor.execute("""
        SELECT COUNT(*) FROM prediction_history
        WHERE user_id = ?
    """, (session["user_id"],))
    total_predictions = cursor.fetchone()[0]

    # Healthy predictions
    cursor.execute("""
        SELECT COUNT(*) FROM prediction_history
        WHERE user_id = ?
        AND LOWER(disease) LIKE '%healthy%'
    """, (session["user_id"],))
    healthy_predictions = cursor.fetchone()[0]

    # Diseased predictions
    diseased_predictions = total_predictions - healthy_predictions

    # Recent 5 predictions
    cursor.execute("""
        SELECT * FROM prediction_history
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 5
    """, (session["user_id"],))
    recent_predictions = cursor.fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        total_predictions=total_predictions,
        healthy_predictions=healthy_predictions,
        diseased_predictions=diseased_predictions,
        recent_predictions=recent_predictions
    )

@app.route("/history")
@login_required
def history():
    records = get_prediction_history(session["user_id"])

    return render_template(
        "history.html",
        records=records,
        history=records
    )

print(app.url_map)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
