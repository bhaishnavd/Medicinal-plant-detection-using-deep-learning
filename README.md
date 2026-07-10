# Medicinal-plant-detection-using-deep-learning
A Flask web app that identifies medicinal plants from uploaded images using a two-stage deep learning pipeline (MobileNetV2 relevance check + MobileNetV2-RNN 40-class classifier). Returns plant name, description, medicinal uses, and region info. Includes MySQL-backed user auth with hashed passwords

-->Medicinal Plant Identification System

A Flask-based web application that identifies medicinal plants from uploaded leaf/plant images using deep learning (MobileNetV2 + RNN), and returns the plant's name, description, medicinal uses, and region-wise availability. Includes a full user authentication system backed by MySQL.


📑 Table of Contents


Overview
Features
Tech Stack
System Architecture
Project Structure
Prerequisites
Installation
Database Setup
Model Setup
Running the Application
Application Routes
How Classification Works
Supported Plant Classes
Security Notes
Known Limitations
Contributing



🔍 Overview

This project lets users upload an image of a plant/leaf, and the system:


Verifies whether the image is actually relevant to the project (a plant/leaf) using a binary MobileNetV2 classifier.
If relevant, classifies it into one of 40 medicinal plant species using a MobileNetV2 + RNN hybrid model.
Displays the plant's name, description, common medicinal uses, and the Indian state(s) where it is commonly found.


The app also includes a registration/login system so that usage can be tied to authenticated users.


✨ Features


🔐 User registration and login with hashed passwords (werkzeug.security)
🖼️ Image upload with format validation (jpg, jpeg, png, jfif)
🧠 Two-stage ML pipeline: relevance check → species classification
📋 Rich metadata (description + medicinal uses) for each identified plant
🗺️ State/region mapping for identified plants (via statename module)
💾 MySQL-backed persistent user storage
🌐 Simple server-rendered UI using Flask templates



🛠️ Tech Stack

LayerTechnologyBackendFlask (Python)Machine LearningPyTorch, TorchVision (MobileNetV2, custom RNN)DatabaseMySQL (via mysql-connector-python)Image ProcessingPillow (PIL), torchvision transformsAuthWerkzeug security (PBKDF2-SHA256 hashing)FrontendHTML templates (Jinja2)


🏗️ System Architecture

User Upload (image)
        │
        ▼
 ┌─────────────────────┐
 │ Relevance Classifier │  (MobileNetV2, 2 classes: relevant / irrelevant)
 └─────────┬────────────┘
           │ relevant
           ▼
 ┌─────────────────────────────┐
 │ Species Classifier (40 cls) │  (MobileNetV2 feature extractor + RNN head)
 └─────────┬────────────────────┘
           │
           ▼
 Plant Name → Description + Uses (lookup) + State (via statename module)
           │
           ▼
     Rendered on upload.html


📁 Project Structure

├── app.py                        # Main Flask application (routes, model loading, inference)
├── statename.py                  # Maps predicted plant name to Indian state(s)
├── mobilenet_irrelevent.pt       # Trained weights: relevance classifier
├── best_model_rnn.pth            # Trained weights: 40-class species classifier
├── Medicinal plant dataset/      # Dataset root (used to derive class names via folder names)
│   ├── Aloevera/
│   ├── Neem/
│   └── ...
├── static/
│   └── uploaded_images/          # Stores user-uploaded images
├── templates/
│   ├── index.html
│   ├── about.html
│   ├── about2.html
│   ├── register.html
│   ├── login.html
│   ├── home.html
│   └── upload.html
└── README.md


✅ Prerequisites


Python 3.8+
MySQL Server (running locally, default port configured as 3307)
pip / virtualenv
(Optional but recommended) CUDA-capable GPU for faster inference



⚙️ Installation


Clone the repository


bash   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>


Create and activate a virtual environment


bash   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate


Install dependencies


bash   pip install flask mysql-connector-python torch torchvision pillow werkzeug


💡 Consider generating a requirements.txt with pip freeze > requirements.txt and committing it so others can run pip install -r requirements.txt.




🗄️ Database Setup


Start your MySQL server and ensure it is listening on the port used in app.py (default here is 3307).
Create the database and users table:


sql   CREATE DATABASE medical_plant;

   USE medical_plant;

   CREATE TABLE users (
       id INT AUTO_INCREMENT PRIMARY KEY,
       email VARCHAR(255) UNIQUE NOT NULL,
       password VARCHAR(255) NOT NULL,
       address VARCHAR(255),
       mobile_number VARCHAR(10)
   );


Update the connection credentials in app.py to match your local setup:


python   mydb = mysql.connector.connect(
       host="localhost",
       user="root",
       password="",
       port="3307",
       database="medical_plant"
   )


⚠️ It's strongly recommended to move these credentials to environment variables instead of hardcoding them (see Security Notes).




🧠 Model Setup

The app expects two pretrained model weight files in the project root:

FilePurposemobilenet_irrelevent.ptBinary relevance classifier (relevant/irrelevant)best_model_rnn.pth40-class medicinal plant species classifier

It also expects a Medicinal plant dataset/ directory containing one subfolder per class (folder names become class labels, sorted alphabetically). This directory is used only to derive class_names at startup — the actual images don't need to be present, but the folder structure must exist.

Medicinal plant dataset/
├── Aloevera/
├── Amla/
├── Amruta Balli/
├── ...
└── Wood sorrel/


📌 Place your trained .pt / .pth files in the project root, or update the paths in app.py accordingly.




▶️ Running the Application

bashpython app.py

By default, Flask will run in debug mode at:

http://127.0.0.1:5000/


🌐 Application Routes

RouteMethod(s)Description/GETLanding/home page/aboutGETAbout page/about2GETSecondary about page/registerGET, POSTUser registration/loginGET, POSTUser login/homeGETAuthenticated home page (requires login)/uploadGET, POSTUpload an image and get plant prediction/upload/<filename>GETServe an uploaded image file


🔬 How Classification Works


Upload validation — Only .jpg, .jpeg, .png, .jfif files are accepted; the file is saved to static/uploaded_images/.
Relevance check — The image is passed through MobileNetModel (a MobileNetV2 backbone fine-tuned for 2-class output) to determine if it is a relevant plant image.
Species classification — If relevant, the image is passed through MobileNetRNN:

MobileNetV2 extracts a 1280-dim feature vector (classifier head replaced with Identity).
The feature vector is fed into a single-layer RNN (RNNClassifier) followed by a fully connected layer and log_softmax to predict one of 40 classes.



Metadata lookup — The predicted class name is matched against a hardcoded dictionary of descriptions and medicinal uses.
State mapping — The statename.stateMyPoint() function returns the Indian state(s) associated with the plant.
Results are rendered on upload.html.



🌱 Supported Plant Classes

The model currently supports 40 classes, including:

Wood sorrel, Brahmi, Basale, Lemon grass, Lemon, Insulin, Amruta Balli, Betel, Castor, Ashoka, Aloevera, Tulasi, Henna, Curry Leaf, Arali, Hibiscus, Betel Nut, Neem, Jasmine, Nithyapushpa, Mint, Nooni, Pomegranate, Pepper, Geranium, Mango, Honge, Amla, Ekka, Raktachandini, Rose, Ashwagandha, Gauva, Ganike, Avocado, Sapota, Doddapatre, Nagadali, Pappaya, Bamboo.


🔒 Security Notes

This project is functional but has a few things worth hardening before any production deployment:


Hardcoded secret key — app.secret_key = "admin" should be replaced with a strong, randomly generated key stored in an environment variable.
Hardcoded DB credentials — Move host, user, password, port, and database into environment variables (e.g. using python-dotenv).
File upload validation — Currently validated by file extension only; consider also validating MIME type/content and sanitizing filenames to prevent path traversal or overwrite attacks.
SQL queries — Parameterized queries are already used (good practice, protects against SQL injection).
Debug mode — app.run(debug=True) should be disabled in production.



🚧 Known Limitations / TODO


The registration route inserts (email, hashed_password, address, mobile_number) but the SQL INSERT statement only lists 3 columns (email, password, mobile_number) — this mismatch should be fixed so address is stored correctly.
No requirements.txt is currently included — recommended to add one for reproducibility.
No automated tests currently included.
Consider adding pagination/history so users can view their past uploads.



🤝 Contributing


Fork the repository
Create a feature branch (git checkout -b feature/your-feature)
Commit your changes (git commit -m "Add your feature")
Push to the branch (git push origin feature/your-feature)
Open a Pull Request
