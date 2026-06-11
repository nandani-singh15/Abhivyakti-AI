# Abhivyakti AI - Sign Language Recognition System

## Overview

Abhivyakti AI is a real-time Sign Language Recognition System that uses computer vision and machine learning to recognize hand gestures and convert them into meaningful text. The system leverages MediaPipe for hand landmark detection and a Random Forest Classifier for gesture classification.

## Features

* Real-time hand gesture detection
* Recognition of single-hand and two-hand signs
* Machine learning-based gesture classification
* Web-based user interface
* Custom dataset creation and training pipeline

## Dataset

A custom dataset containing **21,404 samples** was created using MediaPipe Hands. For each captured frame, MediaPipe detected **21 hand landmarks per hand**, and the normalized landmark coordinates were stored in a CSV file.

To maintain a consistent feature structure, landmark values for a missing hand were filled with zeros when only one hand was present. The dataset was used to train and evaluate the gesture recognition model.

## Technologies Used

* Python
* MediaPipe
* OpenCV
* NumPy
* Pandas
* Scikit-learn
* HTML/CSS
* Flask

## Project Structure

```text
ABHIVYAKTI/
│
├── app.py
├── train.py
├── detect.py
├── collect.py
├── dataset.csv
├── model.pkl
├── static/
├── templates/
├── README.md
└── requirements.txt
```

## Model

The gesture recognition model was trained using a Random Forest Classifier on the custom hand landmark dataset. The trained model is stored as `model.pkl`.

## Installation

1. Clone the repository:

```bash
git clone https://github.com/tanishkas-ch/Abhivyakti-AI.git
```

2. Navigate to the project directory:

```bash
cd Abhivyakti-AI
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
python app.py
```

## Future Enhancements

* Support for a larger sign vocabulary
* Sentence generation from continuous signs
* Text-to-speech integration
* Deep learning-based gesture recognition

## Contributors

- Tanishka Chauhan
- Avika Gupta
- Nandani Singh
- Akash Kumar
- Shaurya Gupta
